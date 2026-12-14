# fa3\_func 用例大面积失败分析报告

- 日期：2026-12-04
- 用例：`/home/w00811046/docs/fa3fumc.yaml`
- 环境：CANN `/home/w00811046/cann`，conda `cann`，`ASCEND_RT_VISIBLE_DEVICES=6`
- 工程：`docs/test/atk/double_benchmark/interfaces/fa3_func`

## 0. 结论（TL;DR）

测试人员反馈 fa3\_func 用例失败率超过 80%。本地复现与 fp64 仲裁表明：**失败不是 NPU 内核精度回归，而是「标杆缺陷 + 测试数据超出算子数值合理域」两类问题叠加。**

| 类别                                                                                   | 占比（抽样）   | 判定     | 状态               |
| ------------------------------------------------------------------------------------ | -------- | ------ | ---------------- |
| A. 标杆 mask 用 `-1e4` 数值哨兵，大 logits 下被屏蔽 KV 泄漏进 softmax                                | 2/4 失败用例 | 标杆 bug | **已修复**，对应用例转为通过 |
| B. `nd(mean∈[-100,100], std∈[1,25])` + `0.1% ×1000` 离群使 logits 达 1e4\~1e6，softmax 病态 | 2/4 失败用例 | 测试数据问题 | 未修，需调整数据域或判据     |

关键证据：同一二进制在原 `[-5,5]` 数据域下 50/50 通过；失败用例全部含 `nd` 或 ×1000 离群；fp64 复核显示 NPU 误差 ≤ 标杆误差（id63 中 NPU 反而比标杆更准）。

***

## 1. 测试范围与用例构成

`fa3fumc.yaml` 生成 1500 条用例：

- 精度：`fp16` 750 条，`bf16` 750 条；
- 张量输入共 5246 个：`nd` 2618 个（49.9%）、`[-5,5]` 均匀 2098 个（40.0%）、`[-0.001,0.001]` 均匀 530 个（10.1%）；
- 所有 q/k/v 均配置 `outlier_values: [0.001, 1000]`（0.1% 元素 ×1000）；
- 判据（yaml `standard.acc.cv_fused_double_benchmark`）：`max_re_ratio=2`、`avg_re_ratio=1.2`、`root_mean_squared_ratio=1.2`；
- shape 覆盖 1\~4096 的 seqlens、Dq∈{64,192}、Dv=512，含 prefill / decode / causal / window。

### 抽样复现

取 13 条小 shape 用例：id `1,2,3,4,12,16,17,24,26,29,59,63,67`，结果 **9 通过 / 4 失败**（失败率 31%），4 条失败用例 100% 含 `nd` 或 ×1000 离群。

***

## 2. 失败用例现象

| id | 模式                                                 | dtype | 关键输入                                                              | logits 峰值 | 修复前 最大/RMS 比例     |
| -- | -------------------------------------------------- | ----- | ----------------------------------------------------------------- | --------- | ----------------- |
| 59 | prefill，causal，q `[1,32,32,192]`                   | bf16  | q `nd`+离群（absmax 1.01e5，mean 169.5，std 2684）；k `nd`（μ=73.4，σ=3.0） | 1.57e6    | 25876.7 / 58812.4 |
| 67 | prefill，causal，q `[1,17,32,192]`，k `[1,64,32,192]` | bf16  | k `[-5,5]`+离群（absmax 4992）                                        | 3.0e4     | 3040.9 / 62.3     |
| 17 | decode，q `[1,15,32,64]`，kv\_len=1                  | fp16  | v `nd`+离群（absmax 2.99e4）；qv `nd`                                  | 1.7e6     | 66.96 / 373.9     |
| 63 | decode，q `[1,32,32,64]`，kv\_len=1                  | fp16  | k/v/qv 均 `nd`                                                     | 4.8e4     | 7.79 / 5.18       |

***

## 3. 根因 A：标杆 mask 哨兵 `-1e4` 失效（id59、id67）

### 3.1 缺陷位置

`benchmark_fa3_func.py` 的 `_core()` 用固定 `-1e4` 模拟 mask：

```python
scores = scores + mask.to(scores.dtype) * -1e4
```

### 3.2 失效机理

mask 的语义应是「该位置概率严格为 0」，即 `scores = -inf`。用 `-1e4` 近似的前提是：

```
logit_max << 1e4
```

否则被屏蔽位置的分数 `-1e4` 仍可能大于真实最大 logit，`exp()` 后反而成为 softmax 的最大项。

- id59：logits 峰值 1.57e6，992 行中有 **56 行（5.6%）** 发生泄漏 → 标杆把被屏蔽的 k/v 算入输出，与 fp64 的 maxabs 误差达 **2.9e4**（输出量级 2.78e4）；
- id67：logits 3.0e4，512 行中 **2 行** 泄漏 → 标杆与 fp64 的 maxabs 误差 **9.7**（输出量级 5）；
- 而 NPU 相对 fp64 的误差分别只有 0.08% 和 0.3%，说明内核 mask 语义正确。

### 3.3 修复

```diff
-        scores = scores + mask.to(scores.dtype) * -1e4
+        scores = scores.masked_fill(mask, float("-inf"))
```

### 3.4 回归结果（重跑原 4 条失败用例）

| id | 修复前                       | 修复后            | 说明                 |
| -- | ------------------------- | -------------- | ------------------ |
| 59 | 失败（max 25876.7）           | **通过**（比例 1.0） | NPU 与 fp16 标杆逐元素一致 |
| 67 | 失败（max 3040.9）            | **通过**（比例 1.0） | 同上                 |
| 17 | 失败（max 66.96 / rms 373.9） | 仍失败            | 无 mask，属根因 B       |
| 63 | 失败（max 7.79 / rms 5.18）   | 仍失败            | 无 mask，属根因 B       |

ripgrep 确认当前目录仅此一处 `-1e4` 哨兵；若其它接口 benchmark 有同样写法需同步修复。

***

## 4. 根因 B：测试数据超出 MLA 数值合理域（id17、id63）

### 4.1 `nd` 生成的不是激活值

```yaml
random_types: {name: nd, mean: [-100, 100], std: [1, 25]}
outlier_values: [0.001, 1000]
```

ATK 对每个张量抽一次 `μ ~ U(-100,100)`、`σ ~ U(1,25)`，整张量填 `N(μ, σ²)`，再以 0.1% 概率把元素 ×1000。于是张量是「±100 的近似常数 + 小噪声 + 稀疏尖峰」，而不是真实 MLA 中零均值、RMS≈1 的激活。

192 维点积不再是零均值抵消，而是同号累加：

```
E[q·k] = d · μq · μk
```

id59 抽到 μq=85、μk=73：

```
q·k ≈ 192 × 85 × 73 ≈ 1.19e6
logit = 0.0722 × 1.19e6 ≈ 8.6e4   → softmax 完全饱和
```

再叠加 ×1000 离群，单元素贡献可达 `0.0722×8.5e4×73 ≈ 4.5e5`，把 logits 推到 1.57e6。

### 4.2 病态放大：为什么两个实现都对不上

- fp32 在 1.7e6 附近的 ulp = 0.125，logits 仅因累加顺序不同就差 1\~2 ulp；
- softmax 权重比 `e^{Δs}`，Δs=0.125 → 权重差 **13%**；
- 输出 = `Σ p_i v_i`，v 最大 3e4 → 绝对差 0.02\~0.03；
- 若该输出元素本身是 3e4 相消后的近零残差，相对误差被放大到 4%\~数百倍。

id17 实测某元素：NPU=-0.755，CPU=-0.710，fp64=-0.729，差异 0.02\~0.03，正是上述机制。

### 4.3 双标杆判据失效

| id | NPU vs fp64    | 标杆 vs fp64     | Benchmark（fp16 vs fp32） | 结论                        |
| -- | -------------- | -------------- | ----------------------- | ------------------------- |
| 17 | rms 0.10       | rms 0.08       | max 9.66e-4，rms 8.08e-5 | 二者同量级，标杆噪声底塌缩，比例被放大 374 倍 |
| 63 | rms **6.5e-4** | rms **2.3e-3** | max 0.1189，rms 2.10e-4  | NPU 比标杆更准，仍判 7.79 倍超标     |

id17 的 Benchmark RMS 仅 8e-5，是因为 softmax 饱和成 one-hot 后「fp16 标杆 vs fp32 标杆」几乎相同；此时任何不同 tiling/累加顺序造成的 0.1 绝对差都会被误判为精度问题。

### 4.4 为什么说 NPU 没问题

- 正确语义的 `-inf` mask + fp32 QK 累加 + fp32 online softmax + fp32 行和，和 CPU 标杆同精度级；
- fp64 仲裁：id59/id67 NPU 误差 0.08%/0.3%，标杆错整个量级；id63 NPU 误差比标杆小 3 倍；
- 原 `[-5,5]` 用例 50/50 通过，同一内核在合理域内无回归。

***

## 5. 建议

1. **标杆**：mask 改 `-inf`（已完成）。若其它 benchmark 有 `-1e4` 写法，同步修复。
2. **数据域**：q/k/v 恢复零均值、RMS O(1) 分布（`[-5,5]` 均匀或 `nd(mean=0, std≤1)`）；离群放大倍数不超过 ~10×，避免 `|q||k|d·scale` 超过 1e3。
3. **判据**：对病态输入改用绝对误差 + 行归一化相对误差，或给 `|ref|` 设下限，避免近零元素放大；极端值鲁棒性应单独建压力用例，不与 O(1) 精度验收混合。
4. **风险未覆盖**：大 shape（B×S² 可达 1e9 元素）存在 OOM 与 650 s 超时风险，本次抽样未覆盖，建议单独确认。

***

## 6. 附录：复跑命令

```bash
# 生成 / 读取用例
# 1500 条：result/fa3fumc/json/all_fa3fumc.json

# 运行 4 条失败用例
conda run -n cann atk task \
  -c /home/w00811046/tmp/fa3an/subset_fix.json \
  -n nodes_accuracy_cpu.yaml -p . \
  --task accuracy --bm_device cpu --single_process --log warning

# 报告
# atk_output/subset_fix_<timestamp>/report/*.xlsx  (statistic / 精度详情)
```

关键文件：

- 标杆：`docs/test/atk/double_benchmark/interfaces/fa3_func/benchmark_fa3_func.py`
- 执行器：`docs/test/atk/double_benchmark/interfaces/fa3_func/execute_fa3_func.py`
- 用例 yaml：`/home/w00811046/docs/fa3fumc.yaml`
