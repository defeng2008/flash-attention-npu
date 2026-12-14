# fa4\_varlen 用例精度失败分析报告

- 日期：2026-12-08
- 用例：`/home/w00811046/docs/syncfa4.csv`（13 条失败用例）
- 环境：CANN `/home/w00811046/cann/cann-9.3.0/cann-9.3.0`，conda `cann`，`ASCEND_RT_VISIBLE_DEVICES=7`
- 工程：`docs/test/atk/double_benchmark/interfaces/fa4_varlen`
- 判据：各用例 json 的 `standard.acc.cv_fused_double_benchmark`，`max_re_ratio=2.0`、`avg_re_ratio=1.2`、`root_mean_squared_ratio=1.2`（bf16 部分用例为 2.0）。**判据未做任何放宽。**

## 0. 结论（TL;DR）

13 条失败由三类相互独立的根因造成，全部定位到**标杆/选路缺陷**，NPU 内核本身没有精度回归：

| 类别 | 用例 | 判定 | 状态 |
| --- | --- | --- | --- |
| A. GEMV 选路在窗口归一化之前求值，带窗口的 MLA decode 被派给无窗口的 GEMV 内核 | 334/343/350/351/353/505/516/628/631/785（10 条） | host 选路 bug | 已修复（关闭 GEMV，全走通用 FAInfer） |
| B. CPU 低精度标杆用全局 max + 归一化概率量化，未复现内核的 512 列分块 online softmax | 1952、1955（2 条，边际） | 标杆缺陷 | 已修复 |
| C. CPU 标杆把**首个 KV stack** 也按 running-max 滞后 4 起算，fp16 量化格点整体错位 | 1718（1 条） | 标杆缺陷 | 已修复 |

修复后：CSV 13 条 **13/13 通过**；既有 `cases/all_fa4_varlen.json` 50 条 **50/50 通过**；`pytest -k v4_mla` **7 passed**。

关键证据：

- A：`mla_decode_gemv.hpp` 全文不含 window/mask 逻辑；10 条用例的 `Actual_最大相对误差` 为 548～4136（与"忽略窗口、退化成全局 attention"的输出差异同规模），关闭 GEMV 后降到 0.046～0.53。
- B：1955 的 `Benchmark_最大相对误差` 由 1.141 抬到 2.447（与内核 2.447 相同），比例由 2.137 降到 1.000。
- C：1718 逐元素 **fp16 位级一致率 76.3% → 98.1%**，标杆最大相对误差 0.1326 → **0.342301**，与内核的 0.342301 完全相同。

***

## 1. 用例构成

| id | dtype | q / k / v | kv | window | qv | 类别 |
| --- | --- | --- | --- | --- | --- | --- |
| 334 | bf16 | `[1,9,64]` / `[256,1,64]` / `[256,1,512]` | 256 | (128,-1) | 有 | A |
| 343 | fp16 | `[1,16,64]` / `[255,1,64]` / `[255,1,512]` | 255 | (64,64) | 有 | A |
| 350 | bf16 | `[1,17,64]` / `[256,1,64]` / `[256,1,512]` | 256 | (128,128) | 有 | A |
| 351 | bf16 | `[1,17,64]` / `[256,1,64]` / `[256,1,512]` | 256 | (128,128) | 有 | A |
| 353 | fp16 | `[1,20,64]` / `[256,1,64]` / `[256,1,512]` | 256 | (128,128) | 有 | A |
| 505 | bf16 | `[1,8,64]` / `[384,1,64]` / `[384,1,512]` | 384 | (128,64) | 有 | A |
| 516 | bf16 | `[1,15,64]` / `[384,1,64]` / `[384,1,512]` | 384 | (64,64) | 有 | A |
| 628 | bf16 | `[1,15,64]` / `[512,1,64]` / `[512,1,512]` | 512 | (128,64) | 有 | A |
| 631 | fp16 | `[1,16,64]` / `[512,1,64]` / `[512,1,512]` | 512 | (64,-1) | 有 | A |
| 785 | fp16 | `[1,20,64]` / `[1025,1,64]` / `[1025,1,512]` | 1025 | (64,128) | 有 | A |
| 1718 | fp16 | `[15,16,192]` / `[1025,16,192]` / `[1025,16,128]` | 1025 | (-1,-1) | 无 | C |
| 1952 | fp16 | `[1025,17,64]` / `[1025,1,64]` / `[1025,1,512]` | 1025 | (128,64) | 有 | B |
| 1955 | bf16 | `[1025,17,64]` / `[1025,1,64]` / `[1025,1,512]` | 1025 | (-1,-1) | 有 | B |

12 条为 MLA absorbed decode（`q` 只有 1 个 token、`qv` 512 维、`head_size_og+head_size_v=576`），1 条（1718）为常规 varlen prefill（`causal=False`、无窗口、无 `qv`）。

***

## 2. ATK 指标口径（本次用数值反推确认）

- `最大相对误差 = max(|x - ref| / |ref|)`，**只统计 `|ref| ≥ 1e-3` 的元素**；`|ref| < 1e-3` 的元素不参与相对误差，单独计「小值域数错数量」。
- `均方根误差 = sqrt(mean((x - ref)^2))`；`平均相对误差 = mean(|x - ref| / |ref|)`（同样只统计 `|ref| ≥ 1e-3`）。
- 三个比例 = `Actual_指标 / Benchmark_指标`：`Actual` 是 NPU 输出，`Benchmark` 是 CPU 低精度标杆，`ref` 是 cpu fp32 节点（纯 fp32、不做 P 量化）。
- 因此判据的物理含义是：**NPU 的误差不得高于 CPU 低精度标杆的 2 倍**。标杆必须与内核是"同一低精度算法"的两个实现，否则两者的噪声底不可比。

反推校验：1718 用该口径复算 NPU 得 `max=0.342301`，报告值 `0.3422839`（差值来自 fp32/fp64 运算），一致。

***

## 3. 根因 A：GEMV 选路丢失窗口（10 条）

### 3.1 缺陷位置

[flash_api.cpp](../../../../../../csrc/ascend910/flash_attn_npu_4/flash_api.cpp#L388-L455) 中，`is_local` 先初始化为 `false`，GEMV gate 在 L406 求值，而真正的窗口归一化在 **L451** 才执行：

```cpp
388:    bool is_local = false;
...
406:    const bool absorbedDecodeShape = IsMlaDecodeGemvShape(..., paged_KV, is_local, is_causal, seqlen_q);
...
451:    NormalizeAttentionWindow(is_causal, seqlen_q, declared_k, window_size_left, window_size_right, is_causal, is_local);
```

即 gate 判定时 `is_local` **恒为 false**，`window_size_left/right` 从未参与选路。

### 3.2 为什么必然错

`mla_decode_gemv.hpp` 是纯 decode GEMV 内核，**整文件没有 window/mask 逻辑**（`grep window` 命中为 0），等价于全量 attention。而 A 类用例窗口只有 64～128，kv 为 255～1025，被屏蔽的 KV 占 50%～94%（如 350/351 屏蔽 127/256，785 屏蔽 960/1025），输出与窗口 attention 完全不是一个量级。

### 3.3 现象

| id | 原 Actual 最大相对误差 | 原 Benchmark 最大相对误差 | 原比例 (max/avg/rms) |
| --- | --- | --- | --- |
| 334 | 1080 | 0.5234 | 2063 / 824 / 700 |
| 343 | 3930 | 0.1506 | 2.609e4 / 7328 / inf |
| 350 | 708 | 0.3594 | 1970 / 708 / 736 |
| 351 | 644 | 0.2461 | 2617 / 486 / 620 |
| 353 | 1035 | 0.07758 | 1.334e4 / 3258 / 4248 |
| 505 | 548 | 0.2197 | 2494 / 780 / 784 |
| 516 | 564 | 0.1079 | 5227 / 852 / 852 |
| 628 | 628 | 0.1367 | 4593 / 708 / 728 |
| 631 | 1484 | 0.07947 | 1.867e4 / 8172 / inf |
| 785 | 4136 | 0.04645 | 8.905e4 / 9608 / inf |

### 3.4 修复

```diff
+    // The absorbed-MLA decode GEMV path is retired: it has no causal or
+    // sliding-window masking, so every shape runs the generic FAInfer kernel.
+    const bool mlaDecodeGemvShape = false;
```

`fwd_args.mlaDecodeGemv`、`partialBase`、GEMV tiling 分支随之全部失效，10 条用例改走 `SplitFuse::FAInfer`（`mha_fwd_kvcache.cpp`），该路径原生支持 causal/sliding-window。

> 注：`absorbedDecodeShape`（L406）仍保留，用于选择 host tiling 而非 AICPU metadata 调度，与内核选择无关，数值上两条路径等价。

***

## 4. 根因 B：标杆未复现 512 列分块 online softmax（1952、1955）

### 4.1 内核的真实链路

- KV 按 `MAX_KV_STACK_LEN = 512` 分 stack（`fa_split.h`）；
- 每个 stack 用 running max `gm` 做 online softmax，允许**滞后 4**：`hm = max(gm, lm - 4)`；embed>256 且 kv>512 时改为精确 max（`exactMaxNeeded`）；
- P 量化的是**未归一化的 exp**（`online_softmax.hpp::DownCastP`，bf16 用 `CAST_RINT`、fp16 用 `CAST_NONE`，两者都是 RNE）；
- 归一化用 **fp32 未量化的行和** `ls`（`CalcLocalRowSum`），不是量化后 P 的和；
- 跨 stack 的累加 `go/gl` 都是 fp32，中间 O 经 GM 以 fp32 回写（`rescale_o.hpp`）。

### 4.2 原标杆的偏差

原实现沿用 fa3 风格：**全局 max** + 先归一化再量化概率。两者差异不只是"分块顺序"，而是**量化对象不同**（归一化概率 vs 未归一化 exp）与**量化格点不同**（全局 max vs 每 stack 的 running max），产生的噪声不再是同一随机过程。

证据（1955，无窗口，不受 A 影响）：标杆最大相对误差 1.141 → 2.447，而内核是 2.447；比例 2.137（失败）→ 1.000。

***

## 5. 根因 C：标杆首块 running max 起算错误（1718）

### 5.1 现象

| 指标 | Actual (NPU) | Benchmark (CPU) | 比例 |
| --- | --- | --- | --- |
| 最大相对误差 | 0.3423 | 0.1326（CSV 中为 0.1401） | 2.58（失败） |
| 平均相对误差 | 3.023e-4 | 2.545e-4 | 0.619 |
| 均方根误差 | 4.744e-4 | 5.383e-4 | 0.881 |

平均与均方根都说明两者是**统计等价**的两个实现，只有 max 差 2.58 倍。

### 5.2 失败元素

`idx=30391`（q\_row=14，head=13，d=55）：`|ref| = 2.056e-3`（几乎是最小的输出），该行 top-1 概率 **0.997**，输出是 3 量级项的相消残差。此时一个 fp16 ulp 的 P 量化差异即产生 `2.4e-4 × 3 ≈ 7e-4` 绝对误差 → 34% 相对误差。NPU 在该元素误差 7.04e-4，标杆 1.79e-4。

### 5.3 根因

内核从**首个 KV stack 自身的行最大值**起算（`dm = 1`），只有后续 stack 才允许滞后 4。原标杆 `gm` 初值取哨兵 `-3e38`，于是首块也走 `hm = max(gm, lm - 4) = lm - 4`：

```
e = exp(s - (lm - 4)) = exp(4) · exp(s - lm)
```

`exp(4) = 54.598` 不是 2 的幂，整块的 fp16 舍入格点因此**整体错位**，量化噪声的实现与内核不同。逐元素位级一致率可以量化这一点：

| 首块规则 | 与内核 fp16 位级一致率 | 标杆最大相对误差 |
| --- | --- | --- |
| `hm = max(gm, lm - 4)`（原实现） | 76.3% | 0.1326 |
| `hm = max(gm, lm)`（精确 running max） | 86.3% | — |
| `hm = lm`（首块，本次修复） | **98.1%** | **0.342301** |

剩余 1.9% 的位级差异来自 fp32 S 的累加顺序（Cube MMA vs BLAS，绝对差约 5e-5），属于不可消除的实现差异。

### 5.4 修复

```diff
-    gm = torch.full((num_heads, q_len), MASK_SENTINEL, dtype=scores.dtype)
+    gm = None
     for kv_start in range(0, kv_len, KV_TILE):
         lm = s_chunk.max(dim=-1).values
-        hm = torch.maximum(gm, lm - threshold)
-        dm = torch.exp(gm - hm)
+        if gm is None:                 # 首块：内核以本块行最大值起算
+            hm = lm
+            dm = torch.ones_like(lm)
+        else:
+            hm = torch.maximum(gm, lm - threshold)
+            dm = torch.exp(gm - hm)
```

该修改**提升了标杆保真度**（位级一致率 76.3% → 98.1%），不是放宽标杆：标杆平均相对误差由 1.676e-4 降到 1.540e-4，最大相对误差变大只是因为与内核命中了同一个相消元素。

***

## 6. 修复清单

| 文件 | 修改 |
| --- | --- |
| `csrc/ascend910/flash_attn_npu_4/flash_api.cpp` | `mlaDecodeGemvShape = false`，GEMV 路径下线，全部走 FAInfer |
| `docs/test/atk/double_benchmark/interfaces/fa4_varlen/benchmark_fa4_varlen.py` | 低精度标杆复现 512 列分块 online softmax（fp32 `gm/gl/go`、P 量化未归一化 exp、fp32 行和归一化）；首块 `hm = lm`、`dm = 1` |
| `tests/test_flash_attn_npu_v4.py` | 新增 v4 MLA window 用例（`test_v4_mla_varlen_window`），覆盖 `q_v` + 滑窗 |

***

## 7. 回归结果

### 7.1 CSV 13 条（保留原窗口参数，报告 `atk_output/fa4_sync_cases_2026-12-08-18-35-08-322487`）

| id | 原比例 max/avg/rms | 修复后 max/avg/rms | 修复后 Actual / Benchmark 最大相对误差 |
| --- | --- | --- | --- |
| 334 | 2063 / 824 / 700 | **1.000 / 0.372 / 0.569** | 0.5252 / 0.5252 |
| 343 | 2.609e4 / 7328 / inf | **1.320 / 0.265 / 0.428** | 0.1987 / 0.1506 |
| 350 | 1970 / 708 / 736 | **1.000 / 0.150 / 0.484** | 0.3601 / 0.3601 |
| 351 | 2617 / 486 / 620 | **1.000 / 0.172 / 0.475** | 0.2462 / 0.2462 |
| 353 | 1.334e4 / 3258 / 4248 | **1.000 / 0.164 / 0.419** | 0.07755 / 0.07755 |
| 505 | 2494 / 780 / 784 | **1.000 / 0.202 / 0.548** | 0.2198 / 0.2198 |
| 516 | 5227 / 852 / 852 | **1.000 / 0.218 / 0.620** | 0.1078 / 0.1078 |
| 628 | 4593 / 708 / 728 | **1.000 / 0.106 / 0.406** | 0.1364 / 0.1364 |
| 631 | 1.867e4 / 8172 / inf | **1.000 / 0.221 / 0.486** | 0.07944 / 0.07944 |
| 785 | 8.905e4 / 9608 / inf | **0.105 / 0.124 / 0.378** | 0.04644 / 0.4402 |
| 1718 | 2.443 / 0.619 / 1.000 | **1.000 / 0.619 / 0.972** | 0.3423 / 0.3423 |
| 1952 | 2.150 / 0.273 / 0.707 | **1.000 / 0.273 / 0.622** | 2.155 / 2.155 |
| 1955 | 2.137 / 0.391 / 1.344 | **1.000 / 0.391 / 1.000** | 2.447 / 2.447 |

13 条中 11 条的 `Actual_最大相对误差` 与 `Benchmark_最大相对误差` **完全相同**，说明标杆已逐元素复现内核的最差元素。

### 7.2 既有全量（`cases/all_fa4_varlen.json`，50 条，其中 38 条带非默认窗口）

- 50/50 通过；最差 max 比例 1.442（id38），其余均 < 1.2。

### 7.3 UT

- `python -m pytest tests/test_flash_attn_npu_v4.py -k "v4_mla" -q` → 7 passed。

***

## 8. 遗留与建议

1. **用例子集必须保留 `attr_tuple`**：`window_size` 在 ATK 的 case json 里是嵌套的 `attr_tuple` 列表，从 CSV 重建子集时若只取 `inputs` 中的 dict，会静默丢掉窗口，得到"无窗口也能通过"的假绿。建议子集直接使用 CSV 的 `用例json信息` 原文。
2. **v3 仍开着 GEMV**：`csrc/ascend910/flash_attn_npu_3/flash_api.cpp` 的 GEMV 选路仍在（此前只加了窗口保护）。若 GEMV 要整体下线，v3 需同步关闭。
3. **选路顺序隐患**：`IsMlaDecodeGemvShape` 依赖的 `is_local` 在窗口归一化之前求值。本次已通过下线 GEMV 消除影响，但 `absorbedDecodeShape` 仍在用同一个 stale 值选择 tiling 路径；后续如需恢复该形状的 metadata 调度，应先做窗口归一化再判定。
4. **不可消除的残差**：fp32 S 的累加顺序（Cube MMA vs CPU BLAS）导致 1.9% 元素存在 1 ulp 差异，这是双标杆体系的本底，不再追查。

***

## 9. 附录：复跑命令

```bash
export TK=/home/w00811046/cann/cann-9.3.0/cann-9.3.0
export ASCEND_TOOLKIT_HOME=$TK ASCEND_HOME_PATH=$TK ASCEND_OPP_PATH=$TK/opp ASCEND_AICPU_PATH=$TK
export LD_LIBRARY_PATH=$TK/lib64:$TK/lib64/plugin/opskernel:$TK/lib64/plugin/nnengine:/usr/local/Ascend/driver/lib64
export PYTHONPATH=$TK/python/site-packages PATH=$TK/bin:$PATH TMPDIR=/home/w00811046/tmp
export ASCEND_RT_VISIBLE_DEVICES=7
conda activate cann

cd docs/test/atk/double_benchmark/interfaces/fa4_varlen
# CSV 13 条（子集 json 需保留 attr_tuple 窗口）
atk task -c /home/w00811046/tmp/fa4_sync_cases.json -n nodes_accuracy_cpu.yaml -p . \
  --task accuracy --bm_device cpu --single_process --log warning --save_data output
# 既有 50 条全量
atk task -c ../../cases/all_fa4_varlen.json -n nodes_accuracy_cpu.yaml -p . \
  --task accuracy --bm_device cpu --single_process --log warning --save_data output
```

关键文件：

- 标杆：`docs/test/atk/double_benchmark/interfaces/fa4_varlen/benchmark_fa4_varlen.py`
- 执行器：`docs/test/atk/double_benchmark/interfaces/fa4_varlen/execute_fa4_varlen.py`
- Host 选路：`csrc/ascend910/flash_attn_npu_4/flash_api.cpp`
- 内核链路：`mha_fwd_kvcache.cpp`、`online_softmax.hpp`、`rescale_o.hpp`、`combine_scale.hpp`
