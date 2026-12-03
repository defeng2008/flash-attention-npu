# cann_mem_compare —— ATK BNSD 显存对比用例

对候选 `flash_attn_npu_3/4` 与 CANN 标杆 `torch_npu.npu_fused_infer_attention_score`
（下文简称 FIA）做**同 shape 显存峰值对比**，判据为：

```
候选峰值显存 / FIA 峰值显存 <= 1.05        # 即劣化不超过 5%
```

该阈值写在每个 `*_mem.yaml` 的 `standard.mem: 1.05`。单条用例的输入+输出总量控制
在 500MB~700MB（目标 600MB），由各接口的 `generate_*_mem.py` 按总量反推 batch。
ATK 在总量 ≥500MiB 时会尝试 L2 豁免；本机 chip model 为 `Unknown`、L2 大小为 0，
`l2_cache_pass` 恒为 False，因此仍按严格 5% 判定，不会因体积变大而放松。

## 目录结构

```
cann_mem_compare/
├── run_memory.sh                 # 汇总入口（--interfaces / --card）
├── verify_memory.py              # 解析报告 xlsx，逐用例复核 ratio<=1.05
├── cases/                        # atk case 生成的 cases.json（共享）
└── interfaces/
    ├── fa3_func/                 # flash_attn_npu_3.flash_attn_func
    ├── fa3_kvcache/              # flash_attn_npu_3.flash_attn_with_kvcache
    └── fa4_func/                 # flash_attn_npu_4.flash_attn_func
```

每个接口目录包含：

| 文件 | 作用 |
| --- | --- |
| `<iface>_mem.yaml` | 用例定义（dtype/形状/属性/`mem: 1.05`） |
| `generate_<iface>_mem.py` | 跨输入约束（Hkv 整除、causal、cache_seqlens） |
| `execute_<iface>_mem.py` | ATK 适配器：候选走 BNSD 视图，标杆走 FIA |
| `benchmark_<iface>_mem.py` | CPU golden（仅为 `device=cpu` 分支保留） |
| `nodes_memory_cann.yaml` | 两个 npu 节点：`candidate`（候选）与 `fia_cann`（标杆，`is_bm`） |
| `run_memory.sh` | 单接口执行：生成 → `atk task --task memory_device` |

## 环境

- conda：`ascend`（含 `atk`、`torch_npu`、`flash_attn_npu_3`、`flash_attn_npu_4`）
- CANN：默认加载 `/home/w00811046/cann/cann-9.2.0/ascend-toolkit/set_env.sh`
- 卡：通过 `--card/ATK_CARD` 映射到 `ASCEND_RT_VISIBLE_DEVICES`，避免多卡机器上
  故障卡（如物理卡 1）被部分 kernel 误用。

> 注意：不要把工作区里只有 Python 源码、没有 `.so` 的 `flash_attn_npu_3/4`
> 目录加入 `sys.path`，否则会遮蔽已安装的包。`run_memory.sh` 只在接口目录执行。

## 使用

```bash
# 全部 3 个接口（默认物理卡 0）
./run_memory.sh

# 指定接口 / 指定卡
./run_memory.sh --interfaces fa3_func,fa3_kvcache --card 3

# 只跑单接口
cd interfaces/fa3_kvcache && bash run_memory.sh

# 复核最新报告（也可传报告 xlsx 或接口目录）
python verify_memory.py
python verify_memory.py interfaces/fa3_kvcache
```

报告位于 `interfaces/<iface>/atk_output/<task>/report/*_reports_*.xlsx`。
`verify_memory.py` 读取 `statistic` sheet 的
`npu_candidate_分配内存（MB）` 与 `npu_fia_cann_分配内存（MB）` 计算 ratio，
任一用例 ratio>1.05 或运行失败即返回非 0。

## 接口映射

| 接口 | 候选 API | 布局 | FIA 映射 | 平台 |
| --- | --- | --- | --- | --- |
| fa3_func | `flash_attn_npu_3.flash_attn_func` | BNSD 存储、BSND 视图 | `input_layout="BNSD"` | 910/950 |
| fa3_kvcache | `flash_attn_npu_3.flash_attn_with_kvcache` | BNSD 存储、BSND 视图 | `input_layout="BNSD"` + `actual_seq_lengths_kv=cache_seqlens` | 910/950 |
| fa4_func | `flash_attn_npu_4.flash_attn_func` | BNSD 存储、BSND 视图 | `input_layout="BNSD"` | 950 |

BNSD 约定：连续 BNSD 存储通过 `t.transpose(1, 2).contiguous().transpose(1, 2)`
作为 BSND 视图交给候选；FIA 侧再 `transpose(1, 2)` 还原为连续 BNSD（无拷贝）。

## 形状设计

- **总量约束**：每条用例的输入+输出总量（含输出张量）控制在 500MB~700MB，目标 600MB。
  生成器先固定 S/H/D（kvcache 还有 capacity），再用 `_fit_batch()` 反推 batch：
  - func：`per_batch = 2*S*D*(3*Hq + 2*Hkv)`（q/qv/out + k/v，fp16/bf16 各 2 字节）。
  - kvcache：`per_batch = 2*D*(3*Sq*Hq + 2*capacity*Hkv)`（q/qv/out + k_cache/v_cache）。
- func：`S∈[1024,2048]`、`H∈[8,16]`、`D=128`，batch 由总量反推（约 19–75）。
  qv 虽不参与计算，但仍计入输入总量。
- kvcache：结构参考 `/home/w00811046/docs/kvcachev3.yaml`，尺寸按 500MB~700MB 调整：
  `Sq∈[1024,2048]`、`capacity∈[2048,4096]`、`H∈[8,16]`、`D=128`，batch 约 15–50。
  `D=8` 生成时向上取整到 16（FIA 要求 headDim 16 对齐），GQA 整除与 `cache_seqlens`
  由生成器保证。

每个接口 `dtype_numbers: 8`，覆盖 `fp16/bf16` 各 8 条，共 **16 条/接口**。实测总量：
fa3_func 600.0–608.0MB、fa3_kvcache 588.2–616.2MB、fa4_func 600.0–608.0MB。

## 910 回归结果（device 0，2026-12-03）

| 接口 | 用例数 | 失败 | max ratio | 结论 |
| --- | --- | --- | --- | --- |
| fa3_kvcache | 16 | 0 | 0.9197 | PASS |
| fa3_func | 16 | 0 | 0.8916 | PASS |

候选内核每次调用有约 50MB 的固定 workspace，因此旧的小 shape 用例（总量仅几 MB）
会出现 ratio 严重失真。把总量提高到 500MB~700MB 后，固定开销被摊薄，两个 910 接口
均在严格 `mem: 1.05` 下通过（ratio 0.89~0.92）。

`fa4_func` 面向 950，本机（910B3）不执行；在 950 机器上直接
`./run_memory.sh --interfaces fa4_func` 即可。
