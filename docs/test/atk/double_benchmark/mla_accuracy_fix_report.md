# MLA FA3/FA4 双标杆精度修复报告

- 日期：2026-12-12
- 分支：`mlav5`
- 代码基线：`MinghuasLab/main` 最新提交 `05e8c70`
- 环境：CANN 9.3.0，Ascend 910B3，`ASCEND_RT_VISIBLE_DEVICES=7`
- 判据：`max_re_ratio=2.0`、`avg_re_ratio=1.2`、`root_mean_squared_ratio=1.2`；bf16 用例的 RMS 判据为 `2.0`
- 说明：本轮没有放宽任何精度阈值。

## 1. 结论

本轮针对 FA3 func、FA4 func、FA4 varlen 三个双标杆接口，复跑了历史失败用例集。已知失败集全部通过：

| 接口 | 历史失败集 | 本轮结果 | 最差 max 比例 | 最差 avg 比例 | 最差 RMS 比例 |
| --- | ---: | ---: | ---: | ---: | ---: |
| FA3 func | 5 | **5/5 通过** | 1.0 | 0.5035 | 0.5844 |
| FA4 func | 16 | **16/16 通过** | 1.0499（706） | 0.6729（1348） | 1.0038（583） |
| FA4 varlen | 13 | **13/13 通过** | 1.3196（343） | 0.6191（1718） | 0.99997（1955） |

结论：三个接口在本轮历史失败集上均未再复现精度失败。更大范围的 2000 条随机 sweep 结果见第 4 节。

### FA4 2000 条全量回归

使用修正后的 FA4 func、FA4 varlen 独立 benchmark 实现，对两个接口各 2000 条用例做 4 路并行回归，判据未放宽。

| 接口 | 用例数 | 执行成功 | 通过 | 失败 | 通过率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| FA4 func | 2000 | 2000 | **2000** | 0 | **100%** |
| FA4 varlen | 2000 | 2000 | **2000** | 0 | **100%** |

最差指标：

| 接口 | 最差 max 比例 | 最差 avg 比例 | 最差 RMS 比例 |
| --- | ---: | ---: | ---: |
| FA4 func | 1.53991（967） | 0.65897（1135） | 1.00333（187） |
| FA4 varlen | 1.85981（1857） | 0.81022（284） | 1.03751（231） |

## 2. 本轮验证结果

### 2.1 FA3 func 5 条历史失败用例

| id | max 比例 | avg 比例 | RMS 比例 | 结果 |
| --- | ---: | ---: | ---: | --- |
| 215 | 1.0 | 0.1852 | 0.4795 | 通过 |
| 852 | 1.0 | 0.0876 | 0.3648 | 通过 |
| 864 | 1.0 | 0.5035 | 0.5844 | 通过 |
| 1215 | 1.0 | 0.2921 | 0.5513 | 通过 |
| 1601 | 1.0 | 0.2513 | 0.5251 | 通过 |

报告目录：

`docs/test/atk/double_benchmark/interfaces/fa3_func/atk_output/fa3_func_failed_5_2026-12-12-17-10-04-158528/report/`

### 2.2 FA4 func 16 条历史失败用例

- 通过：16/16
- 执行失败：0
- 最差 max 比例：1.0499（706）
- 最差 avg 比例：0.6729（1348）
- 最差 RMS 比例：1.0038（583）

报告目录：

`docs/test/atk/double_benchmark/interfaces/fa4_func/atk_output/fa4_func_failed_16_2026-12-12-17-21-38-308946/report/`

### 2.3 FA4 varlen 13 条历史失败用例

- 通过：13/13
- 执行失败：0
- 最差 max 比例：1.3196（343）
- 最差 avg 比例：0.6191（1718）
- 最差 RMS 比例：0.99997（1955）

报告目录：

`docs/test/atk/double_benchmark/interfaces/fa4_varlen/atk_output/fa4_sync_cases_2026-12-12-15-28-57-421948/report/`

### 2.4 相关单测

`python -m pytest tests/test_flash_attn_npu_v4.py -k v4_mla -q`：**4 passed**。

## 3. 复跑命令

```bash
export TK=/home/w00811046/cann/cann-9.3.0/cann-9.3.0
export ASCEND_TOOLKIT_HOME=$TK ASCEND_HOME_PATH=$TK ASCEND_OPP_PATH=$TK/opp ASCEND_AICPU_PATH=$TK
export LD_LIBRARY_PATH=$TK/lib64:$TK/lib64/plugin/opskernel:$TK/lib64/plugin/nnengine:/usr/local/Ascend/driver/lib64
export TMPDIR=/home/w00811046/tmp
export ASCEND_RT_VISIBLE_DEVICES=7
source "$TK/set_env.sh"
```

FA3 func：

```bash
cd docs/test/atk/double_benchmark/interfaces/fa3_func
atk task -c /tmp/fa3_func_failed_5.json -n nodes_accuracy_cpu.yaml -p . \
  --task accuracy --bm_device cpu --single_process --log warning --save_data output
```

FA4 func：

```bash
cd docs/test/atk/double_benchmark/interfaces/fa4_func
atk task -c /tmp/fa4_func_failed_16.json -n nodes_accuracy_cpu.yaml -p . \
  --task accuracy --bm_device cpu --single_process --log warning --save_data output
```

FA4 varlen：

```bash
cd docs/test/atk/double_benchmark/interfaces/fa4_varlen
atk task -c /home/w00811046/tmp/fa4_sync_cases.json -n nodes_accuracy_cpu.yaml -p . \
  --task accuracy --bm_device cpu --single_process --log warning --save_data output
```

## 4. 2000 条随机 sweep（-dt 1000）

使用固定 seed `20261212`，每个接口生成 2000 条用例，按 4 个分片（4×500）并行执行。最新 FA4 回归使用修正后的标杆，`OMP_NUM_THREADS=8`，精度判据不变。

| 接口 | 总数 | 执行成功 | 执行失败 | 精度通过 | 精度失败 |
| --- | ---: | ---: | ---: | ---: | ---: |
| FA3 func | 2000 | 2000 | 0 | **2000** | 0 |
| FA4 func | 2000 | 2000 | 0 | **2000** | 0 |
| FA4 varlen | 2000 | 2000 | 0 | **2000** | 0 |

最差指标：

| 接口 | 最差 max 比例 | 最差 avg 比例 | 最差 RMS 比例 |
| --- | ---: | ---: | ---: |
| FA3 func | 1.236（1900） | 0.653（28） | 0.612（533） |
| FA4 func | 1.53991（967） | 0.65897（1135） | 1.00333（187） |
| FA4 varlen | 1.85981（1857） | 0.81022（284） | 1.03751（231） |

最新 FA4 全量结果：

- FA4 func：2000/2000 通过，首轮失败用例 746 已修复。
- FA4 varlen：2000/2000 通过。

结论：最新 2000 条 sweep 中 FA3 func、FA4 func、FA4 varlen 均**全量通过**，未放宽任何精度阈值。
