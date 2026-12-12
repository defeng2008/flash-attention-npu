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

结论：三个接口在本轮失败集上均未再复现精度失败。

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

## 4. 风险与后续

1. FA3 func 的低精度标杆增加了 score 分块归约，CPU 标杆耗时会有所增加，需要在全量随机 sweep 中关注总耗时。
2. 本轮验证目标是三个接口的历史失败用例集；正式合入前建议再执行一次各接口全量 `cases/all_*.json` 回归。
3. FA4 func 和 FA4 varlen 本轮未新增代码修改，后续若扩大随机形状范围，仍需关注 MLA 近零输出的抵消敏感性。
