#!/usr/bin/env bash
# cann_mem_compare 汇总入口：依次执行 3 个接口的 npu(候选) vs CANN FIA(标杆) 显存对比。
#
# 用法：
#   ./run_memory.sh                          # 全部 3 个接口，物理卡 0
#   ./run_memory.sh --interfaces fa3_kvcache # 只跑指定接口（逗号分隔）
#   ./run_memory.sh --card 3                 # 指定物理卡（映射为 ASCEND_RT_VISIBLE_DEVICES）
#
# 环境：conda ascend（atk + torch_npu + flash_attn_npu_3/4）；
#       CANN set_env.sh 由各接口脚本自动加载。
set -euo pipefail

INTERFACES="fa3_func fa3_kvcache fa4_func"
CARD="${ATK_CARD:-0}"

while [ $# -gt 0 ]; do
  case "$1" in
    --interfaces) INTERFACES="${2//,/ }"; shift 2 ;;
    --card) CARD="$2"; shift 2 ;;
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
    *) echo "[error] 未知参数: $1" >&2; exit 2 ;;
  esac
done

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export ATK_CARD="${CARD}"
export PATH="${HOME}/miniconda3/envs/ascend/bin:${PATH}"

for name in ${INTERFACES}; do
  dir="${ROOT_DIR}/interfaces/${name}"
  if [ ! -f "${dir}/run_memory.sh" ]; then
    echo "[error] 接口不存在: ${name} (${dir})" >&2
    exit 2
  fi
  echo "============================================================"
  echo "[run] ${name} (card ${CARD})"
  echo "============================================================"
  bash "${dir}/run_memory.sh"
done

echo "[done] interfaces: ${INTERFACES}"
