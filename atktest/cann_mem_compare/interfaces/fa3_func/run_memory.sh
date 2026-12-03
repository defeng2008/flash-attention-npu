#!/usr/bin/env bash
# fa3_kvcache —— npu(候选) vs CANN FIA(npu) 峰值显存对比
#
# 流程（yaml 是唯一真值，用例全部由 atk case 生成、不再手写）：
#   1) atk case -f <stem>.yaml -p .  ->  result/<stem>/json/all_<stem>.json
#   2) cp 到 <cat>/cases/all_<stem>.json
#   3) atk task -c cases/all_<stem>.json ... 执行并产出显存报告
#
# 环境约定：conda 环境 ascend（已装 atk + torch_npu + flash_attn_npu_3/4）/
#          CANN set_env.sh（默认 /home/w00811046/cann/cann-9.2.0/ascend-toolkit）
set -euo pipefail

export CONDA_ENV="${ATK_CONDA_ENV:-ascend}"
export TMPDIR="${TMPDIR:-${HOME:-/tmp}/tmp}"
mkdir -p "${TMPDIR}"
ATK="${ATK_BIN:-atk}"

# 加载 CANN 运行环境（torch_npu 需要 libhccl.so 等）
if [ -z "${CANN_ROOT:-}" ]; then
  for _d in "${ASCEND_HOME:-}" "${HOME}"/cann/cann-9.2.0/ascend-toolkit \
            "${HOME}"/cann/*/ascend-toolkit \
            /usr/local/Ascend/ascend-toolkit/latest /usr/local/Ascend/ascend-toolkit/* \
            /home/*/cann/*/ascend-toolkit; do
    if [ -n "${_d}" ] && [ -f "${_d}/set_env.sh" ]; then CANN_ROOT="${_d}"; break; fi
  done
fi
if [ -n "${CANN_ROOT:-}" ] && [ -f "${CANN_ROOT}/set_env.sh" ]; then
  # shellcheck disable=SC1091
  source "${CANN_ROOT}/set_env.sh"
else
  echo "[error] 找不到 CANN set_env.sh（torch_npu 依赖它）。请指定后重试：" >&2
  echo "        export CANN_ROOT=/usr/local/Ascend/ascend-toolkit/latest" >&2
  exit 1
fi

# 已激活环境里有 atk 就直接用，否则经 conda run 进入 CONDA_ENV
if command -v "${ATK}" >/dev/null 2>&1; then
  ATK_CMD=("${ATK}")
else
  ATK_CMD=(conda run --no-capture-output -n "${CONDA_ENV}" "${ATK}")
fi

INTERFACE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INTERFACE_NAME="$(basename "${INTERFACE_DIR}")"
DELIVERY_DIR="$(cd "${INTERFACE_DIR}/../../.." && pwd)"
CASE_DIR="${DELIVERY_DIR}/cann_mem_compare/cases"
SEED="${ATK_SEED:-20261113}"
# 候选与 FIA 标杆同在 device 0，必须串行执行，否则两节点并发跑同一张卡会互相踩显存
_SP="--single_process"

# --card N：限定可见卡为物理卡 N，nodes 里仍用逻辑 device 0。
# 本机 910B3 的物理卡 1 处于 Alarm/Critical，若不禁用可见性，某些 kernel 会误用 card 1。
export ASCEND_RT_VISIBLE_DEVICES="${ATK_CARD:-0}"
NODES_FILE="nodes_memory_cann.yaml"

mkdir -p "${CASE_DIR}"
cd "${INTERFACE_DIR}"

gen_case() {
  local yaml="$1" stem="$2"
  "${ATK_CMD[@]}" case -f "${yaml}" -p . -s "${SEED}" --log warning
  cp "result/${stem}/json/all_${stem}.json" "${CASE_DIR}/all_${stem}.json"
  echo "[gen] ${yaml} -> ${CASE_DIR}/all_${stem}.json"
}

run_case() {
  "${ATK_CMD[@]}" task \
    -c "$1" \
    -n "${NODES_FILE}" \
    -p . \
    --task memory_device \
    --bm_device npu \
    ${_SP} \
    --log warning \
    --save_data input \
    --save_data output
}

STEMS=()
for yaml in "${INTERFACE_NAME}"*.yaml; do
  [ -e "${yaml}" ] || continue
  stem="$(basename "${yaml}" .yaml)"
  gen_case "${yaml}" "${stem}"
  STEMS+=("${stem}")
done
if [ "${#STEMS[@]}" -eq 0 ]; then
  echo "[error] ${INTERFACE_DIR} 下没有 ${INTERFACE_NAME}*.yaml" >&2
  exit 1
fi
for stem in "${STEMS[@]}"; do
  run_case "${CASE_DIR}/all_${stem}.json"
done

echo "[done] ${INTERFACE_NAME} (cann_mem_compare) -> ${CASE_DIR}"
