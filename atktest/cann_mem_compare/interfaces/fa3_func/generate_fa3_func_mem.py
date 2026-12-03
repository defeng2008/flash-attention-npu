"""Cross-input constraints for the BNSD ``flash_attn_func`` (v3) memory cases.

Adapted from ``atktest/accuracy/cases/gen/generate_func_v3.py``; only the
registry name changes.  Keeps q/k/v on the same dtype, ``Hq % Hkv == 0`` and
``Sq <= Sk`` for causal cases.
"""

from atk.case_generator.generator.base_generator import CaseGenerator
from atk.case_generator.generator.generate_types import GENERATOR_REGISTRY

HEADS = (2, 4, 8, 16)
MIN_SEQLEN = 2
# 用例总量（输入+输出）控制在 500MB~700MB，目标 600MB。
TARGET_BYTES = 600 * 1024 * 1024
MIN_BYTES = 500 * 1024 * 1024
MAX_BYTES = 700 * 1024 * 1024


def _nearest(value, choices):
    return min(choices, key=lambda candidate: abs(candidate - max(int(value), 1)))


def _fit_batch(per_batch_bytes):
    """按单 batch 字节数反推 batch，使总量落在 [MIN_BYTES, MAX_BYTES]。"""
    if per_batch_bytes <= 0 or per_batch_bytes > MAX_BYTES:
        raise ValueError(f"per-batch bytes {per_batch_bytes} cannot reach the 500-700MB window")
    batch = max(1, int(round(TARGET_BYTES / per_batch_bytes)))
    if batch * per_batch_bytes > MAX_BYTES:
        batch = max(1, int(MAX_BYTES // per_batch_bytes))
    if batch * per_batch_bytes < MIN_BYTES:
        batch = int(MIN_BYTES // per_batch_bytes) + 1
    total = batch * per_batch_bytes
    if not MIN_BYTES <= total <= MAX_BYTES:
        raise ValueError(f"cannot fit total {total} bytes into 500-700MB")
    return batch


def _inputs(case_config):
    return {item.name: item for item in case_config.inputs if not isinstance(item, list)}


@GENERATOR_REGISTRY.register("fa3_func_bnsd_mem_constraints")
class Fa3FuncBnsdMemConstraints(CaseGenerator):
    def after_case_config(self, case_config):
        inputs = _inputs(case_config)
        batch, seqlen_q, heads_q, head_dim = inputs["q"].shape
        seqlen_k = inputs["k"].shape[1]

        heads_q = max(int(heads_q), 2)
        valid_heads = tuple(head for head in HEADS if head <= heads_q and heads_q % head == 0)
        heads_q = _nearest(heads_q, valid_heads)
        heads_kv = _nearest(inputs["k"].shape[2], valid_heads)
        dtype = inputs["q"].dtype

        seqlen = max(int(seqlen_q), int(seqlen_k), MIN_SEQLEN)
        # q/qv/out 为 Sq*Hq*D，k/v 为 S*Hkv*D，均 2 字节 dtype：
        # 6*S*D*Hq + 4*S*D*Hkv 字节/batch（qv 虽不参与计算，仍计入输入总量）。
        batch = _fit_batch(2 * seqlen * head_dim * (3 * heads_q + 2 * heads_kv))

        inputs["q"].shape = [batch, seqlen, heads_q, head_dim]
        for name, shape in (
            ("k", [batch, seqlen, heads_kv, head_dim]),
            ("v", [batch, seqlen, heads_kv, head_dim]),
        ):
            inputs[name].dtype = dtype
            inputs[name].shape = shape

        # qv is exposed but not consumed by the memory cases.
        inputs["qv"].dtype = dtype
        inputs["qv"].shape = [batch, seqlen, heads_q, head_dim]
        inputs["qv"].range_values = "default"
        for name in ("q_descale", "k_descale", "v_descale"):
            inputs[name].range_values = "default"
        return case_config
