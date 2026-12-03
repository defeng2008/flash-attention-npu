"""Cross-input constraints for the BNSD ``flash_attn_with_kvcache`` (v3) memory cases.

Adapted from ``atktest/accuracy/cases/gen/generate_kvcache_v3.py``.  Only the
registry name changes: the cache stays non-paged and append-free, and the
candidate is exercised through the BNSD storage view.
"""

from atk.case_generator.generator.base_generator import CaseGenerator
from atk.case_generator.generator.generate_types import GENERATOR_REGISTRY


CAPACITY_CHOICES = (2048, 4096)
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


@GENERATOR_REGISTRY.register("fa3_kvcache_bnsd_mem_constraints")
class Fa3KvCacheMemConstraints(CaseGenerator):
    def after_case_config(self, case_config):
        inputs = _inputs(case_config)
        batch, seqlen_q, heads_q, head_dim = inputs["q"].shape
        capacity = inputs["k_cache"].shape[1]

        # 标杆 FIA 的 BNSD + 无 rope 场景要求 headDim 16 对齐（head_dim=8 会 tiling 失败）。
        # 参考 yaml 的取值空间为 {8,16,32,64,128,256}，这里仅把 8 向上取整到 16。
        head_dim = max(16, ((int(head_dim) + 15) // 16) * 16)
        heads_q = max(int(heads_q), 2)
        valid_kv_heads = tuple(head for head in HEADS if head <= heads_q and heads_q % head == 0)
        heads_q = _nearest(heads_q, valid_kv_heads)
        heads_kv = _nearest(inputs["k_cache"].shape[2], valid_kv_heads)
        dtype = inputs["q"].dtype

        seqlen_q = max(seqlen_q, MIN_SEQLEN)
        capacity = max(capacity, MIN_SEQLEN)
        if inputs["causal"].range_values is True and capacity < seqlen_q:
            capacity = min(value for value in CAPACITY_CHOICES if value >= seqlen_q)
        capacity = max(capacity, seqlen_q)

        # q/qv/out 为 Sq*Hq*D，k_cache/v_cache 为 capacity*Hkv*D，均 2 字节 dtype：
        # 6*Sq*Hq*D + 4*capacity*Hkv*D 字节/batch（qv 虽不参与计算，仍计入输入总量）。
        per_batch = 2 * head_dim * (3 * seqlen_q * heads_q + 2 * capacity * heads_kv)
        batch = _fit_batch(per_batch)

        inputs["q"].shape = [batch, seqlen_q, heads_q, head_dim]
        for name in ("k_cache", "v_cache"):
            inputs[name].dtype = dtype
            inputs[name].shape = [batch, capacity, heads_kv, head_dim]
        inputs["cache_seqlens"].dtype = "int32"
        inputs["cache_seqlens"].shape = [batch]
        lower = seqlen_q if inputs["causal"].range_values else 1
        if batch > 1:
            # Non-paged B>1 currently requires every effective length to equal capacity.
            length_range = [capacity, capacity]
        else:
            length_range = [lower, capacity]
        inputs["cache_seqlens"].range_values = length_range

        # page_table empty -> non-paged; k/v/qv empty -> no append-KV.
        inputs["page_table"].dtype = "int32"
        inputs["page_table"].shape = [batch, 1]
        inputs["page_table"].range_values = "default"
        for name in ("k", "v"):
            inputs[name].dtype = dtype
            inputs[name].shape = [batch, MIN_SEQLEN, heads_kv, head_dim]
            inputs[name].range_values = "default"
        inputs["qv"].dtype = dtype
        inputs["qv"].shape = [batch, seqlen_q, heads_q, head_dim]
        inputs["qv"].range_values = "default"
        for name in (
            "rotary_cos", "rotary_sin", "cache_batch_idx", "cache_leftpad",
            "cu_seqlens_q", "cu_seqlens_k_new", "rotary_seqlens",
            "q_descale", "k_descale", "v_descale", "scheduler_metadata",
        ):
            inputs[name].range_values = "default"
        inputs["max_seqlen_q"].range_values = "default"
        return case_config
