"""ATK CPU/GPU/NPU adapter for the BNSD ``flash_attn_with_kvcache`` (v3) accuracy cases.

See ``execute_flash_attn_with_kvcache_v2_bnsd.py`` for the BNSD rationale.  v3 uses
``page_table``; it is always empty here so the cache is a plain non-paged tensor.
"""

import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi

from benchmark_flash_attn_with_kvcache_v3 import (
    flash_attn_with_kvcache as cpu_flash_attn_with_kvcache,
)
from benchmark_flash_attn_with_kvcache_v3 import (
    flash_attn_with_kvcache_fp32 as cpu_flash_attn_with_kvcache_fp32,
)

FP32_NODE_NAME = "fp32"


def _bnsd_view(tensor):
    """Hand a contiguous BNSD ``(B, H, S, D)`` storage in as its ``(B, S, H, D)`` view."""
    view = tensor.transpose(1, 2).contiguous().transpose(1, 2)
    assert not view.is_contiguous(), "BNSD view degenerated to contiguous; the case missed the BNSD path"
    return view


@register("flash_attn_with_kvcache_v3_bnsd_accuracy")
class FlashAttnWithKvCacheV3BnsdApi(BaseApi):
    def _case_dtype(self):
        """CPU 双标杆输出回落到用例 dtype（比较器要求主/远端 dtype 一致）。"""
        inputs = getattr(getattr(self.task_result, "case_config", None), "inputs", None) or []
        for entry in inputs:
            if not isinstance(entry, list) and getattr(entry, "name", None) == "q":
                name = str(getattr(entry, "dtype", "")).lower()
                return {"fp16": torch.float16, "bf16": torch.bfloat16}.get(name, torch.bfloat16)
        return torch.bfloat16

    def init_by_input_data(self, input_data):
        """ATK 在 to_device 之后、内存采样之前回调：NPU 上只做一次 BNSD 布局转换。

        避免每轮 forward 都执行 ``.contiguous()``，额外多分配一份 BNSD 内存。
        """
        if self.device == "npu":
            for name in ("q", "k_cache", "v_cache"):
                input_data.kwargs[name] = _bnsd_view(input_data.kwargs[name])
        return input_data

    def __call__(self, input_data, with_output=False):
        kwargs = dict(input_data.kwargs)
        if self.device == "cpu":
            # fp16 节点=低精度标杆；fp32 节点=纯 fp32 标杆（仅作 cpu_benchmark）。
            fn = (
                cpu_flash_attn_with_kvcache_fp32
                if getattr(self, "name", "") == FP32_NODE_NAME
                else cpu_flash_attn_with_kvcache
            )
            return fn(**kwargs).to(self._case_dtype())
        if self.device == "gpu":
            # TriDao official FA3 (hopper) benchmark; imported lazily because
            # flash_attn_interface is only importable on Hopper GPU hosts.
            try:
                import flash_attn_interface as gpu_fa3
            except ImportError:
                from flash_attn_3 import flash_attn_interface as gpu_fa3

            kwargs = {
                name: value.to(f"cuda:{self.device_id}") if isinstance(value, torch.Tensor) else value
                for name, value in kwargs.items()
            }
            return gpu_fa3.flash_attn_with_kvcache(**kwargs)
        if self.device == "npu":
            from flash_attn_npu_3 import flash_attn_with_kvcache, get_scheduler_metadata

            kwargs = {
                name: value.to(f"npu:{self.device_id}") if isinstance(value, torch.Tensor) else value
                for name, value in kwargs.items()
            }
            q = kwargs["q"]
            k_cache = kwargs["k_cache"]
            v_cache = kwargs["v_cache"]
            page_table = kwargs.get("page_table")
            cache_seqlens = kwargs.get("cache_seqlens")
            if page_table is None:
                page_size = None
                max_seqlen_k = k_cache.shape[1]
            else:
                page_size = k_cache.shape[1]
                max_seqlen_k = page_size * page_table.shape[1]
            if cache_seqlens is None:
                cache_seqlens = torch.full(
                    (q.shape[0],), max_seqlen_k, dtype=torch.int32, device=q.device
                )
                kwargs["cache_seqlens"] = cache_seqlens
            cu_seqlens_q = kwargs.get("cu_seqlens_q")
            max_seqlen_q = (
                kwargs.get("max_seqlen_q") if cu_seqlens_q is not None else q.shape[1]
            )
            if os.environ.get("FA_ATK_USE_SCHEDULER_METADATA", "1") != "0":
                kwargs["scheduler_metadata"] = get_scheduler_metadata(
                    q.shape[0],
                    max_seqlen_q,
                    max_seqlen_k,
                    q.shape[2],
                    k_cache.shape[2],
                    q.shape[3],
                    cache_seqlens,
                    qkv_dtype=q.dtype,
                    headdim_v=v_cache.shape[3],
                    cu_seqlens_q=cu_seqlens_q,
                    cu_seqlens_k_new=kwargs.get("cu_seqlens_k_new"),
                    cache_leftpad=kwargs.get("cache_leftpad"),
                    page_size=page_size,
                    max_seqlen_k_new=0 if kwargs.get("k") is None else kwargs["k"].shape[1],
                    causal=kwargs.get("causal", False),
                    window_size=kwargs.get("window_size", (-1, -1)),
                    attention_chunk=kwargs.get("attention_chunk", 0),
                    has_softcap=bool(kwargs.get("softcap", 0.0)),
                    num_splits=kwargs.get("num_splits", 0),
                    pack_gqa=kwargs.get("pack_gqa"),
                    sm_margin=kwargs.get("sm_margin", 0),
                )
            else:
                kwargs["scheduler_metadata"] = None
            return flash_attn_with_kvcache(**kwargs)
        raise RuntimeError(f"Unsupported backend: {self.device}")
