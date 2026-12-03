"""ATK npu adapter for fa3_func BNSD memory compare.

候选：``flash_attn_npu_3.flash_attn_func``（BNSD 存储，零拷贝读取）。
标杆：``torch_npu.npu_fused_infer_attention_score``（input_layout="BNSD"）。
"""

import inspect
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi

from benchmark_fa3_func_mem import flash_attn_func as cpu_impl


def _npu_fn():
    """惰性导入 NPU 候选实现：CPU/GPU 机器没有 torch_npu。"""
    from flash_attn_npu_3 import flash_attn_func as fn
    return fn


FIA_NODE_NAME = "fia_cann"


def _bnsd_view(tensor):
    """把连续 BNSD ``(B, H, S, D)`` 存储作为其 ``(B, S, H, D)`` 视图交给候选实现。"""
    view = tensor.transpose(1, 2).contiguous().transpose(1, 2)
    assert not view.is_contiguous(), "BNSD view degenerated to contiguous; the case missed the BNSD path"
    return view


@register("fa3_func_bnsd_mem")
class Fa3FuncMem(BaseApi):
    _NPU_ACCEPTED = None

    @classmethod
    def _npu_accepted(cls):
        if cls._NPU_ACCEPTED is None:
            cls._NPU_ACCEPTED = set(inspect.signature(_npu_fn()).parameters)
        return cls._NPU_ACCEPTED

    @staticmethod
    def _move(kw, dev):
        return {n: (v.to(dev) if isinstance(v, torch.Tensor) else v) for n, v in kw.items()}

    def _case_dtype(self):
        inputs = getattr(getattr(self.task_result, "case_config", None), "inputs", None) or []
        for entry in inputs:
            if not isinstance(entry, list) and getattr(entry, "name", None) == "q":
                name = str(getattr(entry, "dtype", "")).lower()
                return {"fp16": torch.float16, "bf16": torch.bfloat16}.get(name, torch.bfloat16)
        return torch.bfloat16

    def init_by_input_data(self, input_data):
        """ATK 在 to_device 之后、内存采样之前回调：只做一次 BNSD 布局转换。"""
        if self.device == "npu":
            for name in ("q", "k", "v"):
                value = input_data.kwargs.get(name)
                if isinstance(value, torch.Tensor):
                    input_data.kwargs[name] = _bnsd_view(value)
        return input_data

    def __call__(self, input_data, with_output=False):
        kw = dict(input_data.kwargs)
        if self.device == "cpu":
            return cpu_impl(**kw)
        if self.device == "npu":
            if getattr(self, "name", "") == FIA_NODE_NAME:
                return self._fia(kw)
            npu_fn = _npu_fn()
            return npu_fn(**self._move(
                {n: v for n, v in kw.items() if n in self._npu_accepted()},
                f"npu:{self.device_id}"))
        raise RuntimeError(f"Unsupported backend: {self.device}")

    def _fia(self, kw):
        """CANN FIA 标杆：通用 BNSD 映射。"""
        import torch_npu
        fia = torch_npu.npu_fused_infer_attention_score
        dev = f"npu:{self.device_id}"
        target_dtype = self._case_dtype()

        def _dt(t):
            if isinstance(t, torch.Tensor) and t.dtype in (torch.float32, torch.float64):
                return t.to(target_dtype)
            return t

        # kw 里是 BNSD 存储的 BSND 视图；transpose(1, 2) 还原成连续 BNSD。
        q = _dt(kw["q"]).transpose(1, 2).contiguous()
        k = _dt(kw["k"]).transpose(1, 2).contiguous()
        v = _dt(kw["v"]).transpose(1, 2).contiguous()

        causal = bool(kw.get("causal", False))
        mask = None
        if causal:
            mask = torch.triu(torch.ones(2048, 2048), diagonal=1).bool().to(dev)

        scale = kw.get("softmax_scale")
        if scale is None:
            scale = q.shape[-1] ** -0.5

        batch, seqlen_q, seqlen_k = q.shape[0], q.shape[2], k.shape[2]
        return fia(q, k, v,
                   atten_mask=mask,
                   actual_seq_lengths=[seqlen_q] * batch,
                   actual_seq_lengths_kv=[seqlen_k] * batch,
                   num_heads=q.shape[1],
                   scale=float(scale),
                   input_layout="BNSD",
                   num_key_value_heads=k.shape[1],
                   sparse_mode=3 if causal else 0)[0]
