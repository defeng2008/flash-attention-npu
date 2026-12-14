"""MLA CPU 双标杆 for fa4_varlen (double_benchmark).

两个入口：
  * flash_attn_varlen_func      —— 低精度标杆：P=exp 按用例 dtype 量化、fp32 累加、输出用例 dtype；
  * flash_attn_varlen_func_fp32 —— 纯 fp32 标杆：P 不做低精度量化（fp32 计算），输出随输入 dtype。

低精度标杆复现内核的未归一化 exp、P 低精度量化和 fp32 PV 累加；
fp32 标杆不做 P 量化，用作高精度参照（ATK 的 cpu_benchmark 就是它）。
两者的输出 dtype 都跟随输入（ATK 的 benchmark 任务会把 bf16/fp16 输入升到 fp32），
由 execute 在返回前统一回落到用例 dtype：比较器不允许两侧 dtype 不同（fp32 参照 vs
bf16 候选会直接报 "The dtypes of local and remote are different"）。
"""

import torch

BLOCK = 128

NORMAL_KV_TILE = 512
MLA_DECODE_KV_TILE = 384
MASK_SENTINEL = -3e38
RESCALE_LAG = 4.0
EXACT_MAX_EMBED = 256


def _ascend_exp(x):
    """Match the basic ``AscendC::Exp<float>`` hardware vexp path."""
    return torch.exp(x)


def _is_mla_decode_perf_shape(q, k, v, qv):
    """Mirror MlaDecodePerf::MatchesShape for KV-stack selection."""
    return (
        qv is not None
        and q.shape[0] == 1
        and q.shape[1] == 32
        and k.shape[1] == 1
        and q.shape[-1] == 64
        and k.shape[-1] == 64
        and v.shape[-1] == 512
    )


def _low_precision_attention_core(q, k, v, qv, scale, causal, window_size, length, mask_fn, p_dtype=None):
    """Run the kernel's unnormalized-P online-softmax path for one sequence."""
    if length is not None:
        k = k[:length]
        v = v[:length]

    if qv is not None:
        # MLA absorbed decode uses [qv latent | q rope] x [v latent | k rope].
        q_cat = torch.cat([qv.float().transpose(0, 1), q.float().transpose(0, 1)], dim=-1)
        k_cat = torch.cat([v.float().transpose(0, 1), k.float().transpose(0, 1)], dim=-1)
        scores = (q_cat @ k_cat.transpose(-1, -2)) * scale
        value = v.float().transpose(0, 1)
    else:
        qh = q.float().transpose(0, 1)
        kh = k.float().transpose(0, 1)
        scores = (qh @ kh.transpose(-1, -2)) * scale
        value = v.float().transpose(0, 1)

    mask = mask_fn(scores.shape[-2], scores.shape[-1], causal, window_size)
    valid = torch.ones_like(scores, dtype=torch.bool) if mask is None else ~mask
    if mask is not None:
        scores = scores.masked_fill(mask, MASK_SENTINEL)

    if value.shape[0] != scores.shape[0] and scores.shape[0] % value.shape[0] == 0:
        value = value.repeat_interleave(scores.shape[0] // value.shape[0], dim=0)

    mla_decode = _is_mla_decode_perf_shape(q, k, v, qv)
    kv_tile = MLA_DECODE_KV_TILE if mla_decode else NORMAL_KV_TILE
    # Full MLA decode can span several KV stacks.  A lagged running max changes
    # fp16 P quantization at near-zero outputs, so use the global max here.
    threshold = 0.0 if (mask is None and mla_decode) else (
        0.0 if (q.shape[-1] > EXACT_MAX_EMBED and scores.shape[-1] > kv_tile) else RESCALE_LAG
    )
    num_heads, q_len, kv_len = scores.shape
    gm = None
    gl = torch.zeros((num_heads, q_len), dtype=scores.dtype)
    go = torch.zeros((num_heads, q_len, value.shape[-1]), dtype=scores.dtype)

    for kv_start in range(0, kv_len, kv_tile):
        kv_end = min(kv_start + kv_tile, kv_len)
        s_chunk = scores[..., kv_start:kv_end]
        valid_chunk = valid[..., kv_start:kv_end]
        row_valid = valid_chunk.any(dim=-1)
        if not row_valid.any():
            continue

        lm = s_chunk.max(dim=-1).values
        if gm is None:
            gm = torch.where(row_valid, lm, torch.zeros_like(lm))
            hm = lm
            dm = torch.ones_like(lm)
        else:
            hm = torch.where(row_valid, torch.maximum(gm, lm - threshold), gm)
            dm = torch.exp(gm - hm)

        ls = _ascend_exp(s_chunk - hm.unsqueeze(-1))
        ls = torch.where(valid_chunk, ls, torch.zeros_like(ls))
        probs = ls.to(p_dtype or q.dtype).float()
        go = go * dm.unsqueeze(-1) + probs @ value[..., kv_start:kv_end, :]
        gl = gl * dm + ls.sum(dim=-1)
        gm = hm

    out = torch.where(
        gl.unsqueeze(-1) > 0,
        go / gl.clamp_min(torch.finfo(gl.dtype).tiny).unsqueeze(-1),
        torch.zeros_like(go),
    )
    return out.transpose(0, 1).to(p_dtype or q.dtype)

def _mask(sq, sk, causal, window_size):
    left, right = window_size
    if sk > 0 and left >= sk - 1:
        left = -1
    if sq > 0 and right >= sq - 1:
        right = -1
    if causal:
        right = 0
    if left < 0 and right == 0:
        return torch.triu(torch.ones(sq, sk, dtype=torch.bool), diagonal=sk - sq + 1)
    if left < 0 and right <= 0:
        return None
    q_pos = torch.arange(sq)[:, None]
    k_pos = torch.arange(sk)[None, :]
    center = q_pos + sk - sq
    return ((left >= 0) & (k_pos < center - left)) | ((right >= 0) & (k_pos > center + right))


def _paged(cache, table):
    blocks = [cache[int(p)] for p in table if int(p) >= 0]
    if not blocks:
        return cache[:0]
    return torch.cat(blocks, dim=0)


def _core(q, k, v, qv, scale, causal, window_size, length, quantize=True, p_dtype=None):
    """q/k/v: [S, H, D] single sequence; length: valid KV rows (None = all).

    quantize=True uses the unnormalized-P low-precision reference.
    quantize=False remains the pure fp32 reference with the original mask path.
    """
    if quantize:
        return _low_precision_attention_core(
            q, k, v, qv, scale, causal, window_size, length, _mask, p_dtype
        )

    qh = q.float().transpose(0, 1)
    if qv is not None:
        qnh = qv.float().transpose(0, 1)
        kh = k.float().transpose(0, 1)
        vh = v.float().transpose(0, 1)
        scores = (qnh @ vh.transpose(-1, -2) + qh @ kh.transpose(-1, -2)) * scale
        value = vh
    else:
        kh = k.float().transpose(0, 1)
        vh = v.float().transpose(0, 1)
        scores = (qh @ kh.transpose(-1, -2)) * scale
        value = vh
    if length is not None:
        scores = scores[..., :length]
        value = value[..., :length, :]
    mask = _mask(scores.shape[-2], scores.shape[-1], causal, window_size)
    if mask is not None:
        scores = scores + mask.to(scores.dtype) * -1e4
    e = torch.exp(scores - scores.max(dim=-1, keepdim=True).values)
    length_sum = e.sum(dim=-1, keepdim=True)
    if value.shape[0] != e.shape[0] and e.shape[0] % value.shape[0] == 0:
        value = value.repeat_interleave(e.shape[0] // value.shape[0], dim=0)
    return (e @ value / length_sum).transpose(0, 1)


def _bsnd(q, k, v, qv, scale, causal, window_size, lengths, page_table, quantize=True, p_dtype=None):
    outs = []
    for b in range(q.shape[0]):
        kb, vb = k[b], v[b]
        length = int(lengths[b]) if lengths is not None else None
        if page_table is not None:
            kb, vb = _paged(k, page_table[b]), _paged(v, page_table[b])
            kb, vb = kb[:length], vb[:length]
            length = None
        outs.append(_core(q[b], kb, vb, None if qv is None else qv[b], scale, causal, window_size,
                          length, quantize, p_dtype))
    out = torch.stack(outs)
    return out.to(q.dtype)


def _tnd(q, k, v, qv, cu_q, cu_k, scale, causal, window_size, page_table=None, seqlens=None,
         quantize=True, p_dtype=None):
    outs = []
    for b in range(len(cu_q) - 1):
        qs, qe = int(cu_q[b]), int(cu_q[b + 1])
        kb, vb = k, v
        if page_table is not None:
            # paged KV：内核只接受 page_table + seqused_k，每 batch 的 KV 长度取自 seqused_k。
            kb, vb = _paged(k, page_table[b]), _paged(v, page_table[b])
            seql = int(seqlens[b])
            kb, vb = kb[:seql], vb[:seql]
            ks, ke = 0, seql
        else:
            ks, ke = int(cu_k[b]), int(cu_k[b + 1])
        outs.append(_core(q[qs:qe], kb[ks:ke], vb[ks:ke],
                          None if qv is None else qv[qs:qe], scale, causal, window_size, None,
                          quantize, p_dtype))
    out = torch.cat(outs, dim=0)
    return out.to(q.dtype)


def _run(kw, quantize, p_dtype=None):
    q = kw["q"]
    k = kw.get("k", kw.get("k_cache"))
    v = kw.get("v", kw.get("v_cache"))
    qv = kw.get("qv")
    scale = kw.get("softmax_scale")
    if scale is None:
        scale = (q.shape[-1] + (qv.shape[-1] if qv is not None else 0)) ** -0.5
    causal = bool(kw.get("causal", False))
    window = tuple(kw.get("window_size") or (-1, -1))
    if kw.get("cu_seqlens_q") is not None:
        return _tnd(q, k, v, qv, kw["cu_seqlens_q"], kw.get("cu_seqlens_k"), scale, causal, window,
                    kw.get("page_table"), kw.get("seqused_k"), quantize, p_dtype)
    lengths = None
    if kw.get("cache_seqlens") is not None:
        cs = kw["cache_seqlens"]
        lengths = [cs] * q.shape[0] if isinstance(cs, int) else list(cs)
    if kw.get("seqused_k") is not None:
        lengths = list(kw["seqused_k"])
    return _bsnd(q, k, v, qv, scale, causal, window, lengths, kw.get("page_table"), quantize, p_dtype)


def flash_attn_varlen_func(**kw):
    """低精度标杆：P 按用例 dtype 量化、fp32 累加、输出用例 dtype。"""
    p_dtype = kw.pop("_p_dtype", None)
    return _run(kw, True, p_dtype)


def flash_attn_varlen_func_fp32(**kw):
    """纯 fp32 标杆：P 不做低精度量化（fp32 计算），输出随输入 dtype。"""
    kw.pop("_p_dtype", None)
    return _run(kw, False)
