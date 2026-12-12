"""MLA CPU 双标杆 for fa3_func (double_benchmark).

两个入口：
  * flash_attn_func      —— 低精度标杆：P=exp 按用例 dtype 量化、fp32 累加、输出用例 dtype；
  * flash_attn_func_fp32 —— 纯 fp32 标杆：P 不做低精度量化（fp32 计算），输出随输入 dtype。

低精度标杆复现内核链路（量化「未归一化的 exp」而不是 softmax 归一化后的概率），
fp32 标杆故意不复现量化，用作高精度参照（ATK 的 cpu_benchmark 就是它）。
两者的输出 dtype 都跟随输入（ATK 的 benchmark 任务会把 bf16/fp16 输入升到 fp32），
由 execute 在返回前统一回落到用例 dtype：比较器不允许两侧 dtype 不同（fp32 参照 vs
bf16 候选会直接报 "The dtypes of local and remote are different"）。
"""

import torch

BLOCK = 128

# FAInfer (generic forward) streams the KV range in 512-column stacks and keeps
# one running max per row; masked elements are pushed to -3e38 by the device
# mask, not -inf. The first KV stack starts from its own row max (dm = 1); the
# npu_3 kernel keeps an exact running max, so later stacks use hm = max(gm, lm).
KV_TILE = 512
MASK_SENTINEL = -3e38
# Cube MMA accumulates the K dimension in 16-element fragments, while CPU BLAS
# uses a different reduction order.  Keep the low-precision path on the same
# fragment order so a score value that lands on a P-quantization boundary does
# not round to the neighbouring BF16/FP16 bucket.
DOT_CHUNK = 16


def _matmul_chunked(a, b, chunk=DOT_CHUNK):
    """a[..., M, K] @ b[..., N, K]^T with sequential K-fragment accumulation."""
    out = None
    for start in range(0, a.shape[-1], chunk):
        part = a[..., start:start + chunk] @ b[..., start:start + chunk].transpose(-1, -2)
        out = part if out is None else out + part
    return out


def _matmul_chunked_rows(a, b, chunk=DOT_CHUNK):
    """Small-matrix variant: reduce each K fragment with torch.sum, then add fragments."""
    out = []
    for head in range(a.shape[0]):
        b_head = b[head if b.shape[0] > 1 else 0]
        head_out = None
        for start in range(0, a.shape[-1], chunk):
            part = (a[head, :, None, start:start + chunk] *
                    b_head[None, :, start:start + chunk]).sum(dim=-1)
            head_out = part if head_out is None else head_out + part
        out.append(head_out)
    return torch.stack(out, dim=0)


def _score_matmul(a, b):
    """Use the row-wise fragment order for small decode shapes; matmul chunks otherwise."""
    heads = max(a.shape[0], b.shape[0])
    if a.shape[-2] <= 32 and heads * a.shape[-2] * b.shape[-2] <= 65536:
        return _matmul_chunked_rows(a, b)
    return _matmul_chunked(a, b)


def _matmul_direct(a, b):
    return torch.matmul(a, b.transpose(-1, -2))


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


def _core(q, k, v, qv, scale, causal, window_size, length, quantize=True):
    """q/k/v: [S, H, D] single sequence; length: valid KV rows (None = all).

    quantize=True 复现内核 FAInfer 的在线 softmax：KV 按 512 列分块、行内 running
    max，每块把未归一化的 exp 量化到用例 dtype 后再与 V 做 fp32 累加；
    quantize=False 走纯 fp32（全局 max、不量化）。
    """
    qh = q.float().transpose(0, 1)
    matmul = _score_matmul if quantize else _matmul_direct
    if qv is not None:
        qnh = qv.float().transpose(0, 1)
        kh = k.float().transpose(0, 1)
        vh = v.float().transpose(0, 1)
        scores = (matmul(qnh, vh) + matmul(qh, kh)) * scale
        value = vh
    else:
        kh = k.float().transpose(0, 1)
        vh = v.float().transpose(0, 1)
        scores = matmul(qh, kh) * scale
        value = vh
    if length is not None:
        scores = scores[..., :length]
        value = value[..., :length, :]
    mask = _mask(scores.shape[-2], scores.shape[-1], causal, window_size)
    if not quantize:
        # fp32 标杆：mask 用 -inf（概率严格为 0），全局 max 归一化。
        if mask is not None:
            scores = scores.masked_fill(mask, float("-inf"))
        e = torch.exp(scores - scores.max(dim=-1, keepdim=True).values)
        length_sum = e.sum(dim=-1, keepdim=True)
        if value.shape[0] != e.shape[0] and e.shape[0] % value.shape[0] == 0:
            value = value.repeat_interleave(e.shape[0] // value.shape[0], dim=0)
        return (e @ value / length_sum).transpose(0, 1)

    # 低精度标杆：逐 512 列 KV 块的 online softmax。内核掩码是 -3e38（不是 -inf）：
    # 整块被掩码时 hm=gm、dm=1、exp(-3e38-gm)=0，等价于跳过；首块被掩码产生的临时
    # 非零 P 会被下一块的 dm=0 抹掉，这里逐字复现同一口径。
    if mask is not None:
        scores = scores + mask.to(scores.dtype) * MASK_SENTINEL
    if value.shape[0] != scores.shape[0] and scores.shape[0] % value.shape[0] == 0:
        value = value.repeat_interleave(scores.shape[0] // value.shape[0], dim=0)
    num_heads, q_len, kv_len = scores.shape
    gm = None
    gl = torch.zeros((num_heads, q_len), dtype=scores.dtype)
    go = torch.zeros((num_heads, q_len, value.shape[-1]), dtype=scores.dtype)
    for kv_start in range(0, kv_len, KV_TILE):
        kv_end = min(kv_start + KV_TILE, kv_len)
        s_chunk = scores[..., kv_start:kv_end]
        lm = s_chunk.max(dim=-1).values
        if gm is None:
            # 内核以首个 KV stack 自身的行最大值起算（dm = 1）；首块若先减一个常数，
            # 等于把整块 exp 统一缩放，低精度舍入格点会整体错位。
            hm = lm
            dm = torch.ones_like(lm)
        else:
            hm = torch.maximum(gm, lm)
            dm = torch.exp(gm - hm)
        ls = torch.exp(s_chunk - hm.unsqueeze(-1))
        probs = ls.to(q.dtype).float()
        go = go * dm.unsqueeze(-1) + probs @ value[..., kv_start:kv_end, :].float()
        gl = gl * dm + ls.sum(dim=-1)
        gm = hm
    return (go / gl.unsqueeze(-1)).transpose(0, 1)


def _bsnd(q, k, v, qv, scale, causal, window_size, lengths, page_table, quantize=True):
    outs = []
    for b in range(q.shape[0]):
        kb, vb = k[b], v[b]
        length = int(lengths[b]) if lengths is not None else None
        if page_table is not None:
            kb, vb = _paged(k, page_table[b]), _paged(v, page_table[b])
            kb, vb = kb[:length], vb[:length]
            length = None
        outs.append(_core(q[b], kb, vb, None if qv is None else qv[b], scale, causal, window_size,
                          length, quantize))
    out = torch.stack(outs)
    return out.to(q.dtype)


def _tnd(q, k, v, qv, cu_q, cu_k, scale, causal, window_size, page_table=None, seqlens=None,
         quantize=True):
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
                          quantize))
    out = torch.cat(outs, dim=0)
    return out.to(q.dtype)


def _run(kw, quantize):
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
                    kw.get("page_table"), kw.get("seqused_k"), quantize)
    lengths = None
    if kw.get("cache_seqlens") is not None:
        cs = kw["cache_seqlens"]
        lengths = [cs] * q.shape[0] if isinstance(cs, int) else list(cs)
    if kw.get("seqused_k") is not None:
        lengths = list(kw["seqused_k"])
    return _bsnd(q, k, v, qv, scale, causal, window, lengths, kw.get("page_table"), quantize)


def flash_attn_func(**kw):
    """低精度标杆：P 按用例 dtype 量化、fp32 累加、输出用例 dtype。"""
    return _run(kw, True)


def flash_attn_func_fp32(**kw):
    """纯 fp32 标杆：P 不做低精度量化（fp32 计算），输出随输入 dtype。"""
    return _run(kw, False)
