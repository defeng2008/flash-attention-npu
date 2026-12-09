# MLA generic FAInfer 性能优化方案

## 1. 背景与目标

本文档记录 `mlaperf` 分支上 generic `FAInfer` 的 MLA 性能优化方案。

记录日期：2026-11-25。

后续更新时间：2026-12-10（显式 `mlaDecodePerf` 字段、代码收敛和性能复核）。

验收场景覆盖 FA3/FA4 的以下 5 个接口：

- FA3 `flash_attn_func`：BSND；
- FA3 `flash_attn_with_kvcache`：BSND；
- FA3 `flash_attn_varlen_func`：TND；
- FA4 `flash_attn_func`：BSND；
- FA4 `flash_attn_varlen_func`：TND。

性能门限为：

```text
candidate FAInfer kernel time / same-layout FIA kernel time <= 1.05
```

测试设备为 Ascend 910B3，CANN 9.2.0。benchmark 只统计设备计算内核时间，
不包含 Python wrapper、host launch、metadata AICPU 和 workspace 初始化时间。

本轮验收只针对 generic `FAInfer`。`MlaDecodeGemv` 已从 host、metadata、
dispatch 和构建依赖中移除，相关内核源码已删除。

## 2. 用户场景

### 2.1 Prefill

```text
q:       (B=1, S=198, Hq=32, Dq=192)
k:       (B=1, S=198, Hkv=32, Dk=192)
v:       (B=1, S=198, Hkv=32, Dv=128)
causal:  true
```

MLA prefill 使用普通 `q/k/v`，QK head dim 为 192，V head dim 为 128。
prefill 不启用 decode compact L1，FA3/FA4 prefill 均保持静态 512-token
容量。384-token stack 仅用于目标 MLA decode。

### 2.2 Decode

```text
q_rope:  (B=1, Sq=1, Hq=32, D_rope=64)
qv:      (B=1, Sq=1, Hq=32, D_latent=512)
k_rope:  (B=1, Skv=1025, Hkv=1, D_rope=64)
v:       (B=1, Skv=1025, Hkv=1, D_latent=512)
out:     (B=1, Sq=1, Hq=32, Dv=512)
```

absorbed decode 的 QK 逻辑 head dim 为：

```text
embedQK = D_rope + D_latent = 64 + 512 = 576
```

canonical absorbed decode 必须显式传入 `qv`。`q/k D=64、v D=512` 且没有
`qv` 的调用不是合法非 MLA 场景；当前接口会将其识别为 MLA 不等 head-dim
路径并拒绝，避免误走 absorbed MLA 的 compact/384-token 调度。

decode 是本轮优化的主要目标。原 generic 路径约 35--38 us，而 FIA 约
23.7--24.7 us，距离 1.05x 门限有明显差距。

## 3. 最终 decode 调度

### 3.1 QN tile

decode 的 query 只有 1 行，但每个 KV head 对应 32 个 query head。
原调度将整个 group 作为一个 QN block：

```text
qSeqlen = 1
groupSize = 32
qNBlockTile = 32
```

此时任务数过少，单个 block 的工作量和流水过长。目标 MLA shape 下对
QN tile 增加上限：

```cpp
if (mlaDecodePerf) {
    qNBlockTile = min(qNBlockTile, 16U);
}
```

因此 32 个 query head 被拆成：

```text
16 + 16
```

即 2 个可并行的 QN task。

该规则在 host 侧确定一次，AICPU metadata 和 device kernel 只消费下发的
`mlaDecodePerf` 标志，不再各自根据 shape 重算：

- `fa_split::GetQNBlockTile`
- `fa_metadata.aicpu::GetQNBlockTile`
- `KernelCommon::GetQNBlockTile`

### 3.2 KV stack

目标 MLA decode
（`Sq=1、Hq=32、Hkv=1、Dq=Dk=64、Dv=512`）的 `KV=1025` 使用
384-token stack：

```text
[0, 384), [384, 768), [768, 1025)
```

配合 2 个 QN task，总任务数为：

```text
2 QN blocks x 3 KV stacks = 6 blocks
```

384 是当前硬件和 kernel 流水下的稳定点：

- 384 正好由 3 个 128-token QK tile 组成；
- 每核只处理一个 KV stack；
- 相比 512-token stack，缩短了单核 QK/PV 循环；
- 相比更小 stack，没有引入额外的分片和 combine 开销。

FA3 和 FA4 的容量处理略有不同：

- FA3 保留全局编译期 `MAX_KV_STACK_LEN=512`，只在 decode FD 实例中使用
  运行时 `kvStackLen=384`。这保证 prefill 的 causal softmax 静态缓冲不变。
- FA4 保留全局 `MAX_KV_STACK_LEN=512`，只在目标 MLA decode 任务中使用
  运行时 `kvStackLen=384`；workspace 仍按 512 上界分配。

#### 3.2.1 K L1 tile 与双 buffer

`kvStackLen=384` 是逻辑 KV stack 长度，不是单块 K L1 buffer 的尺寸。
QK 物理 tile 为：

```text
128 tokens × 256 head-dim
```

MLA decode 参数：

```text
nDynNum = 128
kDynNum = 256
sizeof(ElementK) = 2 B
DOUBLE_BUFFER = 2
```

单个 K stage：

```text
128 × 256 × 2 B = 64 KiB
```

K pool：

```cpp
qkKPoolSize =
    nDynNum * kDynNum * sizeof(ElementK) * DOUBLE_BUFFER;
```

因此 K pool 为：

```text
2 × 64 KiB = 128 KiB
```

一个 384-token stack 被拆成：

```text
384 / 128 = 3 个 KV token chunk
```

576 维 QK head dim 再按 256 切分：

```text
ceil(576 / 256) = 3 个 head-dim slice
```

K stage 按 KV chunk 做 ping-pong：

```cpp
l1KPingPongFlag = pingPongState->l1PingPongFlag;
pingPongState->l1PingPongFlag = 1U - l1KPingPongFlag;
```

当前 128-token chunk 参与 QK 计算时，另一份 K stage 可用于下一 chunk
的预取。QN16/QN32 只改变 Q/P rows 和 task 数，不改变 K tile 粒度，也不改变
K 的双 buffer 分配。

### 3.3 launch block 数

metadata path 原先把 `launchBlockDim` 固定为硬件 blockDim 数，例如 40。

decode auto split 实际只需要 6 个 block。额外启动的 block 会进入 FD/Sync
路径，带来空转、同步和不必要的事件等待。

现在 host 根据实际任务数计算 launch 维度：

```text
tasks =
    batch
    x num_heads_k
    x qNBlocks
    x KV segments

launchBlockDim = min(blockDim, max(1, tasks))
```

对于当前 decode：

```text
tasks = 1 x 1 x 2 x 3 = 6
```

因此只启动 6 个 block。

### 3.4 auto split 作为验收路径

benchmark 对所有 MLA candidate 显式设置为：

```python
num_splits=0
```

即启用 auto flash-decode，而不是使用 `num_splits=1` 的单 block 串行 KV 路径。

### 3.5 host 统一下发 mlaDecodePerf

`MlaDecodePerf::MatchesShape` 只作为 host-side predicate 使用。FA3/FA4
`flash_api.cpp` 在 forward 和 `get_scheduler_metadata` 中分别计算一次
`mlaDecodePerf`（canonical Q/K dim 均为 64），通过内部 metadata 参数统一
下发：

- `FAMetadataArgs` 增加 `mlaDecodePerf` 字段；
- AICPU metadata 直接读取该字段生成调度，不再调用 `MatchesShape`；
- FA3 将原 `padding1` 拆为显式 `uint32_t mlaDecodePerf` 和 `uint32_t reserved0`；
- FA4 将原 `padding1` 拆为显式 `uint32_t mlaDecodePerf` 和 `uint32_t reserved0`；`fusedTask` 继续使用原 padding3 槽位；
- kernel 初始化时直接读取 `mlaDecodePerf`，不再做 Q/K/V shape 比较。

FA3 的 `mlaDecodePerf` 位于 offset 96，`fusedTask` 位于 offset 116，结构为
`2408 B`；FA4 的 `mlaDecodePerf` 位于 offset 80，`fusedTask` 位于 offset 96，
结构为 `2368 B`。非显式 metadata 路径由 host 在本地 CPU tiling 中写入，
显式 metadata 路径由 AICPU 写入。

### 3.6 非 MLA 场景边界

当前接口的 MLA 分类规则是：

```cpp
const bool is_mla = has_q_v || (q.size(-1) != v.size(-1));
```

因此：

- 普通非 MLA attention 的 Q/K/V head dim 应一致；Q dim 为 64 时 V dim
  也应为 64，V dim 为 512 时 Q/K dim 也应为 512；
- `q/k=64、v=512` 且无 `qv` 会被归类为 MLA/不等 head-dim 路径，不是
  普通非 MLA 场景；
- 该 shape 不能直接复用 absorbed MLA 的 perf 调度。当前 host 侧要求
  canonical MLA decode shape 必须带 `qv`，否则显式报错；
- 如果未来需要支持通用的 QK head dim 与 V head dim 不同，应新增独立的
  kernel capability/tuning 标志和形状矩阵，而不是把 absorbed MLA 的
  `mlaDecodePerf` 直接泛化。

## 4. FA3 特殊处理

### 4.1 canonical MLA decode flash-decode

最初 FA3 的 flash-decode 只在 paged + varlen 组合下启用，dense MLA decode
无法使用 KV 分核。新增 `mlaDecodePerf` 后把 FD eligibility 拆成：

```cpp
genericFdLayout = pagedKV && isVarlen;
mlaFdLayout = mlaDecodePerf && (numSplits != 1);
fdLayout = genericFdLayout || mlaFdLayout;
```

再叠加通用门限：

```text
!is_local
&& maskType != MASK_TYPE_BAND
&& maxQSeqlen * groupSize <= 128
&& maxQSeqlen <= 16
&& maxKVSeqlen >= 1024
&& minQSeqlen > 0
&& (isLongSeq || isShortSeq)
```

即：

- dense BSND/TND canonical MLA：允许 FD；
- paged TND/varlen canonical MLA：允许 FD；
- paged BSND canonical MLA：允许 FD，不再强制回退 regular 路径；
- `num_splits=1`：明确不切分，canonical MLA 不进入 FD；
- `num_splits=0` 或 `>1`：允许按 auto/指定预算进入 FD。

FA3 kernel 的 FD specialization 由 device metadata 的 `flashDecodeFlag`
选择，不再要求 `PagedCacheFlag=true`。metadata 路径计算 launch block 数时，
paged KV 必须使用 `max_num_blocks_per_seq * page_block_size` 作为 KV 长度上界；
不能把 `k.size(1)` 当作 KV 序列长度，因为 paged 时该维是 page size。

canonical paged BSND MLA 实测 3 轮中位数：

```text
num_splits=0 (FD)       27.41 us
num_splits=1 (no split) 38.63 us
```

FD 路径约快 21%。

### 4.2 cube/vector KV stack 一致性

canonical dense MLA decode 的 1025-token 精度问题最终定位为 cube/vector
调度参数不一致，而不是 combine 算法本身：

```text
cube:   kvStackLen = 384  (mlaDecodePerf = true)
vector: kvStackLen = 512  (赋值被错误地放在 __DAV_C220_CUBE__ 内)
```

结果是 cube 按 384 token 生成 QK/PV 和 partial O，vector 却按 512 列执行
online-softmax 行归约及 combine。对于 `KV=1025` 的三段
`[0,384) / [384,768) / [768,1025)`，这会系统性污染 partial LSE/O；paged/varlen
FD 因为不使用 384 调优（两者都是 512）而没有暴露。

修复方式是把：

```cpp
kvStackLen = (FLASH_DECODE_FLAG && mlaDecodePerf)
                 ? MlaDecodePerf::kKvStackLen
                 : MAX_KV_STACK_LEN;
```

移到 `__DAV_C220_CUBE__` 之外，使 cube 和 vector 使用同一份运行时
`kvStackLen`。384-token stack、QN16、compact L1、2-stage V 等性能参数均保留，
没有回退到非 FD 路径。

### 4.3 compact L1：MLA 与 generic 策略解耦

FA3 compact decode L1 最初是 `70625fe` 引入的通用能力，原始判定为：

```cpp
!FLASH_DECODE_FLAG && embed == 512U && embedV == 512U &&
kvNewSeqlen == 0U && maxQSeqlen * groupSize <= 64U
```

该条件覆盖非 MLA 的 D=512 dense decode。后续 MLA 调优把同一个
`compactDecodeL1` 条件收窄为：

```cpp
mlaDecodePerf && !PAGED_CACHE_FLAG && kvNewSeqlen == 0U
```

这会把 `compactDecodeL1` 与 `mlaDecodePerf` 两个不同概念绑定在一起：
non-MLA D=512 decode 会静默退回 regular D>256 布局，而不是继续使用
compact L1。该问题不是通过回退 MLA 调优解决，而是把两个策略拆开：

```cpp
compactDecodeL1 =
    !FLASH_DECODE_FLAG && embed == 512U && embedV == 512U &&
    kvNewSeqlen == 0U && maxQSeqlen * groupSize <= 64U;
```

MLA compact 直接由 `mlaDecodePerf` 选择，不再绑定 `PAGED_CACHE_FLAG`：

- canonical MLA 在 host 侧禁止 append-KV，因此 `kvNewSeqlen` 必为 0；
- compact PV 的 `copyVHeadDimSliceToL1` 已有 paged 分支，canonical paged
  BSND 和 paged TND-FD 均已验证走 compact L1 后结果正确。

分支顺序固定为：

```text
<=256 regular L1
-> MLA compact L1
-> generic compact L1
-> regular D>256 L1
```

两者只共享无策略含义的 `initCompactDecode` 物理布局初始化和 L1 offset
计算；eligibility、QN tile、KV stack 和后续调优保持独立。具体参数为：

| 分支 | QN tile | KV stack | V stages |
|---|---|---:|---:|
| MLA compact | host 下发 `mlaDecodePerf=1`，QN cap 16 | 384 | 2 |
| generic compact | 固定 Q/P L1 rows = 64 | 512 | 2 |

MLA compact 与 generic compact 都保持两阶段 V stream；两者的 eligibility、
QN tile 和 KV stack 仍独立。非 canonical absorbed MLA
的 `embed` 是 rope 维 64，不满足原始 `embed == 512` 条件，因此走 regular
D>256 路径，不会误用 generic compact。

canonical paged MLA 与 dense MLA 使用同一套 compact PV/V-slice 路径，页地址
由 `copyVHeadDimSliceToL1` 的 paged 分支处理；非 canonical paged MLA 因
`mlaDecodePerf=0` 仍走 regular PV。FA4 当前没有 generic compact 需求，
只由 `mlaDecodePerf` 选择 MLA compact 路径。

#### 4.3.1 compact L1 设计动机与性能收益

FA3 compact 路径同时服务 generic D=512 compact decode 和 canonical MLA
decode，核心目标是：

- 将 P 常驻 L1，在 V 的多个 128 列输出切片间复用；
- 缩小实际 Q/P rows，释放固定 128 行 Q buffer 的空闲空间；
- 使用省出的 L1 为 V 建立两阶段预取；
- 保持 512-token KV stack，不通过缩短 stack 换取 L1 容量。

compact 路径的地址布局为：

```text
[ Q ][ QK K pool ][ P ][ V stage 0 ][ V stage 1 ][ ND copy ]

pBufOffset = L1_QK_SIZE + qkKPoolSize
vBufOffset = pBufOffset + kPVPoolSize
ndCopyL1Offset = vBufOffset + vPoolSize
```

典型占用：

| 路径 | Q | K pool | P | V | 总计 |
|---|---:|---:|---:|---:|---:|
| MLA compact，Q rows=16、KV=384 | 18 KiB | 128 KiB | 12 KiB | 2 x 64 KiB | 约 286 KiB |
| generic compact，Q/P rows=64、KV=512 | 64 KiB | 128 KiB | 64 KiB | 2 x 64 KiB | 约 384 KiB |

P 必须放在 K pool 之后，不能直接复用 K pool。compact PV 会让 P 在整个
V head-dim 切片循环中常驻，同时 delayed PV 的 P/V 生命周期会和后续 QK
的 K 预取重叠。若 P/V 与 K pool 别名，下一轮 QK 可能覆盖仍被 PV 使用的
P，或 V 预取覆盖 K，导致精度或流水错误。因此 compact 用独立的 K/P/V
区域换取 P 复用和流水安全。

性能收益主要来自：

- P 只从 GM 搬运一次，而不是每个 V 输出切片重新搬运。V=512 按 128 列
  切片时，P 搬运量理论上降为原来的约 `1/4`；generic compact 每 stack
  约减少 `192 KiB`，MLA compact 约减少 `36 KiB`；
- MLA 的 Q L1 从固定 `128 x 576 x 2 B = 144 KiB` 降到
  `16 x 576 x 2 B = 18 KiB`，释放约 `126 KiB`；generic compact 从
  128 KiB 降到 64 KiB，释放约 64 KiB；
- 释放的空间用于 V 两阶段 128 列切片预取，可在当前切片计算时提前搬运
  下一片 V，隐藏 GM-to-L1 延迟；
- compact 本身保持 KV stack，不增加分片开销；MLA 再叠加 QN cap 16 和
  KV stack 384，提高 decode task 并行度。

append-KV 的 compact 路径当前被 eligibility 排除，`ndCopyL1Offset` 在
compact 下通常不会实际使用；仍将其放在 P/V 之后，是为了保持所有路径的
L1 地址布局完整且无别名。具体 A/B 结果见第 8 节。

### 4.4 V 预取和 event 映射

MLA compact PV 保持两阶段 V stream：

```cpp
vL1Stages = DOUBLE_BUFFER
```

V event id 使用：

```text
stage 0 -> EVENT_ID5
stage 1 -> EVENT_ID6
```

这样避开 QK 的 K ping-pong event 0/1 及 P 使用的 event 4。4-stage 在
FA3/FA4 A/B 中没有带来稳定收益，已移除其专用 event 映射。

### 4.5 LSE 输出

benchmark-only 的最终 LSE 跳过开关已删除。FA3/FA4 始终输出最终全局
LSE；FD split 中间仍生成 partial LSE，供 combine 做数值稳定的重缩放。

## 5. FA4 特殊处理

### 5.1 compact decode L1

FA4 decode 根据实际 Q tile 分配 Q L1：

```text
qL1Rows = 16
```

原先按固定 128 行预留 Q L1：

```text
128 x 576 x 2 B = 144 KiB
```

实际 decode 只需要：

```text
16 x 576 x 2 B = 18 KiB
```

这部分释放出的 L1 用于 compact decode 的两阶段 V 预取和其余 L1 工作区。

### 5.2 QK/PV L1 分配参数化

FA4 `BlockMmadQK::init` 增加 `qRows` 参数，K L1 起始地址不再默认使用
`L1TileShape::M=128`，而是按实际 Q rows 计算：

```text
K pool offset = qRows * qDyn + stage * nDyn * kDyn
```

FA4 `BlockMmadPV::init` 保持原签名，V pool 的起点仍按原 `pPoolSize` 计算。
compact path 下 `kPVDyn = nDyn * kDyn / L1TileShape::M`，Q/KV 使用同一 dtype，
因此 `pPoolSize` 与共享 K/P pool 大小相等，不需要额外参数。

这样 compact decode 的 L1 布局为：

```text
Q:  18 KiB
K/P shared: 128 KiB
V:  2 x 64 KiB = 128 KiB
```

总占用约 274 KiB，低于 512 KiB L1 预算。

### 5.3 V event 映射

FA4 与 FA3 都使用两阶段 V event 映射：

```text
{5, 6}
```

## 6. UB 与 L1 内存分配

### 6.1 UB 基础单位

910B3 每个 vector subcore 的 UB 预算按 192 KiB 管理，代码中的基础单位是：

```text
UB_UINT8_BLOCK_SIZE  = 16384 B = 16 KiB
UB_UINT8_VECTOR_SIZE = 1024 B  = 1 KiB
REPEAT_SIZE_IN_BYTE  = 256 B   = 0.25 KiB
MAX_UB_S_ELEM_NUM    = 8192 float = 32 KiB
```

online softmax、rescale、combine 和空任务初始化会复用同一块 UB。
下表中的 offset 描述的是各处理阶段自身的逻辑布局，不应简单相加作为
峰值 UB 占用。

### 6.2 Online softmax UB

FA3/FA4 online softmax 的主要 offset 如下：

| 区域 | Offset | 大小/说明 |
|---|---:|---|
| `LS_UB_TENSOR` | 0 KiB | 2 个 ping-pong S slot，每个 32 KiB，共 64 KiB |
| `LP_UB_TENSOR` | 64 KiB | P 输出区域，占用到约 128 KiB |
| `MASK32_UB_TENSOR` | 64 KiB | FA4 mask 转换区，与 LP 区域分阶段复用 |
| `MASK16_UB_TENSOR` | 80 KiB | FA4 half mask 中间区 |
| `SOFTCAP_UB_TENSOR` | 96 KiB | softcap 标量/中间区 |
| `TV_UB_TENSOR` | 160 KiB | 向量临时区和 reduction 临时区 |
| `LM_UB_TENSOR` | 168 KiB | running max |
| `HM_UB_TENSOR` | 169 KiB | 临时 max |
| `LL_UB_TENSOR` | 169.25 KiB | 临时 log/行和 |
| `GM_UB_TENSOR` | 169.5 KiB | global max |
| `GL_UB_TENSOR` | 170.25 KiB | global sum |
| `DM_UB_TENSOR` | 171 KiB | rescale factor |
| `LSE_STAGING_UB` | 173.75 KiB | LSE staging，到 176 KiB |
| raw mask | 176 KiB | FA4 mask 区，到 192 KiB |

FA3 causal mask 还有独立的 task-state 和标量 scratch：

```text
CAUSAL_KEEP_UB_OFFSET = 176 KiB
TASK_GM_UB_TENSOR_OFFSET = 180.5 KiB
TASK_GL_UB_TENSOR_OFFSET = 183.5 KiB
SELECT_SCALAR_UB_OFFSET = 186.5 KiB
```

这些区域用于 causal/SWA 的算术 mask 构造，与 FA4 raw mask 的使用阶段不同。
FA3 和 FA4 的最后一个有效 UB offset 均在 192 KiB 以内。

### 6.3 Rescale O UB

rescale O 与 online softmax 使用同一块 UB，起始阶段会覆盖其中部分区域：

| 区域 | Offset | 大小/说明 |
|---|---:|---|
| `LO_UB_TENSOR` | 96 KiB | 当前 stack 的 FP32 O |
| `GO_UB_TENSOR` | 128 KiB | 累计 FP32 O / BF16 输出复用区 |
| `TV_UB_TENSOR` | 160 KiB | 向量临时区 |
| `HM_UB_TENSOR` | 169 KiB | 临时 max/scale |
| `GM_UB_TENSOR` | 169.5 KiB | global max |
| `GL_UB_TENSOR` | 170.25 KiB | global sum |
| `DM_UB_TENSOR` | 171 KiB | 行级 rescale factor |
| `LSE_STAGING_UB` | 173.75 KiB | LSE 标量与 broadcast staging |

`LO` 和 `GO` 各占约 32 KiB。实现中保留了静态断言，确保 DM 行区和
LSE staging 不重叠。

### 6.4 Combine UB

FD combine 使用独立但同样共享的 UB 布局。基础块为 6 KiB，broadcast/line
块为 32 KiB：

| 区域 | Offset |
|---|---:|
| `LL_UB` | 0 KiB |
| `LM_UB` | 6 KiB |
| `BROADCAST_UB` | 12 KiB |
| `TL_UB` | 18 KiB |
| `RS_UB` | 24 KiB |
| `TS_UB` | 30 KiB |
| `GL_UB` | 36 KiB |
| `BROADCASTO_UB` | 42 KiB |
| `GO_UB` | 74 KiB |
| `GO16_UB` | 106 KiB |
| `TEMP_REDUCE_UB` | 138 KiB |

`BROADCAST_UB` 与 scale tensor、`BROADCASTO_UB` 与 FP32 output temporary
存在显式 alias，目的是减少 combine 阶段的 UB footprint。

### 6.5 L1 通用公式

FAInfer 的 L1 数据区主要由 Q、QK K pool、P 和 V pool 组成：

```text
Q bytes =
    qRows * RoundUp(embedQK, 16) * sizeof(ElementQ)

QK K pool bytes =
    nDyn * kDyn * sizeof(ElementK) * QK_STAGES

V pool bytes =
    vStages * vSegLen * vSliceWidth * sizeof(ElementV)
```

其中：

```text
QK_STAGES = 2
bf16/fp16 element size = 2 B
L1_MAX_SIZE = 524288 B = 512 KiB
```

K 和 P 在 QK/PV 不同阶段共享同一块 L1。FA4 保持原 `pPoolSize`
计算方式；FA3 compact decode 则把 P 单独放在 K pool 之后。

### 6.6 FA3 decode L1

FA3 dense absorbed decode 的 compact L1 布局：

| 区域 | Offset | 大小 |
|---|---:|---:|
| Q | 0 | 18 KiB |
| QK K pool | 18 KiB | 128 KiB |
| P | 146 KiB | 12 KiB |
| V pool | 158 KiB | 128 KiB |
| 合计 | - | 286 KiB |

计算过程：

```text
Q  = 16 x 576 x 2 B                          = 18 KiB
K  = 128 x 256 x 2 B x 2 stages              = 128 KiB
P  = 16 x 384 x 2 B x 1 stage                = 12 KiB
V  = 2 x 256 x 128 x 2 B                     = 128 KiB
```

保留约 226 KiB L1 余量。`ndCopyTensor` 地址虽然会计算到 V pool 之后，
但 MLA decode 不支持 append-KV，因此该区域不产生实际写回。

canonical FA3 paged MLA decode 也使用上述 compact 布局；页地址由 compact PV
的 V-slice paged copy 路径解析。非 canonical paged MLA 仍走 regular PV。

### 6.7 FA4 decode L1

FA4 absorbed decode 的 compact L1 布局：

| 区域 | Offset | 大小 |
|---|---:|---:|
| Q | 0 | 18 KiB |
| K/P shared pool | 18 KiB | 128 KiB |
| V pool | 146 KiB | 128 KiB |
| 合计 | - | 274 KiB |

FA4 的 P L1 直接落在 K/P shared pool 中，不再增加独立 12 KiB P 区域，
因此比 FA3 compact 少约 12 KiB。

保留约 238 KiB L1 余量，用于：

- V 两阶段预取；
- 未来调整 head-dim slice；
- 避免 Q、K/P、V 区在 runtime shape 变化时越界。

### 6.8 Prefill L1

prefill 的 `embedQK=192`，不使用 decode compact 布局，也不拆分 head dim：

FA3：

```text
Q:             64 KiB
K/P shared:   128 KiB
V:            128 KiB
-----------------------
合计:         320 KiB
```

FA4：

```text
Q:             64 KiB
K/P shared:   128 KiB
V:             96 KiB
-----------------------
合计:         288 KiB
```

FA3/FA4 prefill 的 V stack 均保持 512 token；目标 MLA decode 使用运行时
384-token stack。

### 6.9 L0 与 workspace 边界

L0A/L0B/L0C 使用 Catlass tile 的固定 ping-pong 分配，不属于上述
UB/L1 预算。QK 和 PV 的 L0 tile shape 仍为：

```text
QK: 128 x 128 x 128
PV: 128 x 128 x 128
```

GM workspace 与 UB/L1 独立，主要由以下部分组成：

- `mm1OutSize`
- `smOnlineOutSize`
- `mm2OutSize`
- `UpdateSize`
- FD partial LSE
- FD partial O

explicit scheduler metadata 路径使用固定 `128 x 512` workspace block
基准，并按硬件 `blockDim` 预留，即使 decode 只启动 6 个 block：

```text
WORKSPACE_BLOCK_SIZE_DB = 128 x 512
```

FA3/FA4 在 40 AI core 设备上的四个基础 workspace pool 合计约 140 MiB。
另外还会预留 FD partial O/LSE 上界和约 10 MiB 的额外 split partial 区。

当前 384-token、QN16 decode 的理论 split partial 大小约为：

```text
partial LSE: 2 groups x 3 splits x 16 heads x 4 B = 384 B
partial O:   2 groups x 3 splits x 16 heads x 512 x 4 B = 192 KiB
```

因此主要 memory 优化发生在 L1：减少了 Q 预留，并把释放出的空间用于
V 预取；GM workspace 仍按保守上界分配，以保证 graph capture 和不同
shape 下无需依赖动态 host 读取。

## 7. Benchmark 口径调整

`bench_mla_vs_fia.py` 做以下调整：

1. `MlaDecodeGemv` 已删除，benchmark 直接测 generic FAInfer。
2. `FA_COMPUTE_PATTERNS` 只保留 `"FAInfer"`。
3. 所有 candidate 显式使用 `num_splits=0`。
4. benchmark decode 保留最终 LSE 输出，和实际算子行为一致。

最终 FIA 只匹配：

```text
FusedInferAttentionScore
```

metadata、Fill、Sub 等 kernel 仍打印，但不计入 MLA 计算内核总时间。

## 8. 最终性能结果

完整 benchmark 最终结果：

| 场景 | Candidate | FIA | Ratio | 结果 |
|---|---:|---:|---:|---|
| FA3 BSND func | 24.89 us | 24.09 us | 1.033x | PASS |
| FA3 BSND kvcache | 24.82 us | 24.09 us | 1.030x | PASS |
| FA4 BSND func | 24.48 us | 24.09 us | 1.016x | PASS |
| FA3 TND varlen | 24.75 us | 24.60 us | 1.006x | PASS |
| FA4 TND varlen | 24.58 us | 24.60 us | 0.999x | PASS |

同一轮 prefill 也全部通过：

| 场景 | Candidate | FIA | Ratio | 结果 |
|---|---:|---:|---:|---|
| FA3 BSND func | 49.85 us | 49.98 us | 0.997x | PASS |
| FA3 BSND kvcache | 50.67 us | 49.98 us | 1.014x | PASS |
| FA4 BSND func | 42.31 us | 49.98 us | 0.847x | PASS |
| FA3 TND varlen | 50.83 us | 54.62 us | 0.931x | PASS |
| FA4 TND varlen | 46.09 us | 54.62 us | 0.844x | PASS |

汇总结果位于：

```text
docs/test/perf/perf_outputs/bench_kernel_summary.csv
```

完成 384-token cube/vector 一致性修复后，在同一台共享 910B3、CANN 9.2
上复跑了完整 benchmark。共享设备波动较大，本轮 FA3 decode 计算内核实测为：

| 场景 | 修复后 FA3 | FIA | 说明 |
|---|---:|---:|---|
| BSND func | 26.25 us（25.92--28.24） | 23.48 us（23.42--24.05） | 3 次复跑中位数/区间 |
| BSND kvcache | 26.72 us（26.12--26.87） | 23.48 us（23.42--24.05） | 3 次复跑中位数/区间 |
| TND varlen | 26.91 us（26.60--27.87） | 23.81 us（23.53--24.52） | 3 次复跑中位数/区间 |

与“直接回退非 FD”的对照结果相比，性能没有劣化，且 kvcache/varlen 明显改善：

| 场景 | 非 FD 回退 | 修复后 FD |
|---|---:|---:|
| BSND func | 27.76 us | 26.25 us |
| BSND kvcache | 33.40 us | 26.72 us |
| TND varlen | 27.87 us | 26.91 us |

因此不能采用非 FD 回退。绝对 `candidate/FIA <= 1.05x` 门限在当前共享设备上
仍受整机负载影响，需在空闲设备上复跑确认；本次提交保留完整注释和复现命令，
便于后续直接复核。

compact L1 策略解耦的 A/B 验证在 Ascend 910B3、CANN 9.2 上完成，当前 HEAD
与修改后二进制交替运行 5 轮，按中位数统计 FAInfer kernel time：

| 场景 | 当前 HEAD | 解耦后 | Ratio |
|---|---:|---:|---:|
| MLA BSND | 26.87 us | 25.98 us | 0.967x |
| MLA TND | 27.15 us | 26.80 us | 0.987x |
| non-MLA D512 BSND | 34.95 us | 33.58 us | 0.961x |
| non-MLA D512 TND | 36.60 us | 34.22 us | 0.935x |

非 MLA D512 场景按原始逻辑恢复 generic compact（固定 Q/P L1 rows=64、
KV512、V 两阶段）后，BSND/TND 均未劣化；canonical MLA 路径的 QN16、KV384
和 2-stage V 参数保持不变。共享设备单轮结果仍可能出现 >5% 偏差，验收应以
多轮中位数为准。

V-stage 4 -> 2 的 A/B 也按 3 轮中位数完成：

| 场景 | 4-stage | 2-stage | Ratio |
|---|---:|---:|---:|
| FA3 dense BSND | 26.98 us | 26.94 us | 0.999x |
| FA3 dense TND | 27.70 us | 27.85 us | 1.005x |
| FA3 paged BSND FD | 27.23 us | 27.41 us | 1.007x |
| FA4 dense BSND | 26.03 us | 25.89 us | 0.995x |
| FA4 dense TND | 25.54 us | 26.07 us | 1.021x |

所有场景都在 5% 噪声容限内，未观察到稳定性能劣化，因此 FA3/FA4 的 MLA
compact L1 统一保留两阶段 V stream，并删除仅供 4-stage 使用的 event 映射。

代码收敛后的 2026-12-10 A/B 在 CANN 9.2、Ascend910B3 上完成。重构前后各取
3 轮中位数，decode 结果如下：

| 场景 | 重构前 | 重构后 | Ratio |
|---|---:|---:|---:|
| FA3 BSND func | 27.41 us | 27.09 us | 0.988x |
| FA3 BSND kvcache | 27.51 us | 27.37 us | 0.995x |
| FA3 TND varlen | 26.89 us | 27.09 us | 1.007x |
| FA4 BSND func | 25.11 us | 24.92 us | 0.992x |
| FA4 TND varlen | 25.72 us | 25.47 us | 0.990x |

所有 decode 场景均在 `1.03x` 噪声门限内。绝对 `candidate/FIA <= 1.05x`
门限连续复跑 3 轮仍受共享设备 FIA 基线波动影响：decode FIA 基线约为
`23.3--23.6 us`，绝对门限未稳定通过；重构前同样存在该现象。

共享设备上重新执行绝对 `candidate/FIA <= 1.05x` 门限时，prefill 全部通过，
但 FA3/FA4 decode 仍因整机负载超过门限；FA4 也同时超限，说明该偏差不是
V-stage 从 4 改为 2 引入的。绝对门限仍需在空闲设备上复核。

## 9. 已排除的参数方向

以下方向经过验证，不采用：

| 参数/方案 | 结果 |
|---|---|
| KV stack 128 | 分片过多，进入异常/挂起边界 |
| KV stack 256 | 任务数增加到 10，固定 combine/task 开销抵消收益 |
| KV stack 320 | 任务与 metadata 核数不完全匹配，存在额外 idle/Sync 风险 |
| KV stack 352 | 不是完整 128-tile 边界，尾块效率下降 |
| QN tile 32 | 单 block 的 M 加大，decode 反而变慢 |
| 无 FD、单 block 串行 3 个 KV stack | 约 28--30 us，明显慢于 384-token FD |

保留的最终组合：

```text
QN tile       = 16
KV stack      = 384
FD tasks      = 6
V stages      = 2
Launcher      = min(blockDim, tasks)
```

## 10. 共享设备噪声

Ascend 910B3 为共享设备，实测相同二进制、相同输入的单任务时间会波动。
本轮验证中曾观察到：

- FA3 decode func：26.16--27.89 us；
- FA4 decode func：24.99--26.39 us；
- FIA BSND decode：23.42--23.48 us；
- FIA TND decode：23.76--24.10 us。

因此接近 1.05x 时应复跑确认。历史上在空闲设备上曾得到全部 PASS；
2026-12-09 在本轮共享设备复核时，prefill 全部通过，但 decode 行受整机负载
影响仍未稳定达到 1.05x：

| decode 场景 | Candidate | FIA | Ratio | 结果 |
|---|---:|---:|---:|---|
| FA3 BSND func | 26.16 us | 23.42 us | 1.117x | FAIL |
| FA3 BSND kvcache | 26.40 us | 23.42 us | 1.127x | FAIL |
| FA4 BSND func | 25.14 us | 23.42 us | 1.073x | FAIL |
| FA3 TND varlen | 27.44 us | 23.76 us | 1.155x | FAIL |
| FA4 TND varlen | 24.99 us | 23.76 us | 1.052x | FAIL |

该轮 FA4 同样超限，说明结果不是 V-stage 4→2 单独引入的；绝对门限仍需在
空闲设备上复核。

## 11. 正确性验证

完整 MLA 功能测试：

```bash
python3 -m pytest -q \
  docs/test/funcs/test_flash_attn_npu_v3_mla.py \
  docs/test/funcs/test_flash_attn_npu_v4_mla.py
```

原始验收环境结果：

```text
84 passed
```

后续 host 统一下发改动补充验证：

- canonical shape 的 metadata tiling flag 为 `1`，非目标 shape 为 `0`；
- 无 `qv` 的 canonical shape 在 FA3/FA4 均明确报错；
- FA3/FA4 非目标 shape 回退用例通过；
- dense FA3 MLA decode 的 `kv_len=1025` 已改为 cube/vector 同用
  384-token stack，原 6 个 `78 passed, 6 failed` 用例全部修复；
- 完整 MLA 回归最终结果为 `84 passed`；
- 新增 `tests/test_flash_attn_npu_v3.py::test_v3_mla_decode_dense_fd_kv1025`，
  覆盖 bf16/fp16、batch=1/2 的 dense FD `num_splits=0` 路径；
- 新增 non-MLA D512 dense decode generic compact 用例，覆盖 BSND/TND、
  bf16/fp16、显式 scheduler metadata 和 Q-row 边界；
- 新增 canonical MLA paged compact 用例，覆盖 paged BSND 与 paged TND-FD、
  bf16/fp16，并分别验证 `num_splits=0` 和 `num_splits=1`；
- 新增 canonical paged MLA explicit scheduler metadata 用例，验证 AICPU
  metadata 与 host CPU tiling 的 FD/no-split 语义一致；
- 新增 qv 场景 Q/qv/K/V BNSD layout 一致性检查，避免 mixed layout 被错误
  转置为 BNSD；
- `MlaDecodeGemv` 实现和构建依赖已删除；
- FA3/FA4 compact decode 的 V-stage 从 4 改为 2，3 轮 A/B 中位数均在 5%
  噪声容限内；
- 新增非 canonical absorbed MLA decode 用例，确认 `mlaDecodePerf=0` 时走
  generic path，且不会误用 MLA 的 QN16/KV384 参数；
- FA3/FA4 MLA 回归最终为 `50 + 34 = 84 passed`，新增 compact 用例为
  `8 passed`。

覆盖内容包含：

- FA3/FA4 prefill；
- dense decode；
- varlen decode；
- paged decode；
- fp16 / bf16；
- absorbed MLA q/qv split；
- paged MLA no-FD 回退路径。

静态检查：

```text
git diff --check
python3 -m ruff check docs/test/perf/bench_mla_vs_fia.py
```

均通过。

## 12. 构建与复现

FA3：

```bash
source /home/w00811046/cann/cann-9.2.0/cann-9.2.0/set_env.sh
FLASH_ATTN_BUILD_VERSION=v3 \
FLASH_ATTN_BUILD_NPU=910 \
python3 setup.py build_ext --inplace
```

FA4：

```bash
source /home/w00811046/cann/cann-9.2.0/cann-9.2.0/set_env.sh
FLASH_ATTN_BUILD_VERSION=v4 \
FLASH_ATTN_BUILD_NPU=910 \
python3 setup.py build_ext --inplace
```

性能测试：

```bash
source /home/w00811046/cann/cann-9.2.0/cann-9.2.0/set_env.sh
python3 docs/test/perf/bench_mla_vs_fia.py
```

## 13. 关键文件

FA3：

- `csrc/ascend910/flash_attn_npu_3/kernel_common.hpp`
- `csrc/ascend910/flash_attn_npu_3/fa_split.h`
- `csrc/ascend910/flash_attn_npu_3/fa_metadata.aicpu`
- `csrc/ascend910/flash_attn_npu_3/flash_api.cpp`
- `csrc/ascend910/flash_attn_npu_3/fa_metadata_args.h`
- `csrc/ascend910/flash_attn_npu_3/tilingdata.h`
- `csrc/ascend910/flash_attn_npu_3/fwd_dispatch.hpp`
- `csrc/ascend910/flash_attn_npu_3/fwd_dispatch_impl.hpp`
- `csrc/ascend910/flash_attn_npu_3/mha_fwd_kvcache.cpp`
- `csrc/ascend910/flash_attn_npu_3/pv_matmul.hpp`

FA4：

- `csrc/ascend910/flash_attn_npu_4/kernel_common.hpp`
- `csrc/ascend910/flash_attn_npu_4/fa_split.h`
- `csrc/ascend910/flash_attn_npu_4/fa_metadata.aicpu`
- `csrc/ascend910/flash_attn_npu_4/flash_api.cpp`
- `csrc/ascend910/flash_attn_npu_4/fa_metadata_args.h`
- `csrc/ascend910/flash_attn_npu_4/tilingdata.h`
- `csrc/ascend910/flash_attn_npu_4/fwd_dispatch.hpp`
- `csrc/ascend910/flash_attn_npu_4/fwd_dispatch_impl.hpp`
- `csrc/ascend910/flash_attn_npu_4/mha_fwd_kvcache.cpp`
- `csrc/ascend910/flash_attn_npu_4/qk_matmul.hpp`
- `csrc/ascend910/flash_attn_npu_4/pv_matmul.hpp`

Benchmark：

- `docs/test/perf/bench_mla_vs_fia.py`
