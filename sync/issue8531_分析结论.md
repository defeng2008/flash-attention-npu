# issue 8531 分析结论：FlashAttentionScore TND 极小 D 的 GM 越界报错

- Issue：https://gitcode.com/cann/ops-transformer/issues/8531
- 环境：Ascend910B3（A2，AIC/AIV MIX）×1，CANN 9.3.0-beta.1（`cann-9.3.0`），内置 `flash_attention_score` kernel
- 仓库：`ops-transformer`，分支 `issue8531`，基线 HEAD `b48f59571`
- 结论日期：2026-11-30

---

## 1. 结论（TL;DR）

1. **这不是算子越界写，而是 mssanitizer memcheck 的误报。**
   报错的 8 字节 GM 写落在 **AscendC KFC 系统 workspace 预留区** 的 AIC→AIV 消息头上（`workspace + 0x4000`），
   该地址处在 host 实际申请、并传给 kernel 的 workspace 分配块内部，属合法写。
2. **`ops-transformer` 的 FlashAttentionScore 源码无需修改**：`git diff -- attention/` 为空，未提交任何改动；
   被证伪的临时补丁已回退并留档。（工作区另有 `posembedding/norm_rope_concat` 的 UT 改动，属其它任务的既有改动，本 issue 未触碰。）
3. **算子数值正确**：`attentionOut` 与 CPU golden 逐元素一致（D=1：16/16；D=8：128/128）；
   `softmax_max/softmax_sum` 与 golden 一致，且物理排布符合文档约定。
4. issue 中“仅 D=1/T=1 触发、D=64 不报、应按 `Sq_i×Skv_i×D` 截断尾部向量写”的推断在本环境**不成立**：
   D=1 / D=32 / D=64 / T=1 四个有效采样报的是**完全相同**的地址、大小、指令序号；输出张量写入长度也精确等于 logical size。

---

## 2. 复现

调用：`aclnnFlashAttentionVarLenScore`，TND、fp16、`q/k/v=[T=8,N=2,D=1]`、
`actualSeqQLen=actualSeqKvLen=[8]`、`sparseMode=0`、无 mask；`softmaxMax/Sum=[T,N,8]` fp32。

- 程序返回正常：`[GWS]=0, ws=16792576`、`[EXEC] ret=0`、`[SYNC] ret=0`。
- `mssanitizer -t memcheck` 稳定报唯一一条：

```
WARNING: out of bounds of size 8
   at 0x12c041204000 on GM when writing data in
   FlashAttentionScore_d510be03e39ccdbb4abc4f0db5af9547_1145857072
   in block aic(0) on device 0
   code in <unknown> (serialNo:662)
```

- 同一份日志还含 3 条 `Register FFTS_BASE_ADDR was not reset ...`。
  **判读要点**：只有出现 FFTS 告警，才说明 DBI 插桩真正生效；缺少它时的“无越界”是假阴性。

---

## 3. 根因定位

### 3.1 报错地址 = workspace 基址 + 0x4000

- 复现程序打印 `workspace = 0x12c041200000`，报错地址 `0x12c041204000`，偏移恰为 `0x4000`。
- mssanitizer 调试日志（`MSSANITIZER_ENABLE_DEBUG_LOG=1`）自身记录了该块：

```
Add heap block. serialNo:13, memInfoSrc:ACL, addr:0x12c041200000, size:16792608   (D=1)
Add heap block. serialNo:13, memInfoSrc:ACL, addr:0x12c041200000, size:16817184   (D=64)
```

  即报错地址**完整落在工具已知的 ACL 堆块内部**，并非块外。

### 3.2 该地址是 KFC 的消息头（不是输出尾块）

CANN 头文件 `asc/impl/basic_api/dav_c220/kfc/kfc_comm.h`：

| 常量/函数 | 值/语义 |
|---|---|
| `MAX_BLOCK_AIV_NUM` | 2 |
| `BIDIRECTION_NUM` | 2 |
| `MAX_MSG_COUNT` | 64（`kernel_macros.h`） |
| `sizeof(KfcMsg)` | 128（按 cacheline 对齐） |
| `GetMsgHead` | `flatBlockID = get_block_idx()*2 + i`，地址 = `&kfcMsg[flatBlockID*BIDIRECTION_NUM*MAX_MSG_COUNT]` |
| `ClearWorkspaceImpl` | 清 `BIDIRECTION_NUM*MAX_MSG_COUNT*AlignTo32(sizeof(KfcMsg))*MIX_NUM = 2*64*128*2 = 0x8000` 字节 |

`flatBlockID = 1`（第 2 个 AIV）时偏移 `1*2*64*128 = 0x4000`，**与报错地址完全一致**。

内存取证（poison 扫描）：

- workspace `[0, 0x8000)` 被清零（`ClearWorkspaceImpl` 的行为）；
- `0x0` 与 `0x4000` 各被写入 8 字节 KFC flag：`00 80 00 fd 02 00 00 00`（两个 AIV 的消息头）；
- 用户区写在 `[0x1000000, +0x2800)`，都在 userWs 内。

### 3.3 该区域是 host 预留的 16MB 系统 workspace

- `attention/flash_attention_score/op_host/arch22/flash_attention_score_tiling_general.cpp:75`
  → `WORK_SPACE_RESERVE_SIZE = 16 * 1024 * 1024`；
- `GetUserWorkspace(workspace) = __get_kfc_workspace_addr() + RESERVED_WORKSPACE(16MB)`
  （`asc/impl/basic_api/dav_c220/kernel_operator_common_impl.h:55-68`）；
- 因此 `workspace + 0x4000` 属于 KFC 合法使用的系统区，且总分配为 `16MB + userWs`。

### 3.4 与 shape 无关（否定“D=1 尾块越界”与“workspace 公式不一致”）

| 采样 | ws | userWs | 报错 |
|---|---|---|---|
| T=8 N=2 D=1 | 16792576 | 15360 (0x3C00) | ws+0x4000，size 8，serialNo 662 |
| T=8 N=2 D=32 | — | 23552 (0x5C00) | 同上 |
| T=8 N=2 D=64 | 16817152 | 39936 (0x9C00) | 同上 |
| T=1 N=1 D=1 | 16785408 | 8192 (0x2000) | 同上 |

对应日志 `mc_bt.d1` / `mc_ctrl_d32` / `mc_ctrl_d64` / `mc_d1` / `mc_d1b` / `mc_e1` 均各含 3 条 FFTS 告警（插桩有效）、
且报错内容逐字节同构。若是输出尾块写或 workspace 边界问题，不可能随 userWs 变化而地址不变。

> 关于 issue 所说“D=64 不报”：本机可复现出同款**假阴性**——并发运行两个 memcheck 时，
> 日志只打印 `missed debug_line information`、无 FFTS 告警（如 `mc_d8`，113 字节），此时不会报告任何越界。

---

## 4. 排除算子侧缺陷的证据

### 4.1 输出张量的写入长度精确

`oob_check`：输入全 0、`v=1.0`，输出缓冲用 `0x5A` 填充并追加 8192B slack，
统计“实际被改写的最高偏移”（TND、fp16）：

| 形状 | attentionOut | softmaxMax | softmaxSum |
|---|---|---|---|
| T=8 N=2 D=1 | 32/32 B | 512/512 B | 512/512 B |
| T=1 N=1 D=1 | 2/2 B | 32/32 B | 32/32 B |
| T=17 N=2 D=1（尾块） | 68/68 B | 1088/1088 B | 1088/1088 B |
| T=8 N=2 D=16 | 512/512 B | 512/512 B | 512/512 B |

即写入区间严格等于 logical size，**不存在任何“多写 1 个 8 元素向量”的现象**（含尾块 T=17）。

### 4.2 建议修改点其实已存在

issue 建议“检查 TND kernel 在 D=1 尾块上的向量写循环上界（`CeilDiv(D,8)*8` 与真实 D 取小）”，
但 `op_kernel/arch22/flash_attention_var_len_score.h:487` 已有：

```cpp
this->s2EndIdx = Min(CeilDiv(this->s2EndIdx, 8) * 8, actualS2Len);
```

且无论该截断如何调整，都不会影响固定地址 `workspace+0x4000` 的 KFC 消息头写。

### 4.3 曾尝试的 host 侧补丁被证伪并已回退

最初的假设是“用户 workspace 太小时 KFC 消息头越界”，于是在 host tiling 给 userWs 加 32KB 下限。
实测 D=64 的 userWs = 0x9C00（39936B）已 > 0x4000，仍报同一地址/同一 serialNo
→ 报错边界不随 userWs 变化，该方向错误。
补丁已 `git checkout` 回退，留档 `.work/issue8531/rejected_ws_patch.diff`，
**当前 `attention/` 目录无任何改动**（`git diff -- attention/` 为空）。

---

## 5. 数值正确性验证

- 输入：`repro_num` 用确定性模式填充（`q=(i%7-3)*0.25`、`k=((i*3)%5-2)*0.25`、`v=(i%5-2)*0.5`，均转 fp16），
  `scaleValue=1.0`、`keepProb=1.0`、`pre/post tokens=INT_MAX`（无 mask）。
- Golden（`check_num.py`）：每个 `(t,h)` 对全部 8 个 key 计算 `softmax(q·kᵀ)·v`（fp64 计算后与 fp16 输出比对）。

| 形状 | attentionOut 一致数 | 结论 |
|---|---|---|
| T=8 N=2 D=1 | 16/16 | 一致 |
| T=8 N=2 D=8 | 128/128 | 一致 |

- `softmax_max/softmax_sum`：数值与 golden 一致，但缓冲区物理排布为 `[N,T,8]`；
  文档 `docs/aclnnFlashAttentionVarLenScore.md:296` 明确为
  “`[T,N,8]`（声明形状；缓冲区内数据按 `[N,T,8]` 排布）” → **符合文档，不是缺陷**。

---

## 6. 工具侧规避实验（失败，作为结论补强）

在 `repro_rep` 中按文档化接口对全部输入/输出张量及 workspace 调用
`SanitizerReportMalloc(ptr, size)`（`tools/mssanitizer/include/sanitizer.h`），再跑 memcheck：

- 结果仍报同一地址：`out of bounds of size 8 at 0x12c041204000 ... serialNo:676`；
- 说明该误报**不是**“工具不知道 workspace 分配”导致，至少无法通过显式上报消除；
- 另有旁证：同为 KFC 消息头的 `workspace+0x0` 同类写不报，只有 `+0x4000` 报，
  即工具对该块的可写边界恰好停在 `0x4000`，属工具建模问题。

---

## 7. 最终定性

| 项 | 判定 |
|---|---|
| 算子 GM 越界写 | 不存在（地址在合法分配内、写入长度精确、数值正确） |
| 根因 | mssanitizer memcheck 对含 16MB KFC 系统预留区的 workspace 建模不当，把 `+0x4000` 消息头写判为越界 |
| issue 描述的 shape 相关性 | 本环境不复现（D=32/64、T=1 报同一地址）；其“D=64 不报”可由插桩失效导致的假阴性解释 |
| 源码修改 | 不需要；`git diff -- attention/` 为空 |
| 影响面 | 所有使用 AscendC KFC（MIX 内核）且 workspace 含系统预留区的算子，都会稳定出现该条误报 |

**建议**：向 mssanitizer 团队反馈（附本报告证据：`workspace+0x4000`、8B、`aic(0)`、与 D 无关、
块内地址、`SanitizerReportMalloc` 无效）；CI 中可按“地址 = workspace 基址 + 0x4000、size 8、
kernel 为 FlashAttentionScore”过滤该条，其余报告仍然有效。

---

## 8. 证据与产物清单（`.work/issue8531/`）

| 文件 | 说明 |
|---|---|
| `repro.cpp` / `repro` | issue 同款复现程序 |
| `mc_bt.d1`、`mc_ctrl_d32`、`mc_ctrl_d64`、`mc_d1`、`mc_d1b`、`mc_e1` | 有效 memcheck 报告（含 FFTS 告警） |
| `mc_d8`、`mc_d1.builtin`、`mc_d64.builtin` | 插桩失效的假阴性样本（113B，仅 Start 行） |
| `mindstudio_sanitizer_log/` | mssanitizer 调试日志（heap block、kernel summary） |
| `oob_check.cpp` / `oob_check` | poison + slack 写边界检测 |
| `poison_d1.out`、`poison_d64.out` | workspace 内容取证（KFC 消息头、用户区写范围） |
| `repro_num.cpp` / `repro_num`、`num_d1.txt`、`num_d8.txt`、`check_num.py` | 数值 golden 比对 |
| `repro_rep.cpp` / `repro_rep`、`mc_rep_d1`、`rep_d1.out` | `SanitizerReportMalloc` 规避实验 |
| `rejected_ws_patch.diff` | 被证伪的 host workspace 下限补丁（已回退） |
| `build_baseline.log`、`build_fixed.log` | 构建日志（修复版构建已终止，未使用） |
| `FINDINGS.md` | 过程记录（本结论的精简版） |
