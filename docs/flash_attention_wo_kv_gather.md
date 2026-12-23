# tinyInfer Advance 08｜让 FlashAttention 直接读取 Paged KV Cache

这一讲接着 `docs/advance04_flashattention.md` 和 `docs/advance05_flashdecoding.md`，以 `tinyInfer-master(20261221-162552).zip` 为基线。先解决一个问题。已经有了物理 KV 页和逻辑页表，为什么 prefill 还要在显存里再拼一份连续 K/V？

**只需把页表翻译放到原来发起 `cp.async` 的位置。** 每个 CTA 按逻辑顺序取出当前 head 用到的 32 行 K/V，直接写进它原来的 shared memory tile。后面的 WMMA 仍然读连续的 `[32,128]`，无需理解页表。整条请求的 `k_hist` 和 `v_hist` 都可以消失。

本讲固定 `blockDim.x = 128`、4 个 warp、`Br = Bc = 32`、`Hd = 128`。保留单请求 launch、现有 GQA 映射和 `q_len == 1` 的 Flash-Decoding。第一遍建议跟着第 1～3 节推一遍地址，第二遍从第 4 节开始落代码。第 8 节还提供了从本文代码块自动生成一份独立实验工程的命令，手动修改和自动生成任选一种。

---

# 0. 最终目录变化

所有路径相对包含 `setup.py` 的工程根目录。当前版本把绑定统一放在 `tinyinfer/csrc/bind.cpp`，请用这个文件，不要按旧讲义另外建立一个 pybind 模块。

| 步骤 | 文件 | 操作 | 目的 |
|---|---|---|---|
| 4 | `tinyinfer/csrc/flash_attention_1.cu` | [NEW] 全文件 | 分页加载、WMMA 主循环、launcher、C ABI |
| 5 | `tinyinfer/csrc/bind.cpp` | [MOD] 插入两段 | 实参检查、输出分配、注册新入口 |
| 6 | `setup.py` | [MOD] 全文件 | 把新旧 FA 一起编进 `tinyinfer._C` |
| 7.1 | `tinyinfer/layers/flash_attention.py` | [MOD] 全文件 | 保留旧接口，增加 paged wrapper |
| 7.2 | `tinyinfer/layers/attention.py` | [MOD] 全文件 | 去掉所有显式历史 KV 拼接，保留写缓存与分流 |
| 9 | `tests/test_flash_attention_1.py` | [NEW] 独立验证，可选 | 随机数据、混合请求、异常输入，无需模型权重 |

本讲只交付这份 Markdown。表中的操作是你在实验工程里复现时需要做的事。`flash_attention.cu`、`flash_decoding.cu`、`utils.cuh`、`cpasync.cuh`、`model_runner.py`、调度器和模型权重都保持原样。

**关于“所有 gather”的范围。** 这个版本里有三处方法依赖 `gather_sequence_kv`。完整方案清掉 `attention.py` 内的全部调用。`flash` 的多 token 分支直接用新核，已弃用的 FlashInfer 方法删除，现役 FlashInfer 继续使用分页 API。为了保留独立可用的 `torch` 后端，同时去掉它的全历史拼接，完整方案将该分支改成逐页 PyTorch 参考计算。这会改变原 SDPA 基线的性能和浮点归约顺序。如只想改自研 Flash 路径并保留原始 SDPA，第 7.3 节给出了精确的最小替换范围。

---

# 1. 先找出多余的数据移动

## 1.1 从 Qwen3Attention 追到 kernel

打开 `tinyinfer/models/qwen3.py` 的 `Qwen3Attention.forward`。Q 和 K 已经完成归一化与 RoPE，V 也已拆成多头视图。进入 `self.attn(q, k, v)` 时，第一维是这一轮所有请求拼接后的 token 数。每一层先调用一次 `store_kv`，再沿 `cu_seqlens_q` 拆分请求。

旧的 `_flash_attend_uniform` 在多 token 分支里调用两次 `gather_sequence_kv`。每次都把 GPU 页表转成 Python 列表，遍历物理页并把切片交给 `torch.cat`。切片通常是视图，实际复制发生在拼接输出时。随后旧 FA 又把这些连续张量的局部 tile 从全局内存读入 shared memory。

新路径如下。图里的分支针对单个请求，写缓存发生在拆分请求之前。

```mermaid
flowchart TD
    A["本层所有新 K/V"] --> B["store_kv 按 slot_mapping 写页"]
    B --> C["按 cu_seqlens_q 切 Q"]
    C --> D{"当前后端"}
    D -->|flash| E{"q_len 等于 1"}
    E -->|是| F["原 Flash-Decoding"]
    E -->|否| G["flash_attention_1"]
    D -->|torch| H["逐页 PyTorch 参考计算"]
    D -->|flashinfer| I["原分页 FlashInfer"]
    F --> J["按请求顺序拼接输出"]
    G --> J
    H --> J
    I --> J
```

**保留两次 `index_copy_`。** 它们把本轮新增的 token 写回 cache。去掉写入会让当前 chunk 看不到自己的 K/V。还要保留最后的 `torch.cat(outputs, dim=0)`，它拼接的是各请求的输出。分辨这两类操作时，看输入对象及长度就够了。

## 1.2 省了多少数据

记 $L$ 为当前请求的有效上下文长度，$H_{kv}$ 为 KV head 数，$D$ 为 head_dim，$b$ 为元素字节数。旧路径同时持有的两份连续历史张量占用

$$
M_{\mathrm{hist}}=2L H_{kv}D b.
$$

取 $L=4096$、$H_{kv}=8$、$D=128$、BF16，单层单请求的 K 和 V 各 8 MiB，合计 16 MiB。仅拼接就要逻辑上读 16 MiB、写 16 MiB。新核省掉这对中间张量及其拼接，也去掉 Flash 路径把页表读回 CPU 的步骤。这里的 32 MiB 是算子层面的读写量，缓存命中、分配器复用和 CTA 间重复读取都会影响实际 DRAM 计数。不能据此推算固定加速比。

---

# 2. 把逻辑位置翻译成物理地址

## 2.1 先确定每个参数到底指什么

翻到 `tinyinfer/engine/model_runner.py` 的 `prepare_batch`。它对每个请求计算 `end = start + item.num_tokens` 并把 `end` 追加到 `context_lens`。同一批的短页表右侧补 `-1`，有些请求还可能预分配了未来会使用的页。因此真实边界必须由 `context_len` 给出。

| 参数 | 形状或类型 | 含义 |
|---|---|---|
| `q_i` | `[Tq,Hq,128]` | 当前请求本轮新增的 Q |
| `cache_k`、`cache_v` | 各 `[N,P,Hkv,128]` | `layer_kv` 返回的两个连续视图，N 是整层物理页容量 |
| `block_table` | `[B]`，CUDA int32 | `ctx.block_tables[i]`，前 $\lceil L/P\rceil$ 项有效 |
| `slot_mapping` | `[total_tokens]`，CUDA int64 | 新 token 的写入槽号，仅供 `store_kv` 用 |
| `context_len` | Python int，记作 $L$ | 历史前缀加上本轮新增 token |
| `query_start_pos` | Python int，记作 $s$ | 当前请求的第一个 Q 在序列中的绝对位置，运行时 $s=L-T_q$ |
| `kvcache_block_size` | 记作 $P$ | 每个物理页容纳的 token 数，与 CTA 的线程数无关 |
| `Br`、`Bc` | 均为 32 | 一个 CTA 的 Q 行数、一次循环处理的 KV 行数 |

要区分三个数。`N` 是整层有多少物理页，$\lceil L/P\rceil$ 是当前请求的有效逻辑页数，$\lceil L/32\rceil$ 是覆盖全部 K/V 需要的计算 tile 数。当前核从 `L` 推出循环边界，所以只额外传 `N` 做物理页号检查。原 decoding 用一个 CTA 处理一个逻辑页，prefill 用同一个 CTA 顺序处理多个 KV tile，不需要 decoding 的 `partial_l/m/O` 和第二次跨页归约。

## 2.2 一行 K 到底从哪里读

对于逻辑 token $t$、query head $h_q$ 和列 $d$，分别计算

$$
g = H_q/H_{kv},\qquad h_{kv}=\lfloor h_q/g\rfloor,
$$

$$
j=\lfloor t/P\rfloor,\qquad u=t\bmod P,\qquad f=\mathrm{table}[j],\qquad \mathrm{slot}=fP+u,
$$

$$
\mathrm{offset}(t,h_q,d)=\big(\mathrm{slot}\cdot H_{kv}+h_{kv}\big)D+d.
$$

这里是元素偏移。指针类型已经是 `T*`，代码里不再乘 `sizeof(T)`。`slot` 和后续地址乘法使用 `size_t`。同一物理页内固定 KV head 的两行起点相差 `Hkv * Hd` 个元素，写入 shared memory 后行距缩为 `Hd`。

举例取 `P=16, Hq=32, Hkv=8, D=128`，页表为 `[7,2,11]`。`q_head=13` 对应 `kv_head=3`。逻辑 token 19 落在逻辑页 1、物理页 2、页内第 3 行，`slot=35`，第 0 列的元素偏移为 `(35*8+3)*128=36224`。这正是 `store_kv` 写入的槽位。读端不需要再传 `slot_mapping`。

## 2.3 为什么只写两种搬运方式

每个 KV tile 从 `k0 = kv_iter * 32` 开始。若 $P$ 是 32 的正整数倍，`k0 % P` 只能是 `0,32,...,P-32`，一个 tile 总能落在同一页。若 $P=16$，前 16 行和后 16 行分别落在两页。于是只需让 `rows` 取 16 或 32，每段查一次逻辑页号，K 和 V 共享段首地址计算。这里的“一次”表示同一段只使用一个页号，各线程执行同样的索引表达式，不保证硬件只发出一条全 CTA 的全局读指令。

| 页长 $P$ | 第 0 个 tile | 第 1 个 tile | 每个完整 tile 的逻辑分段数 |
|---|---|---|---|
| 16 | 页 0、1 各 16 行 | 页 2、3 各 16 行 | 2 |
| 32 | 页 0 的 0～31 | 页 1 的 0～31 | 1 |
| 64 | 页 0 的 0～31 | 页 0 的 32～63 | 1 |
| 128 / 256 | 页 0 的 0～31 | 页 0 的 32～63 | 1 |

仅有 `P >= 16` 还不够。例如 `P=48` 时第二个 tile 横跨页界。本讲绑定明确接受 `P == 16` 或 `P % 32 == 0` 且 `P >= 32`，覆盖 16、32、64、128、256 等配置。遇到不支持的值直接报错。

## 2.4 拿一个尾块逐行推演

继续用 `P=16` 和页表 `[7,2,11]`，令 `L=45, Tq=33`，所以 `s=12`。第一个 CTA 的 Q 行对应绝对位置 12～43，第二个 CTA 仅有一行有效，对应 44。两者都需要访问两个 KV tile。

| `k0` | `r` | 逻辑 token 范围 | 查表结果 | 目标 shared 行 | 实际动作 |
|---|---|---|---|---|---|
| 0 | 0 | 0～15 | 7 | 0～15 | 复制 16 行 |
| 0 | 16 | 16～31 | 2 | 16～31 | 复制 16 行 |
| 32 | 0 | 32～47 | 11 | 0～15 | 复制 13 行，补 3 行零 |
| 32 | 16 | 48～63 | 不访问 | 16～31 | 整段补零 |

最后一段最容易出错。若先求 `table[3]` 再检查 token 边界，紧凑表已经越界。若只跳过加载，复用的 shared 槽里会留下上一次的数据。`cpasync.cuh` 的 `cooperative_load_2d` 已经支持有效源行数 `ROW` 小于目标行数 `row`。把源指针移到段首、传 `ROW=valid`、`row_offset=0` 和 `row=rows` 即可。整段无效时 `valid=0`，给它合法基址，仍然发出目标范围内的零填充。

**补零、长度 mask、因果 mask 各管一件事。** 补零使无效 V 不会以 `0 * NaN` 污染 PV。无效 K 即使已清零，点积为 0 仍会参与 softmax，所以还要检查 `k_abs_pos < L`。因果条件再剔除当前 query 尚不可见的有效 token。比如绝对位置 12 只能看 0～12，第一个 CTA 的末行只能看 0～43，第二个 CTA 的唯一有效行能看 0～44。

---

# 3. 哪些并行策略维持原样

## 3.1 四个 warp 如何计算矩阵

`grid = (Hq, 1, ceil(Tq / 32))`。`blockIdx.x` 选 Q head，`blockIdx.z` 选本轮的 Q tile。每个 CTA 装入一次 Q，沿上下文滚动 K/V。因果模式只遍历到当前 CTA 最后一行可见的那个 KV tile。令 `q0=32*blockIdx.z`，`nq=min(32,Tq-q0)`，则

$$
n_{\mathrm{tiles}}=\min\left(\left\lceil L/32\right\rceil,\left\lfloor(s+q_0+n_q-1)/32\right\rfloor+1\right).
$$

裁去整块未来 KV 只节省循环次数，同一 tile 内仍需逐行逐列做 mask。

| 阶段 | CTA 计算 | warp 分工 | 每个 warp 的工作 |
|---|---|---|---|
| $QK^\top$ | $[32,128]\times[128,32]$ | 4 个 `16×16` 输出块，warp 0、1、2、3 对应左上、右上、左下、右下 | 固定一个输出块，沿 D 累加 8 次 `16×16×16` WMMA |
| Softmax | `[32,32]` | warp `w` 处理第 `8w` 到 `8w+7` 行 | 每 lane 一列，依次做 8 行的 max、sum |
| $PV$ | $[32,32]\times[32,128]$ | 输出分成 `2×8` 个块，编号 `w,w+4,w+8,w+12` | 每块沿 Bc 累加 2 次 WMMA，共 8 次 |
| 更新输出 | `[32,128]` | 按线性下标步进 128 | 每线程最多更新 32 个 FP32 元素 |

K 在 shared memory 中仍按 `[Bc,Hd]` 行主序存放，WMMA 把它解读为列主序的 $K^\top$。V 保持行主序。以 BF16 为例，每行 128 个元素分成 16 个 16 B 向量，128 个线程每轮协作搬 8 行。整块 K 每线程发 4 次拷贝，V 同理。页长 16 时每段各发 2 次，拷贝总量不变。

## 3.2 为什么分了页也能算同一个 softmax

用 $m$、$\ell$、$U$ 记录一行在已扫描范围内的最大值、指数和、未归一化加权和。初值为 $(-\infty,0,0)$。对当前 tile 的有效列集合 $J$，令 $s_j=\mathrm{scale}\cdot q^\top k_j$，则

$$
\begin{aligned}
m' &= \max\left(m,\max_{j\in J}s_j\right), & \alpha &= \exp(m-m'),\\
p_j &= \exp(s_j-m'), & \ell' &= \alpha\ell+\sum_{j\in J}p_j,\\
U' &= \alpha U+\sum_{j\in J}p_jv_j, & O &= U_{\mathrm{final}}/\ell_{\mathrm{final}}.
\end{aligned}
$$

前一块的每个指数项换到新基准 $m'$ 时都会乘以相同的 $\alpha$，所以分子、分母都要缩放。物理页边界不参与这个递推。有效 query 的第一块至少能看到 token 0，后续某块若整行不可见，则旧最大值有限、$\alpha=1$、新贡献为零。无效 Q 行要单独跳过 softmax，避免 $-\infty-(-\infty)$。FP16/BF16 路径把概率写回 `P_sm` 时会舍入一次，分母和累加器保持 FP32，因此使用容差对比。

## 3.3 双缓冲在哪里等待

原版在 prologue 和 mainloop 各有一组直接读取 `K_batch/V_batch` 的代码。两处都必须换成同一个分页 helper。双缓冲先提交 Q，再提交 KV 0，等待后启动循环。每次循环先向另一个槽预取，再计算当前槽。

| 轮次 | 当前读槽 | 并行发起的加载 | 轮末 |
|---|---|---|---|
| 初始化 | 无 | Q、KV 0 → 槽 0 | `wait_group<0>()` 后做 CTA 同步 |
| 0 | 槽 0 | KV 1 → 槽 1 | 等槽 1 写完且所有 warp 读完槽 0 |
| 1 | 槽 1 | KV 2 → 槽 0 | 等槽 0 写完且所有 warp 读完槽 1 |
| 2，假设最后一轮 | 槽 0 | 无 | 同步后写回结果 |

`commit_group` 放在 helper 的分段循环外，每个线程把该 tile 的 K/V 一起提交。`wait_group<0>` 等待该线程自己的异步组，`__syncthreads()` 负责 CTA 内线程之间的可见性与槽位复用。两者都保留。`bad_page |= load_paged_kv_tile(...)` 使用非短路运算，始终执行搬运和提交。

## 3.4 核对 shared memory 大小

沿用原来的独立缓冲区布局。令 $S$ 为 KV 缓冲级数，$b$ 为 `sizeof(T)`，总字节数为

$$
b(B_rD+2SB_cD+B_rB_c)+4(B_rB_c+2B_rD+4B_r).
$$

| 缓冲区 | FP16 / BF16，双缓冲 | FP32，单缓冲 |
|---|---:|---:|
| Q | 8,192 B | 16,384 B |
| K 和 V 合计 | 32,768 B | 32,768 B |
| S 和 P 合计 | 6,144 B | 8,192 B |
| PV 和 O 合计 | 32,768 B | 32,768 B |
| `m_old, m_new, l, alpha_sm` | 512 B | 512 B |
| 总计 | **80,384 B** | **90,624 B** |

原 FP32 若也开两级，需要 123,392 B。为降低每 CTA 的 shared memory 要求，本文只在 FP32 的 CUDA Core 兼容分支改成单缓冲，当轮加载后立即等待。FP16/BF16 保留两级流水。两条路径均采用 128 线程和相同的 32×32 分块。动态共享内存首地址按 32 B 对齐，各区偏移和 WMMA 子块起点也保持该对齐。launcher 设置动态共享内存上限，设备可用额度须覆盖对应字节数。

---

# 4. [NEW] 新建 `tinyinfer/csrc/flash_attention_1.cu`

将下面一个代码块完整写入新文件。可以对照旧 `flash_attention.cu` 阅读。先看 `[1]` 里的 `valid`、`slot` 和 `stride`，再看 `[3]`、`[4]` 如何选择槽，最后看 `[6]`、`[7]` 如何发射。`Stage 1a～1d` 沿用原来的计算顺序。旧文件继续编译，新文件使用独立命名空间和独立导出符号。

<!-- ti:cu -->

```cuda
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <mma.h>
#include <math_constants.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <stdexcept>
#include <string>

#include <ATen/cuda/CUDAContext.h>
#include "utils.cuh"
#include "cpasync.cuh"

namespace wmma = nvcuda::wmma;

namespace fa1_detail {

constexpr int NUM_WARPS = 4;
constexpr int NUM_THREADS = NUM_WARPS * 32;

template <typename T, size_t Br, size_t Bc, size_t Hd, size_t PP_STAGE>
constexpr size_t shared_memory_bytes() {
    return sizeof(T) * (Br * Hd + 2 * PP_STAGE * Bc * Hd + Br * Bc)
         + sizeof(float) * (Br * Bc + 2 * Br * Hd + 4 * Br);
}


// [1] 为当前 head 组装一块 [32, Hd] 的 K 和 V。
// 返回值只用于报告有效区内的非法页号。尾部 padding 不查表。
template <typename T, size_t Bc, size_t Hd>
__device__ __forceinline__ bool load_paged_kv_tile(
    T* k_dst, T* v_dst, const T* k_cache, const T* v_cache,
    const int* table, int k0, int context_len, int page_size,
    int num_pages, int kv_heads, int kv_head
) {
    static_assert(Bc == 32);
    const int rows = page_size == 16 ? 16 : 32;
    const size_t stride = static_cast<size_t>(kv_heads) * Hd;
    const size_t head_col = static_cast<size_t>(kv_head) * Hd;
    bool bad = false;

    // k0 对齐 32。页长为 16 时分两段，页长为 32 的倍数时只有一段。
    for (int r = 0; r < static_cast<int>(Bc); r += rows) {
        const int token = k0 + r;
        int valid = min(rows, max(0, context_len - token));
        size_t slot = 0;  // 整段无效时给 cp.async 一个有效的占位地址
        if (valid > 0) {
            const int logical = token / page_size;
            const int physical = table[logical];
            if (static_cast<unsigned>(physical) >= static_cast<unsigned>(num_pages)) {
                bad = true;
                valid = 0;
            } else {
                slot = static_cast<size_t>(physical) * page_size + (token % page_size);
            }
        }
        // 全局源指针已移动到段首，row_offset 必须为 0。无效行仍要覆盖 SMEM。
        cooperative_load_2d<T, 16>(k_dst + r * Hd, k_cache + slot * stride, valid, stride, 0, head_col, rows, Hd);
        cooperative_load_2d<T, 16>(v_dst + r * Hd, v_cache + slot * stride, valid, stride, 0, head_col, rows, Hd);
    }
    commit_group();  // 每个线程把整块 K 和 V 的拷贝合并成一组
    return bad;
}

} // namespace fa1_detail

// [2] 每次 launch 对应一个请求，沿 head 与 query tile 并行。
template <typename T, size_t Br = 32, size_t Bc = 32, size_t Hd = 128, size_t PP_STAGE = 2>
__global__ void kernel_flash_attention_1(
    int context_len, int q_seq_len, int q_heads, int kv_heads,
    int query_start_pos, float scale, bool is_causal,
    const T* __restrict__ Q, const T* __restrict__ KCache,
    const T* __restrict__ VCache, const int* __restrict__ block_table,
    int num_pages, int page_size, T* __restrict__ O
) {
    static_assert(Br == 32 && Bc == 32 && Hd == 128);
    static_assert(PP_STAGE == 1 || PP_STAGE == 2);
    static_assert(std::is_same_v<T, half> || std::is_same_v<T, __nv_bfloat16> || std::is_same_v<T, float>);

    constexpr int NUM_WARPS = fa1_detail::NUM_WARPS;
    constexpr int NUM_THREADS = fa1_detail::NUM_THREADS;
    constexpr int QK_M_TILES = Br / 16;
    constexpr int QK_N_TILES = Bc / 16;
    constexpr int QK_TILES = QK_M_TILES * QK_N_TILES;
    constexpr int PV_N_TILES = Hd / 16;
    constexpr int PV_TILES = (Br / 16) * PV_N_TILES;
    constexpr int ROWS_PER_WARP = Br / NUM_WARPS;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    const int bid_x = blockIdx.x;
    const int bid_z = blockIdx.z;
    const int group_size = q_heads / kv_heads;
    const int kv_head = bid_x / group_size;

    const int q_block_start = bid_z * static_cast<int>(Br);
    const int valid_q_rows = min(static_cast<int>(Br), q_seq_len - q_block_start);
    if (valid_q_rows <= 0) return;

    const int q_abs_end = query_start_pos + q_block_start + valid_q_rows - 1;
    const int total_kv_tiles = (context_len + static_cast<int>(Bc) - 1) / static_cast<int>(Bc);
    const int num_kv_tiles = is_causal
        ? min(total_kv_tiles, q_abs_end / static_cast<int>(Bc) + 1)
        : total_kv_tiles;

    // Dynamic shared-memory layout. All sections are 32-byte aligned.
    extern __shared__ __align__(32) unsigned char smem_raw[];
    size_t offset = 0;

    T* Q_sm = reinterpret_cast<T*>(smem_raw + offset);
    offset += sizeof(T) * Br * Hd;

    T* K_sm = reinterpret_cast<T*>(smem_raw + offset);
    offset += sizeof(T) * PP_STAGE * Bc * Hd;

    T* V_sm = reinterpret_cast<T*>(smem_raw + offset);
    offset += sizeof(T) * PP_STAGE * Bc * Hd;

    float* S_sm = reinterpret_cast<float*>(smem_raw + offset);
    offset += sizeof(float) * Br * Bc;

    T* P_sm = reinterpret_cast<T*>(smem_raw + offset);
    offset += sizeof(T) * Br * Bc;

    float* PV_sm = reinterpret_cast<float*>(smem_raw + offset);
    offset += sizeof(float) * Br * Hd;

    float* O_sm = reinterpret_cast<float*>(smem_raw + offset);
    offset += sizeof(float) * Br * Hd;

    float* m_old = reinterpret_cast<float*>(smem_raw + offset);
    offset += sizeof(float) * Br;

    float* m_new = reinterpret_cast<float*>(smem_raw + offset);
    offset += sizeof(float) * Br;

    float* l = reinterpret_cast<float*>(smem_raw + offset);
    offset += sizeof(float) * Br;

    float* alpha_sm = reinterpret_cast<float*>(smem_raw + offset);

    // Initialize FP32 output/statistics before issuing the first copies.
    for (int idx = tid; idx < static_cast<int>(Br * Hd); idx += NUM_THREADS) O_sm[idx] = 0.0f;
    if (tid < static_cast<int>(Br)) {
        m_old[tid] = -CUDART_INF_F;
        m_new[tid] = -CUDART_INF_F;
        l[tid] = 0.0f;
        alpha_sm[tid] = 0.0f;
    }

    // [3] Prologue。双缓冲先准备 KV tile 0，单缓冲在循环内同步等待。
    cooperative_load_2d<T, 16>(Q_sm, Q, q_seq_len, q_heads * Hd, q_block_start, bid_x * Hd, Br, Hd);
    commit_group();
    bool bad_page = false;
    if constexpr (PP_STAGE == 2) {
        bad_page = fa1_detail::load_paged_kv_tile<T, Bc, Hd>(
            K_sm, V_sm, KCache, VCache, block_table, 0, context_len, page_size, num_pages, kv_heads, kv_head
        );
    }
    wait_group<0>();
    __syncthreads();

    // [4] Mainloop。每个 CTA 只遍历自己可见的 KV tiles。
    for (int kv_iter = 0; kv_iter < num_kv_tiles; ++kv_iter) {
        const int cur = kv_iter % static_cast<int>(PP_STAGE);
        T* K_cur = K_sm + cur * Bc * Hd;
        T* V_cur = V_sm + cur * Bc * Hd;
        if constexpr (PP_STAGE == 2) {
            if (kv_iter + 1 < num_kv_tiles) {
                const int next = cur ^ 1;
                const int k0 = (kv_iter + 1) * static_cast<int>(Bc);
                bad_page |= fa1_detail::load_paged_kv_tile<T, Bc, Hd>(
                    K_sm + next * Bc * Hd, V_sm + next * Bc * Hd, KCache, VCache,
                    block_table, k0, context_len, page_size, num_pages, kv_heads, kv_head
                );
            }
        } else {
            const int k0 = kv_iter * static_cast<int>(Bc);
            bad_page |= fa1_detail::load_paged_kv_tile<T, Bc, Hd>(
                K_cur, V_cur, KCache, VCache, block_table, k0, context_len, page_size, num_pages, kv_heads, kv_head
            );
            wait_group<0>();
            __syncthreads();
        }

        // Stage 1a: S = Q @ K^T. FP16/BF16 use WMMA with FP32 accumulation.
        if constexpr (std::is_same<T, float>::value) {
            for (int idx = tid; idx < static_cast<int>(Br * Bc); idx += NUM_THREADS) {
                const int row = idx / static_cast<int>(Bc);
                const int col = idx % static_cast<int>(Bc);
                float sum = 0.0f;
                for (int d = 0; d < static_cast<int>(Hd); ++d) {
                    sum = fmaf(Q_sm[row * Hd + d], K_cur[col * Hd + d], sum);
                }
                S_sm[idx] = sum;
            }
        } else {
            for (int tile = warp_id; tile < QK_TILES; tile += NUM_WARPS) {
                const int warp_m = tile / QK_N_TILES;
                const int warp_n = tile % QK_N_TILES;

                wmma::fragment<wmma::matrix_a, 16, 16, 16, T, wmma::row_major> q_frag;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, T, wmma::col_major> k_frag;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_frag;
                wmma::fill_fragment(s_frag, 0.0f);

                for (int kk = 0; kk < static_cast<int>(Hd); kk += 16) {
                    wmma::load_matrix_sync(q_frag, Q_sm + warp_m * 16 * Hd + kk, Hd);
                    // K is row-major [Bc,Hd], interpreted as column-major K^T [Hd,Bc].
                    wmma::load_matrix_sync(k_frag, K_cur + warp_n * 16 * Hd + kk, Hd);
                    wmma::mma_sync(s_frag, q_frag, k_frag, s_frag);
                }

                wmma::store_matrix_sync(S_sm + warp_m * 16 * Bc + warp_n * 16, s_frag, Bc, wmma::mem_row_major);
            }
        }
        __syncthreads();

        // Stage 1b: scale + causal mask + online softmax.
        // One warp handles ROWS_PER_WARP rows; lane_id maps to one K column.
        const int kv_block_start = kv_iter * static_cast<int>(Bc);
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            const int row = warp_id * ROWS_PER_WARP + r;

            if (row >= valid_q_rows) {
                P_sm[row * Bc + lane_id] = from_float<T>(0.0f);
                if (lane_id == 0) {
                    m_new[row] = m_old[row];
                    alpha_sm[row] = 0.0f;
                }
                continue;
            }

            const int q_abs_pos = query_start_pos + q_block_start + row;
            const int k_abs_pos = kv_block_start + lane_id;
            const bool keep = (k_abs_pos < context_len) &&
                              (!is_causal || (k_abs_pos <= q_abs_pos));

            float score = S_sm[row * Bc + lane_id] * scale;
            if (!keep) score = -CUDART_INF_F;

            float row_max = warp_reduce_max(score);
            row_max = __shfl_sync(0xffffffff, row_max, 0);

            const float new_m = fmaxf(m_old[row], row_max);
            const float alpha = expf(m_old[row] - new_m);
            const float p = keep ? expf(score - new_m) : 0.0f;
            const float row_sum = warp_reduce_sum(p);

            P_sm[row * Bc + lane_id] = from_float<T>(p);
            if (lane_id == 0) {
                m_new[row] = new_m;
                alpha_sm[row] = alpha;
                l[row] = alpha * l[row] + row_sum;
            }
        }
        __syncthreads();

        // Stage 1c: PV = P @ V. Softmax arithmetic stays FP32;
        // P is converted to T only for the Tensor Core operand.
        if constexpr (std::is_same<T, float>::value) {
            for (int idx = tid; idx < static_cast<int>(Br * Hd); idx += NUM_THREADS) {
                const int row = idx / static_cast<int>(Hd);
                const int col = idx % static_cast<int>(Hd);
                float sum = 0.0f;
                for (int k = 0; k < static_cast<int>(Bc); ++k) {
                    sum = fmaf(P_sm[row * Bc + k], V_cur[k * Hd + col], sum);
                }
                PV_sm[idx] = sum;
            }
        } else {
            for (int tile = warp_id; tile < PV_TILES; tile += NUM_WARPS) {
                const int warp_m = tile / PV_N_TILES;
                const int warp_n = tile % PV_N_TILES;

                wmma::fragment<wmma::matrix_a, 16, 16, 16, T, wmma::row_major> p_frag;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, T, wmma::row_major> v_frag;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> pv_frag;
                wmma::fill_fragment(pv_frag, 0.0f);

                for (int kk = 0; kk < static_cast<int>(Bc); kk += 16) {
                    wmma::load_matrix_sync(p_frag, P_sm + warp_m * 16 * Bc + kk, Bc);
                    wmma::load_matrix_sync(v_frag, V_cur + kk * Hd + warp_n * 16, Hd);
                    wmma::mma_sync(pv_frag, p_frag, v_frag, pv_frag);
                }

                wmma::store_matrix_sync(PV_sm + warp_m * 16 * Hd + warp_n * 16, pv_frag, Hd, wmma::mem_row_major);
            }
        }
        __syncthreads();

        // Stage 1d: O = alpha * O + PV, all in FP32.
        for (int idx = tid; idx < static_cast<int>(Br * Hd); idx += NUM_THREADS) {
            const int row = idx / static_cast<int>(Hd);
            if (row < valid_q_rows) O_sm[idx] = alpha_sm[row] * O_sm[idx] + PV_sm[idx];
        }
        if (tid < static_cast<int>(Br)) m_old[tid] = m_new[tid];

        // 双缓冲必须等预取完成，单缓冲也必须等所有 warp 用完当前槽。
        if constexpr (PP_STAGE == 2) wait_group<0>();
        __syncthreads();
    }

    // [5] Epilogue。有效区非法页显式产生 NaN，不把错误静默当成零页。
    for (int idx = tid; idx < static_cast<int>(Br * Hd); idx += NUM_THREADS) {
        const int row = idx / static_cast<int>(Hd);
        const int col = idx % static_cast<int>(Hd);
        if (row < valid_q_rows) {
            const size_t token = static_cast<size_t>(q_block_start + row);
            const float out = bad_page ? CUDART_NAN_F : O_sm[idx] / l[row];
            O[(token * q_heads + bid_x) * Hd + col] = from_float<T>(out);
        }
    }
}

// [6] Typed launcher。BF16/FP16 双缓冲，FP32 单缓冲。
template <typename T, size_t Br = 32, size_t Bc = 32, size_t Hd = 128>
void launch_flash_attention_1(
    const void* q, const void* k_cache, const void* v_cache, const int* table, void* out,
    int context_len, int q_len, int q_heads, int kv_heads, int num_pages, int page_size,
    int query_start_pos, float scale, bool is_causal, cudaStream_t stream
) {
    constexpr size_t stages = std::is_same_v<T, float> ? 1 : 2;
    constexpr size_t bytes = fa1_detail::shared_memory_bytes<T, Br, Bc, Hd, stages>();
    static_assert(bytes == (std::is_same_v<T, float> ? 90624 : 80384));
    const dim3 grid(q_heads, 1, (q_len + Br - 1) / Br);
    CUDA_CHECK(cudaFuncSetAttribute(kernel_flash_attention_1<T, Br, Bc, Hd, stages>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes)));
    kernel_flash_attention_1<T, Br, Bc, Hd, stages><<<grid, fa1_detail::NUM_THREADS, bytes, stream>>>(
        context_len, q_len, q_heads, kv_heads, query_start_pos, scale, is_causal,
        static_cast<const T*>(q), static_cast<const T*>(k_cache), static_cast<const T*>(v_cache),
        table, num_pages, page_size, static_cast<T*>(out)
    );
    CUDA_CHECK(cudaGetLastError());
}

// [7] C ABI。形状、类型、设备、对齐由 bind.cpp 检查。
extern "C" void flash_attention_1_forward_cuda(
    const void* q, const void* k_cache, const void* v_cache, const int* table, void* out,
    int dtype_code, int context_len, int q_len, int q_heads, int kv_heads,
    int num_pages, int page_size, int query_start_pos, float scale, bool is_causal
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    switch (dtype_code) {
        case 0:
            launch_flash_attention_1<half>(
                q, k_cache, v_cache, table, out, context_len, q_len, q_heads, kv_heads,
                num_pages, page_size, query_start_pos, scale, is_causal, stream
            );
            break;
        case 1:
            launch_flash_attention_1<__nv_bfloat16>(
                q, k_cache, v_cache, table, out, context_len, q_len, q_heads, kv_heads,
                num_pages, page_size, query_start_pos, scale, is_causal, stream
            );
            break;
        case 2:
            launch_flash_attention_1<float>(
                q, k_cache, v_cache, table, out, context_len, q_len, q_heads, kv_heads,
                num_pages, page_size, query_start_pos, scale, is_causal, stream
            );
            break;
        default:
            throw std::runtime_error("Unsupported paged FlashAttention dtype_code");
    }
}
```

**读完代码后做一次反向检查。** 在 `kernel_flash_attention_1` 内搜索 `KCache` 和 `VCache`，所有实际取数都由 `load_paged_kv_tile` 统一完成。再搜索 `K_cur` 和 `V_cur`，它们只指向 shared memory。这样的边界允许后续替换页表寻址策略而不动两次矩阵乘法。

---

# 5. [MOD] 在 `tinyinfer/csrc/bind.cpp` 接通 C++ 和 Python

## 5.1 声明 C ABI，新增张量入口

在文件开头 `#include <c10/cuda/CUDAGuard.h>` 之后、旧 `flash_attention_forward_cuda` 的声明之前插入下面整段。它使用文件开头已有的 `torch/extension.h` 和 `CUDAGuard.h`。旧函数和旧注册都保留。

<!-- ti:bind -->

```cpp
// [NEW] Paged FlashAttention for a single request
#include <cstdint>
#include <climits>
#include <cmath>

extern "C" void flash_attention_1_forward_cuda(
    const void* q, const void* k_cache, const void* v_cache, const int* table, void* out,
    int dtype_code, int context_len, int q_len, int q_heads, int kv_heads,
    int num_pages, int page_size, int query_start_pos, float scale, bool is_causal
);

torch::Tensor flash_attention_1_forward(
    torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor block_table,
    int64_t context_len, int64_t kvcache_block_size, int64_t query_start_pos, double scale, bool is_causal
) {
    TORCH_CHECK(q.is_cuda(), "q must be CUDA");
    TORCH_CHECK(k_cache.device() == q.device() && v_cache.device() == q.device() && block_table.device() == q.device(), "device mismatch");
    TORCH_CHECK(q.dim() == 3 && k_cache.dim() == 4 && k_cache.sizes() == v_cache.sizes(), "expected Q[T,Hq,D], K/V[N,P,Hkv,D]");
    TORCH_CHECK(q.size(2) == 128 && k_cache.size(3) == 128, "head_dim must be 128");
    TORCH_CHECK(q.scalar_type() == k_cache.scalar_type() && q.scalar_type() == v_cache.scalar_type(), "dtype mismatch");
    TORCH_CHECK(block_table.dim() == 1 && block_table.scalar_type() == at::kInt, "expected int32 block_table[B]");
    TORCH_CHECK(q.is_contiguous() && k_cache.is_contiguous() && v_cache.is_contiguous() && block_table.is_contiguous(), "contiguous tensors required");
    const auto aligned = [](const torch::Tensor& x) { return reinterpret_cast<std::uintptr_t>(x.data_ptr()) % 16 == 0; };
    TORCH_CHECK(aligned(q) && aligned(k_cache) && aligned(v_cache), "cp.async requires 16-byte aligned Q/K/V");

    const int64_t tq = q.size(0), hq = q.size(1), hkv = k_cache.size(2);
    const int64_t n = k_cache.size(0), p = k_cache.size(1);
    TORCH_CHECK(n > 0 && n <= INT_MAX && p == kvcache_block_size && p <= INT_MAX, "bad cache shape or page_size");
    TORCH_CHECK(p == 16 || (p >= 32 && p % 32 == 0), "page size must be 16 or a positive multiple of 32");
    TORCH_CHECK(hq > 0 && hq <= INT_MAX && hkv > 0 && hq % hkv == 0, "invalid GQA ratio");
    TORCH_CHECK(tq > 0 && tq <= 65535LL * 32, "invalid q_len for grid.z");
    TORCH_CHECK(context_len >= tq && context_len <= INT_MAX - 31, "invalid context_len");
    TORCH_CHECK(query_start_pos >= 0 && query_start_pos <= context_len - tq, "invalid query range");
    TORCH_CHECK(block_table.numel() >= (context_len + p - 1) / p, "block_table too short");
    TORCH_CHECK(std::isfinite(static_cast<float>(scale)), "scale must be finite");

    int code = -1;
    if (q.scalar_type() == at::kHalf) code = 0;
    else if (q.scalar_type() == at::kBFloat16) code = 1;
    else if (q.scalar_type() == at::kFloat) code = 2;
    TORCH_CHECK(code >= 0, "expected fp16, bf16 or fp32");

    c10::cuda::CUDAGuard guard(q.device());
    auto out = torch::empty_like(q);
    flash_attention_1_forward_cuda(
        q.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(), block_table.data_ptr<int>(), out.data_ptr(),
        code, static_cast<int>(context_len), static_cast<int>(tq), static_cast<int>(hq), static_cast<int>(hkv),
        static_cast<int>(n), static_cast<int>(p), static_cast<int>(query_start_pos), static_cast<float>(scale), is_causal
    );
    return out;
}
```

这里容易沿用错旧接口的维度。旧连续 K 的 `size(0)` 是长度、`size(1)` 是 KV 头数。现在 `size(0)` 是物理容量，`size(1)` 是页长，`size(2)` 才是 KV 头数。上下文长度独立传入。`CUDAGuard` 先选择 Q 所在设备，launcher 再取得该设备的 PyTorch 当前流，写缓存和读缓存按流顺序执行。

绑定只在主机检查张量元数据，不对页表内容执行 `.item()`、`.cpu()` 或 `.tolist()`。遇到实际访问的非法物理页号，kernel 不去访问非法地址，将涉及的 CTA 输出标记为 NaN，方便测试立即发现。合法逻辑范围之外的页表项忽略。这个策略只用于新 FA，原 decoding 的边界行为保持原样。

## 5.2 注册 pybind 函数

在这个版本约第 980 行找到唯一的 `PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {`。紧跟左花括号插入下面的完整调用。这个注册块在模块内部，上一节的 C++ 函数在模块外部。

<!-- ti:reg -->

```cpp
    m.def(
        "flash_attention_1_forward", &flash_attention_1_forward, "Paged FlashAttention forward",
        pybind11::arg("q"), pybind11::arg("k_cache"), pybind11::arg("v_cache"),
        pybind11::arg("block_table"), pybind11::arg("context_len"), pybind11::arg("kvcache_block_size"),
        pybind11::arg("query_start_pos"), pybind11::arg("scale"), pybind11::arg("is_causal")
    );
```

本讲只有一个扩展 `tinyinfer._C`。绑定导出名是 `flash_attention_1_forward`，C ABI 的名字多了 `_cuda`。Python 只调用前者。

---

# 6. [MOD] 修改工程根目录 `setup.py`

在 `sources` 中紧跟 `flash_attention.cu` 增加新编译单元。下面给出完整文件。当前 `linear.cu` 还直接调用 cuBLAS，这里显式链接 `cublas`，避免依赖其他模块预先加载该符号。已有工程若已通过本机配置链接 cuBLAS，新增编译单元才是本次功能所需的改动。

<!-- ti:setup -->

```python
# MAX_JOBS=4 python -m pip install -e . --no-build-isolation 会自动调用该文件

import os
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension


ROOT = os.path.dirname(os.path.abspath(__file__))
CUTLASS_INCLUDE = os.path.join(
    ROOT,
    "third_party/cutlass/include"
)

setup(
    name="tinyinfer",

    ext_modules=[
        CUDAExtension(
            name="tinyinfer._C",

            sources=[
                "tinyinfer/csrc/bind.cpp",
                "tinyinfer/csrc/flash_attention.cu",
                "tinyinfer/csrc/flash_attention_1.cu",  # [NEW]
                "tinyinfer/csrc/flash_decoding.cu",
                "tinyinfer/csrc/rmsnorm.cu",
                "tinyinfer/csrc/rope.cu",
                "tinyinfer/csrc/linear.cu",
                "tinyinfer/csrc/mlp.cu",
                "tinyinfer/csrc/mlp_fp4.cu",
                "tinyinfer/csrc/lm_head.cu",
                "tinyinfer/csrc/lm_head_fp4.cu"
            ],

            # CUTLASS Header-only library
            include_dirs=[
                CUTLASS_INCLUDE,
            ],

            libraries=["cublas"],  # linear.cu 直接调用 cuBLAS
            extra_compile_args={
                "cxx": [
                    "-O3",
                    "-std=c++20",
                ],

                "nvcc": [
                    "-O3",
                    "-std=c++20",
                    "-lineinfo",
                ],
            },
        ),
    ],

    cmdclass={
        "build_ext": BuildExtension,
    },
)
```

---

# 7. [MOD] Python 入口与 Attention 分流

## 7.1 `tinyinfer/layers/flash_attention.py` 全文件

旧的连续接口可供已有 benchmark 使用，新的 `flash_attention_1` 接口与 `flash_decoding` 前六个参数顺序相同，再增加绝对位置、scale 和因果开关。这里特意禁止对不连续的整层缓存做隐式复制。正常的 `PagedKVCache.layer_kv` 取的是前两维的整数索引，剩余四维连续。Q 和一行页表可以按需整理为连续视图。

<!-- ti:wrapper -->

```python
import torch
from tinyinfer.utils.extension import load_extension


# 连续 K/V 接口保留给旧 benchmark。
def flash_attention(q, k, v, query_start_pos, scale, is_causal):
    if not q.is_cuda:
        raise ValueError("FlashAttention requires CUDA tensors")
    return load_extension().flash_attention_forward(q.contiguous(), k.contiguous(), v.contiguous(), int(query_start_pos), float(scale), is_causal)


# [NEW] 单请求 paged prefill，保留原 flash_attention() 供基准测试使用。
def flash_attention_1(
    q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, block_table: torch.Tensor,
    context_len: int, kvcache_block_size: int, query_start_pos: int, scale: float, is_causal: bool = True,
) -> torch.Tensor:
    if not q.is_cuda:
        raise ValueError("Paged FlashAttention requires CUDA tensors")
    if not k_cache.is_contiguous() or not v_cache.is_contiguous():
        raise ValueError("Expected contiguous layer_kv views, refusing to copy the entire KV cache")
    if block_table.ndim != 1 or block_table.dtype != torch.int32:
        raise ValueError("Expected a 1-D int32 block_table")
    return load_extension().flash_attention_1_forward(q.contiguous(), k_cache, v_cache, block_table.contiguous(), int(context_len), int(kvcache_block_size), int(query_start_pos), float(scale), bool(is_causal))
```

## 7.2 `tinyinfer/layers/attention.py` 全文件

先看旧文件中要删掉的调用点，再整体替换。不要在原类后面追加同名的第二个类。

| 旧位置 | 处理 |
|---|---|
| `gather_sequence_kv`、`_KV_GATHER_PROFILER`、旧调用图注释 | 删除 |
| `_flash_attend_uniform` | 一行 Q 沿用 FD，多行 Q 调用 `flash_attention_1` |
| `_torch_attend_uniform`、`_repeat` | 按物理页视图逐页合并，GQA 的 group 并入 Q 行维 |
| `_flashinfer_attend_uniform_deprecated` | 删除失效的连续 KV 版本 |
| `_flashinfer_attend_uniform` | 保留现有分页实现 |
| `forward` | 先写 cache，后按请求取表，保留原始输出顺序 |

<!-- ti:att -->

```python
import torch
from torch import nn

from tinyinfer.utils.context import get_context
from tinyinfer.utils.profiler import TimeProfiler
from tinyinfer.layers.flash_attention import flash_attention_1
from tinyinfer.layers.flash_decoding import flash_decoding


_STORE_KV_PROFILER = TimeProfiler().register(name="store_kv", description="Write current K/V into paged KV cache", cycle=35, enabled=True)
_FA_PROFILER = TimeProfiler().register(name="flash attention", description="Paged FlashAttention", cycle=35, enabled=True)
_FD_PROFILER = TimeProfiler().register(name="flash decoding", description="Flash decoding only", cycle=35, enabled=True)
_FLASHINFER_FA_PROFILER = TimeProfiler().register(name="flashinfer attention", description="FlashInfer attention only", cycle=35, enabled=True)
_FLASHINFER_FD_PROFILER = TimeProfiler().register(name="flashinfer decoding", description="FlashInfer decoding only", cycle=35, enabled=True)


def store_kv(cache_k, cache_v, k, v, slot_mapping, block_size):
    if k.shape != v.shape or k.shape[0] != slot_mapping.numel():
        raise ValueError("K/V shape or slot_mapping length mismatch")
    if cache_k.shape != cache_v.shape or cache_k.shape[1] != block_size or cache_k.shape[2:] != k.shape[1:]:
        raise ValueError("K/V cache shape mismatch")
    hkv, d = k.shape[1:]
    cache_k.view(-1, hkv, d).index_copy_(0, slot_mapping, k)
    cache_v.view(-1, hkv, d).index_copy_(0, slot_mapping, v)


class PagedKVCache(nn.Module):
    def __init__(self, num_layers, num_blocks, block_size, num_kv_heads, head_dim, dtype=torch.float16, device="cuda"):
        super().__init__()
        self.num_layers = int(num_layers)
        self.num_blocks = int(num_blocks)
        self.block_size = int(block_size)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        shape = (num_layers, 2, num_blocks, block_size, num_kv_heads, head_dim)
        self.register_buffer("storage", torch.empty(shape, dtype=dtype, device=device), persistent=False)

    def layer_kv(self, layer_idx):
        if not 0 <= layer_idx < self.num_layers:
            raise IndexError("layer_idx out of range")
        return self.storage[layer_idx, 0], self.storage[layer_idx, 1]

    def size(self) -> int:
        return self.storage.numel() * self.storage.element_size()


class Attention(nn.Module):
    def __init__(self, layer_idx, num_heads, num_kv_heads, head_dim, scale, kv_cache, block_size, backend="torch"):
        super().__init__()
        if num_kv_heads <= 0 or num_heads % num_kv_heads != 0:
            raise ValueError("num_heads must be divisible by num_kv_heads")
        if backend not in {"torch", "flash", "flashinfer"}:
            raise ValueError("unsupported attention backend")
        self.layer_idx = layer_idx
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.scale = scale
        self.kv_cache = kv_cache
        self.block_size = block_size
        self.backend = backend

    def set_kv_cache(self, kv_cache: PagedKVCache) -> None:
        if kv_cache.block_size != self.block_size:
            raise ValueError("KV cache block_size mismatch")
        self.kv_cache = kv_cache

    # [MOD] Flash 路径。两个分支都直接接收整层缓存和当前请求的一行页表。
    def _flash_attend_uniform(self, q_i, cache_k, cache_v, block_table, context_len, query_start_pos):
        if q_i.shape[0] == 1:
            _FD_PROFILER.record_start()
            try:
                return flash_decoding(q_i, cache_k, cache_v, block_table, context_len, self.block_size, self.scale)
            finally:
                _FD_PROFILER.record_end()

        _FA_PROFILER.record_start()
        try:
            return flash_attention_1(q_i, cache_k, cache_v, block_table, context_len, self.block_size, query_start_pos, self.scale, True)
        finally:
            _FA_PROFILER.record_end()

    # [MOD] 纯 PyTorch 对照。每页独立读视图，在线合并，支持 CPU。
    def _torch_attend_uniform(self, q_i, cache_k, cache_v, block_table, context_len, query_start_pos):
        tq, hq, d = q_i.shape
        hkv, p = cache_k.size(2), self.block_size
        if not 0 < tq <= context_len or not 0 <= query_start_pos <= context_len - tq:
            raise ValueError("invalid query range")
        pages = (context_len + p - 1) // p
        if block_table.numel() < pages:
            raise ValueError("block_table too short")
        # 把 GQA 的 group 与 Tq 合并为一次 bmm 的行维，避免扩展 K/V head。
        g = hq // hkv
        q = q_i.transpose(0, 1).reshape(hkv, g * tq, d).float()
        pos = torch.arange(tq, device=q.device).repeat(g) + query_start_pos
        m = q.new_full((hkv, g * tq, 1), -torch.inf)
        den = torch.zeros_like(m)
        acc = torch.zeros_like(q)
        # 只复制页号。CUDA 上这里有一次主机同步，仅用于 torch 参考分支。
        ids = block_table[:pages].tolist()
        for j, physical in enumerate(ids):
            if not 0 <= physical < cache_k.size(0):
                raise ValueError("invalid physical page")
            start = j * p
            take = min(p, context_len - start)
            k = cache_k[physical, :take].transpose(0, 1).float()
            v = cache_v[physical, :take].transpose(0, 1).float()
            score = torch.bmm(q, k.transpose(1, 2)) * self.scale
            visible = (start + torch.arange(take, device=q.device))[None, :] <= pos[:, None]
            score.masked_fill_(~visible, -torch.inf)
            new_m = torch.maximum(m, score.amax(dim=-1, keepdim=True))
            alpha = torch.exp(m - new_m)
            prob = torch.exp(score - new_m)
            acc = acc * alpha + torch.bmm(prob, v)
            den = den * alpha + prob.sum(dim=-1, keepdim=True)
            m = new_m
        return (acc / den).reshape(hq, tq, d).transpose(0, 1).to(q_i.dtype)

    # 保留已经采用分页接口的 FlashInfer 路径。
    def _flashinfer_attend_uniform(
        self,
        q_i: torch.Tensor,
        cache_k: torch.Tensor,
        cache_v: torch.Tensor,
        block_table: torch.Tensor,
        context_len: int,
        query_start_pos: int,
    ) -> torch.Tensor:
        import flashinfer

        q_len, num_qo_heads, head_dim = q_i.shape
        num_kv_heads = cache_k.shape[2]
        page_size = self.block_size
        num_pages = (context_len + page_size - 1) // page_size

        block_indices = block_table[:num_pages].to(device=q_i.device, dtype=torch.int32).contiguous()

        if not hasattr(self.kv_cache, "_flashinfer_workspace"):
            self.kv_cache._flashinfer_workspace = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=q_i.device)

        workspace = self.kv_cache._flashinfer_workspace

        if q_len == 1:
            # Paged Decode
            _FLASHINFER_FD_PROFILER.record_start()
            out = flashinfer.decode.trtllm_batch_decode_with_kv_cache(
                query=q_i,
                kv_cache=(cache_k, cache_v),
                workspace_buffer=workspace,
                block_tables=block_indices.unsqueeze(0),
                seq_lens=torch.tensor([context_len], dtype=torch.uint32, device=q_i.device),
                max_seq_len=context_len,
                bmm1_scale=self.scale,
                kv_layout="NHD",
                backend="auto",
            )
            _FLASHINFER_FD_PROFILER.record_end()
        else:
            # Paged Prefill
            if not hasattr(self.kv_cache, "_flashinfer_prefill_wrapper"):
                self.kv_cache._flashinfer_prefill_wrapper = (
                    flashinfer.prefill.BatchPrefillWithPagedKVCacheWrapper(workspace, kv_layout="NHD")
                )

            wrapper = self.kv_cache._flashinfer_prefill_wrapper

            wrapper.plan(
                qo_indptr=torch.tensor([0, q_len], dtype=torch.int32, device=q_i.device),
                paged_kv_indptr=torch.tensor([0, num_pages], dtype=torch.int32, device=q_i.device),
                paged_kv_indices=block_indices,
                paged_kv_last_page_len=torch.tensor([(context_len - 1) % page_size + 1], dtype=torch.int32, device=q_i.device),
                num_qo_heads=num_qo_heads,
                num_kv_heads=num_kv_heads,
                head_dim_qk=head_dim,
                page_size=page_size,
                causal=True,
                sm_scale=self.scale,
                q_data_type=q_i.dtype,
                kv_data_type=cache_k.dtype,
            )

            _FLASHINFER_FA_PROFILER.record_start()
            out = wrapper.run(q_i, (cache_k, cache_v))
            _FLASHINFER_FA_PROFILER.record_end()

        return out

    def forward(self, q, k, v):
        ctx = get_context()
        cache_k, cache_v = self.kv_cache.layer_kv(self.layer_idx)
        _STORE_KV_PROFILER.record_start()
        try:
            store_kv(cache_k, cache_v, k, v, ctx.slot_mapping, self.block_size)
        finally:
            _STORE_KV_PROFILER.record_end()

        if self.backend == "flash":
            attend = self._flash_attend_uniform
        elif self.backend == "torch":
            attend = self._torch_attend_uniform
        elif self.backend == "flashinfer":
            attend = self._flashinfer_attend_uniform
        else:
            raise ValueError(f"unsupported attention backend: {self.backend}")

        cu_q = ctx.cu_seqlens_q
        outputs = []
        for i in range(len(cu_q) - 1):
            qs, qe = cu_q[i], cu_q[i + 1]
            context_len = ctx.context_lens[i]
            query_start = context_len - (qe - qs)
            outputs.append(attend(q[qs:qe], cache_k, cache_v, ctx.block_tables[i], context_len, query_start))
        return torch.cat(outputs, dim=0)
```

`torch` 参考分支只把有效页号列表送回 CPU，仍有一次 CUDA 同步。`cache_k[physical, :take]` 和 V 对应切片按当前页访问，FP32 转换限制在这页内。`q` 的行顺序是每个 KV head 下先 group、再 token，所以位置向量使用 `repeat(g)`。首个逻辑页包含位置 0，后续全被遮住的页会保留旧的有限最大值。长度很大时这个后端会多次发起 PyTorch 运算，做性能对比请用第 10 节的旧 FA 基线。`flash` 的两条分支均无需回读页号。

## 7.3 只改 Flash 路径时的最小范围

若需保留项目原始 SDPA 作为独立基线，可跳过第 7.2 节的整文件替换。在原 `attention.py` 中将 `from tinyinfer.layers.flash_attention import flash_attention` 改成 `from tinyinfer.layers.flash_attention import flash_attention_1`，然后用下方完整方法替换从 `def _flash_attend_uniform` 到下一个方法前的内容。原 `forward` 已经传入六个需要的参数，所以这条最小路径无需改它的执行逻辑。可把旧注释同步改成 `# q_len > 1 -> paged FlashAttention`。

```python
    def _flash_attend_uniform(self, q_i, cache_k, cache_v, block_table, context_len, query_start_pos):
        if q_i.shape[0] == 1:
            _FD_PROFILER.record_start()
            try:
                return flash_decoding(q_i, cache_k, cache_v, block_table, context_len, self.block_size, self.scale)
            finally:
                _FD_PROFILER.record_end()

        _FA_PROFILER.record_start()
        try:
            return flash_attention_1(q_i, cache_k, cache_v, block_table, context_len, self.block_size, query_start_pos, self.scale, True)
        finally:
            _FA_PROFILER.record_end()
```

这条可选路径只清除 Flash 的 gather，原 Torch 和废弃方法里仍会保留旧代码。**若希望整个 `attention.py` 都没有历史 K/V 拼接，请直接用第 7.2 节**，无需重复做本节。下文的自动提取默认使用完整方案。

---

# 8. 复现与编译

## 8.1 可选，直接从 Markdown 生成实验副本

如果已经按第 4～7 节手动修改，可以直接去第 8.2 节，并将第 9 节代码单独复制到测试文件。否则，把原始 Markdown 保存为 `docs/flash_attention_wo_kv_gather.md`，在未修改的工程根目录运行以下命令。它只提取标记过的代码块，按固定位置插入绑定，在工程的同级新建 `tinyInfer-fa1-lab`。目标目录已存在会停止，原目录里的源码不会被写入。请使用原始 Markdown 文本，避免编辑器另存时删除 HTML 标记。

```bash
python - <<'PY'
from pathlib import Path
import re
import shutil

root = Path.cwd()
dst = root.parent / "tinyInfer-fa1-lab"
if dst.exists():
    raise FileExistsError(dst)
doc = (root / "docs/flash_attention_wo_kv_gather.md").read_text(encoding="utf-8")
blocks = dict(re.findall(r"^<!-- ti:([a-z]+) -->\n\n```\w+\n(.*?)^```$", doc, re.M | re.S))
assert set(blocks) == {"cu", "bind", "reg", "setup", "wrapper", "att", "test"}, sorted(blocks)
cpp = (root / "tinyinfer/csrc/bind.cpp").read_text(encoding="utf-8")
inc = "#include <c10/cuda/CUDAGuard.h>"
mod = "PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {"
assert cpp.count(inc) == cpp.count(mod) == 1 and "flash_attention_1_forward" not in cpp
cpp = cpp.replace(inc, inc + "\n\n" + blocks["bind"], 1)
cpp = cpp.replace(mod, mod + "\n" + blocks["reg"], 1)
files = {
    "tinyinfer/csrc/flash_attention_1.cu": blocks["cu"],
    "tinyinfer/csrc/bind.cpp": cpp,
    "setup.py": blocks["setup"],
    "tinyinfer/layers/flash_attention.py": blocks["wrapper"],
    "tinyinfer/layers/attention.py": blocks["att"],
    "tests/test_flash_attention_1.py": blocks["test"],
}
for path, code in files.items():
    if path.endswith(".py"):
        compile(code, path, "exec")
ignore = shutil.ignore_patterns(".git", ".venv", "__pycache__", "*.egg-info", "*.so", "build", "dist")
shutil.copytree(root, dst, ignore=ignore)
for path, code in files.items():
    out = dst / path
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(code, encoding="utf-8")
print("Ready:", dst)
PY
```

看到 `Ready` 后，在同一终端执行下面一行。手动修改的读者留在自己的实验工程根目录。

```bash
cd ../tinyInfer-fa1-lab
```

## 8.2 检查已有环境和 CUTLASS

沿用原来可运行 tinyInfer 的 Python 与 CUDA 环境。以下示例针对 WSL、RTX 5090、CUDA 13.0 和支持该 GPU 的 CUDA 版 PyTorch。其他机器按本机环境设置 `CUDA_HOME` 和架构。整个项目还编译了其他使用 TMA 的算子，单独满足本节 FA 的硬件条件并不等于能编译其余算子。

```bash
export CUDA_HOME=/usr/local/cuda-13.0
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_CUDA_ARCH_LIST="12.0"
nvcc --version
python - <<'PY'
import torch
print("PyTorch", torch.__version__, "CUDA", torch.version.cuda)
assert torch.cuda.is_available()
print(torch.cuda.get_device_name(), torch.cuda.get_device_capability())
print("BF16", torch.cuda.is_bf16_supported())
PY
```

上传的压缩包里没有 `third_party/cutlass/include`，但 `linear.cu` 的第 11～15 行直接包含 CUTLASS 头文件，`setup.py` 也已经指向该路径。已有可用的本地 CUTLASS 时优先沿用。全新解压且该目录不存在时，可以这样补齐。已有残缺目录不自动覆盖。

```bash
mkdir -p third_party
if [ ! -e third_party/cutlass ]; then
    git clone --depth 1 https://github.com/NVIDIA/cutlass.git third_party/cutlass
fi
test -f third_party/cutlass/include/cutlass/cutlass.h && test -f third_party/cutlass/include/cutlass/gemm/device/gemm.h && echo "CUTLASS OK"
```

## 8.3 构建并确认加载的是新版扩展

在实验目录内运行。若使用同一个 Python 环境，editable install 会改变该环境里 `tinyinfer` 指向的工程路径。想隔离原工程，可先用已有 PyTorch 环境执行 `python -m venv --system-site-packages .venv` 和 `source .venv/bin/activate`。关闭之前运行的 UI 进程再启动新进程，避免 `load_extension` 的缓存继续返回旧模块。

```bash
python -m pip install "setuptools>=68" wheel ninja
MAX_JOBS=4 python -m pip install -v -e '.[ui]' --no-build-isolation
python - <<'PY'
from tinyinfer.utils.extension import load_extension
from tinyinfer.layers import attention
ext = load_extension()
print("extension", ext.__file__)
print("attention", attention.__file__)
for item in ("flash_attention_forward", "flash_attention_1_forward", "flash_decoding_forward"):
    assert hasattr(ext, item), item
print("bindings OK")
PY
```

编译日志应包含新 `flash_attention_1.cu`，导入结果应指向实验目录。需要确认动态共享内存上限时，可以在同一 GPU 上运行下面的独立探针。它只在临时目录生成一个小程序。

```bash
tmpdir=$(mktemp -d)
cat > "$tmpdir/smem.cu" <<'CU'
#include <cuda_runtime.h>
#include <cstdio>
int main() {
    int dev = 0, bytes = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 1;
    if (cudaDeviceGetAttribute(&bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) return 2;
    std::printf("opt-in shared memory per block = %d bytes\n", bytes);
    return bytes >= 90624 ? 0 : 3;
}
CU
nvcc "$tmpdir/smem.cu" -o "$tmpdir/smem" && "$tmpdir/smem"
```

双缓冲 BF16/FP16 至少需要 80,384 B，包含 FP32 测试时要求至少 90,624 B。上面的设备属性给出硬件上限，最终仍以具体 kernel 的属性设置和发射结果为准。

---

# 9. [NEW] 不加载模型的正确性测试

## 9.1 如何防止同一处索引错误在两边相互抵消

先生成按逻辑顺序排列的 K/V，分别用两条独立路径计算。参考值直接使用原数据做 FP32 稠密注意力，使用绝对位置构造 mask。被测路径把原数据逆序、隔页写入 cache，再交给新核。无效区预填 NaN。若两边都使用同一个页表 helper 恢复连续 KV，错误可能相互抵消。

对于 `Tq=2, L=33`，第一行 Q 应可见 0～31，第二行可见 0～32。只按局部行号构造左上角三角形会令它们只能看 1、2 个 token。测试显式构造位置，避免这个错误。混合批次另外检查一次真实的 `Attention.forward`，其中 A 写入时跨页，B 走单 token decoding。用 mock 包装器计数，但保留原始 CUDA 调用。

## 9.2 新建 `tests/test_flash_attention_1.py`

手动复现时若没有 `tests` 目录，先执行 `mkdir -p tests`。自动提取已包含此文件。

<!-- ti:test -->

```python
import math
from unittest.mock import patch

import torch
import tinyinfer.layers.attention as layer
from tinyinfer.layers.flash_attention import flash_attention_1
from tinyinfer.utils.context import reset_context, set_context
from tinyinfer.utils.profiler import TimeProfiler


D = 128
SCALE = 1 / math.sqrt(D)
DEV = "cuda"


def dense(q, k, v, start, causal=True, scale=SCALE):
    # 独立 oracle。只使用生成时的原始逻辑 K/V，不用页表逆向还原。
    rep = q.size(1) // k.size(1)
    a = q.transpose(0, 1).float()
    b = k.transpose(0, 1).float().repeat_interleave(rep, dim=0)
    c = v.transpose(0, 1).float().repeat_interleave(rep, dim=0)
    s = (a @ b.transpose(1, 2)) * scale
    if causal:
        pos_q = start + torch.arange(q.size(0), device=q.device)
        pos_k = torch.arange(k.size(0), device=q.device)
        s.masked_fill_(pos_k[None, :] > pos_q[:, None], -torch.inf)
    return (s.softmax(-1) @ c).transpose(0, 1)


def check(out, ref, dtype):
    assert out.shape == ref.shape and out.dtype == dtype and out.device == ref.device
    assert torch.isfinite(out).all().item(), "non-finite output"
    tol = {torch.float16: 0.004, torch.bfloat16: 0.025, torch.float32: 0.00005}[dtype]
    torch.testing.assert_close(out.float(), ref, rtol=tol, atol=tol)
    return (out.float() - ref).abs().max().item()


def one(p, length, tq, hq, hkv, dtype, causal=True, padded=False):
    pages = (length + p - 1) // p
    # 逆序、隔页分配。紧凑表能让 sanitizer 抓住无效的第二次读表。
    ids = list(range(2 * pages, 0, -2))
    table = torch.tensor(ids + ([1, -1] if padded else []), device=DEV, dtype=torch.int32)
    q = torch.randn(tq, hq, D, device=DEV, dtype=dtype)
    k = torch.randn(length, hkv, D, device=DEV, dtype=dtype)
    v = torch.randn_like(k)
    kc = torch.full((2 * pages + 1, p, hkv, D), torch.nan, device=DEV, dtype=dtype)
    vc = torch.full_like(kc, torch.nan)
    for j, ph in enumerate(ids):
        a, b = j * p, min(length, (j + 1) * p)
        kc[ph, :b-a].copy_(k[a:b])
        vc[ph, :b-a].copy_(v[a:b])
    start = length - tq
    scale = 0.073
    out = flash_attention_1(q, kc, vc, table, length, p, start, scale, causal)
    return check(out, dense(q, k, v, start, causal, scale), dtype)


def mixed():
    # A 已缓存 31，写 3 个。B 已缓存 16，写 1 个。两者共用同一层缓存。
    p, hq, hkv, dtype = 16, 8, 2, torch.bfloat16
    cache = layer.PagedKVCache(1, 8, p, hkv, D, dtype=dtype, device=DEV)
    cache.storage.fill_(torch.nan)
    kc, vc = cache.layer_kv(0)
    qa = torch.randn(3, hq, D, device=DEV, dtype=dtype)
    qb = torch.randn(1, hq, D, device=DEV, dtype=dtype)
    ka = torch.randn(34, hkv, D, device=DEV, dtype=dtype)
    kb = torch.randn(17, hkv, D, device=DEV, dtype=dtype)
    va, vb = torch.randn_like(ka), torch.randn_like(kb)
    for buf, a, b in ((kc, ka, kb), (vc, va, vb)):
        buf[5].copy_(a[:16])
        buf[2, :15].copy_(a[16:31])
        buf[3].copy_(b[:16])
    tables = torch.tensor([[5, 2, 7], [3, 1, -1]], device=DEV, dtype=torch.int32)
    slots = torch.tensor([2*p+15, 7*p, 7*p+1, 1*p], device=DEV, dtype=torch.long)
    set_context(cu_seqlens_q=[0, 3, 4], context_lens=[34, 17], slot_mapping=slots, block_tables=tables)
    try:
        q = torch.cat([qa, qb])
        k = torch.cat([ka[31:], kb[16:]])
        v = torch.cat([va[31:], vb[16:]])
        ref = torch.cat([dense(qa, ka, va, 31), dense(qb, kb, vb, 16)])
        for backend in ("flash", "torch"):
            attn = layer.Attention(0, hq, hkv, D, SCALE, cache, p, backend=backend)
            kc.view(-1, hkv, D).index_fill_(0, slots, torch.nan)
            vc.view(-1, hkv, D).index_fill_(0, slots, torch.nan)
            with patch.object(layer, "flash_attention_1", wraps=layer.flash_attention_1) as fa, patch.object(layer, "flash_decoding", wraps=layer.flash_decoding) as fd:
                out = attn(q, k, v)
                expected = 1 if backend == "flash" else 0
                assert fa.call_count == fd.call_count == expected
            print("mixed", backend, "max_abs", check(out, ref, dtype))
    finally:
        reset_context()


def bad_inputs():
    q = torch.zeros((2, 4, D), dtype=torch.float16, device=DEV)
    for p, length, ids in [(24, 2, [0]), (16, 17, [0])]:
        cache = torch.zeros((2, p, 2, D), device=DEV, dtype=q.dtype)
        table = torch.tensor(ids, device=DEV, dtype=torch.int32)
        try:
            flash_attention_1(q, cache, cache.clone(), table, length, p, length - 2, SCALE)
        except RuntimeError as exc:
            assert ("page size" if p == 24 else "too short") in str(exc), str(exc)
        else:
            raise AssertionError("invalid metadata accepted")
    table = torch.tensor([-1], device=DEV, dtype=torch.int32)
    out = flash_attention_1(q, cache, cache.clone(), table, 2, 16, 0, SCALE)
    assert torch.isnan(out).all().item()


@torch.inference_mode()
def main():
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    TimeProfiler.PROFILER = False
    torch.manual_seed(20261222)
    torch.backends.cuda.matmul.allow_tf32 = False
    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        errors = []
        for p in (16, 32, 64, 128, 256):
            for length, tq in [(2, 2), (15, 15), (16, 16), (17, 17), (31, 31), (32, 32), (33, 33), (45, 33), (p+1, 2), (2*p+3, 35)]:
                errors.append(one(p, length, tq, 8, 2, dtype))
            errors.append(one(p, 79, 32, 4, 4, dtype, padded=True))
            errors.append(one(p, 97, 19, 8, 1, dtype, causal=False))
        print(dtype, len(errors), "cases, max_abs", max(errors))
    with torch.cuda.stream(torch.cuda.Stream()):
        print("side stream", one(16, 1025, 65, 16, 8, torch.bfloat16, padded=True))
    torch.cuda.synchronize()
    mixed()
    bad_inputs()
    torch.cuda.synchronize()
    print("PASS")


if __name__ == "__main__":
    main()
```

## 9.3 运行与定位

```bash
python tests/test_flash_attention_1.py
CUDA_LAUNCH_BLOCKING=1 python tests/test_flash_attention_1.py
compute-sanitizer --tool memcheck --error-exitcode 1 python tests/test_flash_attention_1.py
```

正常情况下，第一条命令对每种 dtype 打印 60 个基础样例的最大绝对误差，随后打印非默认流、混合批次两条后端的结果，最后输出 `PASS`。第二条用于确定出错的发射点，第三条在安装 Compute Sanitizer 后检查越界。性能测量前恢复异步执行。紧凑表可能落在分配器切出的较大内存块内，memcheck 无报错也不能代替对读表条件的代码检查。

| 症状 | 优先排查 |
|---|---|
| `P=32` 正确，`P=16` 错误 | 后半块是否独立查表，第二段目的地址是否加了 `16*Hd` |
| `P=64/128/256` 在第 2 个 tile 开始错误 | 段首是否遗漏 `token % page_size`，是否重复加了 `row_offset` |
| `L=33/45` 时出现 NaN | 无效 V 是否清零，非法页号是否落在有效区，是否读了不存在的第二页 |
| 首次 prefill 对，带历史 chunk 错 | `query_start_pos` 是否为 `L-Tq`，因果 mask 是否比较绝对位置 |
| 只有 GQA 错 | `kv_heads` 应从 cache 第 2 维取得，行距应为 `Hkv*Hd` |
| 只有大于两个 tile 时错误 | 是否把预取写进当前槽，循环末是否同时等待异步组和 CTA |
| 只有新符号找不到 | 核对 `sources`、`m.def`、`ext.__file__`，使用新 Python 进程 |
| `invalid argument` 或资源不足 | 检查动态共享内存上限、架构和实际实例化的 dtype |

---

# 10. 验收性能与项目调用链

## 10.1 只测去掉 gather 这一项

比较三个量。第一组是已有连续张量的旧 FA，第二组复现原始 `tolist + 切片 + cat + 旧 FA`，第三组是直接读页的新 FA。第二组对第三组回答本讲的优化收益，第一组对第三组帮助估计分页寻址引入的代价。第一组已拥有准备好的连续输入，不含其生成成本。下面的历史拼接只存在于临时 A/B 实验，生产 `attention.py` 没有这个调用。

```bash
python - <<'PY'
import statistics
import time
import torch
from tinyinfer.layers.flash_attention import flash_attention, flash_attention_1

torch.manual_seed(42)
p, L, tq, hq, hkv, d = 16, 4096, 128, 16, 8, 128
device, dtype = "cuda", torch.bfloat16
q = torch.randn(tq, hq, d, device=device, dtype=dtype)
k = torch.randn(L, hkv, d, device=device, dtype=dtype)
v = torch.randn_like(k)
n = L // p
assert L % p == 0
table = torch.randperm(n, device=device, dtype=torch.int32)
kc = torch.empty(n, p, hkv, d, device=device, dtype=dtype)
vc = torch.empty_like(kc)
kc.index_copy_(0, table.long(), k.view_as(kc))
vc.index_copy_(0, table.long(), v.view_as(vc))
scale = d ** -0.5

def old_dense():
    return flash_attention(q, k, v, L-tq, scale, True)

def old_total():
    kh = torch.cat([kc[i] for i in table.tolist()], dim=0)
    vh = torch.cat([vc[i] for i in table.tolist()], dim=0)
    return flash_attention(q, kh, vh, L-tq, scale, True)

def new_total():
    return flash_attention_1(q, kc, vc, table, L, p, L-tq, scale, True)

def bench(fn):
    for _ in range(10):
        fn()
    torch.cuda.synchronize()
    vals = []
    for _ in range(5):
        t = time.perf_counter()
        for _ in range(30):
            fn()
        torch.cuda.synchronize()
        vals.append((time.perf_counter() - t) * 1e6 / 30)
    return statistics.median(vals)

torch.testing.assert_close(old_total().float(), new_total().float(), atol=0.025, rtol=0.025)
a, b, c = [bench(f) for f in (old_dense, old_total, new_total)]
print(f"dense only {a:.2f} us | old total {b:.2f} us | paged {c:.2f} us | old/new {b/c:.3f}x")
PY
```

计时使用主机墙钟并在每组结束时同步，覆盖 Python 构造列表和等待 GPU 页表的成本。每个数是多次连续调用的摊销时间，不能直接视作单请求 TTFT。建议固定 `L` 和 `Tq`，先把 `p` 改成 32、64、128、256 重测，再固定 `p=16` 改 `Tq`。运行时长由机器实测决定。

## 10.2 启动已有 Qwen3 入口

`examples/advance07_sd.py` 默认后端是 `torch`，必须显式选择 `flash`。以下以本地 Qwen3-0.6B 为例，模型路径不同只改 `MODEL`。先不开投机解码，保持其他变量简单。设置较小的 token 预算后，发送 token 数明显超过 128 的请求即可观察多个 prefill chunk。

```bash
MODEL="$HOME/huggingface/Qwen3-0.6B"
python examples/advance07_sd.py --attention-backend flash --model "$MODEL" --block-size 16 --max-num-batched-tokens 128 --max-num-seqs 4 --max-model-len 4096
```

浏览器打开 `http://127.0.0.1:8000/`，先发长 prompt，再发送一条共享长前缀的请求。按下面四项验收。

1. 真实模型初始化时的 dummy prefill 能通过，`layer_kv` 的 shape、dtype 和 block size 与绑定一致。
2. 多 token 请求中能在 CUDA trace 看到 `kernel_flash_attention_1`，单 token 请求仍能看到原 `kernel_flash_decoding` 和 `kernel_flash_decoding_reduce`。
3. Flash 分支前没有为 K 和 V 分别准备的两次全历史 `aten::cat`，也没有该分支从 CUDA 页表回读 Python 列表的操作。最终拼接各个请求输出的 `aten::cat` 仍存在。
4. 检查混合批次的结果顺序与前缀命中后的 query 起点。不要以生成文本是否逐字一致作为唯一正确性证据，先通过第 9 节的数值对照。

## 10.3 本讲到哪里结束

本次改变的边界是一次请求内部的 KV 读取。一次多 token 请求只发射一个分页 FA 计算核。整个 mixed batch 依旧由 Python 逐请求分发，`store_kv` 仍是两次独立写入，GQA 的多个 Q head 也可能重复读取同一个 KV head。后续若做真正的 batched paged attention，需要把 `cu_seqlens_q`、每请求的 `context_len`、二维页表和 CTA 到请求的映射一起送入 GPU。这部分不在本讲改动中。

**验证记录。** 本文以指定压缩包核对了路径、符号与参数，做了 Markdown 提取、Python 语法及主机端数值检查。CPU 检查用线程屏障模拟 CTA，用同步复制和矩阵运算替代硬件指令，抽查了 7 个 FP16 和 2 个 FP32 的 CTA，覆盖五种页长，分别与稠密参考比较。另用 NumPy 模拟逐页 PyTorch 方法所用的张量操作，在 150 个页长、分组和序列形状组合上对照了稠密计算。这些检查不能验证 NVCC 编译、GPU 异步访存时序、真实 WMMA 舍入、BF16、扩展链接或端到端性能。生成本文的环境未提供 NVCC、GPU 和 PyTorch，第 8～10 节给出本机验证步骤，没有填写未经实测的 GPU 结果。

**便于对照的材料**

- 工程内 `docs/advance04_flashattention.md` 与 `docs/advance05_flashdecoding.md` 分别说明原始 FA 和分阶段 FD 的设计。
- `tinyinfer/csrc/cpasync.cuh` 的 `cooperative_load_2d`、`tinyinfer/csrc/utils.cuh` 的 warp 归约函数是本讲直接复用的实现。
- [NVIDIA PTX ISA · cp.async](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async) 可对照源字节数、补零及异步组语义。
- [CUDA C++ Programming Guide · Warp Matrix Functions](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#wmma) 可对照 fragment、矩阵布局和对齐约束。
