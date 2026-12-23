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
    return sizeof(T) * (Br * Hd + 2 * PP_STAGE * Bc * Hd + Br * Bc) + sizeof(float) * (Br * Bc + 2 * Br * Hd + 4 * Br);
}


// [1] 为当前 head 组装一块 [32, Hd] 的 K 和 V;
// 仅支持page_size = 16/32/64/128/...
// 即一个CTA必然负责一个KV head, 但是该KV head可能处于不同的KV cache page内, 且有可能不完整、需要padding
template <typename T, size_t Bc, size_t Hd>
__device__ __forceinline__ bool load_paged_kv_tile(
    T* k_dst,            // SMEM中当前K tile的起始地址 [Bc, Hd]
    T* v_dst,            // SMEM中当前V tile的起始地址 [Bc, Hd]

    const T* k_cache,    // GMEM中当前层完整K Cache的起始地址
    const T* v_cache,    // GMEM中当前层完整V Cache的起始地址
    const int* table,    // 当前请求的逻辑页号到物理页号的映射表

    int k0,              // 当前KV tile对应的第一个token的逻辑位置
    int context_len,     // 当前请求本轮attention涉及的有效KV token总数
    int page_size,       // 每个物理KV Cache Block能够容纳的token数
    int num_pages,       // 当前层KV Cache分配的物理Block总数

    int kv_heads,        // KV head总数
    int kv_head          // 当前CTA负责读取的KV head编号
) {
    static_assert(Bc == 32);
    const int rows = (page_size == 16) ? 16 : 32;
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
            if (physical < 0 || physical >= num_pages) {
                bad = true; valid = 0;
            } 
            else {
                slot = static_cast<size_t>(physical) * page_size + (token % page_size);
            }
        }
        cooperative_load_2d<T, 16>(k_dst + r * Hd, k_cache + slot * stride, valid, stride, 0, head_col, rows, Hd, 0);
        cooperative_load_2d<T, 16>(v_dst + r * Hd, v_cache + slot * stride, valid, stride, 0, head_col, rows, Hd, 0);
    }
    commit_group();  // 每个线程把整块 K 和 V 的拷贝合并成一组
    return bad;
}

} // namespace fa1_detail





// Q/O layout: [Tq, Hq, Hd]. Each launch handles one sequence.
// K/V layout: [num_pages, page_size, Hkv, Hd]. block_table maps logical to physical pages.
// FP16/BF16 use WMMA; FP32 uses a CUDA-Core fallback.
// QK, softmax statistics, PV accumulation and O accumulation use FP32.
template <typename T, size_t Br = 32, size_t Bc = 32, size_t Hd = 128, size_t PP_STAGE = 2>
__global__ void kernel_flash_attention_paged(
    int context_len,
    int q_seq_len,
    int q_heads,
    int kv_heads,
    float scale,
    bool is_causal,
    const T* __restrict__ Q,
    const T* __restrict__ KCache,
    const T* __restrict__ VCache,
    const int* __restrict__ block_table,
    int num_pages,
    int page_size,
    T* __restrict__ O
) {
    static_assert(Br % 16 == 0, "Br must be a multiple of 16");
    static_assert(Bc == 32, "This implementation uses one warp to reduce 32 columns");
    static_assert(Hd % 16 == 0, "Hd must be a multiple of 16");
    static_assert(Hd % (16 / sizeof(T)) == 0, "Hd must be divisible by the cp.async vector width");
    static_assert(Br % fa1_detail::NUM_WARPS == 0, "Br must be divisible by 4");
    static_assert(PP_STAGE >= 2 && PP_STAGE <= 8, "PP_STAGE must be in [2, 8]");
    static_assert(
        std::is_same<T, half>::value ||
        std::is_same<T, __nv_bfloat16>::value ||
        std::is_same<T, float>::value,
        "Supported types: half, __nv_bfloat16 and float"
    );

    const int query_start_pos = context_len - q_seq_len;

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
    const int num_kv_tiles = is_causal ? min(total_kv_tiles, q_abs_end / static_cast<int>(Bc) + 1) : total_kv_tiles;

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

    // Initialize FP32 output/statistics.
    for (int idx = tid; idx < static_cast<int>(Br * Hd); idx += NUM_THREADS) O_sm[idx] = 0.0f;
    if (tid < static_cast<int>(Br)) {
        m_old[tid] = -CUDART_INF_F;
        m_new[tid] = -CUDART_INF_F;
        l[tid] = 0.0f;
        alpha_sm[tid] = 0.0f;
    }

    bool bad_page = false;

    // ------------------------------ Prologue ------------------------------
    cooperative_load_2d<T, 16>(
        Q_sm, Q,
        q_seq_len, q_heads * static_cast<int>(Hd),
        q_block_start, bid_x * static_cast<int>(Hd),
        Br, Hd
    );
    commit_group();

    // Preload the first PP_STAGE-1 KV tiles into distinct shared-memory stages.
    for (int s = 0; s < static_cast<int>(PP_STAGE - 1) && s < num_kv_tiles; ++s) {
        const int k_start = s * static_cast<int>(Bc);
        bad_page |= fa1_detail::load_paged_kv_tile<T, Bc, Hd>(
            K_sm + s * Bc * Hd, V_sm + s * Bc * Hd,
            KCache, VCache, block_table,
            k_start, context_len, page_size, num_pages,
            kv_heads, kv_head
        );
    }

    wait_group<0>();
    __syncthreads();

    // ------------------------------ Mainloop ------------------------------
    for (int kv_iter = 0; kv_iter < num_kv_tiles; ++kv_iter) {
        const int prefetch_iter = kv_iter + static_cast<int>(PP_STAGE) - 1;
        const bool has_prefetch = prefetch_iter < num_kv_tiles;

        // Stage 0: prefetch the future K/V tile into the free ring-buffer slot.
        if (has_prefetch) {
            const int prefetch_stage = prefetch_iter % static_cast<int>(PP_STAGE);
            const int k_start = prefetch_iter * static_cast<int>(Bc);
            bad_page |= fa1_detail::load_paged_kv_tile<T, Bc, Hd>(
                K_sm + prefetch_stage * Bc * Hd, V_sm + prefetch_stage * Bc * Hd,
                KCache, VCache, block_table,
                k_start, context_len, page_size, num_pages,
                kv_heads, kv_head
            );
        }

        const int cur_stage = kv_iter % static_cast<int>(PP_STAGE);
        T* K_cur = K_sm + cur_stage * Bc * Hd;
        T* V_cur = V_sm + cur_stage * Bc * Hd;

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

                wmma::store_matrix_sync(
                    S_sm + warp_m * 16 * Bc + warp_n * 16,
                    s_frag, Bc, wmma::mem_row_major
                );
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

                wmma::store_matrix_sync(
                    PV_sm + warp_m * 16 * Hd + warp_n * 16,
                    pv_frag, Hd, wmma::mem_row_major
                );
            }
        }
        __syncthreads();

        // Stage 1d: O = alpha * O + PV, all in FP32.
        for (int idx = tid; idx < static_cast<int>(Br * Hd); idx += NUM_THREADS) {
            const int row = idx / static_cast<int>(Hd);
            if (row < valid_q_rows) O_sm[idx] = alpha_sm[row] * O_sm[idx] + PV_sm[idx];
        }
        if (tid < static_cast<int>(Br)) m_old[tid] = m_new[tid];

        // Wait for the next stage. Drain all groups when no more prefetches are issued.
        if (has_prefetch) {
            wait_group<static_cast<int>(PP_STAGE) - 2>();
        } else {
            wait_group<0>();
        }
        // Also guarantees all warps have finished consuming the current K/V buffer
        // before its ring-buffer slot is reused.
        __syncthreads();
    }

    // ------------------------------ Epilogue ------------------------------
    for (int idx = tid; idx < static_cast<int>(Br * Hd); idx += NUM_THREADS) {
        const int row = idx / static_cast<int>(Hd);
        const int col = idx % static_cast<int>(Hd);
        if (row < valid_q_rows) {
            const size_t q_token = static_cast<size_t>(q_block_start + row);
            const float out = bad_page ? CUDART_NAN_F : O_sm[idx] / l[row];
            O[(q_token * q_heads + bid_x) * Hd + col] = from_float<T>(out);
        }
    }
}






template <typename T, size_t Br = 32, size_t Bc = 32, size_t Hd = 128, size_t PP_STAGE = 2>
void launch_flash_attention_paged(
    const void* q, 
    const void* k_cache, 
    const void* v_cache, 
    const int* table, 
    void* out,
    int context_len, 
    int q_len, 
    int q_heads, 
    int kv_heads, 
    int num_pages, 
    int page_size,
    float scale, 
    bool is_causal, 
    cudaStream_t stream
) {
    constexpr size_t bytes = fa1_detail::shared_memory_bytes<T, Br, Bc, Hd, PP_STAGE>();
    const dim3 grid(q_heads, 1, (q_len + Br - 1) / Br);
    
    CUDA_CHECK(cudaFuncSetAttribute(kernel_flash_attention_paged<T, Br, Bc, Hd, PP_STAGE>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes)));
    kernel_flash_attention_paged<T, Br, Bc, Hd, PP_STAGE><<<grid, fa1_detail::NUM_THREADS, bytes, stream>>>(
        context_len, q_len, q_heads, kv_heads, scale, is_causal,
        static_cast<const T*>(q), static_cast<const T*>(k_cache), static_cast<const T*>(v_cache),
        table, num_pages, page_size, static_cast<T*>(out)
    );
    
    CUDA_CHECK(cudaGetLastError());
}






// 对外接口
extern "C" void flash_attention_paged_forward_cuda(
    const void* q, 
    const void* k_cache, 
    const void* v_cache, 
    const int* table, 
    void* out,
    int dtype_code, 
    int context_len, 
    int q_len, 
    int q_heads, 
    int kv_heads,
    int num_pages, 
    int page_size, 
    float scale, 
    bool is_causal
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    switch (dtype_code) {
        case 0:
            launch_flash_attention_paged<half, 32, 32, 128, 2>(
                q, k_cache, v_cache, table, out, context_len, q_len, q_heads, kv_heads,
                num_pages, page_size, scale, is_causal, stream
            );
            break;
        case 1:
            launch_flash_attention_paged<__nv_bfloat16, 32, 32, 128, 2>(
                q, k_cache, v_cache, table, out, context_len, q_len, q_heads, kv_heads,
                num_pages, page_size, scale, is_causal, stream
            );
            break;
        case 2:
            launch_flash_attention_paged<float, 16, 32, 128, 2>(
                q, k_cache, v_cache, table, out, context_len, q_len, q_heads, kv_heads,
                num_pages, page_size, scale, is_causal, stream
            );
            break;
        default:
            throw std::runtime_error("Unsupported paged FlashAttention dtype_code");
    }
}