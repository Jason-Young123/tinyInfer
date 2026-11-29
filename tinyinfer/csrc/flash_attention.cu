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

namespace fa_detail {

constexpr int NUM_WARPS = 4;
constexpr int NUM_THREADS = NUM_WARPS * 32;

template <typename T, size_t Br, size_t Bc, size_t Hd, size_t PP_STAGE>
constexpr size_t shared_memory_bytes() {
    return sizeof(T) * (Br * Hd + 2 * PP_STAGE * Bc * Hd + Br * Bc)
         + sizeof(float) * (Br * Bc + 2 * Br * Hd + 4 * Br);
}

} // namespace fa_detail


// Q/K/V layout: [B, T, H, D]. The current Python wrapper uses [T,H,D], so B=1.
// FP16/BF16 use WMMA; FP32 uses a CUDA-Core fallback.
// QK, softmax statistics, PV accumulation and O accumulation use FP32.
template <typename T, size_t Br, size_t Bc, size_t Hd, size_t PP_STAGE>
__global__ void kernel_flash_attention(
    int target_seq_len,
    int src_seq_len,
    int q_heads,
    int kv_heads,
    int query_start_pos,
    float scale,
    bool is_causal,
    const T* __restrict__ Q,
    const T* __restrict__ K,
    const T* __restrict__ V,
    T* __restrict__ O
) {
    static_assert(Br % 16 == 0, "Br must be a multiple of 16");
    static_assert(Bc == 32, "This implementation uses one warp to reduce 32 columns");
    static_assert(Bc % 16 == 0, "Bc must be a multiple of 16");
    static_assert(Hd % 16 == 0, "Hd must be a multiple of 16");
    static_assert(Hd % (16 / sizeof(T)) == 0, "Hd must be divisible by the cp.async vector width");
    static_assert(Br % fa_detail::NUM_WARPS == 0, "Br must be divisible by 4");
    static_assert(PP_STAGE >= 2 && PP_STAGE <= 8, "PP_STAGE must be in [2, 8]");
    static_assert(
        std::is_same<T, half>::value ||
        std::is_same<T, __nv_bfloat16>::value ||
        std::is_same<T, float>::value,
        "Supported types: half, __nv_bfloat16 and float"
    );

    constexpr int NUM_WARPS = fa_detail::NUM_WARPS;
    constexpr int NUM_THREADS = fa_detail::NUM_THREADS;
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
    const int bid_y = blockIdx.y;
    const int bid_z = blockIdx.z;
    const int group_size = q_heads / kv_heads;
    const int kv_head = bid_x / group_size;

    const int q_block_start = bid_z * static_cast<int>(Br);
    const int valid_q_rows = min(static_cast<int>(Br), src_seq_len - q_block_start);
    if (valid_q_rows <= 0) return;

    const int q_abs_end = query_start_pos + q_block_start + valid_q_rows - 1;
    const int total_kv_tiles = (target_seq_len + static_cast<int>(Bc) - 1) / static_cast<int>(Bc);
    const int num_kv_tiles = is_causal
        ? min(total_kv_tiles, q_abs_end / static_cast<int>(Bc) + 1)
        : total_kv_tiles;

    // Dynamic shared-memory layout. All sections are 16-byte aligned.
    extern __shared__ __align__(16) unsigned char smem_raw[];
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

    // Initialize FP32 output/statistics while Q/K/V are asynchronously loaded.
    for (int idx = tid; idx < static_cast<int>(Br * Hd); idx += NUM_THREADS) O_sm[idx] = 0.0f;
    if (tid < static_cast<int>(Br)) {
        m_old[tid] = -CUDART_INF_F;
        m_new[tid] = -CUDART_INF_F;
        l[tid] = 0.0f;
        alpha_sm[tid] = 0.0f;
    }

    // Current C ABI launches batch=1; retaining the batch offset keeps the kernel layout general.
    const T* Q_batch = Q + static_cast<size_t>(bid_y) * src_seq_len * q_heads * Hd;
    const T* K_batch = K + static_cast<size_t>(bid_y) * target_seq_len * kv_heads * Hd;
    const T* V_batch = V + static_cast<size_t>(bid_y) * target_seq_len * kv_heads * Hd;

    // ------------------------------ Prologue ------------------------------
    cooperative_load_2d<T, 16>(
        Q_sm, Q_batch,
        src_seq_len, q_heads * static_cast<int>(Hd),
        q_block_start, bid_x * static_cast<int>(Hd),
        Br, Hd
    );
    commit_group();

    // Preload the first PP_STAGE-1 KV tiles into distinct shared-memory stages.
    for (int s = 0; s < static_cast<int>(PP_STAGE - 1) && s < num_kv_tiles; ++s) {
        const int k_start = s * static_cast<int>(Bc);
        cooperative_load_2d<T, 16>(
            K_sm + s * Bc * Hd, K_batch,
            target_seq_len, kv_heads * static_cast<int>(Hd),
            k_start, kv_head * static_cast<int>(Hd),
            Bc, Hd
        );
        cooperative_load_2d<T, 16>(
            V_sm + s * Bc * Hd, V_batch,
            target_seq_len, kv_heads * static_cast<int>(Hd),
            k_start, kv_head * static_cast<int>(Hd),
            Bc, Hd
        );
        commit_group();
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
            cooperative_load_2d<T, 16>(
                K_sm + prefetch_stage * Bc * Hd, K_batch,
                target_seq_len, kv_heads * static_cast<int>(Hd),
                k_start, kv_head * static_cast<int>(Hd),
                Bc, Hd
            );
            cooperative_load_2d<T, 16>(
                V_sm + prefetch_stage * Bc * Hd, V_batch,
                target_seq_len, kv_heads * static_cast<int>(Hd),
                k_start, kv_head * static_cast<int>(Hd),
                Bc, Hd
            );
            commit_group();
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
            const bool keep = (k_abs_pos < target_seq_len) &&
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
            const int q_token = q_block_start + row;
            const float out = O_sm[idx] / l[row];
            O[((bid_y * src_seq_len + q_token) * q_heads + bid_x) * Hd + col] = from_float<T>(out);
        }
    }
}


template <typename T, size_t Br = 32, size_t Bc = 32, size_t Hd = 128, size_t PP_STAGE = 2>
void launch_flash_attention_kernel(
    const T* Q,
    const T* K,
    const T* V,
    T* O,
    int target_seq_len,
    int src_seq_len,
    int q_heads,
    int kv_heads,
    int query_start_pos,
    float scale,
    bool is_causal,
    cudaStream_t stream
) {
    constexpr size_t smem_bytes = fa_detail::shared_memory_bytes<T, Br, Bc, Hd, PP_STAGE>();
    const dim3 grid(q_heads, 1, (src_seq_len + static_cast<int>(Br) - 1) / static_cast<int>(Br));

    CUDA_CHECK(cudaFuncSetAttribute(
        kernel_flash_attention<T, Br, Bc, Hd, PP_STAGE>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(smem_bytes)
    ));

    kernel_flash_attention<T, Br, Bc, Hd, PP_STAGE>
        <<<grid, fa_detail::NUM_THREADS, smem_bytes, stream>>>(
            target_seq_len, src_seq_len, q_heads, kv_heads,
            query_start_pos, scale, is_causal, Q, K, V, O
        );
    CUDA_CHECK(cudaGetLastError());
}


// Drop-in replacement for the previous C ABI.
// dtype_code: 0=FP16, 1=BF16, 2=FP32. Current Python tensors are [T,H,D], so B=1.
extern "C" void flash_attention_forward_cuda(
    const void* q,
    const void* k,
    const void* v,
    void* out,
    int dtype_code,
    int target_seq_len,
    int src_seq_len,
    int q_heads,
    int kv_heads,
    int head_dim,
    int query_start_pos,
    float scale,
    bool is_causal
) {
    if (target_seq_len <= 0 || src_seq_len <= 0 || q_heads <= 0 || kv_heads <= 0) {
        throw std::runtime_error("Invalid FlashAttention dimensions.");
    }
    if (q_heads % kv_heads != 0) throw std::runtime_error("q_heads must be divisible by kv_heads.");
    if (head_dim != 128) throw std::runtime_error("This kernel is instantiated for head_dim=128.");
    if (query_start_pos < 0 || query_start_pos + src_seq_len > target_seq_len) {
        throw std::runtime_error("Invalid query range.");
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    switch (dtype_code) {
        case 0:
            launch_flash_attention_kernel<half, 32, 32, 128, 2>(
                static_cast<const half*>(q), static_cast<const half*>(k),
                static_cast<const half*>(v), static_cast<half*>(out),
                target_seq_len, src_seq_len, q_heads, kv_heads,
                query_start_pos, scale, is_causal, stream
            );
            break;

        case 1:
            launch_flash_attention_kernel<__nv_bfloat16, 32, 32, 128, 2>(
                static_cast<const __nv_bfloat16*>(q), static_cast<const __nv_bfloat16*>(k),
                static_cast<const __nv_bfloat16*>(v), static_cast<__nv_bfloat16*>(out),
                target_seq_len, src_seq_len, q_heads, kv_heads,
                query_start_pos, scale, is_causal, stream
            );
            break;

        case 2:
            launch_flash_attention_kernel<float, 32, 32, 128, 2>(
                static_cast<const float*>(q), static_cast<const float*>(k),
                static_cast<const float*>(v), static_cast<float*>(out),
                target_seq_len, src_seq_len, q_heads, kv_heads,
                query_start_pos, scale, is_causal, stream
            );
            break;

        default:
            throw std::runtime_error("Unsupported FlashAttention dtype_code.");
    }
}



