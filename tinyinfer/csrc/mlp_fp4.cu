#include "utils.cuh"
#include "cpasync.cuh"
#include <mma.h>
#include <cstdint>
#include <string.h>

namespace wmma = nvcuda::wmma;

constexpr int MLP_THREADS = 256;
constexpr int MLP_NUM_WARPS = MLP_THREADS / 32;
constexpr int MLP_TCORE_THREADS = 128;
constexpr int MLP_TCORE_NUM_WARPS = MLP_TCORE_THREADS / 32;
constexpr int WMMA_M = 16;
constexpr int WMMA_N = 16;
constexpr int WMMA_K = 16;

/************************************ version1: ccore without pipeline, for small M *********************************/
template <typename T, int VEC_SIZE>
__global__ void mlp_stage1_mxfp4_ccore(
    const T* __restrict__ X,     // [M, hidden_dim]
    const uint8_t* __restrict__ gate,  // [intermediate, hidden_dim // 2]
    const uint8_t* __restrict__ gate_scale,  // [intermediate, hidden_dim // 32]
    const uint8_t* __restrict__ up,    // [intermediate, hidden_dim // 2]
    const uint8_t* __restrict__ up_scale,    // [intermediate, hidden_dim // 32]
    size_t hidden_dim,
    size_t intermediate,
    T* __restrict__ O            // [M, intermediate]
) {
    static_assert(sizeof(T) * VEC_SIZE == 16);

    int tid = threadIdx.x;
    int bidx = blockIdx.x, bidy = blockIdx.y;
    int warpid = tid >> 5;
    int laneid = tid & 31;

    size_t row = static_cast<size_t>(bidx) * MLP_NUM_WARPS + warpid;
    if (row >= intermediate) return;

    float sum_x_gate = float(0), sum_x_up = float(0);

    size_t base1 = static_cast<size_t>(bidy) * hidden_dim;
    size_t base2 = row * (hidden_dim / 2);
    size_t base_scale = row * (hidden_dim / 32);
    const float4* X4 = reinterpret_cast<const float4*>(X + base1);
    const uint32_t* G4 = reinterpret_cast<const uint32_t*>(gate + base2);
    const uint8_t* Gs = gate_scale + base_scale;
    const uint32_t* U4 = reinterpret_cast<const uint32_t*>(up + base2);
    const uint8_t* Us = up_scale + base_scale;

    size_t num_vec = hidden_dim / VEC_SIZE;
    for(size_t vec_idx = laneid; vec_idx < num_vec; vec_idx += warpSize) {
        float4 x_tmp = X4[vec_idx]; // 包含8个16b数据
        uint32_t gate_tmp = G4[vec_idx]; // 包含8个4b数据
        uint32_t up_tmp = U4[vec_idx];
        float gate_scale_tmp = decode_e8m0(Gs[vec_idx >> 2]); // 每4个uint32向量(32个FP4元素)共享一个Scale
        float up_scale_tmp = decode_e8m0(Us[vec_idx >> 2]);

        const T* x_ptr = reinterpret_cast<const T*>(&x_tmp);
        float partial_sum_x_gate = 0.0, partial_sum_x_up = 0.0;
        
        #pragma unroll
        for (int j = 0; j < VEC_SIZE; ++j) {
            float x = to_float(x_ptr[j]);

            uint32_t g_code = (gate_tmp >> (j * 4)) & 0xF;
            uint32_t u_code = (up_tmp >> (j * 4)) & 0xF;

            partial_sum_x_gate = fmaf(x, decode_e2m1(g_code), partial_sum_x_gate);
            partial_sum_x_up = fmaf(x, decode_e2m1(u_code), partial_sum_x_up);
        }

        sum_x_gate = fmaf(partial_sum_x_gate, gate_scale_tmp, sum_x_gate);
        sum_x_up = fmaf(partial_sum_x_up, up_scale_tmp, sum_x_up);
    }
    sum_x_gate = warp_reduce_sum<float>(sum_x_gate); // 一级规约
    sum_x_up = warp_reduce_sum<float>(sum_x_up);

    if(laneid == 0) {
        O[bidy * intermediate + row] = from_float<T>(silu_f(sum_x_gate) * sum_x_up);
    }
}


template <typename T, int VEC_SIZE>
__global__ void mlp_stage2_mxfp4_ccore(
    const T* __restrict__ X,             // [M, intermediate]
    const uint8_t* __restrict__ down,    // [hidden_dim, intermediate / 2]
    const uint8_t* __restrict__ down_scale, // [hidden_dim, intermediate / 32]
    size_t hidden_dim,
    size_t intermediate,
    T* __restrict__ O                    // [M, hidden_dim]
) {
    static_assert(sizeof(T) * VEC_SIZE == 16);

    int tid = threadIdx.x;
    int bidx = blockIdx.x, bidy = blockIdx.y;
    int warpid = tid >> 5;
    int laneid = tid & 31;

    float sum_x_down = 0.0f;

    size_t out_idx = static_cast<size_t>(bidx) * MLP_NUM_WARPS + warpid;
    if (out_idx >= hidden_dim) {
        return;
    }

    size_t base1 = static_cast<size_t>(bidy) * intermediate;
    size_t base2 = out_idx * (intermediate / 2);
    size_t base_scale = out_idx * (intermediate / 32);

    const float4* X4 = reinterpret_cast<const float4*>(X + base1);
    const uint32_t* D4 = reinterpret_cast<const uint32_t*>(down + base2);
    const uint8_t* Ds = down_scale + base_scale;

    size_t num_vec = intermediate / VEC_SIZE;

    for (size_t vec_idx = laneid; vec_idx < num_vec; vec_idx += warpSize) {
        float4 x_tmp = X4[vec_idx];
        uint32_t down_tmp = D4[vec_idx];

        // 每32个FP4权重共享一个E8M0 Scale
        float down_scale_tmp = decode_e8m0(Ds[vec_idx >> 2]);

        const T* x_ptr = reinterpret_cast<const T*>(&x_tmp);
        float partial_sum_x_down = 0.0;

        #pragma unroll
        for (int j = 0; j < VEC_SIZE; ++j) {
            float x = to_float(x_ptr[j]);

            // 每个uint32包含8个FP4元素
            uint32_t d_code = (down_tmp >> (j * 4)) & 0xF;

            partial_sum_x_down = fmaf(x, decode_e2m1(d_code), partial_sum_x_down);
        }
        
        sum_x_down = fmaf(partial_sum_x_down, down_scale_tmp, sum_x_down);
    }

    sum_x_down = warp_reduce_sum<float>(sum_x_down);

    if (laneid == 0) {
        O[static_cast<size_t>(bidy) * hidden_dim + out_idx] = from_float<T>(sum_x_down);
    }
}


/************************************ version2: W4A16 with cp.async + BF16 WMMA *********************************/
// sQ and sS are multi-buffered. Each warp expands only its own N_TILE rows into sB.
// Global layout: weight[N, K / 2], scale[N, K / 32]. K is measured in logical elements.
// 注意这里的weight由一个block协同加载, 因此尺寸为CTA_N_TILE而非N_TILE
template <int CTA_N_TILE, int K_TILE, int K_STRIDE, int PP_STAGE>
struct alignas(32) MXFP4WeightTile {
    static_assert(K_TILE > 0 && K_TILE % 32 == 0, "MXFP4 requires complete 32-element groups");
    static_assert(K_STRIDE >= K_TILE && K_STRIDE % 8 == 0, "Invalid BF16 stride");
    uint32_t sQ[PP_STAGE][CTA_N_TILE][K_TILE / 8];   // 8 E2M1 codes per word
    uint8_t  sS[PP_STAGE][CTA_N_TILE][K_TILE / 32];  // 1 E8M0 scale per group
    alignas(32) __nv_bfloat16 sB[CTA_N_TILE][K_STRIDE]; // 存放反量化后结果
};


// 由一个block协同加载量化后的weight子块(包括scale和quantized_value)
template <int CTA_N_TILE, int K_TILE, int K_STRIDE, int PP_STAGE>
__device__ __forceinline__ void load_mxfp4_tile(
    MXFP4WeightTile<CTA_N_TILE, K_TILE, K_STRIDE, PP_STAGE>& tile,
    int stage, 
    const uint8_t* weight, 
    const uint8_t* scale,
    size_t N, 
    size_t K, 
    size_t n0, 
    size_t k0
) {
    // One 16-byte transaction covers 32 FP4 values. Zero-fill any invalid vectors.
    cooperative_load_2d<uint8_t, 16>(
        reinterpret_cast<uint8_t*>(&tile.sQ[stage][0][0]), weight,
        N, K / 2, n0, k0 / 2,
        CTA_N_TILE, K_TILE / 2
    );

    // K_TILE = 64 时每行只取 2 个 scale，不能按连续 16B 跨行拷贝。
    constexpr int GROUPS = K_TILE / 32;
    #pragma unroll
    for (int idx = threadIdx.x; idx < CTA_N_TILE * GROUPS; idx += MLP_TCORE_THREADS) {
        int row = idx / GROUPS, group = idx % GROUPS;
        size_t n = n0 + row, g = k0 / 32 + group;
        tile.sS[stage][row][group] = (n < N && g < K / 32) ? scale[n * (K / 32) + g] : 127;
    }
    // Caller commits A and all packed weights together. Scalar scales need the CTA barrier.
}



// 一个block内每个warp各自反量化自己负责的子块
// 注意对于tcore版本, 每个scale最好在反量化时就乘上去, 而不是像ccore那样提出来最后处理, 原因在于wmma过程中很难提取出共同的scale,
// 就算能够提出来, 也要使用temp accumulator, 从而增大寄存器压力
template <int N_TILE, int CTA_N_TILE, int K_TILE, int K_STRIDE, int PP_STAGE>
__device__ __forceinline__ void decode_mxfp4_tile(
    MXFP4WeightTile<CTA_N_TILE, K_TILE, K_STRIDE, PP_STAGE>& tile,
    int curr, int warpid, int laneid
) {
    static_assert(CTA_N_TILE == MLP_TCORE_NUM_WARPS * N_TILE);
    constexpr int WORDS = K_TILE / 8;

    // Each lane converts one uint32_t into eight consecutive BF16 elements per iteration.
    #pragma unroll
    for (int idx = laneid; idx < N_TILE * WORDS; idx += 32) {
        int row = warpid * N_TILE + idx / WORDS;
        int word = idx % WORDS;
        uint32_t bits = tile.sQ[curr][row][word];
        float scale = decode_e8m0(tile.sS[curr][row][word >> 2]);

        alignas(16) __nv_bfloat16 values[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t code = (bits >> (4 * j)) & 0xFu;
            values[j] = __float2bfloat16_rn(decode_e2m1(code) * scale);
        }
        memcpy(&tile.sB[row][word * 8], values, sizeof(values));
    }
    // Caller synchronizes the warp before loading the BF16 fragments.
}


// O = silu(X @ dequant(gate).T) * (X @ dequant(up).T)
// One Warp computes one (M_TILE x N_TILE) output tile.
// One CTA contains 4 Warps, producing a M_TILE x (4 * N_TILE) output tile.
// Gate Projection and Up Projection share the same A tile.
template <int M_TILE, int K_TILE, int N_TILE, int PP_STAGE>
__global__ void mlp_stage1_mxfp4_tcore(
    const __nv_bfloat16* __restrict__ X,     // [M, hidden_dim]; A
    const uint8_t* __restrict__ gate,          // [intermediate, hidden_dim / 2]
    const uint8_t* __restrict__ gate_scale,    // [intermediate, hidden_dim / 32]
    const uint8_t* __restrict__ up,          // [intermediate, hidden_dim / 2]
    const uint8_t* __restrict__ up_scale,    // [intermediate, hidden_dim / 32]
    size_t M,                                // M
    size_t hidden_dim,                       // K
    size_t intermediate,                     // N
    __nv_bfloat16* __restrict__ O            // [M, intermediate]
) {
    // Compile-time parameters.
    constexpr int CTA_N_TILE = MLP_TCORE_NUM_WARPS * N_TILE;
    constexpr int K_STRIDE_BYTES = get_min_stride_bytes(K_TILE * sizeof(__nv_bfloat16), 4, 4);
    constexpr int N_STRIDE_BYTES = get_min_stride_bytes(CTA_N_TILE * sizeof(float), 4, 8);

    static_assert(K_STRIDE_BYTES > 0 && N_STRIDE_BYTES > 0, "Invalid shared memory stride");
    static_assert(K_STRIDE_BYTES % 16 == 0 && N_STRIDE_BYTES % 16 == 0, "Invalid WMMA stride alignment");

    constexpr int K_STRIDE = K_STRIDE_BYTES / sizeof(__nv_bfloat16);
    constexpr int N_STRIDE = N_STRIDE_BYTES / sizeof(float);
    constexpr int K_PADDING = K_STRIDE - K_TILE;
    constexpr int M_TILES = M_TILE / WMMA_M;
    constexpr int N_TILES = N_TILE / WMMA_N;

    static_assert(M_TILE > 0 && K_TILE > 0 && N_TILE > 0, "Invalid tile size");
    static_assert((M_TILE % WMMA_M == 0) && (K_TILE % WMMA_K == 0) && (N_TILE % WMMA_N == 0), "Invalid M_TILE/K_TILE/N_TILE");
    static_assert(PP_STAGE >= 2 && PP_STAGE <= 8, "Invalid PP_STAGE");

    // A/B_gate/B_up tile in shared memory; multi-stage buffering.
    struct SharedAB {
        __nv_bfloat16 sA[PP_STAGE][M_TILE][K_STRIDE];
        MXFP4WeightTile<CTA_N_TILE, K_TILE, K_STRIDE, PP_STAGE> sG; // 包含量化前的存储空间和量化后数据存储空间
        MXFP4WeightTile<CTA_N_TILE, K_TILE, K_STRIDE, PP_STAGE> sU;
    };

    union SharedStorage {
        SharedAB ab;
        // Temporary output tile for converting FP32 accumulators to BF16.
        float sC[M_TILE][N_STRIDE]; // 由于wmma需要写smem, 因此smem的布局也需要考虑bank conflict
    };

    static_assert(sizeof(SharedStorage) <= 48 * 1024, "Static shared memory exceeds 48 KiB");

    int tid = threadIdx.x;
    int warpid = tid >> 5;

    size_t K = hidden_dim, N = intermediate;
    size_t n0 = static_cast<size_t>(blockIdx.y) * CTA_N_TILE;
    size_t m0 = static_cast<size_t>(blockIdx.x) * M_TILE;

    __shared__ __align__(32) SharedStorage smem;

    // A Fragments, shared by Gate Projection and Up Projection.
    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, __nv_bfloat16, wmma::row_major> a_frag[M_TILES];

    // B Fragments (B_gate + B_up).
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, __nv_bfloat16, wmma::col_major> g_frag[N_TILES];
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, __nv_bfloat16, wmma::col_major> u_frag[N_TILES];

    // C Fragments (C_gate + C_up); FP32 Accumulators.
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> gate_acc[M_TILES][N_TILES];
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> up_acc[M_TILES][N_TILES];

    #pragma unroll
    for (int i = 0; i < M_TILES; ++i) {
        #pragma unroll
        for (int j = 0; j < N_TILES; ++j) {
            wmma::fill_fragment(gate_acc[i][j], 0.0f);
            wmma::fill_fragment(up_acc[i][j], 0.0f);
        }
    }

    // K dimension: ceil(K / K_TILE) iterations.
    size_t num_iters = (K + K_TILE - 1) / K_TILE;

    // ------------------------------ Prologue ------------------------------
    // Prefetch the first PP_STAGE - 1 tiles.
    for (int stage = 0; stage < PP_STAGE - 1 && static_cast<size_t>(stage) < num_iters; ++stage) {
        size_t k0 = static_cast<size_t>(stage) * K_TILE;

        cooperative_load_2d<__nv_bfloat16, 16>( // Load A
            &smem.ab.sA[stage][0][0], X,
            M, K, m0, k0,
            M_TILE, K_TILE, K_PADDING
        );
        load_mxfp4_tile(smem.ab.sG, stage, gate, gate_scale, N, K, n0, k0);
        load_mxfp4_tile(smem.ab.sU, stage, up, up_scale, N, K, n0, k0);

        commit_group();
    }

    // Wait until the first tile is ready.
    if (num_iters < PP_STAGE - 1) wait_group<0>();
    else wait_group<PP_STAGE - 2>();
    __syncthreads();

    // ------------------------------ Mainloop ------------------------------
    // Mainloop: PP_STAGE-stage pipeline.
    for (size_t iter = 0; iter < num_iters; ++iter) {
        int curr = static_cast<int>(iter % PP_STAGE);
        size_t prefetch_iter = iter + PP_STAGE - 1;
        int next = static_cast<int>(prefetch_iter % PP_STAGE);

        // Stage 1: Prefetch the NEXT tile asynchronously.
        if (prefetch_iter < num_iters) {
            size_t next_k0 = prefetch_iter * K_TILE;

            cooperative_load_2d<__nv_bfloat16, 16>(
                &smem.ab.sA[next][0][0], X,
                M, K, m0, next_k0,
                M_TILE, K_TILE, K_PADDING
            );
            load_mxfp4_tile(smem.ab.sG, next, gate, gate_scale, N, K, n0, next_k0);
            load_mxfp4_tile(smem.ab.sU, next, up, up_scale, N, K, n0, next_k0);

            commit_group();
        }

        // Stage 2: Dequantize CURRENT weights into warp-private rows of shared memory.
        decode_mxfp4_tile<N_TILE>(smem.ab.sG, curr, warpid, tid & 31);
        decode_mxfp4_tile<N_TILE>(smem.ab.sU, curr, warpid, tid & 31);
        __syncwarp();

        // Stage 3: Load CURRENT BF16 fragments.
        #pragma unroll
        for (int k = 0; k < K_TILE; k += WMMA_K) {

            // Load B_gate and B_up Fragments.
            #pragma unroll
            for (int j = 0; j < N_TILES; ++j) {
                int row = warpid * N_TILE + j * WMMA_N;
                wmma::load_matrix_sync(g_frag[j], &smem.ab.sG.sB[row][k], K_STRIDE);
                wmma::load_matrix_sync(u_frag[j], &smem.ab.sU.sB[row][k], K_STRIDE);
            }

            // Load A Fragments.
            #pragma unroll
            for (int i = 0; i < M_TILES; ++i) {
                wmma::load_matrix_sync(a_frag[i], &smem.ab.sA[curr][i * WMMA_M][k], K_STRIDE);
            }

            // Stage 4: Tensor Core MMA.
            #pragma unroll
            for (int i = 0; i < M_TILES; ++i) {
                #pragma unroll
                for (int j = 0; j < N_TILES; ++j) {
                    wmma::mma_sync(gate_acc[i][j], a_frag[i], g_frag[j], gate_acc[i][j]);
                    wmma::mma_sync(up_acc[i][j], a_frag[i], u_frag[j], up_acc[i][j]);
                }
            }
        }

        // Stage 5: Wait for the NEXT tile and protect the single-buffered sB.
        if (iter + 1 < num_iters) {
            if (prefetch_iter < num_iters) wait_group<PP_STAGE - 2>();
            else wait_group<0>();
            __syncthreads();
        }
    }
    __syncthreads();

    // ------------------------------ Epilogue ------------------------------
    // Stage 1: Fused SwiGLU in registers.
    // Reuse gate_acc to store the final FP32 output; 每个warp都会负责M_TILES x N_TILES个输出子块
    #pragma unroll
    for (int i = 0; i < M_TILES; ++i) {
        #pragma unroll
        for (int j = 0; j < N_TILES; ++j) {
            #pragma unroll
            for (int t = 0; t < gate_acc[i][j].num_elements; ++t) {
                float g = gate_acc[i][j].x[t];
                float u = up_acc[i][j].x[t];
                gate_acc[i][j].x[t] = silu_f(g) * u;
            }
        }
    }

    // Stage 2: Store FP32 accumulators to shared memory.
    #pragma unroll
    for (int i = 0; i < M_TILES; ++i) {
        #pragma unroll
        for (int j = 0; j < N_TILES; ++j) {
            int row = i * WMMA_M;
            int col = warpid * N_TILE + j * WMMA_N;
            wmma::store_matrix_sync(&smem.sC[row][col], gate_acc[i][j], N_STRIDE, wmma::mem_row_major);
        }
    }
    __syncthreads();

    // Stage 3: Convert FP32 output to BF16.
    // All threads in the CTA cooperatively store the output tile.
    #pragma unroll
    for (int idx = tid; idx < M_TILE * CTA_N_TILE; idx += MLP_TCORE_THREADS) {
        int _m = idx / CTA_N_TILE;
        int _n = idx % CTA_N_TILE;
        size_t m = m0 + _m;
        size_t n = n0 + _n;
        if (m < M && n < N) {
            O[m * N + n] = __float2bfloat16_rn(smem.sC[_m][_n]);
        }
    }
}


// O = X @ dequant(down).T
// One Warp computes one (M_TILE x N_TILE) output tile.
// One CTA contains 4 Warps, producing a M_TILE x (4 * N_TILE) output tile.
template <int M_TILE, int K_TILE, int N_TILE, int PP_STAGE>
__global__ void mlp_stage2_mxfp4_tcore(
    const __nv_bfloat16* __restrict__ X,     // [M, intermediate]; A
    const uint8_t* __restrict__ down,          // [hidden_dim, intermediate / 2]
    const uint8_t* __restrict__ down_scale,    // [hidden_dim, intermediate / 32]
    size_t M,                                // M
    size_t intermediate,                     // K
    size_t hidden_dim,                       // N
    __nv_bfloat16* __restrict__ O            // [M, hidden_dim]
) {
    // Compile-time parameters.
    constexpr int CTA_N_TILE = MLP_TCORE_NUM_WARPS * N_TILE;
    constexpr int K_STRIDE_BYTES = get_min_stride_bytes(K_TILE * sizeof(__nv_bfloat16), 4, 4);
    constexpr int N_STRIDE_BYTES = get_min_stride_bytes(CTA_N_TILE * sizeof(float), 4, 8);

    static_assert(K_STRIDE_BYTES > 0 && N_STRIDE_BYTES > 0, "Invalid shared memory stride");
    static_assert(K_STRIDE_BYTES % 16 == 0 && N_STRIDE_BYTES % 16 == 0, "Invalid WMMA stride alignment");

    constexpr int K_STRIDE = K_STRIDE_BYTES / sizeof(__nv_bfloat16);
    constexpr int N_STRIDE = N_STRIDE_BYTES / sizeof(float);
    constexpr int K_PADDING = K_STRIDE - K_TILE;
    constexpr int M_TILES = M_TILE / WMMA_M;
    constexpr int N_TILES = N_TILE / WMMA_N;

    static_assert(M_TILE > 0 && K_TILE > 0 && N_TILE > 0, "Invalid tile size");
    static_assert((M_TILE % WMMA_M == 0) && (K_TILE % WMMA_K == 0) && (N_TILE % WMMA_N == 0), "Invalid M_TILE/K_TILE/N_TILE");
    static_assert(PP_STAGE >= 2 && PP_STAGE <= 8, "Invalid PP_STAGE");

    // A/B_down tile in shared memory; multi-stage buffering.
    struct SharedAB {
        __nv_bfloat16 sA[PP_STAGE][M_TILE][K_STRIDE];
        MXFP4WeightTile<CTA_N_TILE, K_TILE, K_STRIDE, PP_STAGE> sD;
    };

    union SharedStorage {
        SharedAB ab;
        // Temporary output tile for converting FP32 accumulators to BF16.
        float sC[M_TILE][N_STRIDE]; // 由于wmma需要写smem, 因此smem的布局也需要考虑bank conflict
    };

    static_assert(sizeof(SharedStorage) <= 48 * 1024, "Static shared memory exceeds 48 KiB");

    int tid = threadIdx.x;
    int warpid = tid >> 5;

    size_t K = intermediate, N = hidden_dim;
    size_t n0 = static_cast<size_t>(blockIdx.y) * CTA_N_TILE;
    size_t m0 = static_cast<size_t>(blockIdx.x) * M_TILE;

    __shared__ __align__(32) SharedStorage smem;

    // A Fragments.
    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, __nv_bfloat16, wmma::row_major> a_frag[M_TILES];

    // B Fragments (B_down).
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, __nv_bfloat16, wmma::col_major> d_frag[N_TILES];

    // C Fragments (C_down); FP32 Accumulators.
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> down_acc[M_TILES][N_TILES];

    #pragma unroll
    for (int i = 0; i < M_TILES; ++i) {
        #pragma unroll
        for (int j = 0; j < N_TILES; ++j) {
            wmma::fill_fragment(down_acc[i][j], 0.0f);
        }
    }

    // K dimension: ceil(K / K_TILE) iterations.
    size_t num_iters = (K + K_TILE - 1) / K_TILE;

    // ------------------------------ Prologue ------------------------------
    // Prefetch the first PP_STAGE - 1 tiles.
    for (int stage = 0; stage < PP_STAGE - 1 && static_cast<size_t>(stage) < num_iters; ++stage) {
        size_t k0 = static_cast<size_t>(stage) * K_TILE;

        cooperative_load_2d<__nv_bfloat16, 16>( // Load A
            &smem.ab.sA[stage][0][0], X,
            M, K, m0, k0,
            M_TILE, K_TILE, K_PADDING
        );
        load_mxfp4_tile(smem.ab.sD, stage, down, down_scale, N, K, n0, k0);

        commit_group();
    }

    // Wait until the first tile is ready.
    if (num_iters < PP_STAGE - 1) wait_group<0>();
    else wait_group<PP_STAGE - 2>();
    __syncthreads();

    // ------------------------------ Mainloop ------------------------------
    // Mainloop: PP_STAGE-stage pipeline.
    for (size_t iter = 0; iter < num_iters; ++iter) {
        int curr = static_cast<int>(iter % PP_STAGE);
        size_t prefetch_iter = iter + PP_STAGE - 1;
        int next = static_cast<int>(prefetch_iter % PP_STAGE);

        // Stage 1: Prefetch the NEXT tile asynchronously.
        if (prefetch_iter < num_iters) {
            size_t next_k0 = prefetch_iter * K_TILE;

            cooperative_load_2d<__nv_bfloat16, 16>(
                &smem.ab.sA[next][0][0], X,
                M, K, m0, next_k0,
                M_TILE, K_TILE, K_PADDING
            );
            load_mxfp4_tile(smem.ab.sD, next, down, down_scale, N, K, n0, next_k0);

            commit_group();
        }

        // Stage 2: Dequantize CURRENT weights into warp-private rows of shared memory.
        decode_mxfp4_tile<N_TILE>(smem.ab.sD, curr, warpid, tid & 31);
        __syncwarp();

        // Stage 3: Load CURRENT BF16 fragments.
        #pragma unroll
        for (int k = 0; k < K_TILE; k += WMMA_K) {

            // Load B_down Fragments.
            #pragma unroll
            for (int j = 0; j < N_TILES; ++j) {
                int row = warpid * N_TILE + j * WMMA_N;
                wmma::load_matrix_sync(d_frag[j], &smem.ab.sD.sB[row][k], K_STRIDE);
            }

            // Load A Fragments.
            #pragma unroll
            for (int i = 0; i < M_TILES; ++i) {
                wmma::load_matrix_sync(a_frag[i], &smem.ab.sA[curr][i * WMMA_M][k], K_STRIDE);
            }

            // Stage 4: Tensor Core MMA.
            #pragma unroll
            for (int i = 0; i < M_TILES; ++i) {
                #pragma unroll
                for (int j = 0; j < N_TILES; ++j) {
                    wmma::mma_sync(down_acc[i][j], a_frag[i], d_frag[j], down_acc[i][j]);
                }
            }
        }

        // Stage 5: Wait for the NEXT tile and protect the single-buffered sB.
        if (iter + 1 < num_iters) {
            if (prefetch_iter < num_iters) wait_group<PP_STAGE - 2>();
            else wait_group<0>();
            __syncthreads();
        }
    }
    __syncthreads();

    // ------------------------------ Epilogue ------------------------------
    // Stage 1: Store FP32 accumulators to shared memory.
    #pragma unroll
    for (int i = 0; i < M_TILES; ++i) {
        #pragma unroll
        for (int j = 0; j < N_TILES; ++j) {
            int row = i * WMMA_M;
            int col = warpid * N_TILE + j * WMMA_N;
            wmma::store_matrix_sync(&smem.sC[row][col], down_acc[i][j], N_STRIDE, wmma::mem_row_major);
        }
    }
    __syncthreads();

    // Stage 2: Convert FP32 output to BF16.
    // All threads in the CTA cooperatively store the output tile.
    #pragma unroll
    for (int idx = tid; idx < M_TILE * CTA_N_TILE; idx += MLP_TCORE_THREADS) {
        int _m = idx / CTA_N_TILE;
        int _n = idx % CTA_N_TILE;
        size_t m = m0 + _m;
        size_t n = n0 + _n;
        if (m < M && n < N) {
            O[m * N + n] = __float2bfloat16_rn(smem.sC[_m][_n]);
        }
    }
}


/************************************ Launchers *********************************/
template <typename T, int VEC_SIZE>
void launch_mlp_mxfp4_ccore_typed(
    const T* X,                   // [M, hidden_dim]
    const uint8_t* gate,         // [intermediate, hidden_dim / 2]
    const uint8_t* gate_scale,   // [intermediate, hidden_dim / 32]
    const uint8_t* up,           // [intermediate, hidden_dim / 2]
    const uint8_t* up_scale,     // [intermediate, hidden_dim / 32]
    const uint8_t* down,         // [hidden_dim, intermediate / 2]
    const uint8_t* down_scale,   // [hidden_dim, intermediate / 32]
    size_t M,
    size_t hidden_dim,
    size_t intermediate,
    T* tmp,                      // [M, intermediate]
    T* O                         // [M, hidden_dim]
) {
    if (hidden_dim % 32 != 0 || intermediate % 32 != 0) {
        throw std::runtime_error("Invalid MXFP4 MLP dimensions");
    }

    const dim3 block_dim(MLP_THREADS);
    const dim3 grid_dim_stage1((intermediate + MLP_NUM_WARPS - 1) / MLP_NUM_WARPS, M);
    const dim3 grid_dim_stage2((hidden_dim + MLP_NUM_WARPS - 1) / MLP_NUM_WARPS, M);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    mlp_stage1_mxfp4_ccore<T, VEC_SIZE><<<grid_dim_stage1, block_dim, 0, stream>>>(X, gate, gate_scale, up, up_scale, hidden_dim, intermediate, tmp);
    CUDA_CHECK(cudaGetLastError());
    mlp_stage2_mxfp4_ccore<T, VEC_SIZE><<<grid_dim_stage2, block_dim, 0, stream>>>(tmp, down, down_scale, hidden_dim, intermediate, O);
    CUDA_CHECK(cudaGetLastError());
}




template <int M_TILE, int K_TILE, int N_TILE, int PP_STAGE>
void launch_mlp_mxfp4_tcore_typed(
    const __nv_bfloat16* X,
    const uint8_t* gate, const uint8_t* gate_scale,
    const uint8_t* up, const uint8_t* up_scale,
    const uint8_t* down, const uint8_t* down_scale,
    size_t M, size_t hidden_dim, size_t intermediate,
    __nv_bfloat16* tmp, __nv_bfloat16* O
) {
    constexpr int CTA_N_TILE = MLP_TCORE_NUM_WARPS * N_TILE;
    if (hidden_dim > 65535ULL * CTA_N_TILE || intermediate > 65535ULL * CTA_N_TILE) {
        throw std::runtime_error("MXFP4 MLP exceeds the TCore grid.y limit");
    }

    const dim3 block_dim(MLP_TCORE_THREADS);
    const dim3 grid_dim_stage1((M + M_TILE - 1) / M_TILE, (intermediate + CTA_N_TILE - 1) / CTA_N_TILE);
    const dim3 grid_dim_stage2((M + M_TILE - 1) / M_TILE, (hidden_dim + CTA_N_TILE - 1) / CTA_N_TILE);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    // Both TCore stages take dimensions in (M, K, N) order.
    mlp_stage1_mxfp4_tcore<M_TILE, K_TILE, N_TILE, PP_STAGE><<<grid_dim_stage1, block_dim, 0, stream>>>(X, gate, gate_scale, up, up_scale, M, hidden_dim, intermediate, tmp);
    CUDA_CHECK(cudaGetLastError());
    mlp_stage2_mxfp4_tcore<M_TILE, K_TILE, N_TILE, PP_STAGE><<<grid_dim_stage2, block_dim, 0, stream>>>(tmp, down, down_scale, M, intermediate, hidden_dim, O);
    CUDA_CHECK(cudaGetLastError());
}







extern "C" void mlp_forward_mxfp4_cuda(
    const void* X,
    const void* gate, const void* gate_scale,
    const void* up, const void* up_scale,
    const void* down, const void* down_scale,
    size_t M, size_t hidden_dim, size_t intermediate,
    void* tmp, void* O, int dtype_code
) {
    if (M == 0 || M > 65535 || hidden_dim == 0 || intermediate == 0 || hidden_dim % 32 != 0 || intermediate % 32 != 0) {
        throw std::runtime_error("MXFP4 MLP requires 1 <= M <= 65535 and positive dimensions divisible by 32");
    }
    if (dtype_code != 0 && dtype_code != 1) throw std::runtime_error("MXFP4 MLP expects FP16 or BF16 activations");

    // CCore uses float4 and uint32_t. TCore uses 16-byte cp.async for X and packed weights.
    const auto aligned = [](const void* p, int a) { return reinterpret_cast<std::uintptr_t>(p) % a == 0; };
    const int weight_alignment = (dtype_code == 1 && M > 6) ? 16 : 4;
    if (!aligned(X, 16) || !aligned(tmp, 16) || !aligned(gate, weight_alignment) ||
        !aligned(up, weight_alignment) || !aligned(down, weight_alignment)) {
        throw std::runtime_error("Misaligned MXFP4 MLP activation or packed weight pointer");
    }

    const auto* G = static_cast<const uint8_t*>(gate);
    const auto* Gs = static_cast<const uint8_t*>(gate_scale);
    const auto* U = static_cast<const uint8_t*>(up);
    const auto* Us = static_cast<const uint8_t*>(up_scale);
    const auto* D = static_cast<const uint8_t*>(down);
    const auto* Ds = static_cast<const uint8_t*>(down_scale);

    if (dtype_code == 0) { // Preserve the original FP16 path.
        launch_mlp_mxfp4_ccore_typed<half, 8>(static_cast<const half*>(X), G, Gs, U, Us, D, Ds, M, hidden_dim, intermediate, static_cast<half*>(tmp), static_cast<half*>(O));
        return;
    }

    const auto* x = static_cast<const __nv_bfloat16*>(X);
    auto* y = static_cast<__nv_bfloat16*>(tmp);
    auto* out = static_cast<__nv_bfloat16*>(O);

    // Initial thresholds inherited from the BF16 MLP. Tune separately for MXFP4.
    if (M <= 6) {
        launch_mlp_mxfp4_ccore_typed<__nv_bfloat16, 8>(x, G, Gs, U, Us, D, Ds, M, hidden_dim, intermediate, y, out);
    }
    else if (M <= 16) {
        launch_mlp_mxfp4_tcore_typed<16, 64, 16, 2>(x, G, Gs, U, Us, D, Ds, M, hidden_dim, intermediate, y, out);
    }
    else {
        launch_mlp_mxfp4_tcore_typed<32, 64, 16, 2>(x, G, Gs, U, Us, D, Ds, M, hidden_dim, intermediate, y, out);
    }
}
