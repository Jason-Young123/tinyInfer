#include "utils.cuh"
#include "cpasync.cuh"
#include <mma.h>
#include <cuda_bf16.h>

using namespace nvcuda;

// CUDA Core configuration.
constexpr int MLP_CCORE_THREADS = 256;
constexpr int MLP_CCORE_NUM_WARPS = MLP_CCORE_THREADS / 32;

// Tensor Core configuration.
constexpr int MLP_TCORE_THREADS = 128;
constexpr int MLP_TCORE_NUM_WARPS = MLP_TCORE_THREADS / 32;

// WMMA_* 为固定参数
constexpr int WMMA_M = 16;
constexpr int WMMA_N = 16;
constexpr int WMMA_K = 16;




/************************************ version1: ccore without pipeline (naive), for small M *********************************/
//stage1: O = silu(x @ gate) * (x @ up); gridDim = [intermediate, N]
template <typename T, int VEC_SIZE>
__global__ void mlp_stage1_ccore_noPP(
    const T* __restrict__ X,     // [N, hidden_dim]
    const T* __restrict__ gate,  // [intermediate, hidden_dim]
    const T* __restrict__ up,    // [intermediate, hidden_dim]
    size_t hidden_dim,
    size_t intermediate,
    T* __restrict__ O            // [N, intermediate]
) {
    static_assert(sizeof(T) * VEC_SIZE == 16);

    int tid = threadIdx.x;
    int bidx = blockIdx.x, bidy = blockIdx.y;
    int warpid = tid >> 5;
    int laneid = tid & 31;

    float sum_x_gate = float(0), sum_x_up = float(0);
    size_t base1 = static_cast<size_t>(bidy) * hidden_dim;
    size_t base2 = (static_cast<size_t>(bidx) * MLP_CCORE_NUM_WARPS + warpid) * hidden_dim;
    const float4* X4 = reinterpret_cast<const float4*>(X + base1);
    const float4* G4 = reinterpret_cast<const float4*>(gate + base2);
    const float4* U4 = reinterpret_cast<const float4*>(up + base2);
    size_t num_vec = hidden_dim / VEC_SIZE;

    for(size_t vec_idx = laneid; vec_idx < num_vec; vec_idx += warpSize) {
        float4 x_tmp = X4[vec_idx];
        float4 gate_tmp = G4[vec_idx];
        float4 up_tmp = U4[vec_idx];
        const T* x_ptr = reinterpret_cast<const T*>(&x_tmp);
        const T* gate_ptr = reinterpret_cast<const T*>(&gate_tmp);
        const T* up_ptr = reinterpret_cast<const T*>(&up_tmp);

        #pragma unroll
        for (int j = 0; j < VEC_SIZE; ++j) {
            float x = to_float(x_ptr[j]);
            sum_x_gate = fmaf(x, to_float(gate_ptr[j]), sum_x_gate);
            sum_x_up = fmaf(x, to_float(up_ptr[j]), sum_x_up);
        }
    }
    sum_x_gate = warp_reduce_sum<float>(sum_x_gate); // 一级规约
    sum_x_up = warp_reduce_sum<float>(sum_x_up);

    if(laneid == 0) {
        O[bidy * intermediate + (bidx * MLP_CCORE_NUM_WARPS + warpid)] = from_float<T>(silu_f(sum_x_gate) * sum_x_up);
    }
}


//stage2: O = x @ down; gridDim = [hidden_dim, N]
template <typename T, int VEC_SIZE>
__global__ void mlp_stage2_ccore_noPP(
    const T* __restrict__ X,     // [N, intermediate]
    const T* __restrict__ down,  // [hidden_dim, intermediate]
    size_t hidden_dim,
    size_t intermediate,
    T* __restrict__ O            // [N, hidden_dim]
) {
    static_assert(sizeof(T) * VEC_SIZE == 16);

    int tid = threadIdx.x;
    int bidx = blockIdx.x, bidy = blockIdx.y;
    int warpid = tid >> 5;
    int laneid = tid & 31;

    float sum_x_down = float(0);
    size_t out_idx = static_cast<size_t>(bidx) * MLP_CCORE_NUM_WARPS + warpid;
    if(out_idx >= hidden_dim) {
        return; 
    }
    size_t base1 = static_cast<size_t>(bidy) * intermediate;
    size_t base2 = out_idx * intermediate;
    const float4* X4 = reinterpret_cast<const float4*>(X + base1);
    const float4* D4 = reinterpret_cast<const float4*>(down + base2);
    size_t num_vec = intermediate / VEC_SIZE;

    for(size_t vec_idx = laneid; vec_idx < num_vec; vec_idx += warpSize) {
        float4 x_tmp = X4[vec_idx];
        float4 down_tmp = D4[vec_idx];
        const T* x_ptr = reinterpret_cast<const T*>(&x_tmp);
        const T* down_ptr = reinterpret_cast<const T*>(&down_tmp);

        #pragma unroll
        for (int j = 0; j < VEC_SIZE; ++j) {
            sum_x_down = fmaf(to_float(x_ptr[j]), to_float(down_ptr[j]), sum_x_down);
        }
    }
    sum_x_down = warp_reduce_sum<float>(sum_x_down);
    
    if(laneid == 0) {
        O[bidy * hidden_dim + out_idx] = from_float<T>(sum_x_down);
    }
}




/************************************ version2: ccore with pipeline, for small M *********************************/
// 针对小 M (M <= 8) 时效率较高; 默认采用两级PP(测试标明增大PP_STAGE没有优势)
template <typename T, int VEC_SIZE>
__global__ void mlp_stage1_ccore(
    const T* __restrict__ X,     // [N, hidden_dim]
    const T* __restrict__ gate,  // [intermediate, hidden_dim]
    const T* __restrict__ up,    // [intermediate, hidden_dim]
    size_t hidden_dim,
    size_t intermediate,
    T* __restrict__ O            // [N, intermediate]
) {
    static_assert(sizeof(T) * VEC_SIZE == 16);

    int tid = threadIdx.x;
    int bidx = blockIdx.x, bidy = blockIdx.y;
    int warpid = tid >> 5;
    int laneid = tid & 31;

    float sum_x_gate = float(0), sum_x_up = float(0);
    size_t out_idx = static_cast<size_t>(bidx) * MLP_CCORE_NUM_WARPS + warpid;
    if(out_idx >= intermediate) {
        return;
    }
    size_t base1 = static_cast<size_t>(bidy) * hidden_dim;
    size_t base2 = out_idx * hidden_dim;
    const float4* X4 = reinterpret_cast<const float4*>(X + base1);
    const float4* G4 = reinterpret_cast<const float4*>(gate + base2);
    const float4* U4 = reinterpret_cast<const float4*>(up + base2);
    size_t num_vec = hidden_dim / VEC_SIZE;

    
    // prologue: PP_STAGE - 1 轮预取
    float4 zero = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 x0 = zero, g0 = zero, u0 = zero;
    size_t idx0 = laneid;
    if(idx0 < num_vec) {
        x0 = X4[idx0]; g0 = G4[idx0]; u0 = U4[idx0];
    }
    size_t num_iters = (num_vec + warpSize - 1) / warpSize;

    // Steady State
    for(size_t iter = 1; iter < num_iters; ++iter) {
        size_t idx = laneid + iter * warpSize;

        // Load next batch
        float4 x1 = zero, g1 = zero, u1 = zero;
        if(idx < num_vec) {
            x1 = X4[idx]; g1 = G4[idx]; u1 = U4[idx];
        }

        // Compute current batch
        const T* xptr = reinterpret_cast<const T*>(&x0);
        const T* gptr = reinterpret_cast<const T*>(&g0);
        const T* uptr = reinterpret_cast<const T*>(&u0);
        #pragma unroll
        for(int j = 0; j < VEC_SIZE; ++j) {
            float x = to_float(xptr[j]);
            sum_x_gate = fmaf(x, to_float(gptr[j]), sum_x_gate);
            sum_x_up = fmaf(x, to_float(uptr[j]), sum_x_up);
        }

        // Rotate buffers
        x0 = x1; g0 = g1; u0 = u1;
    }

    // Epilogue
    const T* xptr = reinterpret_cast<const T*>(&x0);
    const T* gptr = reinterpret_cast<const T*>(&g0);
    const T* uptr = reinterpret_cast<const T*>(&u0);
    #pragma unroll
    for(int j = 0; j < VEC_SIZE; ++j) {
        float x = to_float(xptr[j]);
        sum_x_gate = fmaf(x, to_float(gptr[j]), sum_x_gate);
        sum_x_up = fmaf(x, to_float(uptr[j]), sum_x_up);
    }

    sum_x_gate = warp_reduce_sum<float>(sum_x_gate); // 一级规约
    sum_x_up = warp_reduce_sum<float>(sum_x_up);

    if(laneid == 0) {
        O[bidy * intermediate + out_idx] = from_float<T>(silu_f(sum_x_gate) * sum_x_up);
    }
}


// PP_STAGE = 2; 假设intermediate是VEC_SIZE的整数倍
template <typename T, int VEC_SIZE>
__global__ void mlp_stage2_ccore(
    const T* __restrict__ X,     // [N, intermediate]
    const T* __restrict__ down,  // [hidden_dim, intermediate]
    size_t hidden_dim,
    size_t intermediate,
    T* __restrict__ O           // [N, hidden_dim]
) {
    static_assert(sizeof(T) * VEC_SIZE == 16);

    int tid = threadIdx.x;
    int bidx = blockIdx.x, bidy = blockIdx.y;
    int warpid = tid >> 5;
    int laneid = tid & 31;

    float sum_x_down = float(0);
    size_t out_idx = static_cast<size_t>(bidx) * MLP_CCORE_NUM_WARPS + warpid;
    if(out_idx >= hidden_dim) {
        return;
    }
    size_t base1 = static_cast<size_t>(bidy) * intermediate;
    size_t base2 = out_idx * intermediate;
    const float4* X4 = reinterpret_cast<const float4*>(X + base1);
    const float4* D4 = reinterpret_cast<const float4*>(down + base2);
    size_t num_vec = intermediate / VEC_SIZE;

    // prologue: PP_STAGE - 1 轮预取
    float4 zero = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 x0 = zero, d0 = zero;
    size_t idx0 = laneid;
    if(idx0 < num_vec) {
        x0 = X4[idx0]; d0 = D4[idx0];
    }
    size_t num_iters = (num_vec + warpSize - 1) / warpSize;

    // Steady State
    for(size_t iter = 1; iter < num_iters; ++iter) {
        size_t idx = laneid + iter * warpSize;

        // Load next batch
        float4 x1 = zero, d1 = zero;
        if(idx < num_vec) {
            x1 = X4[idx]; d1 = D4[idx];
        }

        // Compute current batch
        const T* xptr = reinterpret_cast<const T*>(&x0);
        const T* dptr = reinterpret_cast<const T*>(&d0);
        #pragma unroll
        for(int j = 0; j < VEC_SIZE; ++j) {
            sum_x_down = fmaf(to_float(xptr[j]), to_float(dptr[j]), sum_x_down);
        }

        // Rotate buffers
        x0 = x1; d0 = d1;
    }

    // Epilogue
    const T* xptr = reinterpret_cast<const T*>(&x0);
    const T* dptr = reinterpret_cast<const T*>(&d0);
    #pragma unroll
    for(int j = 0; j < VEC_SIZE; ++j) {
        sum_x_down = fmaf(to_float(xptr[j]), to_float(dptr[j]), sum_x_down);
    }

    sum_x_down = warp_reduce_sum<float>(sum_x_down);

    if(laneid == 0) {
        O[bidy * hidden_dim + out_idx] = from_float<T>(sum_x_down);
    }
}






/************************************ version3: tcore with pipeline and wmma, for large M *********************************/
// O = silu(X @ gate.T) * (X @ up.T)
// One Warp computes one (M_TILE x N_TILE) output tile.
// One CTA contains 4 Warps, producing a M_TILE x (4 * N_TILE) output tile.
// Gate Projection and Up Projection share the same A tile.
template <int M_TILE, int K_TILE, int N_TILE, int PP_STAGE>
__global__ void mlp_stage1_tcore(
    const __nv_bfloat16* __restrict__ X,     // [M, hidden_dim]; A
    const __nv_bfloat16* __restrict__ gate,  // [intermediate, hidden_dim]; B_gate
    const __nv_bfloat16* __restrict__ up,    // [intermediate, hidden_dim]; B_up
    size_t M,                                // M
    size_t hidden_dim,                       // K
    size_t intermediate,                     // N
    __nv_bfloat16* __restrict__ O            // [M, intermediate]
) {
    // Compile-time parameters, 由cpu在编译期计算得到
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
        __nv_bfloat16 sG[PP_STAGE][CTA_N_TILE][K_STRIDE];
        __nv_bfloat16 sU[PP_STAGE][CTA_N_TILE][K_STRIDE];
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
        cooperative_load_2d<__nv_bfloat16, 16>( // Load B_gate
            &smem.ab.sG[stage][0][0], gate,
            N, K, n0, k0,
            CTA_N_TILE, K_TILE, K_PADDING
        );
        cooperative_load_2d<__nv_bfloat16, 16>( // Load B_up
            &smem.ab.sU[stage][0][0], up,
            N, K, n0, k0,
            CTA_N_TILE, K_TILE, K_PADDING
        );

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
            cooperative_load_2d<__nv_bfloat16, 16>(
                &smem.ab.sG[next][0][0], gate,
                N, K, n0, next_k0,
                CTA_N_TILE, K_TILE, K_PADDING
            );
            cooperative_load_2d<__nv_bfloat16, 16>(
                &smem.ab.sU[next][0][0], up,
                N, K, n0, next_k0,
                CTA_N_TILE, K_TILE, K_PADDING
            );

            commit_group();
        }

        // Stage 2: Load CURRENT tile and perform Tensor Core MMA.
        #pragma unroll
        for (int k = 0; k < K_TILE; k += WMMA_K) {

            // Load B_gate and B_up Fragments.
            #pragma unroll
            for (int j = 0; j < N_TILES; ++j) {
                int row = warpid * N_TILE + j * WMMA_N;
                wmma::load_matrix_sync(g_frag[j], &smem.ab.sG[curr][row][k], K_STRIDE);
                wmma::load_matrix_sync(u_frag[j], &smem.ab.sU[curr][row][k], K_STRIDE);
            }

            // Load A Fragments.
            #pragma unroll
            for (int i = 0; i < M_TILES; ++i) {
                wmma::load_matrix_sync(a_frag[i], &smem.ab.sA[curr][i * WMMA_M][k], K_STRIDE);
            }

            // Stage 3: Tensor Core MMA.
            #pragma unroll
            for (int i = 0; i < M_TILES; ++i) {
                #pragma unroll
                for (int j = 0; j < N_TILES; ++j) {
                    wmma::mma_sync(gate_acc[i][j], a_frag[i], g_frag[j], gate_acc[i][j]);
                    wmma::mma_sync(up_acc[i][j], a_frag[i], u_frag[j], up_acc[i][j]);
                }
            }
        }

        // Stage 4: Wait for the NEXT tile.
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


// O = X @ down.T
// One Warp computes one (M_TILE x N_TILE) output tile.
// One CTA contains 4 Warps, producing a M_TILE x (4 * N_TILE) output tile.
template <int M_TILE, int K_TILE, int N_TILE, int PP_STAGE>
__global__ void mlp_stage2_tcore(
    const __nv_bfloat16* __restrict__ X,     // [M, intermediate]; A
    const __nv_bfloat16* __restrict__ down,  // [hidden_dim, intermediate]; B_down
    size_t M,                                // M
    size_t intermediate,                     // K
    size_t hidden_dim,                       // N
    __nv_bfloat16* __restrict__ O            // [M, hidden_dim]
) {
    // Compile-time parameters, 由cpu在编译期计算得到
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
        __nv_bfloat16 sD[PP_STAGE][CTA_N_TILE][K_STRIDE];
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
        cooperative_load_2d<__nv_bfloat16, 16>( // Load B_down
            &smem.ab.sD[stage][0][0], down,
            N, K, n0, k0,
            CTA_N_TILE, K_TILE, K_PADDING
        );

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
            cooperative_load_2d<__nv_bfloat16, 16>(
                &smem.ab.sD[next][0][0], down,
                N, K, n0, next_k0,
                CTA_N_TILE, K_TILE, K_PADDING
            );

            commit_group();
        }

        // Stage 2: Load CURRENT tile and perform Tensor Core MMA.
        #pragma unroll
        for (int k = 0; k < K_TILE; k += WMMA_K) {

            // Load B_down Fragments.
            #pragma unroll
            for (int j = 0; j < N_TILES; ++j) {
                int row = warpid * N_TILE + j * WMMA_N;
                wmma::load_matrix_sync(d_frag[j], &smem.ab.sD[curr][row][k], K_STRIDE);
            }

            // Load A Fragments.
            #pragma unroll
            for (int i = 0; i < M_TILES; ++i) {
                wmma::load_matrix_sync(a_frag[i], &smem.ab.sA[curr][i * WMMA_M][k], K_STRIDE);
            }

            // Stage 3: Tensor Core MMA.
            #pragma unroll
            for (int i = 0; i < M_TILES; ++i) {
                #pragma unroll
                for (int j = 0; j < N_TILES; ++j) {
                    wmma::mma_sync(down_acc[i][j], a_frag[i], d_frag[j], down_acc[i][j]);
                }
            }
        }

        // Stage 4: Wait for the NEXT tile.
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





template <typename T, int VEC_SIZE>
void launch_mlp_ccore_typed(
    const T* X,     // [N, hidden_dim]
    const T* gate,  // [intermediate, hidden_dim]
    const T* up,    // [intermediate, hidden_dim]
    const T* down,  // [hidden_dim, intermediate]
    size_t N,
    size_t hidden_dim,
    size_t intermediate,
    T* tmp,         // [N, intermediate]
    T* O            // [N, hidden_dim]
) {
    if (hidden_dim % VEC_SIZE != 0 || intermediate % VEC_SIZE != 0) {//启用向量加载需要满足尺寸为VEC_SIZE的整数倍
        throw std::runtime_error("Invalid MLP dimensions");
    }
    const dim3 block_dim(MLP_CCORE_THREADS);
    const dim3 grid_dim_stage1((intermediate + MLP_CCORE_NUM_WARPS - 1) / MLP_CCORE_NUM_WARPS , N);
    const dim3 grid_dim_stage2((hidden_dim + MLP_CCORE_NUM_WARPS - 1) / MLP_CCORE_NUM_WARPS, N);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    mlp_stage1_ccore<T, VEC_SIZE><<<grid_dim_stage1, block_dim, 0, stream>>>(X, gate, up, hidden_dim, intermediate, tmp);
    CUDA_CHECK(cudaGetLastError());
    mlp_stage2_ccore<T, VEC_SIZE><<<grid_dim_stage2, block_dim, 0, stream>>>(tmp, down, hidden_dim, intermediate, O);
    CUDA_CHECK(cudaGetLastError());
}




template <int M_TILE = 16, int K_TILE = 64, int N_TILE = 16, int PP_STAGE = 2>
void launch_mlp_tcore_typed(
    const __nv_bfloat16* X,     // [M, hidden_dim]
    const __nv_bfloat16* gate,  // [intermediate, hidden_dim]
    const __nv_bfloat16* up,    // [intermediate, hidden_dim]
    const __nv_bfloat16* down,  // [hidden_dim, intermediate]
    size_t M,
    size_t hidden_dim,
    size_t intermediate,
    __nv_bfloat16* tmp,         // [M, intermediate]
    __nv_bfloat16* O            // [M, hidden_dim]
) {
    if (hidden_dim % 8 != 0 || intermediate % 8 != 0) { // cp.async要求BF16矩阵的行跨度为16-byte的整数倍
        throw std::runtime_error("MLP TCore requires hidden_dim and intermediate to be multiples of 8");
    }

    constexpr int CTA_N_TILE = MLP_TCORE_NUM_WARPS * N_TILE;

    const dim3 block_dim(MLP_TCORE_THREADS);
    const dim3 grid_dim_stage1((M + M_TILE - 1) / M_TILE, (intermediate + CTA_N_TILE - 1) / CTA_N_TILE);
    const dim3 grid_dim_stage2((M + M_TILE - 1) / M_TILE, (hidden_dim + CTA_N_TILE - 1) / CTA_N_TILE);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    // Stage 1: tmp = silu(X @ gate.T) * (X @ up.T)
    mlp_stage1_tcore<M_TILE, K_TILE, N_TILE, PP_STAGE><<<grid_dim_stage1, block_dim, 0, stream>>>(X, gate, up, M, hidden_dim, intermediate, tmp);
    CUDA_CHECK(cudaGetLastError());

    // Stage 2: O = tmp @ down.T
    mlp_stage2_tcore<M_TILE, K_TILE, N_TILE, PP_STAGE><<<grid_dim_stage2, block_dim, 0, stream>>>(tmp, down, M, intermediate, hidden_dim, O);
    CUDA_CHECK(cudaGetLastError());
}









extern "C" void mlp_forward_cuda(
    const void* X,     // [M, hidden_dim]
    const void* gate,  // [intermediate, hidden_dim]
    const void* up,    // [intermediate, hidden_dim]
    const void* down,  // [hidden_dim, intermediate]
    size_t M,
    size_t hidden_dim,
    size_t intermediate,
    void* tmp,         // [M, intermediate]
    void* O,           // [M, hidden_dim]
    int dtype_code
) {
    if (dtype_code != 1) { // 由于在 large M 条件下需要走 tcore, 因此当前仅支持 bf16
        throw std::runtime_error("MLP currently supports BF16 only");
    }

    const auto* X_ptr = static_cast<const __nv_bfloat16*>(X);
    const auto* gate_ptr = static_cast<const __nv_bfloat16*>(gate);
    const auto* up_ptr = static_cast<const __nv_bfloat16*>(up);
    const auto* down_ptr = static_cast<const __nv_bfloat16*>(down);
    auto* tmp_ptr = static_cast<__nv_bfloat16*>(tmp);
    auto* O_ptr = static_cast<__nv_bfloat16*>(O);

    if (M <= 6) { // CUDA Core: GEMV with register-level pipelining.
        launch_mlp_ccore_typed<__nv_bfloat16, 8>(
            X_ptr, gate_ptr, up_ptr, down_ptr,
            M, hidden_dim, intermediate, tmp_ptr, O_ptr
        );
    }
    else if (M <= 16) { // Tensor Core: M16K64N16, PP_STAGE = 2.
        launch_mlp_tcore_typed<16, 64, 16, 2>(
            X_ptr, gate_ptr, up_ptr, down_ptr,
            M, hidden_dim, intermediate, tmp_ptr, O_ptr
        );
    }
    else { // Tensor Core: M32K64N16, PP_STAGE = 2.
        launch_mlp_tcore_typed<32, 64, 16, 2>(
            X_ptr, gate_ptr, up_ptr, down_ptr,
            M, hidden_dim, intermediate, tmp_ptr, O_ptr
        );
    }
}