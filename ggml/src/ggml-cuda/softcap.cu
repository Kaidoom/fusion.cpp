#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "softcap.cuh"

#include <type_traits>

template<bool relu_sqr, typename dst_t = float>
static __global__ void softcap_f32(const float * x, dst_t * dst, const float scale, const float softcap, const int k) {
    ggml_cuda_pdl_lc();
    const int i = blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    ggml_cuda_pdl_sync();
    float v = tanhf(scale * x[i]) * softcap;
    if constexpr (relu_sqr) {
        v = fmaxf(v, 0.0f);
        v *= v;
    }
    if constexpr (std::is_same_v<dst_t, block_q8_1>) {
        // Match quantize_q8_1, including the sum of the rounded codes.
        static_assert(CUDA_SOFTCAP_BLOCK_SIZE % QK8_1 == 0);
        const float amax = warp_reduce_max<QK8_1>(fabsf(v));
        const float d = amax / 127.0f;
        const int8_t q = amax == 0.0f ? 0 : roundf(v / d);
        const int sum = warp_reduce_sum<QK8_1, true>((int) q);
        block_q8_1 & b = dst[i / QK8_1];
        b.qs[i % QK8_1] = q;
        if (i % QK8_1 == 0) {
            b.ds = make_half2(d, d * sum);
        }
    } else {
        dst[i] = v;
    }
}

static void softcap_f32_cuda(const float * x, float * dst, const float scale, const float softcap, const int k, const bool relu_sqr, cudaStream_t stream) {
    const int num_blocks = (k + CUDA_SOFTCAP_BLOCK_SIZE - 1) / CUDA_SOFTCAP_BLOCK_SIZE;
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(num_blocks, CUDA_SOFTCAP_BLOCK_SIZE, 0, stream);
    const auto kernel = relu_sqr ? softcap_f32<true> : softcap_f32<false>;
    ggml_cuda_kernel_launch(kernel, launch_params, x, dst, scale, softcap, k);
}

// Fuse the two scales and tanh, optionally followed by squared ReLU.
void ggml_cuda_op_softcap(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * src,
                          ggml_tensor * sqr, block_q8_1 * packed) {
    const ggml_tensor * src0 = src->src[0];
    const float * src0_d = (const float *)src0->data;
    float * dst_d = (float *)(sqr ? sqr : dst)->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);
    GGML_ASSERT(!sqr || sqr->type == GGML_TYPE_F32);

    float scale;
    float softcap;
    memcpy(&scale,   (float *) src->op_params + 0, sizeof(float));
    memcpy(&softcap, (float *) dst->op_params + 0, sizeof(float));

    if (packed) {
        const int n = ggml_nelements(src0);
        GGML_ASSERT(sqr && src0->ne[0] % MATRIX_ROW_PADDING == 0);
        const ggml_cuda_kernel_launch_params params(n / CUDA_SOFTCAP_BLOCK_SIZE, CUDA_SOFTCAP_BLOCK_SIZE, 0, stream);
        ggml_cuda_kernel_launch(softcap_f32<true, block_q8_1>, params, src0_d, packed, scale, softcap, n);
        return;
    }
    softcap_f32_cuda(src0_d, dst_d, scale, softcap, ggml_nelements(src0), sqr != nullptr, stream);
}
