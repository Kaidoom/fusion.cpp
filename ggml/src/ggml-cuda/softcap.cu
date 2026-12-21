#include "common-context.cuh"
#include "common-launch.cuh"
#include "softcap.cuh"

template<bool relu_sqr>
static __global__ void softcap_f32(const float * x, float * dst, const float scale, const float softcap, const int k) {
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
    dst[i] = v;
}

static void softcap_f32_cuda(const float * x, float * dst, const float scale, const float softcap, const int k, const bool relu_sqr, cudaStream_t stream) {
    const int num_blocks = (k + CUDA_SOFTCAP_BLOCK_SIZE - 1) / CUDA_SOFTCAP_BLOCK_SIZE;
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(num_blocks, CUDA_SOFTCAP_BLOCK_SIZE, 0, stream);
    const auto kernel = relu_sqr ? softcap_f32<true> : softcap_f32<false>;
    ggml_cuda_kernel_launch(kernel, launch_params, x, dst, scale, softcap, k);
}

// Fuse the two scales and tanh, optionally followed by squared ReLU.
void ggml_cuda_op_softcap(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * src, ggml_tensor * sqr) {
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

    softcap_f32_cuda(src0_d, dst_d, scale, softcap, ggml_nelements(src0), sqr != nullptr, stream);
}
