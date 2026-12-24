#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <cstdio>
#include <vector>
#include <algorithm>

#define CHECK_HIP(x) do { hipError_t e = (x); if (e != hipSuccess) { fprintf(stderr, "HIP err %d at %d: %s\n", e, __LINE__, hipGetErrorString(e)); return 1; } } while(0)

__global__ void stream_copy_f4(float4* __restrict__ dst, const float4* __restrict__ src, size_t n) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = gridDim.x * blockDim.x;
    for (size_t i = idx; i < n; i += stride) dst[i] = src[i];
}

__global__ void stream_read_f4(float* __restrict__ out, const float4* __restrict__ src, size_t n) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = gridDim.x * blockDim.x;
    float acc = 0.0f;
    for (size_t i = idx; i < n; i += stride) {
        float4 v = src[i];
        acc += v.x + v.y + v.z + v.w;
    }
    if (acc == 1e30f) out[0] = acc;
}

int main() {
    hipDeviceProp_t prop;
    CHECK_HIP(hipGetDeviceProperties(&prop, 0));
    printf("GPU: %s | arch: %s | CUs: %d | VRAM: %.2f GiB | memClock: %d MHz | busWidth: %d bit\n",
           prop.name, prop.gcnArchName, prop.multiProcessorCount,
           prop.totalGlobalMem / (1024.0*1024.0*1024.0), prop.memoryClockRate/1000, prop.memoryBusWidth);

    // 1. Read-only & Copy bandwidth on 512 MiB (far larger than 64 MiB L2)
    size_t bytes = 512ULL * 1024 * 1024;
    size_t n_f4 = bytes / sizeof(float4);
    float4 *d_a = nullptr, *d_b = nullptr;
    float *d_out = nullptr;
    CHECK_HIP(hipMalloc(&d_a, bytes));
    CHECK_HIP(hipMalloc(&d_b, bytes));
    CHECK_HIP(hipMalloc(&d_out, 16));
    CHECK_HIP(hipMemset(d_a, 1, bytes));
    CHECK_HIP(hipMemset(d_b, 0, bytes));

    hipEvent_t ev_s, ev_e;
    CHECK_HIP(hipEventCreate(&ev_s));
    CHECK_HIP(hipEventCreate(&ev_e));

    int blocks = prop.multiProcessorCount * 32;
    int threads = 256;

    // Warmup
    for (int i = 0; i < 5; i++) stream_read_f4<<<blocks, threads>>>(d_out, d_a, n_f4);
    CHECK_HIP(hipDeviceSynchronize());

    std::vector<float> times;
    for (int i = 0; i < 20; i++) {
        CHECK_HIP(hipEventRecord(ev_s));
        stream_read_f4<<<blocks, threads>>>(d_out, d_a, n_f4);
        CHECK_HIP(hipEventRecord(ev_e));
        CHECK_HIP(hipEventSynchronize(ev_e));
        float ms = 0;
        CHECK_HIP(hipEventElapsedTime(&ms, ev_s, ev_e));
        times.push_back(ms);
    }
    std::sort(times.begin(), times.end());
    double read_gbs = (bytes / 1e9) / (times[times.size()/2] / 1e3);
    printf("Measured READ bandwidth (512 MiB, median): %.1f GB/s (best %.1f GB/s)\n",
           read_gbs, (bytes / 1e9) / (times[0] / 1e3));

    times.clear();
    for (int i = 0; i < 5; i++) stream_copy_f4<<<blocks, threads>>>(d_b, d_a, n_f4);
    CHECK_HIP(hipDeviceSynchronize());
    for (int i = 0; i < 20; i++) {
        CHECK_HIP(hipEventRecord(ev_s));
        stream_copy_f4<<<blocks, threads>>>(d_b, d_a, n_f4);
        CHECK_HIP(hipEventRecord(ev_e));
        CHECK_HIP(hipEventSynchronize(ev_e));
        float ms = 0;
        CHECK_HIP(hipEventElapsedTime(&ms, ev_s, ev_e));
        times.push_back(ms);
    }
    std::sort(times.begin(), times.end());
    double copy_gbs = (2.0 * bytes / 1e9) / (times[times.size()/2] / 1e3);
    printf("Measured COPY bandwidth (512 MiB R+W, median): %.1f GB/s (best %.1f GB/s)\n",
           copy_gbs, (2.0 * bytes / 1e9) / (times[0] / 1e3));

    CHECK_HIP(hipFree(d_a));
    CHECK_HIP(hipFree(d_b));
    CHECK_HIP(hipFree(d_out));

    // 2. FP16 & BF16 GEMM TFLOPS at 4096^3 and 8192^3
    hipblasHandle_t handle;
    hipblasCreate(&handle);
    for (int N : {4096, 8192}) {
        size_t sz = (size_t)N * N * 2;
        void *A, *B, *C;
        CHECK_HIP(hipMalloc(&A, sz));
        CHECK_HIP(hipMalloc(&B, sz));
        CHECK_HIP(hipMalloc(&C, sz));
        CHECK_HIP(hipMemset(A, 0, sz));
        CHECK_HIP(hipMemset(B, 0, sz));
        CHECK_HIP(hipMemset(C, 0, sz));
        float alpha = 1.0f, beta = 0.0f;
        for (int dt_idx = 0; dt_idx < 2; dt_idx++) {
            hipDataType dt = dt_idx == 0 ? HIP_R_16F : HIP_R_16BF;
            const char* name = dt_idx == 0 ? "FP16" : "BF16";
            for (int w = 0; w < 3; w++)
                hipblasGemmEx(handle, HIPBLAS_OP_N, HIPBLAS_OP_N, N, N, N, &alpha, A, dt, N, B, dt, N, &beta, C, dt, N, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
            CHECK_HIP(hipDeviceSynchronize());
            times.clear();
            for (int i = 0; i < 10; i++) {
                CHECK_HIP(hipEventRecord(ev_s));
                hipblasGemmEx(handle, HIPBLAS_OP_N, HIPBLAS_OP_N, N, N, N, &alpha, A, dt, N, B, dt, N, &beta, C, dt, N, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
                CHECK_HIP(hipEventRecord(ev_e));
                CHECK_HIP(hipEventSynchronize(ev_e));
                float ms = 0;
                CHECK_HIP(hipEventElapsedTime(&ms, ev_s, ev_e));
                times.push_back(ms);
            }
            std::sort(times.begin(), times.end());
            double flops = 2.0 * N * N * N;
            double tflops = (flops / 1e12) / (times[times.size()/2] / 1e3);
            printf("Measured %s GEMM %d^3 (median): %.1f TFLOPS (%.2f ms)\n", name, N, tflops, times[times.size()/2]);
        }
        CHECK_HIP(hipFree(A)); CHECK_HIP(hipFree(B)); CHECK_HIP(hipFree(C));
    }
    hipblasDestroy(handle);
    return 0;
}
