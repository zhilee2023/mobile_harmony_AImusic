#include "kernel_operator.h"
#define D1_ASCEND
#include "d1_w4a8.h"

// M=1. Input is already signed per-token A8. Output order is gate then up.
// Scalar correctness prototype only, not a vectorized production microkernel.
extern "C" __global__ __aicore__ void d1_gate_up_w4a8(
    GM_ADDR input, GM_ADDR weights, GM_ADDR scales, GM_ADDR tokenScale,
    GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling) {
    constexpr int K = 1024, N = 6144, G = 64;
    for (int n = AscendC::GetBlockIdx(); n < N; n += AscendC::GetBlockNum()) {
        ((__gm__ float*)output)[n] = d1::row<K,G>(
            (__gm__ int8_t*)input, (__gm__ uint8_t*)weights + n*K/2,
            (__gm__ float*)scales + n*(K/G), ((__gm__ float*)tokenScale)[0]);
    }
}
