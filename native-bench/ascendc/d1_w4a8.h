#pragma once
#include <stdint.h>

// Reference arithmetic shared by the host and the Ascend C scalar prototype.
// W: [N,K/2], low nibble first, two's complement. Not upstream Q4_NZ.
#ifdef D1_ASCEND
#define D1_INLINE __aicore__ inline
#define D1_MEM __gm__
#else
#define D1_INLINE inline
#define D1_MEM
#endif
namespace d1 {
D1_INLINE int32_t unpack(uint8_t bits) {
    return static_cast<int32_t>((bits & 15u) ^ 8u) - 8;
}
template<int G>
D1_INLINE int32_t dot(const D1_MEM int8_t* x, const D1_MEM uint8_t* packed) {
    static_assert(G == 64 || G == 128);
    int32_t acc = 0;
    for (int i = 0; i < G/2; ++i) {
        const uint8_t v = packed[i];
        acc += int32_t(x[2*i]) * unpack(v);
        acc += int32_t(x[2*i+1]) * unpack(v >> 4);
    }
    return acc;
}
template<int K, int G>
D1_INLINE float row(const D1_MEM int8_t* x, const D1_MEM uint8_t* w,
                    const D1_MEM float* weightScale, float tokenScale) {
    static_assert(K % G == 0);
    float sum = 0;
    for (int i = 0; i < K/G; ++i)
        sum += float(dot<G>(x+i*G, w+i*(G/2))) * weightScale[i];
    return sum * tokenScale;
}
}
#undef D1_INLINE
#undef D1_MEM
