#include "d1_w4a8.h"
#include <stdio.h>
template<int G> bool check() {
    int8_t x[1024];
    uint8_t w[512] = {};
    float scales[1024/G];
    for (int n=0;n<6144;++n) {
        float expected=0;
        for (int j=0;j<1024/G;++j) {
            int32_t ref=0;
            scales[j]=(1+(j+n)%16)/256.f;
            for (int k=0;k<G;++k) {
                int i=j*G+k;
                x[i]=(i*31+n*13)%256-128;
                int q=(i*7+n/16+j)%16-8;
                if (!(i&1)) w[i/2]=q&15;
                else w[i/2]|=(q&15)<<4;
                ref+=q*x[i];
            }
            if (d1::dot<G>(x+j*G,w+j*G/2)!=ref) return false;
            expected+=ref*scales[j];
        }
        if (d1::row<1024,G>(x,w,scales,1.f/128)!=expected/128) return false;
    }
    return true;
}
int main() {
    if (!check<64>() || !check<128>()) return 1;
    puts("CPU reference G64/G128 exact, 6144 rows each");
}
