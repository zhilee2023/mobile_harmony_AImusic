#include "kernel_operator.h"
using namespace AscendC;
// Standalone alternative to the GM scalar reference. Same host contract.
// One DMA per packed row. Decode signed nibble pairs locally without GM scratch.
extern "C" __global__ __aicore__ void d1_gate_up_w4a8(
    GM_ADDR input, GM_ADDR weights, GM_ADDR scales, GM_ADDR tokenScale,
    GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling) {
    constexpr int K=1024, N=6144, G=64;
    TPipe pipe;
    TQue<QuePosition::VECIN,1> xq, wq;
    pipe.InitBuffer(xq,1,K);
    pipe.InitBuffer(wq,1,K/2);
    GlobalTensor<int8_t> x;
    GlobalTensor<uint8_t> w;
    x.SetGlobalBuffer((__gm__ int8_t*)input,K);
    w.SetGlobalBuffer((__gm__ uint8_t*)weights,N*K/2);
    auto a=xq.AllocTensor<int8_t>();
    DataCopy(a,x,K);
    xq.EnQue(a);
    auto act=xq.DeQue<int8_t>();
    for (int n=GetBlockIdx(); n<N; n+=GetBlockNum()) {
        auto b=wq.AllocTensor<uint8_t>();
        DataCopy(b,w[n*(K/2)],K/2);
        wq.EnQue(b);
        auto packed=wq.DeQue<uint8_t>();
        float sum=0;
        for (int g=0;g<K/G;++g) {
            int32_t dot=0;
            for (int j=0;j<G/2;++j) {
                const int i=g*(G/2)+j;
                int v=packed.GetValue(i);
                dot+=int(act.GetValue(2*i))*(((v&15)^8)-8);
                dot+=int(act.GetValue(2*i+1))*(((v>>4)^8)-8);
            }
            sum+=float(dot)*((__gm__ float*)scales)[n*(K/G)+g];
        }
        wq.FreeTensor(packed);
        ((__gm__ float*)output)[n]=sum*((__gm__ float*)tokenScale)[0];
    }
    xq.FreeTensor(act);
}
