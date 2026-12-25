// Compile/disassemble only. Requires a dedicated host contract for two input tiles.
// Do not launch with the single-token D1 registration.
#include "kernel_operator.h"
using namespace AscendC;
extern "C" __global__ __aicore__ void d1_gate_up_w4a8(
 GM_ADDR input, GM_ADDR weights, GM_ADDR scales, GM_ADDR tokenScale,
 GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling) {
 TPipe pipe;
 TBuf<TPosition::A1> ab;
 TBuf<TPosition::B2> bb;
 TBuf<TPosition::A1> cb;
 pipe.InitBuffer(ab,1024);
 pipe.InitBuffer(bb,1024);
 pipe.InitBuffer(cb,1024);
 auto a=ab.Get<int8_t>();
 auto b=bb.Get<int8_t>();
 auto c=cb.Get<int32_t>();
 GlobalTensor<int8_t> src;
 src.SetGlobalBuffer((__gm__ int8_t*)input,2048);
 GlobalTensor<int8_t> wt;
 wt.SetGlobalBuffer((__gm__ int8_t*)weights,1024);
 GlobalTensor<int32_t> dst;
 dst.SetGlobalBuffer((__gm__ int32_t*)output,512);
 DataCopy(ab.Get<int8_t>(),src,1024);
 LoadData2DParamsV2 lp;
 lp.kStep=2; lp.mStep=1; lp.srcStride=1; lp.dstStride=1;
 LoadData(bb.Get<int8_t>(),wt,lp);
 PipeBarrier<PIPE_ALL>();
 SetMatrixPara(MatrixParaParams(16,64,0));
 MmadFixParams p;
 p.n=16;
 MmadFix(c,a,b,p);
 PipeBarrier<PIPE_ALL>();
 DataCopy(dst,c,256);
 PipeBarrier<PIPE_ALL>();
 DataCopy(ab.Get<int8_t>(),src[1024],1024);
 PipeBarrier<PIPE_ALL>();
 MmadFix(c,a,b,p);
 PipeBarrier<PIPE_ALL>();
 DataCopy(dst[256],c,256);
}
