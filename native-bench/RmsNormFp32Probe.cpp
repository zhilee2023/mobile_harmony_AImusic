// Explicit FP32 square, reduction and normalization on the ARM host.
// Research fallback reference. This file does not execute on the NPU.
#include <arm_neon.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

static std::vector<float> read(const std::string& path, size_t count) {
    std::vector<float> data(count);
    std::ifstream file(path, std::ios::binary);
    if (!file.read(reinterpret_cast<char*>(data.data()), count*sizeof(float)))
        throw std::runtime_error("Incomplete FP32 fixture " + path);
    return data;
}

// NCHW [1,C,1,T]. SIMD lanes are different token positions, not channels.
// Output must not alias input or gamma.
static void rms(const float* x, const float* gamma, float* y,
                int channels, int positions, float epsilon) {
    for (int t=0; t<positions; t+=4) {
        if (t+4<=positions) {
            float32x4_t sum=vdupq_n_f32(0);
            for (int c=0; c<channels; ++c) {
                const auto v=vld1q_f32(x+size_t(c)*positions+t);
                sum=vfmaq_f32(sum,v,v);
            }
            const auto variance=vaddq_f32(vmulq_n_f32(sum,1.0f/channels),vdupq_n_f32(epsilon));
            const auto factor=vdivq_f32(vdupq_n_f32(1),vsqrtq_f32(variance));
            for (int c=0; c<channels; ++c) {
                const auto v=vld1q_f32(x+size_t(c)*positions+t);
                vst1q_f32(y+size_t(c)*positions+t,vmulq_n_f32(vmulq_f32(v,factor),gamma[c]));
            }
        } else {
            float sum=0;
            for (int c=0; c<channels; ++c) {
                const float v=x[size_t(c)*positions+t];
                sum=std::fma(v,v,sum);
            }
            const float factor=1.0f/std::sqrt(sum/channels+epsilon);
            for (int c=0; c<channels; ++c)
                y[size_t(c)*positions+t]=x[size_t(c)*positions+t]*factor*gamma[c];
        }
    }
}

int main(int argc,char** argv) {
    if (argc!=8) {
        std::cerr<<"rms-fp32 input gamma reference channels positions epsilon report\n";
        return 2;
    }
    try {
        const int c=std::stoi(argv[4]),t=std::stoi(argv[5]);
        const float eps=std::stof(argv[6]);
        if(c<=0||t<=0||c>65536||t>65536||!std::isfinite(eps)||eps<=0)
            throw std::runtime_error("Invalid shape or epsilon");
        const size_t count=size_t(c)*t;
        auto x=read(argv[1],count),gamma=read(argv[2],c),ref=read(argv[3],count);
        std::vector<float> y(count);
        std::vector<double> ms;
        for(int round=0;round<7;++round) {
            const auto begin=std::chrono::steady_clock::now();
            rms(x.data(),gamma.data(),y.data(),c,t,eps);
            const double elapsed=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
            if(round)ms.push_back(elapsed);
        }
        double diff=0,energy=0;
        bool finite=true;
        for(size_t i=0;i<count;++i) {
            finite=finite&&std::isfinite(y[i]);
            const double delta=double(y[i])-ref[i];
            diff+=delta*delta;
            energy+=double(ref[i])*ref[i];
        }
        const double error=std::sqrt(diff/std::max(energy,1e-300));
        std::sort(ms.begin(),ms.end());
        std::ofstream output(argv[7]);
        output.precision(12);
        output<<"{\"backend\":\"ARM CPU FP32 NEON\",\"channels\":"<<c
            <<",\"positions\":"<<t<<",\"relativeL2\":"<<error
            <<",\"warmMedianMs\":"<<(ms[2]+ms[3])/2
            <<",\"finite\":"<<(finite?"true":"false")
            <<",\"success\":"<<(finite&&error<0.00001?"true":"false")<<"}\n";
        return output&&finite&&error<0.00001?0:1;
    } catch(const std::exception& e) {
        std::cerr<<e.what()<<'\n';
        return 1;
    }
}
