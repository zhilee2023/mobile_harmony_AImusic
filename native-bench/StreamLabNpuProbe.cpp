// Bounded portable-OM compatibility probe; independent of all installed Apps.
#include <neural_network_runtime/neural_network_core.h>
#include <CANNKit/hiai_options.h>
#include <json.hpp>
#include <dlfcn.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <vector>
#include <atomic>
#include <thread>
#include <filesystem>
#include <memory>
#include <optional>
#include <string_view>
#include <arm_neon.h>
#ifdef LEVO_MNN_KV_PROBE
#include <MNN/Tensor.hpp>
#include <neural_network_runtime/neural_network_runtime.h>
#endif
using Json=nlohmann::json;using Clock=std::chrono::steady_clock;
namespace {
void require(bool ok,const std::string& error){if(!ok)throw std::runtime_error(error);}
double seconds(Clock::time_point tick){return std::chrono::duration<double>(Clock::now()-tick).count();}
long rss(){long a=0,b=0;std::ifstream("/proc/self/statm")>>a>>b;return b*sysconf(_SC_PAGESIZE)/1024;}
void transpose4(const float* source,float* target,int rows,int cols){
    require(rows%4==0&&cols%4==0,"Bridge dimensions require4-wide tiles");
    for(int r=0;r<rows;r+=4)for(int c=0;c<cols;c+=4){
        auto a=vtrnq_f32(vld1q_f32(source+size_t(r)*cols+c),vld1q_f32(source+size_t(r+1)*cols+c));
        auto b=vtrnq_f32(vld1q_f32(source+size_t(r+2)*cols+c),vld1q_f32(source+size_t(r+3)*cols+c));
        vst1q_f32(target+size_t(c)*rows+r,vcombine_f32(vget_low_f32(a.val[0]),vget_low_f32(b.val[0])));
        vst1q_f32(target+size_t(c+1)*rows+r,vcombine_f32(vget_low_f32(a.val[1]),vget_low_f32(b.val[1])));
        vst1q_f32(target+size_t(c+2)*rows+r,vcombine_f32(vget_high_f32(a.val[0]),vget_high_f32(b.val[0])));
        vst1q_f32(target+size_t(c+3)*rows+r,vcombine_f32(vget_high_f32(a.val[1]),vget_high_f32(b.val[1])));
    }
}
struct Samples {
    std::atomic<bool> stop{false};std::atomic<long> peak{0};
    std::atomic<long> minAvailable{std::numeric_limits<long>::max()};
    std::thread worker;
    Samples(){worker=std::thread([this]{while(!stop){sample();std::this_thread::sleep_for(std::chrono::milliseconds(20));}});}
    void sample(){
        long value=rss(),old=peak.load();while(value>old&&!peak.compare_exchange_weak(old,value)){}
        std::ifstream memory("/proc/meminfo");
        std::string line;
        while (std::getline(memory,line)) {
            if (line.compare(0,13,"MemAvailable:")!=0) continue;
            const long freeKb=std::strtol(line.c_str()+13,nullptr,10);
            long previous=minAvailable.load();
            while (freeKb>0&&freeKb<previous&&!minAvailable.compare_exchange_weak(previous,freeKb)) {}
            break;
        }
    }
    ~Samples(){stop=true;worker.join();}
};
template<class T>std::vector<T> read(const std::string& path,size_t maximum){
    std::ifstream in(path,std::ios::binary|std::ios::ate);auto bytes=in.tellg();require(in&&bytes>0&&size_t(bytes)<=maximum&&size_t(bytes)%sizeof(T)==0,"Missing/unbounded fixture: "+path);
    std::vector<T> data(size_t(bytes)/sizeof(T));in.seekg(0);in.read(reinterpret_cast<char*>(data.data()),bytes);require(in.good(),"Short fixture read");return data;
}
struct Api {
    void *hiai=nullptr,*core=nullptr;
#define API_NAMES(F) F(OH_NNDevice_GetAllDevicesID) F(OH_NNDevice_GetName) F(OH_NNCompilation_ConstructWithOfflineModelBuffer) F(OH_NNCompilation_SetDevice) F(OH_NNCompilation_Build) F(OH_NNCompilation_Destroy) F(OH_NNExecutor_Construct) F(OH_NNExecutor_Destroy) F(OH_NNExecutor_GetInputCount) F(OH_NNExecutor_GetOutputCount) F(OH_NNExecutor_CreateInputTensorDesc) F(OH_NNExecutor_CreateOutputTensorDesc) F(OH_NNExecutor_RunSync) F(OH_NNTensorDesc_Destroy) F(OH_NNTensorDesc_GetDataType) F(OH_NNTensorDesc_GetShape) F(OH_NNTensorDesc_GetByteSize) F(OH_NNTensor_Create) F(OH_NNTensor_Destroy) F(OH_NNTensor_GetDataBuffer) F(HMS_HiAIOptions_SetModelDeviceOrder) F(HMS_HiAIOptions_SetOperatorDeviceOrder) F(HMS_HiAIOptions_SetFallbackMode)
#define DECLARE(name) decltype(&name) name=nullptr;
    API_NAMES(DECLARE)
#undef DECLARE
    Api(){
        hiai=dlopen("libhiai_foundation.so",RTLD_NOW|RTLD_GLOBAL);require(hiai,"Missing CANN foundation");
        auto version=reinterpret_cast<const char*(*)()>(dlsym(hiai,"HMS_HiAI_GetVersion"));if(version)version();
        core=dlopen("libneural_network_core.so",RTLD_NOW|RTLD_LOCAL);require(core,"Missing NN core");
#define LOAD(name) name=reinterpret_cast<decltype(name)>(dlsym(core,#name));if(!name)name=reinterpret_cast<decltype(name)>(dlsym(hiai,#name));require(name,"Missing " #name);
        API_NAMES(LOAD)
#undef LOAD
    }
    ~Api(){if(core)dlclose(core);if(hiai)dlclose(hiai);}
};
struct Resources {
    Api& api;OH_NNCompilation* compilation=nullptr;OH_NNExecutor* executor=nullptr;std::vector<NN_Tensor*> tensors;std::vector<NN_TensorDesc*> descriptions;
    explicit Resources(Api& a):api(a){}
    ~Resources(){for(auto i=tensors.rbegin();i!=tensors.rend();++i)api.OH_NNTensor_Destroy(&*i);if(executor)api.OH_NNExecutor_Destroy(&executor);if(compilation)api.OH_NNCompilation_Destroy(&compilation);for(auto d:descriptions)api.OH_NNTensorDesc_Destroy(&d);}
};
#include "StreamLabNpuLinkedProbe.hpp"
#include "StreamLabNpuRenderVae.hpp"
#include "StreamLabNpuDiagnosticMusic.hpp"
#include "StreamLabNpuDitReplay.hpp"
#include "StreamLabNpuFullLm.hpp"

int runOfflineBuildProbe(const std::string& modelPath, const std::string& reportPath) {
    Json report = {{"mode", "strict NPU offline Build only"}, {"success", false}};
    try {
        const auto model = read<unsigned char>(modelPath, 256 * 1024 * 1024);
        report["modelBytes"] = model.size();
        Api api;
        Resources resources(api);
        const auto start = Clock::now();
        resources.compilation = api.OH_NNCompilation_ConstructWithOfflineModelBuffer(model.data(), model.size());
        report["offlineConstructorAccepted"] = resources.compilation != nullptr;
        require(resources.compilation, "NNRT rejected the offline model container");
        const auto device = hiaiVaeDevice(api);
        auto npu = HIAI_EXECUTE_DEVICE_NPU;
        const auto compilation = resources.compilation;
        const auto bind = api.OH_NNCompilation_SetDevice(compilation, device);
        const auto placement = api.HMS_HiAIOptions_SetModelDeviceOrder(compilation, &npu, 1);
        const auto fallback = api.HMS_HiAIOptions_SetFallbackMode(compilation, HIAI_FALLBACK_DISABLED);
        report["setDeviceCode"] = bind;
        report["setNpuOrderCode"] = placement;
        report["disableFallbackCode"] = fallback;
        require(bind == 0 && placement == 0 && fallback == 0, "Strict NPU options rejected");
        const auto build = api.OH_NNCompilation_Build(compilation);
        report["buildCode"] = build;
        report["constructAndBuildMs"] = seconds(start) * 1000;
        report["success"] = build == 0;
    } catch (const std::exception& error) {
        report["error"] = error.what();
    }
    std::ofstream(reportPath) << report.dump(2) << '\n';
    return report["success"] == true ? 0 : 1;
}
#ifdef LEVO_MNN_KV_PROBE
#include "StreamLabNpuKvProbe.hpp"
#include "StreamLabNpuGqaProbe.hpp"
#include "StreamLabNpuLongDecode.hpp"
#include "StreamLabNpuKvWindow.hpp"
#endif

std::optional<DiagnosticBackends> parseDiagnosticBackends(int argc,char** argv) {
    std::optional<HiAI_ExecuteDevice> prefill,decode,dit,vae;
    auto defaultBackend=HIAI_EXECUTE_DEVICE_NPU;
    for(int i=4;i<argc;++i) {
        const std::string_view flag=argv[i];
        if(flag=="--model-cpu" && defaultBackend==HIAI_EXECUTE_DEVICE_NPU) {
            defaultBackend=HIAI_EXECUTE_DEVICE_CPU;
            continue;
        }
        const auto equal=flag.find('=');
        if(equal==std::string_view::npos)return std::nullopt;
        const auto stage=flag.substr(0,equal);
        const auto value=flag.substr(equal+1);
        std::optional<HiAI_ExecuteDevice>* setting=nullptr;
        if(stage=="--prefill")setting=&prefill;
        else if(stage=="--decode")setting=&decode;
        else if(stage=="--dit")setting=&dit;
        else if(stage=="--vae")setting=&vae;
        if(!setting || setting->has_value() || (value!="cpu" && value!="npu"))return std::nullopt;
        *setting=value=="cpu"?HIAI_EXECUTE_DEVICE_CPU:HIAI_EXECUTE_DEVICE_NPU;
    }
    return DiagnosticBackends{prefill.value_or(defaultBackend),decode.value_or(defaultBackend),
                              dit.value_or(defaultBackend),vae.value_or(defaultBackend)};
}
}
int main(int argc,char** argv){
    if(argc==4&&std::string_view(argv[3])=="--offline-build-only")
        return runOfflineBuildProbe(argv[1],argv[2]);
    if(argc==5&&std::string_view(argv[3])=="--dit-cfg-replay")
        return runDitCfgReplay(argv[1],argv[2],argv[4]);
    if(argc==5&&std::string_view(argv[3])=="--dit-full-cfg")
        return runDitFullCfg(argv[1],argv[2],argv[4]);
    if(argc==5&&std::string_view(argv[3])=="--music-full-decode")
        return runFullMusicDecode(argv[1],argv[2],argv[4]);
    if(argc==5&&std::string_view(argv[3])=="--music-full-prefill")
        return runFullMusicPrefill(argv[1],argv[2],argv[4]);
    if(argc==4&&std::string_view(argv[3])=="--music-decode-stage-major")
        return runFullMusicDecodeStageMajor(argv[1],argv[2]);
#ifdef LEVO_MNN_KV_PROBE
    if(argc==6&&std::string_view(argv[3])=="--kv-probe")
        return runKvProbe(argv[1],argv[2],argv[4],argv[5]);
    if(argc==6&&std::string_view(argv[3])=="--gqa-probe")
        return runGqaProbe(argv[1],argv[2],argv[4],argv[5]);
    if(argc==6&&std::string_view(argv[3])=="--gqa-cost")
        return runGqaCost(argv[1],argv[2],argv[4],argv[5]);
    if((argc==5||argc==6)&&std::string_view(argv[3])=="--gqa-long-decode") {
        if(argc==6&&std::string_view(argv[5])!="fixed")return 2;
        return runLongGqaDecode(argv[1],argv[2],argv[4],argc==6);
    }
    if((argc==5||argc==6)&&std::string_view(argv[3])=="--kv-window") {
        if(argc==6&&std::string_view(argv[5])!="online")return 2;
        return runKvWindow(argv[1],argv[2],argv[4],argc==6);
    }
#endif
    if(argc>=4&&std::string(argv[3])=="--diagnostic-music-chain"){
        const auto backends=parseDiagnosticBackends(argc,argv);
        if(!backends) {
            std::cerr<<"Usage: probe <fixtures> <report.json> --diagnostic-music-chain "
                     <<"[--model-cpu] [--prefill=cpu|npu] [--decode=cpu|npu] [--dit=cpu|npu] [--vae=cpu|npu]\n";
            return 2;
        }
        return runDiagnosticMusic(argv[1],argv[2],*backends);
    }
    if(argc>=5&&std::string(argv[3])=="--render-vae"){
        if(argc>6||(argc==6&&std::string(argv[5])!="--model-cpu"))return 2;
        return runVaeRenderer(argv[1],argv[2],argv[4],argc==6);
    }
    if(argc<3||argc>6)return 2;
    bool profiling=false,withBridge=false,tune=false,deviceDefault=false,modelCpu=false,linked=false,captureOutput=false;
    for(int i=3;i<argc;++i){
        std::string flag=argv[i];
        if(flag=="--profile")profiling=true;
        else if(flag=="--bridge")withBridge=true;
        else if(flag=="--auto-tune")tune=true;
        else if(flag=="--device-default")deviceDefault=true;
        else if(flag=="--model-cpu")modelCpu=true;
        else if(flag=="--linked")linked=true;
        else if(flag=="--capture-output")captureOutput=true;
        else return 2;
    }
    if(linked){
        if(profiling||withBridge||tune||deviceDefault||captureOutput)return 2;
        return runLinkedProbe(argv[1],argv[2],modelCpu);
    }
    if(int(tune)+int(deviceDefault)+int(modelCpu)>1)return 2;
    std::string dir=argv[1],sink=argv[2];Json report={{"success",false},{"scope","Manifest-defined CANN benchmark subgraphs"},{"processId",getpid()},{"profilingRequested",profiling},
        {"autoTuningRequested",tune},{"cases",Json::array()},{"hardwareKernelTraceCollected",false},{"cpuSequenceLayoutBridgeTimed",withBridge}};
    Samples samples;auto save=[&]{samples.sample();report["sampledPeakRssMiB"]=samples.peak.load()/1024.;report["memoryScope"]="Process RSS,20ms plus stage checkpoints; NPU private workspace not measured";std::ofstream(sink)<<report.dump(2);};
    try{
        if(withBridge){
            for(auto shape:std::vector<std::pair<int,int>>{{256,1200},{1200,256},{264,1200}}){
                const auto rows=shape.first,cols=shape.second;std::vector<float> source(rows*cols),actual(rows*cols);
                for(size_t i=0;i<source.size();++i)source[i]=float(int(i%8191)-4000);
                transpose4(source.data(),actual.data(),rows,cols);
                for(int r=0;r<rows;++r)for(int c=0;c<cols;++c)require(actual[size_t(c)*rows+r]==source[size_t(r)*cols+c],"NEON transpose disagrees with scalar index reference");
                report["bridgeSelfTests"].push_back({{"rows",rows},{"cols",cols},{"exact",true}});
            }
        }
        Json manifest;std::ifstream(dir+"/manifest.json")>>manifest;report["fixtureScope"]=manifest.at("scope");
        const auto format=manifest.value("format",std::string("om"));
        require(format=="om"||format=="omc","Unsupported CANN model container");
        report["format"]=format=="om"?"portable OM IR":"SoC-specific OMC";
        Api api;const size_t* devices=nullptr;uint32_t count=0;
        require(api.OH_NNDevice_GetAllDevicesID(&devices,&count)==0,"Enumerating NN devices failed");size_t device=0;bool found=false;
        for(uint32_t i=0;i<count;++i){const char* name=nullptr;api.OH_NNDevice_GetName(devices[i],&name);if(name)report["devices"].push_back(name);if(name&&std::string(name)=="HIAI_F"){device=devices[i];found=true;}}
        require(found,"CANN HIAI_F not registered");
        auto getFallback=reinterpret_cast<decltype(&HMS_HiAIOptions_GetFallbackMode)>(dlsym(api.hiai,"HMS_HiAIOptions_GetFallbackMode"));
        auto getOrder=reinterpret_cast<decltype(&HMS_HiAIOptions_GetModelDeviceOrder)>(dlsym(api.hiai,"HMS_HiAIOptions_GetModelDeviceOrder"));
        auto getCount=reinterpret_cast<decltype(&HMS_HiAIOptions_GetModelDeviceCount)>(dlsym(api.hiai,"HMS_HiAIOptions_GetModelDeviceCount"));
        for(const auto& item:manifest["cases"]){
            Json row={{"id",item["id"]},{"success",false},{"phase","reading"},{"runs",Json::array()}};
            auto checkpoint=[&]{Json active=report;active["activeCase"]=row;std::ofstream(sink)<<active.dump(2);};
            try{
                auto buffer=read<unsigned char>(dir+"/"+item["model"].get<std::string>(),256*1024*1024);
                constexpr size_t maxFixtureBytes=64*1024*1024;
                auto x=read<float>(dir+"/"+item["input"].get<std::string>(),maxFixtureBytes),expected=read<float>(dir+"/"+item["reference"].get<std::string>(),maxFixtureBytes);
                const int inputFrames=item.value("sequenceInputFrames",256),outputFrames=item.value("sequenceOutputFrames",256);
                require(inputFrames>0&&inputFrames<=512&&inputFrames%4==0&&outputFrames>0&&outputFrames<=512&&outputFrames%4==0,"Unsupported sequence bridge sizes");
                const bool bridge=withBridge&&item["inputShape"].get<std::vector<int>>()==std::vector<int>({2,1200,1,inputFrames});
                row["cpuBtcNchwBridgeTimed"]=bridge;std::vector<float> sequenceInput,sequenceReference;
                if(bridge){require(x.size()==size_t(2*1200*inputFrames)&&expected.size()==size_t(2*1200*outputFrames),"Bridge element count mismatch");sequenceInput.resize(x.size());sequenceReference.resize(expected.size());for(int b=0;b<2;++b){transpose4(x.data()+b*1200*inputFrames,sequenceInput.data()+b*1200*inputFrames,1200,inputFrames);transpose4(expected.data()+b*1200*outputFrames,sequenceReference.data()+b*1200*outputFrames,1200,outputFrames);}}
                const auto operatorNames=item.value("operators",std::vector<std::string>{});
                const std::string profileDir=dir+"/profile-"+item["id"].get<std::string>();
                Resources owned(api);auto tick=Clock::now();owned.compilation=api.OH_NNCompilation_ConstructWithOfflineModelBuffer(buffer.data(),buffer.size());require(owned.compilation,"Offline constructor failed");
                row["deviceOptionCode"]=int(api.OH_NNCompilation_SetDevice(owned.compilation,device));require(row["deviceOptionCode"]==0,"HIAI_F device bind rejected");
                HiAI_ExecuteDevice requested=modelCpu?HIAI_EXECUTE_DEVICE_CPU:HIAI_EXECUTE_DEVICE_NPU;
                const std::string placement=tune?"auto-tune":deviceDefault?"device-default":modelCpu?"model-cpu":item["placement"].get<std::string>();
                const bool explicitModel=placement=="model"||modelCpu;
                if(explicitModel)row["placementCode"]=int(api.HMS_HiAIOptions_SetModelDeviceOrder(owned.compilation,&requested,1));
                else if(placement=="operators"){require(!operatorNames.empty(),"Empty operator placement policy");Json codes=Json::array();for(const auto& name:operatorNames)codes.push_back(int(api.HMS_HiAIOptions_SetOperatorDeviceOrder(owned.compilation,name.c_str(),&requested,1)));row["operatorPlacementCodes"]=codes;for(auto code:codes)require(code==0,"Operator device placement rejected");}
                if(tune){
                    auto setMode=reinterpret_cast<decltype(&HMS_HiAIOptions_SetTuningMode)>(dlsym(api.hiai,"HMS_HiAIOptions_SetTuningMode"));
                    auto setCache=reinterpret_cast<decltype(&HMS_HiAIOptions_SetTuningCacheDir)>(dlsym(api.hiai,"HMS_HiAIOptions_SetTuningCacheDir"));
                    require(setMode&&setCache,"CANN auxiliary tuning APIs unavailable");
                    const auto cache=dir+"/tuning-"+item["id"].get<std::string>();
                    std::filesystem::create_directories(cache+"/.profiling");
                    row["tuningModeCode"]=int(setMode(owned.compilation,HIAI_TUNING_MODE_AUTO));
                    row["tuningCacheCode"]=int(setCache(owned.compilation,cache.c_str()));
                    require(row["tuningModeCode"]==0&&row["tuningCacheCode"]==0,"Auxiliary tuning options rejected");
                }else{
                    require(explicitModel||placement=="operators"||placement=="device-default","Unknown placement policy");
                }
                if(explicitModel)require(row["placementCode"]==0,"Model device placement rejected");
                row["placement"]=placement;row["fallbackOptionCode"]=int(api.HMS_HiAIOptions_SetFallbackMode(owned.compilation,HIAI_FALLBACK_DISABLED));require(row["fallbackOptionCode"]==0,"Disable fallback rejected");
                if(getFallback){
                    const auto fallback=getFallback(owned.compilation);
                    row["fallbackModeReadback"]=int(fallback);
                    require(fallback==HIAI_FALLBACK_DISABLED,"Fallback mode readback disagrees");
                }
                if(explicitModel&&getOrder&&getCount){
                    const auto count=getCount(owned.compilation);
                    row["modelDeviceCountReadback"]=count;
                    const auto* order=count==1?getOrder(owned.compilation):nullptr;
                    if(order)row["modelDeviceReadback"]=int(*order);
                    require(order&&*order==requested,"Model device readback disagrees");
                }
                auto performance=reinterpret_cast<decltype(&OH_NNCompilation_SetPerformanceMode)>(dlsym(api.core,"OH_NNCompilation_SetPerformanceMode"));
                if(!performance)performance=reinterpret_cast<decltype(performance)>(dlsym(api.hiai,"OH_NNCompilation_SetPerformanceMode"));require(performance,"Performance mode API missing");
                row["performanceModeCode"]=int(performance(owned.compilation,OH_NN_PERFORMANCE_HIGH));require(row["performanceModeCode"]==0,"High performance request rejected");
                if(profiling){
                    std::filesystem::create_directories(profileDir);
                    auto enable=reinterpret_cast<decltype(&HMS_HiAIOptions_SetOmOptions)>(dlsym(api.hiai,"HMS_HiAIOptions_SetOmOptions"));require(enable,"Profiling API unavailable");
                    row["profilingOptionCode"]=int(enable(owned.compilation,HIAI_OM_TYPE_PROFILING,profileDir.c_str()));require(row["profilingOptionCode"]==0,"Profiling option rejected");
                }
                row["phase"]="building";checkpoint();row["buildCode"]=int(api.OH_NNCompilation_Build(owned.compilation));row["loadBuildSeconds"]=seconds(tick);require(row["buildCode"]==0,"CANN offline model build rejected");
                owned.executor=api.OH_NNExecutor_Construct(owned.compilation);require(owned.executor,"No executor");size_t ni=0,no=0;api.OH_NNExecutor_GetInputCount(owned.executor,&ni);api.OH_NNExecutor_GetOutputCount(owned.executor,&no);require(ni==1&&no==1,"Unexpected IO count");
                auto make=[&](bool output){auto d=output?api.OH_NNExecutor_CreateOutputTensorDesc(owned.executor,0):api.OH_NNExecutor_CreateInputTensorDesc(owned.executor,0);require(d,"No IO descriptor");owned.descriptions.push_back(d);OH_NN_DataType type=OH_NN_UNKNOWN;size_t bytes=0,rank=0;int32_t* shape=nullptr;api.OH_NNTensorDesc_GetDataType(d,&type);api.OH_NNTensorDesc_GetByteSize(d,&bytes);api.OH_NNTensorDesc_GetShape(d,&shape,&rank);
                    const auto wanted=item[output?"outputShape":"inputShape"].get<std::vector<int32_t>>();auto actual=std::vector<int32_t>(shape,shape+rank);auto nonUnit=[](std::vector<int32_t> a){a.erase(std::remove(a.begin(),a.end(),1),a.end());return a;};
                    require(type==OH_NN_FLOAT32&&bytes==(output?expected.size():x.size())*4&&nonUnit(actual)==nonUnit(wanted),"FP32 shape/size/order contract mismatch");row[output?"outputShape":"inputShape"]=actual;
                    auto tensor=api.OH_NNTensor_Create(device,d);require(tensor,"Device tensor allocation failed");owned.tensors.push_back(tensor);return tensor;};
                auto in=make(false),out=make(true);auto ip=api.OH_NNTensor_GetDataBuffer(in),op=api.OH_NNTensor_GetDataBuffer(out);require(ip&&op,"Tensor mapping failed");std::vector<float> result(expected.size());
                for(int repeat=0;repeat<4;++repeat){row["phase"]="running";checkpoint();tick=Clock::now();if(bridge){for(int b=0;b<2;++b)transpose4(sequenceInput.data()+b*1200*inputFrames,static_cast<float*>(ip)+b*1200*inputFrames,inputFrames,1200);}else std::memcpy(ip,x.data(),x.size()*4);double upload=seconds(tick);tick=Clock::now();int code=api.OH_NNExecutor_RunSync(owned.executor,&in,1,&out,1);double run=seconds(tick);require(code==0,"RunSync failed");tick=Clock::now();if(bridge){for(int b=0;b<2;++b)transpose4(static_cast<const float*>(op)+b*1200*outputFrames,result.data()+b*1200*outputFrames,1200,outputFrames);}else std::memcpy(result.data(),op,result.size()*4);double download=seconds(tick);
                    row["runs"].push_back({{"mode",repeat?"warm":"first"},{"inputSeconds",upload},{"runSyncSeconds",run},{"outputSeconds",download},{"totalSeconds",upload+run+download}});}
                const auto& reference=bridge?sequenceReference:expected;double error=0,energy=0;for(size_t i=0;i<result.size();++i){require(std::isfinite(result[i]),"Non-finite output");error+=std::pow(double(result[i])-reference[i],2);energy+=double(reference[i])*reference[i];}
                row["relativeL2"]=std::sqrt(error/std::max(energy,1e-30));row["numericalBudget"]=.01;row["success"]=row["relativeL2"].get<double>()<=.01;row["rssAtEndMiB"]=rss()/1024.;samples.sample();row["phase"]="done";
                if(captureOutput){
                    const auto id=item["id"].get<std::string>();
                    require(!id.empty()&&id.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-")==std::string::npos,"Invalid capture name");
                    const auto path=dir+(row["success"]==true?"/captured-":"/rejected-")+id+".f32";
                    std::ofstream file(path,std::ios::binary);
                    file.write(reinterpret_cast<const char*>(result.data()),result.size()*sizeof(float));
                    file.close();
                    require(file.good(),"Output capture failed");
                    row["capturedOutput"]=path;
                }
            }catch(const std::exception& e){row["success"]=false;row["error"]=e.what();}
            report["cases"].push_back(row);save();std::cout<<"OM_COMPAT_CASE "<<row.dump()<<std::endl;
        }
        report["success"]=true;report["meaningOfSuccess"]="Diagnostic completed; inspect individual build/run/numerical results, not proof of exclusive NPU execution";
    }catch(const std::exception& e){report["error"]=e.what();}
    save();return report["success"]==true?0:1;
}
