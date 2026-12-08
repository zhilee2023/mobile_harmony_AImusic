#include "../runtime/include/levo/experimental/StreamLab.hpp"
#include "../runtime/include/levo/experimental/StreamLabProfile.hpp"

using namespace LevoStreamLab;

namespace {
double logitError(const float* actual,const float* reference,int count) {
    double error=0.,energy=0.;
    for(int i=0;i<count;++i) {
        require(std::isfinite(actual[i])&&std::isfinite(reference[i]),"Non-finite logit");
        const double difference=double(actual[i])-reference[i];
        error+=difference*difference;
        energy+=double(reference[i])*reference[i];
    }
    require(energy>0.,"Invalid floating logit reference");
    return std::sqrt(error/energy);
}

void compareProductionAccuracy(const std::string& fixture,Llm& lm,Json& report) {
    constexpr int width=1024,vocab=16385,prompt=513,window=8,block=128,inputAudioBase=151830;
    const auto prefix=read(fixture+"/prefix.f32",size_t(prompt)*width);
    const auto targets=readJson(fixture+"/targets.json").get<std::vector<int>>();
    const auto codes=readJson(fixture+"/codes.json").get<std::vector<int>>();
    auto compare=[&](MNN::Express::VARP logits) {
        require(logits.get()&&logits->getInfo()&&logits->getInfo()->size==vocab,"Missing cropped logits");
        const auto* data=logits->readMap<float>();
        require(data,"Cannot synchronize CPU logits");
        return data;
    };
    Trace trace;
    const auto prefixInput=MNN::Express::_Const(prefix.data(),{prompt,1,width},MNN::Express::NCHW,halide_type_of<float>());
    auto prefill=lm.forward(prefixInput);
    const auto refPrefill=read(fixture+"/prefill-logits.f32",vocab);
    report["prefillRelativeL2"]=logitError(compare(prefill),refPrefill.data(),vocab);
    report["checkpoints"]=Json::array();
    int current=0;
    for(const int duration:targets) {
        const int end=duration*25-1;
        require(end>=current+window&&end<=6000&&static_cast<size_t>(end)<=codes.size(),"Invalid cumulative duration");
        while(current<end-window) {
            const int size=std::min(block,end-window-current);
            std::vector<int> tokens;
            tokens.reserve(size);
            for(int i=0;i<size;++i) {
                const int code=codes[current+i];
                require(code>=0&&code<16384,"Invalid music code");
                tokens.push_back(inputAudioBase+code);
            }
            auto result=lm.forward(tokens,true);
            compare(result);
            current+=size;
            LevoStreamLab::check();
        }
        const auto reference=read(fixture+"/tail-"+std::to_string(duration)+"-logits.f32",size_t(window)*vocab);
        double error=0.;
        int matches=0;
        for(int i=0;i<window;++i) {
            const int code=codes[current++];
            require(code>=0&&code<16384,"Invalid audio token in comparison tail");
            auto result=lm.forward({inputAudioBase+code},false);
            const auto* data=compare(result);
            const auto* ref=reference.data()+size_t(i)*vocab;
            error=std::max(error,logitError(data,ref,vocab));
            matches+=std::max_element(data,data+vocab)-data==std::max_element(ref,ref+vocab)-ref;
        }
        require(lm.getCurrentHistory()==size_t(prompt+current),"CPU history length changed");
        report["checkpoints"].push_back({{"audioEquivalentSeconds",duration},{"kvPositions",prompt+current},
            {"maxDecodeRelativeL2",error},{"decodeTop1AgreementCount",matches},{"sampleCount",window}});
        std::cout<<"QUALITY "<<report["checkpoints"].back().dump()<<std::endl;
    }
    report["success"]=true;
}

void profileProductionDecode(const std::string& fixture,Llm& lm,Json& report) {
    constexpr int width=1024,prompt=513,inputAudioBase=151830,window=8;
    const auto prefix=read(fixture+"/prefix.f32",size_t(prompt)*width);
    const auto codes=readJson(fixture+"/codes.json").get<std::vector<int>>();
    require(codes.size()>=1499,"The profiling fixture needs 1499 actual Decode tokens");
    auto synchronize=[](const MNN::Express::VARP& result) {
        require(result.get()&&result->readMap<float>(),"CPU output synchronization failed");
    };
    LevoStreamProfile::Capture capture;
    capture.operators=true;
    bool recording=false;
    const auto before=capture.before(),after=capture.after();
    lm.setDebugCallback(
        [&](auto&& tensors,auto&& info) { return !recording||before(tensors,info); },
        [&](auto&& tensors,auto&& info) { return !recording||after(tensors,info); });
    const auto input=MNN::Express::_Const(prefix.data(),{prompt,1,width},MNN::Express::NCHW,halide_type_of<float>());
    synchronize(lm.forward(input));
    report["windows"]=Json::array();
    int current=0;
    for (const int endpoint:{window,1499}) {
        while (current<endpoint-window) {
            const int stop=std::min(endpoint-window,current+128);
            std::vector<int> tokens;
            for (;current<stop;++current) tokens.push_back(inputAudioBase+codes[current]);
            synchronize(lm.forward(tokens,true));
        }
        capture.phase=std::to_string(prompt+current+1)+"-"+std::to_string(prompt+endpoint);
        Json durations=Json::array();
        recording=true;
        while(current<endpoint) {
            const int token=inputAudioBase+codes[current++];
            const auto start=Clock::now();
            synchronize(lm.forward({token},false));
            durations.push_back(seconds(start)*1000);
        }
        recording=false;
        require(lm.getCurrentHistory()==size_t(prompt+current),"Unexpected CPU history length");
        report["windows"].push_back({{"phase",capture.phase},{"wallMs",durations}});
    }
    report["profile"]=capture.report();
    lm.setDebugCallback({},{});
    require(capture.error.empty()&&capture.pending.empty()&&!capture.nodes.empty(),"CPU callbacks incomplete");
    report["success"]=true;
}
}

int main(int argc, char** argv) {
    if (argc!=5) return 2;
    const std::string model=argv[1], fixture=argv[2], output=argv[3], mode=argv[4];
    Json report={{"success",false},{"backend","MNN CPU High"},{"mode",mode},{"steps",Json::array()}};
    try {
        require(mode=="floating"||mode=="production"||mode=="quality"||mode=="operators","Unsupported replay mode");
        std::filesystem::create_directories(output);
        Json config={{"base_dir",model+"/"},{"llm_model","llm.mnn"},{"llm_weight","llm.mnn.weight"},
            {"llm_config","llm_config.json"},{"tokenizer_file","tokenizer.mtok"},
            {"embedding_file","embeddings_bf16.bin"},{"backend_type","cpu"},{"precision","high"},
            {"memory",mode=="floating"?"normal":"low"},{"power","high"},{"thread_num",4},
            {"reuse_kv",false},{"attention_mode",8},{"hidden_states",false},{"all_logits",false},
            {"cosyvoice_kleidiai",false},{"dynamic_option",mode=="floating"?0:2},
            {"enable_debug",mode=="operators"},{"tmp_path",output+"/"}};
        std::ofstream(output+"/config.json")<<config.dump(2);
        const auto loadStart=Clock::now();
        std::unique_ptr<Llm,decltype(&Llm::destroy)> lm(Llm::createLLM(output+"/config.json"),&Llm::destroy);
        require(lm&&lm->load(),"Music LLM load failed");
        report["loadMs"]=seconds(loadStart)*1000;
        lm->reset();
        lm->generate_init();
        if(mode=="operators") {
            report["scope"]="Music Decode operator callbacks on short and long true-history replay windows";
            profileProductionDecode(fixture,*lm,report);
            std::ofstream(output+"/result.json")<<report.dump(2)<<'\n';
            return 0;
        }
        if(mode=="quality") {
            report["scope"]="Real music tokens with a CPU batched history, then eight single-token accuracy checks at each endpoint";
            compareProductionAccuracy(fixture,*lm,report);
            std::ofstream(output+"/result.json")<<report.dump(2)<<'\n';
            return 0;
        }
        const auto manifest=readJson(fixture+"/fixture.json");
        const int steps=manifest.at("steps"), prefix=manifest.at("prefixSteps");
        constexpr int width=1024, vocab=16385;
        require(steps>prefix&&steps<=768&&prefix>0,"Invalid replay length");
        const auto input=read(fixture+"/steps.f32",size_t(steps)*width*2);
        std::ofstream logits(output+"/logits.f32",std::ios::binary);
        double elapsed=0;
        for (int n=0;n<steps;++n) {
            const auto start=Clock::now();
            auto embed=MNN::Express::_Const(input.data()+size_t(n)*width*2,{1,1,width},MNN::Express::NCHW,halide_type_of<float>());
            auto outputVar=lm->forward(embed);
            require(outputVar.get()&&outputVar->getInfo()&&outputVar->getInfo()->size==vocab,"Cropped music logits missing");
            auto data=outputVar->readMap<float>();
            require(data,"Unable to read cropped music logits");
            const double ms=seconds(start)*1000;
            for (int i=0;i<vocab;++i) require(std::isfinite(data[i]),"Nonfinite reference logit");
            logits.write(reinterpret_cast<const char*>(data),vocab*sizeof(float));
            require(bool(logits),"Could not write reference logits");
            if(n>=prefix) elapsed+=ms;
            report["steps"].push_back({{"index",n},{"wallMs",ms},{"kvPositions",lm->getCurrentHistory()}});
        }
        report["decodeSteps"]=steps-prefix;
        report["decodeWallMsPerToken"]=elapsed/(steps-prefix);
        report["success"]=true;
    } catch (const std::exception& error) {
        report["error"]=error.what();
    }
    std::cout<<report.dump(2)<<'\n';
    std::filesystem::create_directories(output);
    std::ofstream(output+"/result.json")<<report.dump(2)<<'\n';
    return report["success"]==true ? 0 : 1;
}
