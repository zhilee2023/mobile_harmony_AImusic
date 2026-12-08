// Uses the same strict CANN session and tensor contracts as the linked probe.

Json renderVaeStage(Api& api, size_t device, HiAI_ExecuteDevice backend, const std::string& directory,
                    const Json& stage, const std::vector<float>& input, std::vector<float>& output) {
    const LinkedStageSpec spec{stage.at("model").get<std::string>(),
                              stage.at("inputShape").get<Shape>(), stage.at("outputShape").get<Shape>()};
    auto tick = Clock::now();
    LinkedStage executor(api, device, backend, directory, spec);
    Json info = {{"id",stage.at("id")}, {"setupMs",seconds(tick)*1000},
                 {"modelDeviceReadback",int(backend)}, {"fallbackModeReadback",1}};
    output = executor.run(input, info);
    require(std::all_of(output.begin(), output.end(), [](float v) {return std::isfinite(v);}),
            "VAE stage returned non-finite values");
    return info;
}

std::vector<float> renderVaeTiles(Api& api, size_t device, HiAI_ExecuteDevice backend, const std::string& directory,
                                 const Json& stage, const std::vector<float>& input, Json& report, Samples& rss) {
    int channels = stage.at("inputChannels"), width = stage.at("inputFrames");
    int outChannels = stage.at("outputChannels"), outWidth = stage.at("outputFrames");
    require(channels>0&&width>0&&outChannels>0&&outWidth>0&&channels<=256&&outChannels<=256&&
            width<=122880&&outWidth<=122880&&size_t(channels)*width==input.size(),"Invalid VAE stage geometry");
    std::vector<float> joined(size_t(outChannels)*outWidth), output;
    int published = 0;
    for (const auto& tile : stage.at("tiles")) {
        const int start = tile.at("readStart"), end = tile.at("readEnd"), offset = tile.at("outputStart");
        const auto inputShape = tile.at("inputShape").get<Shape>(), outputShape = tile.at("outputShape").get<Shape>();
        require(start>=0&&end>start&&end<=width&&offset==published&&inputShape==Shape{1,channels,end-start}&&
                outputShape.size()==3&&outputShape[0]==1&&outputShape[1]==outChannels&&
                outputShape[2]>0&&outputShape[2]<=outWidth-offset,"Invalid VAE tile contract");
        auto tick = Clock::now();
        const int inTile = end-start, outTile = outputShape[2];
        std::vector<float> activation(size_t(channels)*inTile);
        for (int c=0;c<channels;++c) std::copy_n(input.data()+size_t(c)*width+start,inTile,activation.data()+size_t(c)*inTile);
        double packing = seconds(tick)*1000;
        auto row = renderVaeStage(api,device,backend,directory,tile,activation,output);
        tick = Clock::now();
        for (int c=0;c<outChannels;++c) std::copy_n(output.data()+size_t(c)*outTile,outTile,joined.data()+size_t(c)*outWidth+offset);
        row["hostSliceAndJoinMs"] = packing+seconds(tick)*1000;
        report.push_back(row);
        published += outTile;
        rss.sample();
    }
    require(published==outWidth,"VAE tiles did not cover the requested waveform");
    return joined;
}

Json writeVaeWav(const std::filesystem::path& output, const std::vector<float>& pcm) {
    constexpr uint32_t sampleRate=48000, samples=122880, pcmBytes=samples*4;
    require(pcm.size()==2*samples,"VAE PCM shape mismatch");
    std::ofstream raw(output/"pcm.f32",std::ios::binary);
    raw.write(reinterpret_cast<const char*>(pcm.data()),pcm.size()*sizeof(float));
    raw.close();
    require(raw.good(),"Wrote incomplete float PCM");
    const auto temporary=output/"music.wav.part";
    std::ofstream wav(temporary,std::ios::binary);
    auto little=[&](uint32_t value,int count) {
        for (int i=0;i<count;++i) wav.put(char((value>>(8*i))&255));
    };
    wav.write("RIFF",4);little(pcmBytes+36,4);wav.write("WAVEfmt ",8);
    little(16,4);little(1,2);little(2,2);little(sampleRate,4);little(sampleRate*4,4);
    little(4,2);little(16,2);wav.write("data",4);little(pcmBytes,4);
    double energy=0;
    float peak=0;
    size_t clipped=0;
    for (uint32_t i=0;i<samples;++i) {
        for (size_t c=0;c<2;++c) {
            const float value=pcm[c*samples+i];
            energy+=double(value)*value;
            peak=std::max(peak,std::abs(value));
            clipped+=std::abs(value)>1;
            little(uint16_t(int16_t(std::clamp(value,-1.f,1.f)*32767)),2);
        }
    }
    wav.close();
    require(wav.good()&&energy>0,"VAE WAV was empty or incomplete");
    std::filesystem::rename(temporary,output/"music.wav");
    return {{"sampleRate",sampleRate},{"channels",2},{"samplesPerChannel",samples},
            {"rms",std::sqrt(energy/pcm.size())},{"peak",peak},{"clippedValues",clipped}};
}

void renderPublicVae(Api& api,size_t device,HiAI_ExecuteDevice backend,const std::string& directory,
                     const std::filesystem::path& output,const std::vector<float>& latent,
                     Json& report,Samples& samples) {
    require(latent.size()==64*64,"Expected cropped 64x64 VAE latent");
    Json manifest;
    std::ifstream(directory+"/render-manifest.json")>>manifest;
    std::vector<float> prefix;
    report["prefix"]=renderVaeStage(api,device,backend,directory,manifest.at("prefix"),latent,prefix);
    const auto& stages=manifest.at("stages");
    require(stages.size()==2,"Two tiled stages are required");
    report["stage4"]=Json::array();report["stage5"]=Json::array();
    auto penultimate=renderVaeTiles(api,device,backend,directory,stages[0],prefix,report["stage4"],samples);
    auto pcm=renderVaeTiles(api,device,backend,directory,stages[1],penultimate,report["stage5"],samples);
    report["wav"]=writeVaeWav(output,pcm);
}

size_t hiaiVaeDevice(Api& api) {
    const size_t* devices=nullptr;
    uint32_t count=0;
    require(api.OH_NNDevice_GetAllDevicesID(&devices,&count)==0&&devices&&count>0,"No NN devices");
    auto hiai=std::find_if(devices,devices+count,[&](size_t id) {
        const char* name=nullptr;
        return api.OH_NNDevice_GetName(id,&name)==0&&name&&std::string(name)=="HIAI_F";
    });
    require(hiai!=devices+count,"CANN HIAI_F is absent");
    return *hiai;
}

int runVaeRenderer(const std::string& directory,const std::string& sink,const std::string& latentPath,bool cpu) {
    Json report={{"success",false},{"backend",cpu?"CANN CPU":"CANN NPU"},{"pid",getpid()}};
    Samples samples;
    const auto start=Clock::now();
    try {
        const auto latent=read<float>(latentPath,64*256*sizeof(float));
        require(latent.size()==64*256,"Expected original 64x256 DiT latent");
        std::vector<float> cropped(64*64);
        for(int c=0;c<64;++c) std::copy_n(latent.data()+c*256,64,cropped.data()+c*64);
        Api api;
        const auto backend=cpu?HIAI_EXECUTE_DEVICE_CPU:HIAI_EXECUTE_DEVICE_NPU;
        renderPublicVae(api,hiaiVaeDevice(api),backend,directory,std::filesystem::path(sink).parent_path(),
                        cropped,report,samples);
        report["success"]=true;
    } catch(const std::exception& e) {
        report["error"]=e.what();
    }
    report["elapsedSeconds"]=seconds(start);
    samples.sample();
    report["sampledProcessPeakRssMiB"]=samples.peak.load()/1024.;
    std::ofstream(sink)<<report.dump(2);
    return report["success"]==true?0:1;
}
