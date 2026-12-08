// Cross-backend diagnostic with real tensor hand-offs and the full public VAE.

struct DiagnosticBackends {
    HiAI_ExecuteDevice prefill;
    HiAI_ExecuteDevice decode;
    HiAI_ExecuteDevice dit;
    HiAI_ExecuteDevice vae;
};

const char* diagnosticBackendName(HiAI_ExecuteDevice backend) {
    return backend==HIAI_EXECUTE_DEVICE_CPU?"CANN CPU":"CANN NPU";
}

void buildDiagnosticLatent(Api& api,size_t device,const DiagnosticBackends& backends,
                           const std::string& directory,std::vector<float>& latent,Json& report) {
    constexpr int channels=1024, prefillPositions=513, produced=64;
    constexpr int ditFeatures=1200, ditInputFrames=264, ditOutputFrames=256, conditionOffset=112;
    constexpr int noiseOffset=1136, latentChannels=64;
    const LinkedStageSpec prefillSpec{"projection/llm-proj-prefill",{1,1024,1,513},{1,3072,1,513}};
    const LinkedStageSpec decodeSpec{"projection/llm-proj-decode",{1,1024,1,1},{1,3072,1,1}};
    std::vector<float> next(channels),anchor(channels);
    auto ditInput=read<float>(directory+"/dit/block-rank4-input.f32",16*1024*1024);
    require(ditInput.size()==size_t(2)*ditFeatures*ditInputFrames,"Invalid DiT diagnostic fixture");
    auto condition=[&](int frame,const std::vector<float>& vector) {
        for(int c=0;c<channels;++c) {
            ditInput[(ditFeatures+conditionOffset+c)*ditInputFrames+frame]+=0.25f*vector[c];
        }
    };
    {
        report["activeStage"]="prefill";
        const auto input=read<float>(directory+"/"+prefillSpec.path+"-input.f32",16*1024*1024);
        Json spec={{"id","synthetic-prefill-projection"},{"model",prefillSpec.path},
                   {"inputShape",prefillSpec.input},{"outputShape",prefillSpec.output}};
        std::vector<float> output;
        report["prefill"]=renderVaeStage(api,device,backends.prefill,directory,spec,input,output);
        report["prefill"]["positions"]=prefillPositions;
        for(int c=0;c<channels;++c) anchor[c]=output[c*prefillPositions+prefillPositions-1];
        next=anchor;
        condition(0,anchor);
    }
    {
        report["activeStage"]="decode";
        auto tick=Clock::now();
        LinkedStage stage(api,device,backends.decode,directory,decodeSpec);
        const double setup=seconds(tick)*1000;
        double forward=0,inputCopy=0,outputCopy=0;
        tick=Clock::now();
        for(int frame=1;frame<produced;++frame) {
            Json row;
            const auto& output=stage.run(next,row);
            for(int c=0;c<channels;++c) {
                require(std::isfinite(output[c]),"Non-finite recurrent projection");
                next[c]=0.75f*anchor[c]+0.25f*output[c];
            }
            condition(frame,next);
            forward+=row.at("runSyncMs").get<double>();
            inputCopy+=row.at("inputCopyMs").get<double>();
            outputCopy+=row.at("outputCopyMs").get<double>();
        }
        report["decode"]={{"id","synthetic-recurrent-projection"},{"steps",produced-1},
                          {"setupMs",setup},{"loopWallMs",seconds(tick)*1000},{"runSyncMs",forward},
                          {"meanRunSyncMs",forward/(produced-1)},{"inputCopyMs",inputCopy},
                          {"outputCopyMs",outputCopy},{"modelDeviceReadback",int(backends.decode)},
                          {"fallbackModeReadback",int(HIAI_FALLBACK_DISABLED)}};
    }
    report["activeStage"]="dit";
    Json spec={{"id","real-first-dit-block"},{"model","dit/block-rank4"},
               {"inputShape",Shape{2,1200,1,264}},{"outputShape",Shape{2,1200,1,256}}};
    std::vector<float> ditOutput;
    report["dit"]=renderVaeStage(api,device,backends.dit,directory,spec,ditInput,ditOutput);
    report["dit"]["blockCount"]=1;
    auto tick=Clock::now();
    latent.resize(latentChannels*produced);
    for(int c=0;c<latentChannels;++c) {
        for(int frame=0;frame<produced;++frame) {
            latent[c*produced+frame]=0.25f*ditOutput[(ditFeatures+noiseOffset+c)*ditOutputFrames+frame];
        }
    }
    report["ditToVaeBridgeMs"]=seconds(tick)*1000;
}

int runDiagnosticMusic(const std::string& directory,const std::string& sink,const DiagnosticBackends& backends) {
    const bool uniform=backends.prefill==backends.decode && backends.prefill==backends.dit &&
                       backends.prefill==backends.vae;
    Json report={{"success",false},{"backend",uniform?diagnosticBackendName(backends.prefill):"CANN mixed"},
                 {"requestedBackends",{{"prefill",diagnosticBackendName(backends.prefill)},
                                        {"decode",diagnosticBackendName(backends.decode)},
                                        {"dit",diagnosticBackendName(backends.dit)},
                                        {"vae",diagnosticBackendName(backends.vae)}}},
                 {"pid",getpid()},{"activeStage","setup"},
                 {"scope","Synthetic prefill and recurrent projections, real first DiT block, full public VAE. No language model, KV, complete diffusion, or music quality claim."}};
    Samples samples;
    const auto start=Clock::now();
    try {
        Api api;
        const size_t device=hiaiVaeDevice(api);
        const auto output=std::filesystem::path(sink).parent_path();
        std::vector<float> latent;
        buildDiagnosticLatent(api,device,backends,directory,latent,report);
        report["leadFinishedSeconds"]=seconds(start);
        report["activeStage"]="vae";
        const auto vaeStart=Clock::now();
        report["vae"]=Json::object();
        renderPublicVae(api,device,backends.vae,directory,output,latent,report["vae"],samples);
        report["vaeSeconds"]=seconds(vaeStart);
        report["wavReadySeconds"]=seconds(start);
        report["activeStage"]="write-latent";
        std::ofstream latentFile(output/"latent.f32",std::ios::binary);
        latentFile.write(reinterpret_cast<const char*>(latent.data()),latent.size()*sizeof(float));
        latentFile.close();
        require(latentFile.good(),"Cannot store diagnostic VAE latent");
        report["success"]=true;
        report.erase("activeStage");
    } catch(const std::exception& error) {
        report["error"]=error.what();
    }
    samples.sample();
    report["processElapsedSeconds"]=seconds(start);
    report["sampledProcessPeakRssMiB"]=samples.peak.load()/1024.;
    std::ofstream(sink)<<report.dump(2);
    return report["success"]==true?0:1;
}
