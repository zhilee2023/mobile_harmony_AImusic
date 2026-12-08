// Same first-block OM and the two captured CFG forward inputs on either backend.

int runDitCfgReplay(const std::string& directory,const std::string& sink,const std::string& backendName) {
    if(backendName!="cpu"&&backendName!="npu")return 2;
    const auto backend=backendName=="cpu"?HIAI_EXECUTE_DEVICE_CPU:HIAI_EXECUTE_DEVICE_NPU;
    Json report={{"success",false},{"backend",backendName},{"batch",2},{"windowFrames",256},
                 {"timesteps",{0.0,0.5}},{"scope","Replay of one DiT block for both CFG steps"},
                 {"rounds",Json::array()}};
    Samples samples;
    try {
        const LinkedStageSpec spec{"block-rank4",{2,1200,1,264},{2,1200,1,256}};
        std::vector<std::vector<float>> inputs,references;
        for(int step=1;step<=2;++step){
            const auto path=directory+"/step-"+std::to_string(step);
            inputs.push_back(read<float>(path+"-input.f32",linkedElements(spec.input)*sizeof(float)));
            references.push_back(read<float>(path+"-reference.f32",linkedElements(spec.output)*sizeof(float)));
        }
        Api api;
        const auto device=hiaiVaeDevice(api);
        const auto start=Clock::now();
        LinkedStage model(api,device,backend,directory,spec);
        report["setupMs"]=seconds(start)*1000;
        report["modelDeviceReadback"]=int(backend);
        report["fallbackModeReadback"]=int(HIAI_FALLBACK_DISABLED);
        for(int run=0;run<6;++run){
            Json window={{"steps",Json::array()},{"kind",run?"warm":"first"}};
            double wall=0,compute=0;
            for(int step=0;step<2;++step){
                Json timing;
                const auto tick=Clock::now();
                const auto& value=model.run(inputs[step],timing);
                wall+=seconds(tick)*1000;
                compute+=timing.at("runSyncMs").get<double>();
                const double error=linkedError(value,references[step]);
                require(error<=0.01,"DiT step exceeds 1% relative L2");
                timing["relativeL2"]=error;
                timing["t"]=step*.5;
                window["steps"].push_back(std::move(timing));
            }
            window["twoReplayWallMs"]=wall;
            window["twoRunSyncMs"]=compute;
            report["rounds"].push_back(std::move(window));
        }
        report["success"]=true;
    } catch(const std::exception& error){
        report["error"]=error.what();
    }
    samples.sample();
    report["sampledProcessPeakRssMiB"]=samples.peak.load()/1024.;
    std::ofstream(sink)<<report.dump(2);
    return report["success"]==true?0:1;
}

int runDitFullCfg(const std::string& directory,const std::string& sink,const std::string& backendName) {
    if(backendName!="cpu"&&backendName!="npu")return 2;
    const auto backend=backendName=="cpu"?HIAI_EXECUTE_DEVICE_CPU:HIAI_EXECUTE_DEVICE_NPU;
    constexpr int frames=256, width=1200, channels=64, stride=frames+1;
    constexpr int latentSize=channels*frames, payloadSize=2*width*stride;
    const LinkedStageSpec spec{"music-dit",{2,width,1,stride},{2,channels,1,frames}};
    Json report={{"success",false},{"backend",backendName},{"batch",2},{"windowFrames",frames},
                 {"layers",22},{"cfgScale",1.5},{"timesteps",{0.0,0.5}},
                 {"fallbackDisabledRequested",true},{"rounds",Json::array()}};
    Samples samples;
    try {
        const auto load=[&](const std::string& file, size_t count) {
            auto data=read<float>(directory+"/"+file+".f32",count*sizeof(float));
            require(data.size()==count,"Incomplete full DiT fixture: "+file);
            return data;
        };
        const auto input=load("step-1-input",payloadSize);
        const auto secondInput=load("step-2-input",payloadSize);
        const auto firstVelocity=load("step-1-reference",2*latentSize);
        const auto secondVelocity=load("step-2-reference",2*latentSize);
        const auto finalReference=load("final-latent",latentSize);
        Api api;
        const auto device=hiaiVaeDevice(api);
        const auto start=Clock::now();
        LinkedStage model(api,device,backend,directory,spec,1024ULL*1024*1024);
        report["setupMs"]=seconds(start)*1000;
        report["modelDeviceReadback"]=int(backend);
        report["fallbackModeReadback"]=int(HIAI_FALLBACK_DISABLED);
        for(int run=0;run<4;++run){
            Json first,second;
            const auto wall=Clock::now();
            auto payload=input;
            std::vector<float> latent(latentSize);
            for(int c=0;c<channels;++c)
                std::copy_n(payload.data()+(width-channels+c)*stride,frames,latent.data()+c*frames);
            auto update=[&](const std::vector<float>& velocity) {
                for(int i=0;i<latentSize;++i)
                    latent[i]+=.5f*(velocity[i]+1.5f*(velocity[i+latentSize]-velocity[i]));
            };
            const auto& velocity1=model.run(payload,first);
            if(run==0)first["relativeL2"]=linkedError(velocity1,firstVelocity);
            update(velocity1);
            for(int row=0;row<2*width;++row)
                payload[row*stride+frames]=secondInput[row*stride+frames];
            for(int b=0;b<2;++b)for(int c=0;c<channels;++c)
                std::copy_n(latent.data()+c*frames,frames,payload.data()+(b*width+width-channels+c)*stride);
            update(model.run(payload,second));
            const double twoStepsWallMs=seconds(wall)*1000;
            const double finalError=linkedError(latent,finalReference);
            report["rounds"].push_back({{"kind",run?"warm":"first"},{"steps",{first,second}},
                {"twoStepsWallMs",twoStepsWallMs},{"twoRunSyncMs",first.at("runSyncMs").get<double>()+second.at("runSyncMs").get<double>()},
                {"finalLatentRelativeL2",finalError}});
            require(finalError<=0.01,"Full DiT CFG latent exceeds 1% relative L2");
            if(run==0){
                Json replay;
                const double error=linkedError(model.run(secondInput,replay),secondVelocity);
                report["matchedSecondStep"]=std::move(replay);
                report["matchedSecondStep"]["relativeL2"]=error;
                require(error<=0.01&&first.at("relativeL2").get<double>()<=0.01,
                        "Full DiT velocity exceeds 1% relative L2 on matched inputs");
            }
        }
        report["success"]=true;
    } catch(const std::exception& error){report["error"]=error.what();}
    samples.sample();
    report["sampledProcessPeakRssMiB"]=samples.peak.load()/1024.;
    std::ofstream(sink)<<report.dump(2);
    return report["success"]==true?0:1;
}
