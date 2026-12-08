// Explicit single-head KV contract for NNRT. MNN owns the host KV tensor.

constexpr int kvWidth=64, kvStride=1024, kvSteps=24, kvFixtureRows=524;

int kvBucket(int count) {
    for(int capacity:{64,128,512,1024}) {
        if(count<=capacity)return capacity;
    }
    throw std::runtime_error("KV position exceeds supported buckets");
}

double kvMedian(std::vector<double> times) {
    std::sort(times.begin(),times.end());
    const auto middle=times.size()/2;
    return times.size()%2?times[middle]:(times[middle-1]+times[middle])/2;
}

void probeKvSequence(Api& api,size_t device,HiAI_ExecuteDevice backend,const std::string& directory,
                     const std::string& mode,int prefix,Json& report,Samples& samples) {
    const bool hostUpdates=mode=="host"||mode=="chunk";
    const bool indexedUpdate=mode.compare(0,7,"scatter")==0;
    const auto graphMode=hostUpdates?"host":mode;
    const auto keys=read<float>(directory+"/k.f32",kvFixtureRows*kvWidth*sizeof(float));
    const auto values=read<float>(directory+"/v.f32",kvFixtureRows*kvWidth*sizeof(float));
    const auto queries=read<float>(directory+"/q.f32",kvSteps*kvWidth*sizeof(float));
    const auto reference=read<float>(directory+"/context-"+std::to_string(prefix)+".f32",kvSteps*kvWidth*sizeof(float));
    require(keys.size()==kvFixtureRows*kvWidth&&values.size()==keys.size()&&queries.size()==kvSteps*kvWidth&&
            reference.size()==queries.size(),"Wrong KV fixture size");
    std::unique_ptr<MNN::Tensor> storage(MNN::Tensor::create<float>({2,kvWidth,kvStride}));
    require(storage&&storage->host<float>(),"MNN tensor allocation failed");
    auto* cache=storage->host<float>();
    std::fill_n(cache,2*kvWidth*kvStride,0.f);
    auto lane=[cache](int plane,int channel){return cache+(plane*kvWidth+channel)*kvStride;};
    for(int position=0;position<prefix;++position) {
        for(int channel=0;channel<kvWidth;++channel) {
            lane(0,channel)[position]=keys[position*kvWidth+channel];
            lane(1,channel)[position]=values[position*kvWidth+channel];
        }
    }
    std::unique_ptr<LinkedStage> executor;
    std::vector<float> input;
    std::vector<double> forwardTimes,stepTimes;
    int currentCapacity=0;
    double contextDifference=0,contextEnergy=0,cacheDifference=0,cacheEnergy=0;
    report["builds"]=Json::array();
    report["steps"]=Json::array();
    for(int step=0;step<kvSteps;++step) {
        const int position=prefix+step;
        const int capacity=kvBucket(mode=="chunk"?position+1:prefix+kvSteps);
        const int inputWidth=3*capacity+1+(hostUpdates?0:(indexedUpdate?3:2+capacity));
        const int outputWidth=hostUpdates?1:2*capacity+1;
        report["activePosition"]=position;
        if(currentCapacity!=capacity) {
            report["phase"]="build";
            const auto begin=Clock::now();
            executor.reset();
            const LinkedStageSpec spec{"kv-"+graphMode+"-"+std::to_string(capacity),
                                       {1,kvWidth,1,inputWidth},{1,kvWidth,1,outputWidth}};
            report["activeModel"]=spec.path;
            executor=std::make_unique<LinkedStage>(api,device,backend,directory,spec);
            input.resize(kvWidth*inputWidth);
            report["builds"].push_back({{"capacity",capacity},{"position",position},
                                         {"setupMs",seconds(begin)*1000},{"modelDeviceReadback",int(backend)},
                                         {"fallbackModeReadback",int(HIAI_FALLBACK_DISABLED)}});
            currentCapacity=capacity;
        }
        report["phase"]="run";
        const auto start=Clock::now();
        for(int c=0;c<kvWidth;++c) {
            auto* row=input.data()+size_t(c)*inputWidth;
            const float freshK=keys[position*kvWidth+c],freshV=values[position*kvWidth+c];
            if(hostUpdates) {
                lane(0,c)[position]=freshK;
                lane(1,c)[position]=freshV;
            }
            row[0]=queries[step*kvWidth+c];
            std::copy_n(lane(0,c),capacity,row+1);
            std::copy_n(lane(1,c),capacity,row+capacity+1);
            std::fill_n(row+2*capacity+1,position+1,0.f);
            std::fill_n(row+2*capacity+position+2,capacity-position-1,-10000.f);
            if(!hostUpdates) {
                const int offset=3*capacity+1;
                row[offset]=freshK;
                row[offset+1]=freshV;
                if(indexedUpdate)row[offset+2]=float(position);
                else {
                    std::fill_n(row+offset+2,capacity,0.f);
                    row[offset+2+position]=1.f;
                }
            }
        }
        const double marshal=seconds(start)*1000;
        Json timings;
        const auto& output=executor->run(input,timings);
        if(!hostUpdates) {
            for(int c=0;c<kvWidth;++c) {
                const auto* row=output.data()+size_t(c)*outputWidth;
                std::copy_n(row+1,capacity,lane(0,c));
                std::copy_n(row+capacity+1,capacity,lane(1,c));
            }
        }
        const double stepMs=seconds(start)*1000;
        forwardTimes.push_back(timings.at("runSyncMs").get<double>());
        stepTimes.push_back(stepMs);
        report["phase"]="validate";
        for(int c=0;c<kvWidth;++c) {
            const double expected=reference[step*kvWidth+c],actual=output[c*outputWidth];
            require(std::isfinite(actual),"Non-finite attention output");
            contextDifference+=(actual-expected)*(actual-expected);
            contextEnergy+=expected*expected;
            for(int p=0;p<capacity;++p) {
                const double expectedK=p<=position?keys[p*kvWidth+c]:0;
                const double expectedV=p<=position?values[p*kvWidth+c]:0;
                const double actualK=lane(0,c)[p],actualV=lane(1,c)[p];
                require(std::isfinite(actualK)&&std::isfinite(actualV),"Non-finite cache");
                cacheDifference+=(actualK-expectedK)*(actualK-expectedK)+(actualV-expectedV)*(actualV-expectedV);
                cacheEnergy+=expectedK*expectedK+expectedV*expectedV;
            }
        }
        timings.update(Json{{"position",position},{"capacity",capacity},{"hostMarshalMs",marshal},
                            {"stepMs",stepMs},{"inputBytes",input.size()*sizeof(float)},
                            {"outputBytes",output.size()*sizeof(float)}});
        report["steps"].push_back(std::move(timings));
        samples.sample();
    }
    report["medianRunSyncMs"]=kvMedian(forwardTimes);
    report["medianStepMs"]=kvMedian(stepTimes);
    report["contextRelativeL2"]=std::sqrt(contextDifference/contextEnergy);
    report["cacheRelativeL2"]=std::sqrt(cacheDifference/cacheEnergy);
    require(report["contextRelativeL2"].get<double>()<=0.01&&report["cacheRelativeL2"].get<double>()<=0.01,
            "Attention or recurrent KV exceeds 1% relative L2");
    report["successful"]=true;
    report["phase"]="done";
}

int runKvProbe(const std::string& directory,const std::string& sink,const std::string& mode,
               const std::string& deviceName) {
    if((mode!="host"&&mode!="chunk"&&mode!="scatter"&&mode!="mask"&&
        mode!="scatter-fp16"&&mode!="scatter-nd"&&mode!="scatter-int32") ||
       (deviceName!="cpu"&&deviceName!="npu"))return 2;
    const auto backend=deviceName=="cpu"?HIAI_EXECUTE_DEVICE_CPU:HIAI_EXECUTE_DEVICE_NPU;
    Json report={{"backend",deviceName},{"mode",mode},{"sequences",Json::array()},{"success",false},
                 {"scope","Synthetic single-head attention. Host KV storage is an MNN tensor; graph-update modes return cache each invocation."}};
    Samples samples;
    try {
        Api api;
        const auto device=hiaiVaeDevice(api);
        bool success=true;
        for(int prefix:{56,500}) {
            Json row={{"prefix",prefix},{"successful",false},{"phase","fixture"}};
            try {
                probeKvSequence(api,device,backend,directory,mode,prefix,row,samples);
            } catch(const std::exception& error) {
                row["error"]=error.what();
                success=false;
            }
            report["sequences"].push_back(std::move(row));
        }
        report["success"]=success;
    } catch(const std::exception& error) {
        report["error"]=error.what();
    }
    report["sampledProcessPeakRssMiB"]=samples.peak.load()/1024.;
    std::ofstream(sink)<<report.dump(2);
    return report["success"]==true?0:1;
}
