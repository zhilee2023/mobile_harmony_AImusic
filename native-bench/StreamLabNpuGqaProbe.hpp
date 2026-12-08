// Qwen3-0.6B first-layer GQA, including the public checkpoint's O projection.

constexpr int gqaKvHeads=8, gqaHeadDim=128, gqaChannels=gqaKvHeads*gqaHeadDim;
constexpr int gqaSteps=48, gqaRows=513+gqaSteps, gqaStride=1024;

int gqaMaskSlots(int capacity){return (capacity+gqaChannels-1)/gqaChannels;}

int gqaLayoutCapacity(std::string_view mode) {
    constexpr std::string_view token="layout-token-", channel="layout-channel-";
    if(mode.substr(0,token.size())==token)mode.remove_prefix(token.size());
    else if(mode.substr(0,channel.size())==channel)mode.remove_prefix(channel.size());
    else return 0;
    if(mode=="576")return 576;
    if(mode=="640")return 640;
    if(mode=="1024")return 1024;
    return 0;
}

void gqaPackTokenRows(float* input,const float* q,const float* k,const float* v,int position,
                      int capacity,bool seed) {
    const int slots=gqaMaskSlots(capacity), width=2*capacity+2+slots;
    if(seed)std::fill_n(input,size_t(gqaChannels)*width,0.f);
    auto mask=[&](int p)->float& {
        const int perHead=slots*gqaHeadDim;
        return input[(size_t(p/perHead)*width+width-slots)*gqaHeadDim+p%perHead];
    };
    if(seed) {
        for(int p=position+1;p<capacity;++p)mask(p)=-10000.f;
    }
    mask(position)=0.f;
    const int first=seed?0:position;
    for(int h=0;h<gqaKvHeads;++h) {
        auto* block=input+size_t(h)*width*gqaHeadDim;
        std::copy_n(q+(2*gqaChannels)*position+h*2*gqaHeadDim,2*gqaHeadDim,block);
        for(int p=first;p<=position;++p) {
            const int index=p*gqaChannels+h*gqaHeadDim;
            std::copy_n(k+index,gqaHeadDim,block+(p+2)*gqaHeadDim);
            std::copy_n(v+index,gqaHeadDim,block+(p+2+capacity)*gqaHeadDim);
        }
    }
}

class GqaQkvProjection {
public:
    explicit GqaQkvProjection(const std::string& directory,int rows=gqaRows)
        : rows_(rows),
          hidden_(read<float>(directory+"/normalized-hidden.f32",size_t(rows)*gqaChannels*sizeof(float))),
          coefficients_(read<float>(directory+"/norm-rope.f32",size_t(2)*(rows+1)*gqaHeadDim*sizeof(float))) {
        require(hidden_.size()==size_t(rows)*gqaChannels&&
                coefficients_.size()==size_t(2)*(rows+1)*gqaHeadDim,"Wrong QKV input fixtures");
    }

    void seed(Api& api,size_t device,HiAI_ExecuteDevice backend,const std::string& directory,
              int prefix,float* keys,float* values,Json& result) {
        constexpr int positions=513;
        auto tick=Clock::now();
        LinkedStage stage(api,device,backend,directory,spec(positions));
        result["setupMs"]=seconds(tick)*1000;
        tick=Clock::now();
        auto* input=stage.mappedInput();
        for(int c=0;c<gqaChannels;++c) {
            for(int p=0;p<positions;++p)input[c*positions+p]=hidden_[p*gqaChannels+c];
        }
        result["hostPackMs"]=seconds(tick)*1000;
        const auto& raw=stage.runMapped(result);
        tick=Clock::now();
        for(int p=0;p<prefix;++p)convert(raw,p,positions,p,nullptr,keys,values);
        result["hostNormRopeMs"]=seconds(tick)*1000;
        result["positions"]=positions;
        result["usedPositions"]=prefix;
    }

    void initDecode(Api& api,size_t device,HiAI_ExecuteDevice backend,const std::string& directory) {
        decode_=std::make_unique<LinkedStage>(api,device,backend,directory,spec(1));
    }

    void step(int position,float* queries,float* keys,float* values,Json& result) {
        auto tick=Clock::now();
        std::copy_n(hidden_.data()+position*gqaChannels,gqaChannels,decode_->mappedInput());
        result["hostPackMs"]=seconds(tick)*1000;
        const auto& raw=decode_->runMapped(result);
        tick=Clock::now();
        convert(raw,0,1,position,queries,keys,values);
        result["hostNormRopeMs"]=seconds(tick)*1000;
    }

private:
    static LinkedStageSpec spec(int positions) {
        return {"qkv-"+std::to_string(positions),
                {1,gqaChannels,1,positions},{1,4*gqaChannels,1,positions}};
    }

    void convert(const std::vector<float>& raw,int row,int positions,int position,
                 float* queries,float* keys,float* values) const {
        const auto* cos=coefficients_.data()+(2+position)*gqaHeadDim;
        const auto* sin=coefficients_.data()+(2+rows_+position)*gqaHeadDim;
        auto transform=[&](int offset,int heads,const float* weight,float* target) {
            for(int h=0;h<heads;++h) {
                float normalized[gqaHeadDim];
                float energy=0;
                const int feature=offset+h*gqaHeadDim;
                for(int d=0;d<gqaHeadDim;++d) {
                    const float x=raw[(feature+d)*positions+row];
                    normalized[d]=x*weight[d];
                    energy+=x*x;
                }
                const float inv=1.f/std::sqrt(energy/gqaHeadDim+1e-6f);
                for(int d=0;d<gqaHeadDim/2;++d) {
                    const int other=d+gqaHeadDim/2;
                    target[h*gqaHeadDim+d]=inv*(normalized[d]*cos[d]-normalized[other]*sin[d]);
                    target[h*gqaHeadDim+other]=inv*(normalized[other]*cos[other]+normalized[d]*sin[other]);
                }
            }
        };
        if(queries)transform(0,2*gqaKvHeads,coefficients_.data(),queries+position*2*gqaChannels);
        transform(2*gqaChannels,gqaKvHeads,coefficients_.data()+gqaHeadDim,keys+position*gqaChannels);
        for(int c=0;c<gqaChannels;++c)values[position*gqaChannels+c]=raw[(3*gqaChannels+c)*positions+row];
    }

    int rows_;
    std::vector<float> hidden_, coefficients_;
    std::unique_ptr<LinkedStage> decode_;
};

void gqaSequence(Api& api,size_t device,HiAI_ExecuteDevice prefillBackend,HiAI_ExecuteDevice backend,
                 const std::string& directory,
                 const std::string& mode,int prefix,Json& report,Samples& samples) {
    const bool mapped=mode!="bulk-1024"&&mode!="bulk-640";
    const bool projected=mode=="projected-buckets";
    const int layoutCapacity=gqaLayoutCapacity(mode);
    const bool tokenMajor=layoutCapacity&&mode.compare(0,13,"layout-token-")==0;
    const bool direct=mode=="shared-640"||mode=="fd-640"||layoutCapacity;
    auto inputSequence=[&](const std::string& filename,int width) {
        const size_t count=size_t(gqaRows)*width;
        if(projected)return std::vector<float>(count);
        auto data=read<float>(directory+"/"+filename+".f32",count*sizeof(float));
        require(data.size()==count,"Wrong GQA fixture "+filename);
        return data;
    };
    auto queries=inputSequence("q",2*gqaChannels);
    auto keys=inputSequence("k",gqaChannels);
    auto values=inputSequence("v",gqaChannels);
    const auto reference=read<float>(directory+"/context-"+std::to_string(prefix)+".f32",
                                     size_t(gqaSteps)*gqaChannels*sizeof(float));
    require(reference.size()==size_t(gqaSteps)*gqaChannels,"Wrong GQA reference");
    std::unique_ptr<MNN::Tensor> storage;
    float* cache=nullptr;
    if(!direct) {
        storage.reset(MNN::Tensor::create<float>({2,gqaChannels,gqaStride}));
        require(storage&&storage->host<float>(),"MNN cache tensor allocation failed");
        cache=storage->host<float>();
        std::fill_n(cache,2*gqaChannels*gqaStride,0.f);
    }
    auto lane=[cache](int plane,int channel){return cache+(plane*gqaChannels+channel)*gqaStride;};
    auto append=[&](int position) {
        for(int c=0;c<gqaChannels;++c) {
            lane(0,c)[position]=keys[position*gqaChannels+c];
            lane(1,c)[position]=values[position*gqaChannels+c];
        }
    };
    auto capacities=std::vector<int>{mode=="bulk-1024"||mode=="mapped-1024"?1024:640};
    if(layoutCapacity) {
        capacities.front()=layoutCapacity;
        report["inputLayout"]=tokenMajor?"token-major":"channel-major";
    }
    if((mode=="mapped-buckets"||projected)&&prefix<512)capacities.insert(capacities.begin(),512);
    report["builds"]=Json::array();
    report["steps"]=Json::array();
    report["phase"]="build";
    std::vector<std::unique_ptr<LinkedStage>> stages;
    std::unique_ptr<MNN::Tensor> sharedView;
    for(int capacity:capacities) {
        const auto begin=Clock::now();
        const int width=2*capacity+3;
        const Shape inputShape=tokenMajor?Shape{1,gqaKvHeads,width,gqaHeadDim}:
                                         Shape{1,gqaKvHeads,gqaHeadDim,width};
        const LinkedStageSpec spec{"gqa-"+std::to_string(capacity)+(tokenMajor?"-token":""),
                                   inputShape,{1,gqaChannels,1,1}};
        report["activeModel"]=spec.path;
        stages.push_back(std::make_unique<LinkedStage>(api,device,backend,directory,spec));
        if(direct) {
            auto& stage=*stages.back();
            if(mode=="fd-640")report["fdAlias"]=stage.useInputFdAlias(device);
            sharedView.reset(MNN::Tensor::create<float>(spec.input,stage.mappedInput(),MNN::Tensor::CAFFE));
            require(sharedView&&sharedView->host<float>()==stage.mappedInput(),"MNN host pointer differs from NNRT");
            report["sharedMnnView"]=true;
            report["owningAllocation"]="NNRT";
        }
        report["builds"].push_back({{"capacity",capacity},{"setupMs",seconds(begin)*1000},
                                    {"modelDeviceReadback",int(backend)},
                                    {"fallbackModeReadback",int(HIAI_FALLBACK_DISABLED)}});
    }
    std::unique_ptr<GqaQkvProjection> projection;
    if(projected) {
        report["phase"]="prefill-projection";
        auto tick=Clock::now();
        projection=std::make_unique<GqaQkvProjection>(directory);
        report["projectedPrefill"]=Json::object();
        projection->seed(api,device,prefillBackend,directory,prefix,keys.data(),values.data(),report["projectedPrefill"]);
        report["projectedPrefill"]["elapsedMs"]=seconds(tick)*1000;
        report["projectedPrefill"]["modelDeviceReadback"]=int(prefillBackend);
        report["projectedPrefill"]["fallbackModeReadback"]=int(HIAI_FALLBACK_DISABLED);
        report["phase"]="decode-projection-build";
        tick=Clock::now();
        projection->initDecode(api,device,backend,directory);
        report["decodeProjectionSetupMs"]=seconds(tick)*1000;
    }
    auto begin=Clock::now();
    if(!direct) {
        for(int i=0;i<prefix;++i)append(i);
    }
    report["hostPrefixSeedMs"]=seconds(begin)*1000;

    std::vector<float> bulk;
    if(!mapped)bulk.resize(size_t(gqaChannels)*(2*capacities.front()+3));
    std::vector<double> forwards, steps, marshals;
    double diff=0, magnitude=0;
    int previous=0;
    for(int step=0;step<gqaSteps;++step) {
        const int position=prefix+step;
        const size_t index=position>=capacities.front()?capacities.size()-1:0;
        const int capacity=capacities[index], width=2*capacity+3;
        auto& stage=*stages[index];
        require(position<capacity,"Decode exceeded GQA bucket");
        report["activePosition"]=position;
        const bool seed=previous!=capacity;
        const auto tick=Clock::now();
        Json timings;
        if(projection) {
            report["phase"]="decode-projection";
            timings["qkvProjection"]=Json::object();
            projection->step(position,queries.data(),keys.data(),values.data(),timings["qkvProjection"]);
        }
        report["phase"]="run";
        const auto marshalStart=Clock::now();
        if(!direct)append(position);
        auto* input=direct?sharedView->host<float>():(mapped?stage.mappedInput():bulk.data());
        if(tokenMajor) {
            gqaPackTokenRows(input,queries.data(),keys.data(),values.data(),position,capacity,seed);
        } else {
            for(int channel=0;channel<gqaChannels;++channel) {
                const int groupHead=channel/gqaHeadDim*2;
                const int dimension=channel%gqaHeadDim;
                auto* row=input+size_t(channel)*width;
                row[0]=queries[position*2*gqaChannels+groupHead*gqaHeadDim+dimension];
                row[1]=queries[position*2*gqaChannels+(groupHead+1)*gqaHeadDim+dimension];
                if(direct) {
                    if(seed) {
                        for(int p=0;p<capacity;++p) {
                            row[p+2]=p<=position?keys[p*gqaChannels+channel]:0.f;
                            row[p+2+capacity]=p<=position?values[p*gqaChannels+channel]:0.f;
                        }
                        row[width-1]=(channel>position&&channel<capacity)?-10000.f:0.f;
                    } else {
                        row[position+2]=keys[position*gqaChannels+channel];
                        row[position+2+capacity]=values[position*gqaChannels+channel];
                    }
                } else if(seed||!mapped) {
                    std::copy_n(lane(0,channel),capacity,row+2);
                    std::copy_n(lane(1,channel),capacity,row+2+capacity);
                    row[width-1]=(channel>position&&channel<capacity)?-10000.f:0.f;
                } else {
                    row[position+2]=lane(0,channel)[position];
                    row[position+2+capacity]=lane(1,channel)[position];
                }
            }
            input[size_t(position)*width+width-1]=0.f;
        }
        const double marshal=seconds(marshalStart)*1000;
        const auto& output=mapped?stage.runMapped(timings):stage.run(bulk,timings);
        const double wall=seconds(tick)*1000;
        for(int channel=0;channel<gqaChannels;++channel) {
            const double expected=reference[step*gqaChannels+channel], actual=output[channel];
            require(std::isfinite(actual),"Non-finite GQA projection");
            diff+=(actual-expected)*(actual-expected);
            magnitude+=expected*expected;
        }
        const auto writeBytes=seed||!mapped?size_t(gqaChannels)*width*sizeof(float):
                                                            (4*gqaChannels+1)*sizeof(float);
        timings.update(Json{{"position",position},{"capacity",capacity},{"newBucket",seed},
                            {"stepMs",wall},{"hostMarshalMs",marshal},{"hostInputWriteBytes",writeBytes}});
        report["steps"].push_back(std::move(timings));
        forwards.push_back(report["steps"].back().at("runSyncMs").get<double>());
        steps.push_back(wall);
        marshals.push_back(marshal);
        previous=capacity;
        samples.sample();
    }
    report["medianStepMs"]=kvMedian(steps);
    report["medianRunSyncMs"]=kvMedian(forwards);
    report["medianHostMarshalMs"]=kvMedian(marshals);
    report["relativeL2"]=std::sqrt(diff/magnitude);
    require(report["relativeL2"].get<double>()<=0.01,"GQA output exceeds 1% relative L2");
    report["phase"]="done";
    report["successful"]=true;
}

int runGqaProbe(const std::string& directory,const std::string& sink,const std::string& mode,
                const std::string& deviceName) {
    const bool projected=mode=="projected-buckets";
    const bool npuPrefill=deviceName=="npu-prefill-cpu-decode";
    const bool cpuPrefill=deviceName=="cpu-prefill-npu-decode";
    if((mode!="bulk-1024"&&mode!="bulk-640"&&mode!="mapped-1024"&&mode!="mapped-640"&&
        mode!="mapped-buckets"&&mode!="shared-640"&&mode!="fd-640"&&!projected&&!gqaLayoutCapacity(mode)) ||
       (deviceName!="cpu"&&deviceName!="npu"&&!(projected&&(npuPrefill||cpuPrefill))))return 2;
    const auto backend=deviceName=="cpu"||npuPrefill?HIAI_EXECUTE_DEVICE_CPU:HIAI_EXECUTE_DEVICE_NPU;
    const auto prefillBackend=npuPrefill?HIAI_EXECUTE_DEVICE_NPU:
                              (cpuPrefill?HIAI_EXECUTE_DEVICE_CPU:backend);
    Json report={{"backend",deviceName},{"mode",mode},{"sequences",Json::array()},{"success",false},
                 {"scope",projected?
                    "Qwen3-0.6B first-layer trained QKV and attention with trained O projection. Teacher-forced normalized embeddings. Host norm, RoPE, and MNN Tensor KV.":
                    "Qwen3-0.6B first-layer attention and trained O projection. Teacher-forced Q/K/V replay. Host MNN Tensor owns canonical KV."}};
    Samples samples;
    try {
        Api api;
        const auto device=hiaiVaeDevice(api);
        bool success=true;
        for(int prefix:{500,513}) {
            Json row={{"prefix",prefix},{"successful",false},{"phase","fixture"}};
            try {
                gqaSequence(api,device,prefillBackend,backend,directory,mode,prefix,row,samples);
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

Json gqaWritePatterns(LinkedStage& stage,const std::vector<float>& input,
                      const std::vector<float>& reference,int capacity) {
    constexpr int position=513;
    constexpr int updateWords=4*gqaChannels+1;
    const int width=2*capacity+3;
    const char* names[]={"clean","contiguous","strided-qkv","full-copy"};
    std::vector<double> sync[4], write[4];
    float* mapped=stage.mappedInput();
    volatile float* stores=mapped;
    for(int repeat=0;repeat<16;++repeat) {
        for(int i=0;i<4;++i) {
            const int kind=(i+repeat)%4;
            const auto begin=Clock::now();
            if(kind==1) {
                for(int w=0;w<updateWords;++w)stores[w]=input[w];
            } else if(kind==2) {
                for(int c=0;c<gqaChannels;++c) {
                    const size_t at=size_t(c)*width;
                    stores[at]=input[at];
                    stores[at+1]=input[at+1];
                    stores[at+position+2]=input[at+position+2];
                    stores[at+position+2+capacity]=input[at+position+2+capacity];
                }
                const size_t mask=size_t(position)*width+width-1;
                stores[mask]=input[mask];
            } else if(kind==3) {
                std::copy(input.begin(),input.end(),mapped);
            }
            const double writeMs=seconds(begin)*1000;
            Json timing;
            const auto& value=stage.runMapped(timing);
            if(repeat==0)require(linkedError(value,reference)<=0.01,"GQA write pattern changed output");
            else {
                sync[kind].push_back(timing.at("runSyncMs"));
                write[kind].push_back(writeMs);
            }
        }
    }
    Json result=Json::object();
    for(int i=0;i<4;++i) {
        result[names[i]]={{"medianRunSyncMs",kvMedian(sync[i])},
                          {"medianHostWriteMs",kvMedian(write[i])},
                          {"runSyncMs",sync[i]}};
    }
    return result;
}

int runGqaCost(const std::string& directory,const std::string& sink,const std::string& backendName,
               const std::string& order) {
    const bool writeTest=order=="writes";
    if((backendName!="cpu"&&backendName!="npu")||(order!="forward"&&order!="reverse"&&!writeTest))return 2;
    const auto backend=backendName=="cpu"?HIAI_EXECUTE_DEVICE_CPU:HIAI_EXECUTE_DEVICE_NPU;
    Json report={{"backend",backendName},{"order",order},{"cases",Json::array()},{"success",false}};
    Samples samples;
    try {
        Api api;
        const auto device=hiaiVaeDevice(api);
        Json manifest;
        std::ifstream(directory+"/fixtures.json")>>manifest;
        auto cases=manifest.at("cases");
        if(order=="reverse")std::reverse(cases.begin(),cases.end());
        bool success=true;
        for(const auto& item:cases) {
            if(writeTest&&item.at("stage")!="full")continue;
            const LinkedStageSpec spec{item.at("id"),item.at("inputShape"),item.at("outputShape")};
            Json row={{"id",spec.path},{"capacity",item.at("capacity")},{"stage",item.at("stage")},
                      {"success",false},{"phase","fixture"}};
            try {
                const auto x=read<float>(directory+"/"+item.at("input").get<std::string>(),16*1024*1024);
                const auto reference=read<float>(directory+"/"+item.at("reference").get<std::string>(),2*1024*1024);
                require(x.size()==linkedElements(spec.input)&&reference.size()==linkedElements(spec.output),
                        "GQA cost fixture geometry disagrees");
                row["phase"]="build";
                const auto begin=Clock::now();
                LinkedStage stage(api,device,backend,directory,spec);
                row["setupMs"]=seconds(begin)*1000;
                row["modelDeviceReadback"]=int(backend);
                row["fallbackModeReadback"]=int(HIAI_FALLBACK_DISABLED);
                std::copy(x.begin(),x.end(),stage.mappedInput());
                row["inputBytes"]=x.size()*sizeof(float);
                row["outputBytes"]=reference.size()*sizeof(float);
                row["phase"]="run";
                std::vector<double> warm;
                double l2=0;
                for(int i=0;i<12;++i) {
                    Json timing;
                    const auto& value=stage.runMapped(timing);
                    const double forward=timing.at("runSyncMs");
                    if(i==0)row["firstRunSyncMs"]=forward;
                    else warm.push_back(forward);
                    l2=std::max(l2,linkedError(value,reference));
                    samples.sample();
                }
                row["warmRunSyncMs"]=warm;
                row["medianWarmRunSyncMs"]=kvMedian(warm);
                row["maxRelativeL2"]=l2;
                require(l2<=0.01,"GQA cost output exceeds 1% relative L2");
                if(writeTest)row["writePatterns"]=gqaWritePatterns(stage,x,reference,item.at("capacity"));
                row["phase"]="done";
                row["success"]=true;
            } catch(const std::exception& error) {
                row["error"]=error.what();
                success=false;
            }
            report["cases"].push_back(std::move(row));
        }
        report["success"]=success;
    } catch(const std::exception& error) {
        report["error"]=error.what();
    }
    report["sampledProcessPeakRssMiB"]=samples.peak.load()/1024.;
    std::ofstream(sink)<<report.dump(2);
    return report["success"]==true?0:1;
}
