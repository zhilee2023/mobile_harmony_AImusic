// Matched 120-second-equivalent, first-layer replay with growing KV on NNRT.

int gqaBatteryTenths() {
    int value=-1;
    std::ifstream("/sys/class/power_supply/Battery/temp")>>value;
    return value;
}

int runLongGqaDecode(const std::string& directory,const std::string& sink,const std::string& backendName,
                     bool fixedCapacity=false) {
    if(backendName!="cpu"&&backendName!="npu")return 2;
    const auto backend=backendName=="cpu"?HIAI_EXECUTE_DEVICE_CPU:HIAI_EXECUTE_DEVICE_NPU;
    constexpr int prefix=513,steps=3000,rows=prefix+steps;
    Json report={{"backend",backendName},{"success",false},{"phase","setup"},{"prefillBackend","CANN CPU"},
                 {"capacityMode",fixedCapacity?"fixed-3584":"bucketed"},
                 {"scope","Qwen3-0.6B public first layer, teacher-forced normalized hidden; serial real QKV, RoPE and GQA with growing KV"},
                 {"prefixPositions",prefix},{"stepsCompleted",0},{"targetSteps",steps},
                 {"blocks",Json::array()},{"buckets",Json::array()},{"checks",Json::array()}};
    Samples samples;
    const auto totalStart=Clock::now();
    try {
        Json checks;
        std::ifstream(directory+"/long-positions.json")>>checks;
        const auto positions=checks.at("positions").get<std::vector<int>>();
        require(!positions.empty()&&positions.front()==0&&positions.back()==steps-1&&
                std::is_sorted(positions.begin(),positions.end()),"Wrong long Decode checks");
        const auto reference=read<float>(directory+"/long-reference.f32",positions.size()*gqaChannels*sizeof(float));
        require(reference.size()==positions.size()*gqaChannels,"Wrong long Decode reference size");
        Api api;
        const size_t device=hiaiVaeDevice(api);
        GqaQkvProjection projection(directory,rows);
        std::vector<float> queries(size_t(rows)*2*gqaChannels),keys(size_t(rows)*gqaChannels),
                           values(keys.size()),expected(gqaChannels);
        report["phase"]="prefill";
        projection.seed(api,device,HIAI_EXECUTE_DEVICE_CPU,directory,prefix,keys.data(),values.data(),report["prefill"]);
        report["phase"]="decode-build";
        auto tick=Clock::now();
        projection.initDecode(api,device,backend,directory);
        report["decodeProjectionSetupMs"]=seconds(tick)*1000;

        std::unique_ptr<LinkedStage> stage;
        std::unique_ptr<MNN::Tensor> input;
        int capacity=0,blockSteps=0;
        size_t checkIndex=0;
        double projectionSum=0,attentionSum=0,decodeSum=0,bucketSetup=0,maxL2=0;
        double blockTotal=0,blockQkv=0,blockAttention=0;
        int bucketSteps=0;
        double bucketDecode=0,bucketQkv=0,bucketGqa=0,bucketSeedPack=0;
        auto finishBucket=[&] {
            if(!bucketSteps)return;
            auto& bucket=report["buckets"].back();
            bucket.update(Json{{"steps",bucketSteps},{"decodeMs",bucketDecode},
                               {"msPerStep",bucketDecode/bucketSteps},{"qkvRunSyncMs",bucketQkv},
                               {"gqaRunSyncMs",bucketGqa},{"initialPackMs",bucketSeedPack}});
            bucketSteps=0;
            bucketDecode=bucketQkv=bucketGqa=bucketSeedPack=0;
        };
        const auto decodeBegin=Clock::now();
        report["batteryStartTenthsC"]=gqaBatteryTenths();
        for(int step=0;step<steps;++step){
            const int position=prefix+step;
            const bool seed=position>=capacity;
            if(seed){
                finishBucket();
                report["phase"]="bucket-build";
                const auto buckets={640,1024,1536,2048,3072,3584};
                const auto it=std::find_if(buckets.begin(),buckets.end(),
                                           [position](int limit){return position<limit;});
                require(it!=buckets.end(),"Long GQA exceeded available buckets");
                capacity=fixedCapacity?3584:*it;
                const int width=2*capacity+2+gqaMaskSlots(capacity);
                const LinkedStageSpec spec{"gqa-"+std::to_string(capacity)+"-token",
                                           {1,gqaKvHeads,width,gqaHeadDim},{1,gqaChannels,1,1}};
                report["activeBucket"]=capacity;
                tick=Clock::now();
                input.reset();
                stage.reset();
                stage=std::make_unique<LinkedStage>(api,device,backend,directory,spec);
                input.reset(MNN::Tensor::create<float>(spec.input,stage->mappedInput(),MNN::Tensor::CAFFE));
                require(input&&input->host<float>()==stage->mappedInput(),"NNRT KV mapping mismatch");
                const double setup=seconds(tick)*1000;
                bucketSetup+=setup;
                report["buckets"].push_back({{"capacity",capacity},{"step",step},{"setupMs",setup},
                    {"modelDeviceReadback",int(backend)},{"fallbackModeReadback",int(HIAI_FALLBACK_DISABLED)}});
            }
            report["phase"]="decode";
            const auto start=Clock::now();
            Json qkv,gqa;
            projection.step(position,queries.data(),keys.data(),values.data(),qkv);
            const auto packStart=Clock::now();
            gqaPackTokenRows(input->host<float>(),queries.data(),keys.data(),values.data(),position,capacity,seed);
            if(seed)bucketSeedPack=seconds(packStart)*1000;
            const auto& output=stage->runMapped(gqa);
            const double wall=seconds(start)*1000;
            const double qkvMs=qkv.at("runSyncMs"),attentionMs=gqa.at("runSyncMs");
            decodeSum+=wall;
            projectionSum+=qkvMs;
            attentionSum+=attentionMs;
            blockTotal+=wall;
            blockQkv+=qkvMs;
            blockAttention+=attentionMs;
            ++blockSteps;
            ++bucketSteps;
            bucketDecode+=wall;
            bucketQkv+=qkvMs;
            bucketGqa+=attentionMs;
            report["stepsCompleted"]=step+1;
            if(checkIndex<positions.size()&&step==positions[checkIndex]){
                std::copy_n(reference.data()+checkIndex*gqaChannels,gqaChannels,expected.data());
                const double l2=linkedError(output,expected);
                report["checks"].push_back({{"step",step},{"relativeL2",l2}});
                maxL2=std::max(maxL2,l2);
                ++checkIndex;
                require(l2<=0.01,"Long GQA output exceeds 1% relative L2");
            }
            if(blockSteps==250||step+1==steps){
                report["blocks"].push_back({{"endStep",step+1},{"kvPositions",position+1},{"steps",blockSteps},
                    {"decodeMs",blockTotal},{"msPerStep",blockTotal/blockSteps},
                    {"qkvRunSyncMs",blockQkv},{"gqaRunSyncMs",blockAttention},{"batteryTenthsC",gqaBatteryTenths()}});
                std::cout<<"LONG_DECODE "<<report["blocks"].back().dump()<<std::endl;
                blockSteps=0;
                blockTotal=blockQkv=blockAttention=0;
            }
        }
        finishBucket();
        require(checkIndex==positions.size(),"Missing long GQA checkpoints");
        report["decodeOnlyMs"]=decodeSum;
        report["decodeWallWithBucketsMs"]=seconds(decodeBegin)*1000;
        report["bucketSetupMs"]=bucketSetup;
        report["qkvRunSyncMs"]=projectionSum;
        report["gqaRunSyncMs"]=attentionSum;
        report["msPerStep"]=decodeSum/steps;
        report["maxRelativeL2"]=maxL2;
        report["phase"]="done";
        report["success"]=true;
    }catch(const std::exception& error){
        report["error"]=error.what();
    }
    samples.sample();
    report["rssPeakMiB"]=samples.peak.load()/1024.;
    report["processMs"]=seconds(totalStart)*1000;
    report["batteryEndTenthsC"]=gqaBatteryTenths();
    std::ofstream(sink)<<report.dump(2);
    return report["success"]==true?0:1;
}
