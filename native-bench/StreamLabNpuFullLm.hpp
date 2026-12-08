// Included by StreamLabNpuProbe.cpp after the NNRT utility declarations.

int runFullMusicPrefill(const std::string& directory, const std::string& output,
                        const std::string& backendName) {
    if (backendName!="cpu"&&backendName!="npu") return 2;
    constexpr int hidden=1024, vocab=16385, headColumns=17;
    const auto backend=backendName=="npu"?HIAI_EXECUTE_DEVICE_NPU:HIAI_EXECUTE_DEVICE_CPU;
    Json report={{"success",false},{"backend",backendName},{"modelLayers",28},
                 {"scope","Batch Music LLM Prefill including output head and all layer KV"},
                 {"groups",Json::array()},{"rounds",Json::array()}};
    Samples samples;
    try {
        std::ifstream config(directory+"/layout.json");
        Json manifest;
        config>>manifest;
        const int positions=manifest.at("positions");
        const int validPositions=manifest.value("validPositions",positions);
        const bool saveKv=manifest.value("saveKv",false);
        require(validPositions>=2&&validPositions<=positions&&positions<=640,"Unsupported fixed Prefill length");
        report["prefillPositions"]=validPositions;
        report["paddedPositions"]=positions;
        const auto raw=read<float>(directory+"/prefix.f32",validPositions*hidden*sizeof(float));
        const auto expected=read<float>(directory+"/prefill-logits.f32",vocab*sizeof(float));
        require(raw.size()==size_t(validPositions)*hidden&&expected.size()==vocab,"Incomplete Prefill reference");
        std::vector<float> input(size_t(positions)*hidden), logits(vocab);
        const auto packStart=Clock::now();
        for (int c=0;c<hidden;++c)
            for (int p=0;p<validPositions;++p)
                input[c*positions+p]=raw[p*hidden+c];
        report["inputPackMs"]=seconds(packStart)*1000;

        Api api;
        const auto device=hiaiVaeDevice(api);
        struct Group {
            int first, stop, columns;
            std::string name;
            std::unique_ptr<LinkedStage> executor;
        };
        std::vector<Group> groups;
        int nextLayer=0;
        for(const auto& row:manifest.at("groups")){
            const int first=row.at("firstLayer"), stop=row.at("stopLayer");
            require(first==nextLayer&&stop>first&&stop<=28,"Invalid or noncontiguous Prefill layers");
            const int columns=(stop==28?headColumns:positions)+2*(stop-first)*positions;
            const auto name=std::filesystem::path(row.at("model").get<std::string>()).stem().string();
            require(name=="prefill-"+(first<10?std::string("0"):std::string())+std::to_string(first),"Invalid Prefill model name");
            report["groups"].push_back({{"first",first},{"stop",stop},{"name",name},{"ready",false}});
            const auto start=Clock::now();
            auto executor=std::make_unique<LinkedStage>(api,device,backend,directory,
                LinkedStageSpec{name,{1,hidden,1,positions},{1,hidden,1,columns}},512*1024*1024);
            report["groups"].back()["setupMs"]=seconds(start)*1000;
            report["groups"].back()["ready"]=true;
            groups.push_back({first,stop,columns,name,std::move(executor)});
            nextLayer=stop;
        }
        require(nextLayer==28,"A full Prefill run requires every layer and the output head");
        std::vector<float> activation(input.size());
        for (int round=0;round<(saveKv?4:3);++round) {
            const auto tick=Clock::now();
            activation=input;
            Json timings=Json::array();
            std::vector<std::vector<float>> exports;
            double syncMs=0;
            for (auto& group:groups) {
                Json step;
                const auto& all=group.executor->run(activation,step);
                const bool last=group.stop==28;
                for (int c=0;c<hidden;++c) {
                    const float* row=all.data()+size_t(c)*group.columns;
                    if (!last) std::copy_n(row,positions,activation.data()+c*positions);
                    else if (c*headColumns<vocab)
                        std::copy_n(row,std::min(headColumns,vocab-c*headColumns),logits.data()+c*headColumns);
                }
                syncMs+=step.at("runSyncMs").get<double>();
                timings.push_back(std::move(step));
                if (round==3) {
                    if (!last) {
                        const auto path=std::filesystem::path(output).parent_path()/(group.name+"-hidden.f32");
                        std::ofstream hiddenFile(path,std::ios::binary);
                        hiddenFile.write(reinterpret_cast<const char*>(activation.data()),activation.size()*sizeof(float));
                        require(bool(hiddenFile),"Cannot capture Prefill hidden boundary");
                    }
                    const int leading=last?headColumns:positions;
                    const int states=2*(group.stop-group.first);
                    auto& packed=exports.emplace_back(size_t(hidden)*states*validPositions);
                    for (int c=0;c<hidden;++c)
                        for (int state=0;state<states;++state)
                            std::copy_n(all.data()+size_t(c)*group.columns+leading+state*positions, validPositions,
                                        packed.data()+(size_t(c)*states+state)*validPositions);
                }
            }
            const auto wallMs=seconds(tick)*1000;
            const auto error=linkedError(logits,expected);
            if (round<3) {
                report["rounds"].push_back({{"wallMs",wallMs},{"runSyncMs",syncMs},{"relativeL2",error},
                    {"top1Matches",std::max_element(logits.begin(),logits.end())-logits.begin()==
                        std::max_element(expected.begin(),expected.end())-expected.begin()},{"groups",timings}});
            }
            for (size_t i=0;i<exports.size();++i) {
                const auto destination=std::filesystem::path(output).parent_path()/(groups[i].name+"-kv.f32");
                std::ofstream file(destination,std::ios::binary);
                file.write(reinterpret_cast<const char*>(exports[i].data()),exports[i].size()*sizeof(float));
                require(bool(file),"Cannot capture Prefill cache");
            }
        }
        report["fallbackModeReadback"]=int(HIAI_FALLBACK_DISABLED);
        report["modelDeviceReadback"]=int(backend);
        for(const auto& row:report["rounds"])
            require(row.at("relativeL2").get<double>()<=.01,"Full Prefill logits relative L2 exceeds 1%");
        report["success"]=true;
    } catch(const std::exception& error) {
        report["error"]=error.what();
    }
    samples.sample();
    report["sampledProcessPeakRssMiB"]=samples.peak.load()/1024.;
    if (samples.minAvailable.load()!=std::numeric_limits<long>::max())
        report["sampledSystemMinAvailableMiB"]=samples.minAvailable.load()/1024.;
    std::ofstream(output)<<report.dump(2)<<'\n';
    return report["success"]==true?0:1;
}

void loadCompactMusicKv(float* mapped, const std::string& cachePath, int prefill, int capacity,
                        int stateCount,int inputColumns,bool planePacking,bool halfKv) {
    constexpr int hidden=1024;
    const size_t values=size_t(hidden)*stateCount*prefill;
    std::ifstream cache(cachePath,std::ios::binary|std::ios::ate);
    const size_t expectedBytes=values*(halfKv?sizeof(uint16_t):sizeof(float));
    require(cache&&cache.tellg()==std::streamoff(expectedBytes),"Incomplete compact Prefill cache");
    cache.seekg(0);
    std::fill_n(mapped,size_t(hidden)*inputColumns,0.f);
    std::vector<uint16_t> halves(halfKv?size_t(prefill):0);
    for (int c=0;c<hidden;++c) {
        for (int j=0;j<stateCount;++j) {
            const int offset=planePacking?(2+j)*capacity:2+j*(capacity-1);
            auto* row=mapped+c*inputColumns+offset;
            if (halfKv) {
                cache.read(reinterpret_cast<char*>(halves.data()),prefill*sizeof(uint16_t));
                for(int r=0;r<prefill;++r){
                    __fp16 value;
                    std::memcpy(&value,&halves[r],sizeof(value));
                    row[r]=value;
                }
            } else {
                cache.read(reinterpret_cast<char*>(row),prefill*sizeof(float));
            }
        }
    }
    require(bool(cache),"Cannot restore compact Prefill cache");
}

int runFullMusicDecode(const std::string& directory, const std::string& output,
                       const std::string& backendName) {
    if (backendName != "cpu" && backendName != "npu") return 2;
    constexpr int hidden = 1024, vocab = 16385, headColumns = 17;
    const auto backend = backendName == "npu" ? HIAI_EXECUTE_DEVICE_NPU : HIAI_EXECUTE_DEVICE_CPU;
    Json report = {{"success", false}, {"backend", backendName}, {"steps", Json::array()},
                   {"modelLayers", 28}, {"scope", "All trained music LLM layers and music logits, teacher-forced single-position decode with host-managed layer KV"}};
    Samples samples;
    try {
        std::ifstream manifestFile(directory+"/fixture.json");
        Json manifest;
        manifestFile >> manifest;
        const int capacity = manifest.at("capacity");
        const int count = manifest.at("steps");
        const int prefill = manifest.at("prefixSteps");
        const bool preloadKv = manifest.value("preloadKv",false);
        const bool compactKv = manifest.value("compactKv",false);
        const bool halfKv = manifest.value("halfKv",false);
        const bool tailFixture = manifest.value("tailFixture",false);
        const bool planePacking = manifest.value("planePacking",false);
        require(capacity >= (planePacking?4:2) && capacity <= (planePacking?6656:768)
                && count > prefill && count <= capacity && prefill >= 1,
                "Invalid replay length or cache capacity");
        require(!tailFixture||preloadKv,"A tail fixture needs a complete prefix cache");
        const int storedSteps=tailFixture?count-prefill:count;
        const auto fixture = read<float>(directory+"/steps.f32",size_t(storedSteps)*hidden*2*sizeof(float));
        const auto reference = read<float>(directory+"/logits.f32",size_t(storedSteps)*vocab*sizeof(float));
        require(fixture.size()==size_t(storedSteps)*hidden*2 && reference.size()==size_t(storedSteps)*vocab,
                "Incomplete music Decode reference");
        report["capacity"] = capacity;
        report["planePacking"] = planePacking;
        report["prefixSteps"] = prefill;
        report["originalPromptPositions"] = manifest.value("originalPromptPositions",prefill);
        report["halfStoragePrefixKv"] = halfKv;
        report["prefixExecution"] = preloadKv ? (compactKv?"preloaded compact KV":"preloaded KV")
                                               : "replayed on selected backend";
        report["groups"] = Json::array();
        const auto buckets = manifest.value("decodeBuckets",std::vector<int>{capacity});
        const bool sameExecutor=manifest.value("sameExecutor",false);
        const bool profileStages=manifest.value("profileStages",false);
        const bool profileTrace=manifest.value("profileTrace",false);
        require(!buckets.empty()&&buckets.back()==capacity&&buckets.front()>prefill,
                "Decode buckets must cover the prefix and reach the configured capacity");
        for (size_t index=1;index<buckets.size();++index)
            require(buckets[index]>buckets[index-1],"Decode buckets must be strictly increasing");
        require(buckets.size()==1||(planePacking&&preloadKv&&compactKv&&tailFixture),
                "Bucket migration requires the compact plane-packed replay fixture");
        report["decodeBuckets"]=buckets;
        report["sameExecutorAcrossShapes"]=sameExecutor;
        require(!sameExecutor||(buckets.size()>1&&buckets.front()==prefill+1&&
                buckets.size()==size_t(count-prefill)&&buckets.back()==count),
                "Dynamic unpadded testing requires one concrete length per Decode step");
        report["bucketSetups"]=Json::array();
        const int repeats=manifest.value("repetitions",1);
        require(repeats>=1&&repeats<=64&&
                (repeats==1||(preloadKv&&tailFixture&&buckets.size()==1&&count-prefill==1)),
                "Repeated timing requires a single preloaded Decode step in one fixed graph");
        report["repetitions"]=repeats;
        Api api;
        const auto device = hiaiVaeDevice(api);
        struct Group {
            int inputColumns, outputColumns, first, stop;
            std::unique_ptr<LinkedStage> executor;
        };
        std::vector<Group> groups;
        std::vector<std::vector<float>> savedKv;
        const auto fullStart=Clock::now();
        double totalSetupMs=0;
        const auto restoreSnapshot=[&](Group& group,std::vector<float>& snapshot,int history,int width) {
            auto* mapped=group.executor->mappedInput();
            std::fill_n(mapped,size_t(hidden)*group.inputColumns,0.f);
            const int states=2*(group.stop-group.first);
            for (int c=0;c<hidden;++c)
                for (int j=0;j<states;++j)
                    std::copy_n(snapshot.data()+(size_t(c)*states+j)*history,history,
                                mapped+size_t(c)*group.inputColumns+(2+j)*width);
            std::vector<float>().swap(snapshot);
        };
        auto openBucket=[&](int activeCapacity,int history,size_t bucketIndex) {
            const auto setupStart=Clock::now();
            const std::string modelDirectory=sameExecutor||buckets.size()==1?directory:directory+"/bucket-"+std::to_string(activeCapacity);
            report["bucketSetups"].push_back({{"capacity",activeCapacity},{"positions",history},{"groups",Json::array()}});
            auto& bucketReport=report["bucketSetups"].back();
            int expected = 0;
            for (const auto& row : manifest.at("groups")) {
                if (planePacking) {
                    samples.sample();
                    require(samples.minAvailable.load()>650*1024,"System RAM fell below the Decode memory guard");
                }
                const int first = row.at("firstLayer"), stop = row.at("stopLayer");
                require(first==expected && stop>first && stop<=28, "Invalid or noncontiguous layers");
                const int planes = 2+2*(stop-first);
                const int in = planePacking?planes*activeCapacity:2+2*(activeCapacity-1)*(stop-first);
                const int out = (stop==28 ? headColumns : 1)+2*(stop-first);
                const std::string name = std::filesystem::path(row.at("model").get<std::string>()).stem().string();
                require(name=="decode-"+(first<10 ? std::string("0") : std::string())+std::to_string(first),
                        "Unexpected Decode filename");
                bucketReport["groups"].push_back({{"first",first},{"stop",stop},{"name",name},{"ready",false}});
                auto& groupReport=bucketReport["groups"].back();
                auto tick=Clock::now();
                const Shape inputShape=planePacking?Shape{1,hidden,planes,activeCapacity}:Shape{1,hidden,1,in};
                auto executor=std::make_unique<LinkedStage>(api,device,backend,modelDirectory,
                    LinkedStageSpec{name,inputShape,{1,hidden,1,out}},256*1024*1024,sameExecutor,
                    profileTrace?modelDirectory+"/trace-"+name:std::string{},profileTrace?&groupReport:nullptr);
                groupReport["modelBuildMs"]=seconds(tick)*1000;
                const auto fillStart=Clock::now();
                const size_t elements = size_t(hidden)*in;
                if (bucketIndex>0) {
                    Group group{in,out,first,stop,std::move(executor)};
                    restoreSnapshot(group,savedKv.at(groups.size()),history,activeCapacity);
                    executor=std::move(group.executor);
                } else if (preloadKv&&compactKv) {
                    require(prefill<activeCapacity,"Compact cache exceeds history capacity");
                    const int stateCount = 2*(stop-first);
                    const auto suffix=name.substr(std::string("decode-").size());
                    const auto cachePath=directory+"/prefill-"+suffix+"-kv"+(halfKv?".f16":".f32");
                    loadCompactMusicKv(executor->mappedInput(),cachePath,prefill,activeCapacity,stateCount,in,planePacking,halfKv);
                } else if (preloadKv) {
                    const auto cache = read<float>(directory+"/"+name+"-prefix.f32",elements*sizeof(float));
                    require(cache.size()==elements,"Missing packed CPU prefix cache");
                    std::copy(cache.begin(),cache.end(),executor->mappedInput());
                } else {
                    std::fill_n(executor->mappedInput(),elements,0.0f);
                }
                if (planePacking) {
                    auto* mask=executor->mappedInput()+activeCapacity;
                    const int valid=preloadKv?history:0;
                    std::fill(mask,mask+valid,0.0f);
                    std::fill(mask+valid,mask+activeCapacity-1,-10000.0f);
                    mask[activeCapacity-1]=0.0f;
                }
                groupReport["cacheRestoreMs"]=seconds(fillStart)*1000;
                groupReport["setupMs"]=seconds(tick)*1000;
                groupReport["ready"]=true;
                groups.push_back({in,out,first,stop,std::move(executor)});
                expected=stop;
            }
            require(expected==28, "A full Decode run requires every layer and the output head");
            const auto elapsed=seconds(setupStart)*1000;
            totalSetupMs+=elapsed;
            bucketReport["loadAndRestoreMs"]=elapsed;
        };
        size_t bucketIndex=0;
        int activeCapacity=buckets.front();
        openBucket(activeCapacity,prefill,bucketIndex);
        std::vector<float> state(hidden), logits(vocab), target(vocab);
        double decodeWallMs=0, decodeSyncMs=0, worstL2=0;
        int sameTop1=0;
        const int firstStep=preloadKv?prefill:0;
        const int iterations=(count-firstStep)*repeats;
        for (int iteration=0;iteration<iterations;++iteration) {
            const int step=firstStep+iteration%(count-firstStep);
            if (step==activeCapacity) {
                const auto migrateStart=Clock::now();
                savedKv.clear();
                for (auto& group:groups) {
                    const int states=2*(group.stop-group.first);
                    auto& snapshot=savedKv.emplace_back(size_t(hidden)*states*step);
                    const auto* mapped=group.executor->mappedInput();
                    for (int c=0;c<hidden;++c)
                        for (int j=0;j<states;++j)
                            std::copy_n(mapped+size_t(c)*group.inputColumns+(2+j)*activeCapacity,step,
                                        snapshot.data()+(size_t(c)*states+j)*step);
                }
                if (!sameExecutor) groups.clear();
                const auto saveMs=seconds(migrateStart)*1000;
                activeCapacity=buckets.at(++bucketIndex);
                if (sameExecutor) {
                    require(activeCapacity==step+1,"An unpadded shape must match the current token position");
                    report["bucketSetups"].push_back({{"capacity",activeCapacity},{"positions",step},{"groups",Json::array()}});
                    const auto startResize=Clock::now();
                    for (size_t index=0;index<groups.size();++index) {
                        auto& group=groups[index];
                        const int planes=2+2*(group.stop-group.first);
                        const auto startGroup=Clock::now();
                        group.executor->resizeInput(device,{1,hidden,planes,activeCapacity});
                        group.inputColumns=planes*activeCapacity;
                        restoreSnapshot(group,savedKv[index],step,activeCapacity);
                        report["bucketSetups"].back()["groups"].push_back({{"first",group.first},{"stop",group.stop},
                            {"ready",true},{"resizeAndRestoreMs",seconds(startGroup)*1000}});
                    }
                    totalSetupMs+=seconds(startResize)*1000;
                } else {
                    openBucket(activeCapacity,step,bucketIndex);
                }
                totalSetupMs+=saveMs;
                auto& setup=report["bucketSetups"].back();
                setup["snapshotAndReleaseMs"]=saveMs;
                setup["switchWallMs"]=seconds(migrateStart)*1000;
            }
            const auto begin=Clock::now();
            const int baselineIndex=tailFixture?step-prefill:step;
            const float* payload=fixture.data()+size_t(baselineIndex)*hidden*2;
            std::copy_n(payload,hidden,state.begin());
            double syncMs=0, outputCopyMs=0;
            Json stageTimes=Json::array();
            for (auto& group : groups) {
                const auto groupStart=Clock::now();
                float* mapped=group.executor->mappedInput();
                for (int c=0;c<hidden;++c) {
                    mapped[c*group.inputColumns]=state[c];
                    if (!planePacking) mapped[c*group.inputColumns+1]=payload[hidden+c];
                }
                if (planePacking) {
                    for (int c=0;c<128;++c) {
                        mapped[c*group.inputColumns+1]=payload[hidden+c];
                        mapped[c*group.inputColumns+2]=payload[hidden+c+128];
                    }
                    if (step>0) mapped[activeCapacity+step-1]=0.0f;
                }
                Json inner;
                const auto written=Clock::now();
                const auto& value=group.executor->runMapped(inner);
                const auto retrieved=Clock::now();
                syncMs+=inner.at("runSyncMs").get<double>();
                outputCopyMs+=inner.at("outputCopyMs").get<double>();
                const bool last=group.stop==28;
                const int cols=last ? headColumns : 1;
                for (int c=0;c<hidden;++c) {
                    const float* row=value.data()+size_t(c)*group.outputColumns;
                    if (last && c*headColumns<vocab)
                        std::copy_n(row,std::min(headColumns,vocab-c*headColumns),logits.data()+c*headColumns);
                    if (!last) state[c]=row[0];
                    // The graph appends the current key/value to the last attention slot.
                    // Preserve it in the fixed history slot for subsequent calls.
                    if (repeats==1&&(step<activeCapacity-1||(planePacking&&bucketIndex+1<buckets.size())))
                        for (int j=0;j<2*(group.stop-group.first);++j)
                            mapped[c*group.inputColumns+(planePacking?(2+j)*activeCapacity:2+j*(activeCapacity-1))+step]=row[cols+j];
                }
                if (profileStages) {
                    inner["firstLayer"]=group.first;
                    inner["stopLayer"]=group.stop;
                    inner["inputBytes"]=size_t(hidden)*group.inputColumns*sizeof(float);
                    inner["outputBytes"]=size_t(hidden)*group.outputColumns*sizeof(float);
                    inner["hostInputPrepareMs"]=std::chrono::duration<double,std::milli>(written-groupStart).count();
                    inner["hostConsumeAndKvWriteMs"]=seconds(retrieved)*1000;
                    stageTimes.push_back(std::move(inner));
                }
            }
            const double wallMs=seconds(begin)*1000;
            std::copy_n(reference.data()+size_t(baselineIndex)*vocab,vocab,target.begin());
            const double error=linkedError(logits,target);
            const auto top1=std::max_element(logits.begin(),logits.end())-logits.begin();
            const auto expectedTop1=std::max_element(target.begin(),target.end())-target.begin();
            if (step>=prefill) {
                decodeWallMs+=wallMs;
                decodeSyncMs+=syncMs;
                worstL2=std::max(worstL2,error);
                sameTop1+=top1==expectedTop1;
            }
            if (count-prefill>=64&&(step-prefill+1)%64==0)
                std::cerr<<"Decode "<<step-prefill+1<<'/'<<count-prefill<<", bucket "<<activeCapacity
                         <<", max relative L2 "<<worstL2<<'\n';
            report["steps"].push_back({{"index",step},{"capacity",activeCapacity},{"wallMs",wallMs},{"runSyncMs",syncMs},
                {"outputCopyMs",outputCopyMs},
                {"relativeL2",error},{"top1",top1},{"referenceTop1",expectedTop1}});
            if (!stageTimes.empty()) report["steps"].back()["stages"]=std::move(stageTimes);
        }
        report["decodeSteps"]=count-prefill;
        report["totalSetupAndMigrationMs"]=totalSetupMs;
        report["totalWallIncludingSetupMs"]=seconds(fullStart)*1000;
        report["decodeWallMsPerToken"]=decodeWallMs/((count-prefill)*repeats);
        report["decodeRunSyncMsPerToken"]=decodeSyncMs/((count-prefill)*repeats);
        report["maxDecodeRelativeL2"]=worstL2;
        report["decodeTop1AgreementCount"]=sameTop1;
        report["fallbackModeReadback"]=int(HIAI_FALLBACK_DISABLED);
        report["modelDeviceReadback"]=int(backend);
        require(worstL2<=.01,"All layers ran but Decode relative L2 exceeds 1%");
        report["success"]=true;
    } catch(const std::exception& error) {
        report["error"]=error.what();
    }
    if (!report["bucketSetups"].empty()) report["groups"]=report["bucketSetups"].back()["groups"];
    samples.sample();
    report["sampledProcessPeakRssMiB"]=samples.peak.load()/1024.;
    if (samples.minAvailable.load()!=std::numeric_limits<long>::max())
        report["sampledSystemMinAvailableMiB"]=samples.minAvailable.load()/1024.;
    std::ofstream(output)<<report.dump(2)<<'\n';
    return report["success"]==true ? 0 : 1;
}

int runFullMusicDecodeStageMajor(const std::string& directory, const std::string& output) {
    constexpr int hidden=1024, vocab=16385, head=17;
    Json report={{"success",false},{"backend","npu"},{"groups",Json::array()},
        {"scope","All trained layers, one group resident at a time, fixed teacher-forced tail; stage-major scheduling"}};
    Samples samples;
    try {
        std::ifstream config(directory+"/fixture.json");
        Json manifest;
        config>>manifest;
        require(manifest.value("tailFixture",false)&&manifest.value("compactKv",false)&&
                manifest.value("preloadKv",false)&&manifest.value("planePacking",false),"Need a packed tail replay fixture");
        const int capacity=manifest.at("capacity"), prefix=manifest.at("prefixSteps"), end=manifest.at("steps");
        const int count=end-prefix;
        require(prefix>=513&&end<=capacity&&capacity<=6656&&count>0&&count<=32,"Invalid tail replay geometry");
        report["capacity"]=capacity;
        report["startingKvPositions"]=prefix;
        report["endingKvPositions"]=end;
        report["decodeSteps"]=count;
        const auto inputs=read<float>(directory+"/steps.f32",size_t(count)*hidden*2*sizeof(float));
        const auto references=read<float>(directory+"/logits.f32",size_t(count)*vocab*sizeof(float));
        require(inputs.size()==size_t(count)*hidden*2&&references.size()==size_t(count)*vocab,"Incomplete tail replay");
        const bool half=manifest.value("halfKv",false);
        Api api;
        const auto device=hiaiVaeDevice(api);
        std::vector<float> activations(size_t(count)*hidden), target(vocab), logits(vocab);
        for(int i=0;i<count;++i) std::copy_n(inputs.data()+size_t(i)*hidden*2,hidden,activations.data()+i*hidden);
        int next=0, agree=0;
        double worst=0, wall=0, sync=0;
        const auto experimentStart=Clock::now();
        for(const auto& row:manifest.at("groups")) {
            const int first=row.at("firstLayer"), stop=row.at("stopLayer");
            require(first==next&&stop>first&&stop<=28,"Invalid or noncontiguous group");
            const auto suffix=(first<10?std::string("0"):std::string())+std::to_string(first);
            const int stateCount=2*(stop-first);
            const int inputColumns=(2+stateCount)*capacity;
            const int leading=stop==28?head:1;
            const int outputColumns=leading+stateCount;
            report["groups"].push_back({{"first",first},{"stop",stop},{"ready",false}});
            const auto init=Clock::now();
            LinkedStage executor(api,device,HIAI_EXECUTE_DEVICE_NPU,directory,
                {"decode-"+suffix,{1,hidden,2+stateCount,capacity},{1,hidden,1,outputColumns}});
            auto* mapped=executor.mappedInput();
            loadCompactMusicKv(mapped,directory+"/prefill-"+suffix+"-kv"+(half?".f16":".f32"),
                               prefix,capacity,stateCount,inputColumns,true,half);
            auto* mask=mapped+capacity;
            std::fill(mask+prefix,mask+capacity-1,-10000.f);
            mask[capacity-1]=0.f;
            report["groups"].back()["ready"]=true;
            report["groups"].back()["setupMs"]=seconds(init)*1000;
            double groupSync=0,groupWall=0;
            for(int i=0;i<count;++i) {
                const auto tick=Clock::now();
                const auto* coeff=inputs.data()+size_t(i)*hidden*2+hidden;
                auto* activation=activations.data()+i*hidden;
                for(int c=0;c<hidden;++c) mapped[size_t(c)*inputColumns]=activation[c];
                for(int c=0;c<128;++c) {
                    mapped[size_t(c)*inputColumns+1]=coeff[c];
                    mapped[size_t(c)*inputColumns+2]=coeff[c+128];
                }
                if (i>0) mask[prefix+i-1]=0.f;
                Json timing;
                const auto& result=executor.runMapped(timing);
                for(int c=0;c<hidden;++c) {
                    const float* values=result.data()+c*outputColumns;
                    if(stop!=28) activation[c]=values[0];
                    else if(c*head<vocab) std::copy_n(values,std::min(head,vocab-c*head),logits.data()+c*head);
                    if(prefix+i<capacity-1)
                        for(int s=0;s<stateCount;++s)
                            mapped[size_t(c)*inputColumns+(s+2)*capacity+prefix+i]=values[leading+s];
                }
                groupWall+=seconds(tick)*1000;
                groupSync+=timing.at("runSyncMs").get<double>();
                if(stop==28) {
                    std::copy_n(references.data()+size_t(i)*vocab,vocab,target.begin());
                    worst=std::max(worst,linkedError(logits,target));
                    agree+=std::max_element(logits.begin(),logits.end())-logits.begin()==
                           std::max_element(target.begin(),target.end())-target.begin();
                }
            }
            report["groups"].back()["wallMs"]=groupWall;
            report["groups"].back()["runSyncMs"]=groupSync;
            wall+=groupWall;
            sync+=groupSync;
            next=stop;
        }
        require(next==28,"Incomplete set of music LLM layers");
        report["allGroupsWallMs"]=seconds(experimentStart)*1000;
        report["stageMajorWallMsPerTokenExcludingSetup"]=wall/count;
        report["stageMajorRunSyncMsPerToken"]=sync/count;
        report["maxDecodeRelativeL2"]=worst;
        report["decodeTop1AgreementCount"]=agree;
        report["fallbackModeReadback"]=int(HIAI_FALLBACK_DISABLED);
        report["modelDeviceReadback"]=int(HIAI_EXECUTE_DEVICE_NPU);
        require(worst<=.01,"Stage-major logits relative L2 exceeds 1%");
        report["success"]=true;
    } catch(const std::exception& error) { report["error"]=error.what(); }
    samples.sample();
    report["sampledProcessPeakRssMiB"]=samples.peak.load()/1024.;
    if (samples.minAvailable.load()!=std::numeric_limits<long>::max())
        report["sampledSystemMinAvailableMiB"]=samples.minAvailable.load()/1024.;
    std::ofstream(output)<<report.dump(2)<<'\n';
    return report["success"]==true?0:1;
}
