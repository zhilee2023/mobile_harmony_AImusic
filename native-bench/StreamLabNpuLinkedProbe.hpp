// Included inside the probe's private namespace to share its NNRT entry points.

using Shape = std::vector<int32_t>;

struct LinkedStageSpec {
    std::string path;
    Shape input;
    Shape output;
};

size_t linkedElements(const Shape& shape) {
    size_t count = 1;
    for (auto dimension : shape) {
        require(dimension > 0, "Invalid linked stage dimension");
        count *= static_cast<size_t>(dimension);
    }
    return count;
}

Shape linkedNonUnit(Shape shape) {
    shape.erase(std::remove(shape.begin(), shape.end(), 1), shape.end());
    return shape;
}

void configureLinkedSession(Resources& resources,size_t device,HiAI_ExecuteDevice backend,
                            const std::string& label,const std::string& profileDirectory={},Json* profile=nullptr) {
    auto& api=resources.api;
    auto* compilation=resources.compilation;
    require(compilation,"Offline constructor failed");
    require(api.OH_NNCompilation_SetDevice(compilation,device)==0,"HIAI_F bind failed");
    require(api.HMS_HiAIOptions_SetModelDeviceOrder(compilation,&backend,1)==0,"Device policy rejected");
    require(api.HMS_HiAIOptions_SetFallbackMode(compilation,HIAI_FALLBACK_DISABLED)==0,"Disable fallback rejected");
    auto fallback=reinterpret_cast<decltype(&HMS_HiAIOptions_GetFallbackMode)>(
        dlsym(api.hiai,"HMS_HiAIOptions_GetFallbackMode"));
    auto count=reinterpret_cast<decltype(&HMS_HiAIOptions_GetModelDeviceCount)>(
        dlsym(api.hiai,"HMS_HiAIOptions_GetModelDeviceCount"));
    auto order=reinterpret_cast<decltype(&HMS_HiAIOptions_GetModelDeviceOrder)>(
        dlsym(api.hiai,"HMS_HiAIOptions_GetModelDeviceOrder"));
    require(fallback&&count&&order&&fallback(compilation)==HIAI_FALLBACK_DISABLED&&
            count(compilation)==1&&order(compilation)&&*order(compilation)==backend,
            "Device or fallback readback disagrees");
    auto performance=reinterpret_cast<decltype(&OH_NNCompilation_SetPerformanceMode)>(
        dlsym(api.core,"OH_NNCompilation_SetPerformanceMode"));
    if(!performance)performance=reinterpret_cast<decltype(performance)>(
        dlsym(api.hiai,"OH_NNCompilation_SetPerformanceMode"));
    require(performance&&performance(compilation,OH_NN_PERFORMANCE_HIGH)==0,"High performance rejected");
    if (profile) {
        std::filesystem::create_directories(profileDirectory);
        auto enable=reinterpret_cast<decltype(&HMS_HiAIOptions_SetOmOptions)>(dlsym(api.hiai,"HMS_HiAIOptions_SetOmOptions"));
        require(enable,"Profiling API unavailable");
        (*profile)["traceOptionCode"]=int(enable(compilation,HIAI_OM_TYPE_PROFILING,profileDirectory.c_str()));
        require(profile->at("traceOptionCode")==0,"Profiling option rejected");
    }
    const auto buildCode = api.OH_NNCompilation_Build(compilation);
    if (profile) (*profile)["buildCode"]=int(buildCode);
    require(buildCode==0,"CANN Build rejected "+label+" (code "+std::to_string(buildCode)+")");
    resources.executor=api.OH_NNExecutor_Construct(compilation);
    if (profile) (*profile)["executorCreated"]=resources.executor!=nullptr;
    require(resources.executor,"Executor construction failed");
    size_t inputs=0,outputs=0;
    require(api.OH_NNExecutor_GetInputCount(resources.executor,&inputs)==0&&
            api.OH_NNExecutor_GetOutputCount(resources.executor,&outputs)==0&&inputs==1&&outputs==1,
            "Need one FP32 input and output");
}

void buildLinkedSession(Resources& resources,size_t device,HiAI_ExecuteDevice backend,
                        const std::vector<unsigned char>& model,const std::string& label,
                        const std::string& profileDirectory={},Json* profile=nullptr) {
    resources.compilation=resources.api.OH_NNCompilation_ConstructWithOfflineModelBuffer(model.data(),model.size());
    configureLinkedSession(resources,device,backend,label,profileDirectory,profile);
}

class LinkedStage {
public:
    LinkedStage(Api& api, size_t device, HiAI_ExecuteDevice backend,
                const std::string& directory, const LinkedStageSpec& spec,
                size_t maxModelBytes = 256 * 1024 * 1024, bool concreteInput = false,
                const std::string& profileDirectory={},Json* profile=nullptr)
        : api_(api), model_(read<unsigned char>(directory + "/" + spec.path + ".om", maxModelBytes)),
          resources_(api), result_(linkedElements(spec.output)) {
        buildLinkedSession(resources_,device,backend,model_,spec.path,profileDirectory,profile);
        input_ = tensor(device, spec.input, false, concreteInput);
        output_ = tensor(device, spec.output, true);
        inputData_ = api_.OH_NNTensor_GetDataBuffer(input_);
        outputData_ = api_.OH_NNTensor_GetDataBuffer(output_);
        require(inputData_ && outputData_, "Tensor mapping failed");
        inputElements_ = linkedElements(spec.input);
    }

    const std::vector<float>& run(const std::vector<float>& input, Json& times) {
        require(input.size() == inputElements_, "Linked stage input size disagrees");
        auto tick = Clock::now();
        std::memcpy(inputData_, input.data(), inputElements_ * sizeof(float));
        times["inputCopyMs"] = seconds(tick) * 1000;
        return runMapped(times);
    }

    float* mappedInput() { return static_cast<float*>(inputData_); }

    void resizeInput(size_t device, const Shape& wanted) {
        auto* descriptor=resources_.descriptions.front();
        setConcreteShape(descriptor,wanted);
        api_.OH_NNTensor_Destroy(&resources_.tensors.front());
        input_=api_.OH_NNTensor_Create(device,descriptor);
        resources_.tensors.front()=input_;
        require(input_,"Dynamic input tensor allocation failed");
        inputData_=api_.OH_NNTensor_GetDataBuffer(input_);
        require(inputData_,"Dynamic input tensor mapping failed");
        inputElements_=linkedElements(wanted);
    }

    Json useInputFdAlias(size_t device) {
        auto getFd=reinterpret_cast<decltype(&OH_NNTensor_GetFd)>(dlsym(api_.core,"OH_NNTensor_GetFd"));
        auto getSize=reinterpret_cast<decltype(&OH_NNTensor_GetSize)>(dlsym(api_.core,"OH_NNTensor_GetSize"));
        auto getOffset=reinterpret_cast<decltype(&OH_NNTensor_GetOffset)>(dlsym(api_.core,"OH_NNTensor_GetOffset"));
        auto create=reinterpret_cast<decltype(&OH_NNTensor_CreateWithFd)>(dlsym(api_.core,"OH_NNTensor_CreateWithFd"));
        require(getFd&&getSize&&getOffset&&create,"NNRT shared fd methods unavailable");
        int fd=-1;
        size_t size=0,offset=0;
        require(getFd(input_,&fd)==0&&fd>=0&&getSize(input_,&size)==0&&getOffset(input_,&offset)==0&&
                offset<=size&&size-offset>=inputElements_*sizeof(float),"NNRT shared fd span rejected");
        auto* alias=create(device,resources_.descriptions.front(),fd,size,offset);
        require(alias,"CreateWithFd rejected the NNRT buffer");
        resources_.tensors.push_back(alias);
        auto* aliasData=static_cast<float*>(api_.OH_NNTensor_GetDataBuffer(alias));
        require(aliasData,"Cannot map CreateWithFd buffer");
        auto* owner=mappedInput();
        owner[0]=1.25f;
        require(aliasData[0]==1.25f,"fd alias cannot see owner writes");
        aliasData[0]=-2.5f;
        require(owner[0]==-2.5f,"fd owner cannot see alias writes");
        owner[0]=0;
        input_=alias;
        return {{"mutualVisibility",true},{"sameVirtualAddress",owner==aliasData},
                {"sharedBytes",size},{"offset",offset}};
    }

    const std::vector<float>& runMapped(Json& times) {
        auto tick = Clock::now();
        const auto code = api_.OH_NNExecutor_RunSync(resources_.executor, &input_, 1, &output_, 1);
        times["runSyncMs"] = seconds(tick) * 1000;
        require(code == 0, "Linked RunSync failed");
        tick = Clock::now();
        std::memcpy(result_.data(), outputData_, result_.size() * sizeof(float));
        times["outputCopyMs"] = seconds(tick) * 1000;
        return result_;
    }

private:
    void setConcreteShape(NN_TensorDesc* descriptor,const Shape& wanted) {
        const auto setShape=reinterpret_cast<decltype(&OH_NNTensorDesc_SetShape)>(dlsym(api_.core,"OH_NNTensorDesc_SetShape"));
        require(setShape&&setShape(descriptor,wanted.data(),wanted.size())==0,"Cannot set concrete input shape");
    }

    NN_Tensor* tensor(size_t device, const Shape& wanted, bool output, bool concrete = false) {
        auto* desc = output ? api_.OH_NNExecutor_CreateOutputTensorDesc(resources_.executor, 0)
                            : api_.OH_NNExecutor_CreateInputTensorDesc(resources_.executor, 0);
        require(desc, "Missing linked IO descriptor");
        resources_.descriptions.push_back(desc);
        if (concrete) setConcreteShape(desc,wanted);
        OH_NN_DataType type = OH_NN_UNKNOWN;
        size_t bytes = 0, rank = 0;
        int32_t* shape = nullptr;
        require(api_.OH_NNTensorDesc_GetDataType(desc, &type) == 0 &&
                api_.OH_NNTensorDesc_GetByteSize(desc, &bytes) == 0 &&
                api_.OH_NNTensorDesc_GetShape(desc, &shape, &rank) == 0 &&
                shape && rank > 0 && type == OH_NN_FLOAT32 &&
                linkedNonUnit(Shape(shape, shape + rank)) == linkedNonUnit(wanted) &&
                bytes == linkedElements(wanted) * sizeof(float), "Linked FP32 shape or layout disagrees");
        auto* value = api_.OH_NNTensor_Create(device, desc);
        require(value, "Device tensor allocation failed");
        resources_.tensors.push_back(value);
        return value;
    }

    Api& api_;
    std::vector<unsigned char> model_;
    Resources resources_;
    std::vector<float> result_;
    NN_Tensor *input_ = nullptr, *output_ = nullptr;
    void *inputData_ = nullptr, *outputData_ = nullptr;
    size_t inputElements_ = 0;
};

double linkedError(const std::vector<float>& actual, const std::vector<float>& expected) {
    require(actual.size() == expected.size(), "Reference shape mismatch");
    double error = 0, energy = 0;
    for (size_t index = 0; index < actual.size(); ++index) {
        require(std::isfinite(actual[index]) && std::isfinite(expected[index]), "Non-finite linked output");
        const double difference = double(actual[index]) - expected[index];
        error += difference * difference;
        energy += double(expected[index]) * expected[index];
    }
    require(energy > 0, "Zero-energy linked reference");
    return std::sqrt(error / energy);
}

int runLinkedProbe(const std::string& directory, const std::string& sink, bool cpu) {
    constexpr int conditionChannels = 1024, prefillFrames = 513, conditionOffset = 112;
    constexpr int ditChannels = 1200, ditInputFrames = 264, ditFrames = 256;
    constexpr int convChannels = 128, convFrames = 16384;
    const std::vector<std::pair<std::string, LinkedStageSpec>> specs{
        {"prefill", {"projection/llm-proj-prefill", {1,1024,1,513}, {1,3072,1,513}}},
        {"decode", {"projection/llm-proj-decode", {1,1024,1,1}, {1,3072,1,1}}},
        {"dit", {"dit/block-rank4", {2,1200,1,264}, {2,1200,1,256}}},
        {"vaeConv", {"control/stack-16384", {1,128,1,16384}, {1,128,1,16384}}},
    };
    Json report = {{"success",false}, {"scope","Linked CANN diagnostic; synthetic projections and VAE convs, one real DiT block"},
                   {"processId",getpid()}, {"backend",cpu ? "CANN CPU" : "CANN NPU"},
                   {"runs",Json::array()}, {"placedStages",Json::array()}};
    Samples samples;
    std::string activeStage = "setup";
    try {
        const auto setupTick = Clock::now();
        Api api;
        const size_t* devices = nullptr;
        uint32_t count = 0;
        require(api.OH_NNDevice_GetAllDevicesID(&devices, &count) == 0 && devices && count > 0,
                "Device enumeration failed");
        auto hiai = std::find_if(devices, devices + count, [&](size_t candidate) {
            const char* name = nullptr;
            return api.OH_NNDevice_GetName(candidate, &name) == 0 && name && std::string(name) == "HIAI_F";
        });
        require(hiai != devices + count, "CANN HIAI_F not registered");
        const auto backend = cpu ? HIAI_EXECUTE_DEVICE_CPU : HIAI_EXECUTE_DEVICE_NPU;
        std::vector<std::unique_ptr<LinkedStage>> stages;
        for (const auto& [name, spec] : specs) {
            activeStage = name;
            const auto tick = Clock::now();
            stages.push_back(std::make_unique<LinkedStage>(api, *hiai, backend, directory, spec));
            report["placedStages"].push_back({{"name",name}, {"buildMs",seconds(tick)*1000},
                                              {"modelDeviceReadback",int(backend)}, {"fallbackModeReadback",1}});
            samples.sample();
        }
        auto prefillInput = read<float>(directory + "/" + specs[0].second.path + "-input.f32", 16 * 1024 * 1024);
        const auto ditSeed = read<float>(directory + "/" + specs[2].second.path + "-input.f32", 16 * 1024 * 1024);
        require(ditSeed.size() == linkedElements(specs[2].second.input), "DiT seed shape mismatch");
        std::vector<float> decodeInput(conditionChannels), ditInput(ditSeed.size()), convInput(convChannels * convFrames);
        report["setupMs"] = seconds(setupTick) * 1000;
        constexpr int warmRuns = 5;
        constexpr int perturbedRun = warmRuns + 1;
        std::vector<float> originalOutput;
        for (int repeat = 0; repeat <= perturbedRun; ++repeat) {
            if (repeat == perturbedRun) for (float& value : prefillInput) value = -value;
            Json row = {{"mode",repeat == 0 ? "first" : repeat == perturbedRun ? "perturbed" : "warm"}};
            const auto start = Clock::now();
            activeStage = "prefill";
            const auto& prefill = stages[0]->run(prefillInput, row["prefill"]);
            auto tick = Clock::now();
            for (int channel = 0; channel < conditionChannels; ++channel) {
                decodeInput[channel] = prefill[channel * prefillFrames + prefillFrames - 1];
            }
            row["prefillToDecodeMs"] = seconds(tick) * 1000;
            activeStage = "decode";
            const auto& decode = stages[1]->run(decodeInput, row["decode"]);
            tick = Clock::now();
            std::copy(ditSeed.begin(), ditSeed.end(), ditInput.begin());
            for (int channel = 0; channel < conditionChannels; ++channel) {
                auto* conditioned = ditInput.data() + (ditChannels + conditionOffset + channel) * ditInputFrames;
                for (int frame = 0; frame < ditFrames - 1; ++frame) {
                    conditioned[frame] += 0.25f * prefill[channel * prefillFrames + frame];
                }
                conditioned[ditFrames - 1] += 0.25f * decode[channel];
            }
            row["projectionToDitMs"] = seconds(tick) * 1000;
            activeStage = "dit";
            const auto& dit = stages[2]->run(ditInput, row["dit"]);
            tick = Clock::now();
            for (int channel = 0; channel < convChannels; ++channel) {
                for (int frame = 0; frame < ditFrames; ++frame) {
                    std::fill_n(convInput.data() + channel * convFrames + frame * (convFrames / ditFrames),
                                convFrames / ditFrames, 0.25f * dit[(ditChannels + channel) * ditFrames + frame]);
                }
            }
            row["ditToVaeConvMs"] = seconds(tick) * 1000;
            activeStage = "vaeConv";
            const auto& output = stages[3]->run(convInput, row["vaeConv"]);
            row["wallMs"] = seconds(start) * 1000;
            samples.sample();
            report["runs"].push_back(row);
            if (repeat != 0 && repeat != perturbedRun) continue;
            if (repeat == 0) originalOutput = output;
            const std::vector<const std::vector<float>*> outputs{&prefill,&decode,&dit,&output};
            const std::string trial = repeat == 0 ? "normal" : "perturbed";
            for (size_t index = 0; index < specs.size(); ++index) {
                const std::string path = directory + "/linked-cpu-" + trial + "-" + specs[index].first + ".f32";
                if (cpu) {
                    linkedError(*outputs[index], *outputs[index]);
                    std::ofstream reference(path, std::ios::binary);
                    reference.write(reinterpret_cast<const char*>(outputs[index]->data()), outputs[index]->size() * sizeof(float));
                    require(reference.good(), "Cannot store linked CPU reference");
                } else {
                    report["relativeL2"][trial][specs[index].first] =
                        linkedError(*outputs[index], read<float>(path, 16 * 1024 * 1024));
                }
            }
            if (repeat == perturbedRun) report["changedInputOutputRelativeL2"] = linkedError(output, originalOutput);
        }
        activeStage = "validation";
        require(report["changedInputOutputRelativeL2"].get<double>() > 1e-4, "Input perturbation did not reach linked output");
        if (!cpu) {
            for (const auto& trial : report["relativeL2"]) {
                for (const auto& error : trial) require(error.get<double>() <= 0.01, "Linked output exceeds 1% L2");
            }
        }
        report["success"] = true;
    } catch (const std::exception& error) {
        report["activeStage"] = activeStage;
        report["error"] = error.what();
    }
    report["sampledProcessPeakRssMiB"] = samples.peak.load() / 1024.;
    std::ofstream(sink) << report.dump(2) << '\n';
    return report["success"] == true ? 0 : 1;
}
