// NNRT shared-memory read windows with explicit byte offset and shape.

constexpr int windowWidth=16, windowStorage=1024;

struct WindowModel {
    OH_NNModel* value=nullptr;
    decltype(&OH_NNModel_Destroy) destroy=nullptr;
    void* runtime=nullptr;
    ~WindowModel(){if(value&&destroy)destroy(&value);if(runtime)dlclose(runtime);}
};

void buildWindowOnline(Api& api,Resources& resources,WindowModel& model,size_t device,
                       HiAI_ExecuteDevice backend,int fixedLength,Json& report) {
    model.runtime=dlopen("libneural_network_runtime.so",RTLD_NOW|RTLD_LOCAL);
    auto symbolAddress=[&](const char* name) {
        auto* address=dlsym(api.core,name);
        return address||!model.runtime?address:dlsym(model.runtime,name);
    };
#define WINDOW_FN(var, symbol) auto var=reinterpret_cast<decltype(&symbol)>(symbolAddress(#symbol)); require(var,"Missing " #symbol)
    WINDOW_FN(create,OH_NNModel_Construct);
    WINDOW_FN(destroy,OH_NNModel_Destroy);
    WINDOW_FN(addTensor,OH_NNModel_AddTensor);
    WINDOW_FN(setData,OH_NNModel_SetTensorData);
    WINDOW_FN(addOp,OH_NNModel_AddOperation);
    WINDOW_FN(specify,OH_NNModel_SpecifyInputsAndOutputs);
    WINDOW_FN(finish,OH_NNModel_Finish);
    WINDOW_FN(compilation,OH_NNCompilation_Construct);
#undef WINDOW_FN
    model.destroy=destroy;
    model.value=create();
    require(model.value,"Online model construct failed");
    const Shape wanted{1,1,fixedLength?fixedLength:-1,windowWidth},output{1,1,1,windowWidth},one{1};
    auto add=[&](OH_NN_DataType dataType,const Shape& shape,OH_NN_TensorType use,const std::string& name) {
        const OH_NN_Tensor tensor{dataType,uint32_t(shape.size()),shape.data(),nullptr,use};
        const auto code=addTensor(model.value,&tensor);
        report["onlineCodes"][name]=int(code);
        require(code==0,"Online tensor rejected: "+name);
    };
    auto okay=[&](OH_NN_ReturnCode code,const std::string& name) {
        report["onlineCodes"][name]=int(code);
        require(code==0,"Online model rejected: "+name);
    };
    add(OH_NN_FLOAT32,wanted,OH_NN_TENSOR,"input");
    add(OH_NN_FLOAT32,output,OH_NN_TENSOR,"output");
    add(OH_NN_INT32,one,OH_NN_TENSOR,"axis");
    add(OH_NN_BOOL,one,OH_NN_REDUCE_SUM_KEEP_DIMS,"keep");
    add(OH_NN_BOOL,one,OH_NN_REDUCE_SUM_REDUCE_TO_END,"toEnd");
    add(OH_NN_FLOAT32,one,OH_NN_REDUCE_SUM_COEFF,"coeff");
    const int32_t axis=2;
    const bool keep=true,toEnd=false;
    const float coeff=1;
    okay(setData(model.value,2,&axis,sizeof(axis)),"axisData");
    okay(setData(model.value,3,&keep,sizeof(keep)),"keepData");
    okay(setData(model.value,4,&toEnd,sizeof(toEnd)),"toEndData");
    okay(setData(model.value,5,&coeff,sizeof(coeff)),"coeffData");
    uint32_t params[]={3,4,5},input[]={0,2},modelInput[]={0},result[]={1};
    const OH_NN_UInt32Array paramArray{params,3},inputArray{input,2},modelInputArray{modelInput,1},
        outputArray{result,1};
    okay(addOp(model.value,OH_NN_OPS_REDUCE_SUM,&paramArray,&inputArray,&outputArray),"operation");
    okay(specify(model.value,&modelInputArray,&outputArray),"io");
    okay(finish(model.value),"finish");
    resources.compilation=compilation(model.value);
    report["phase"]="online-build";
    configureLinkedSession(resources,device,backend,"online window");
}

void probeKvWindows(Api& api,size_t device,HiAI_ExecuteDevice backend,const std::string& directory,
                    const std::string& modelName,int fixedLength,bool online,Json& report) {
    const auto setShape=reinterpret_cast<decltype(&OH_NNTensorDesc_SetShape)>(dlsym(api.core,"OH_NNTensorDesc_SetShape"));
    const auto getRange=reinterpret_cast<decltype(&OH_NNExecutor_GetInputDimRange)>(dlsym(api.core,"OH_NNExecutor_GetInputDimRange"));
    const auto createStorage=reinterpret_cast<decltype(&OH_NNTensor_CreateWithSize)>(dlsym(api.core,"OH_NNTensor_CreateWithSize"));
    const auto createView=reinterpret_cast<decltype(&OH_NNTensor_CreateWithFd)>(dlsym(api.core,"OH_NNTensor_CreateWithFd"));
    const auto getFd=reinterpret_cast<decltype(&OH_NNTensor_GetFd)>(dlsym(api.core,"OH_NNTensor_GetFd"));
    const auto getSize=reinterpret_cast<decltype(&OH_NNTensor_GetSize)>(dlsym(api.core,"OH_NNTensor_GetSize"));
    const auto getOffset=reinterpret_cast<decltype(&OH_NNTensor_GetOffset)>(dlsym(api.core,"OH_NNTensor_GetOffset"));
    require(setShape&&getRange&&createStorage&&createView&&getFd&&getSize&&getOffset,"NNRT window APIs unavailable");

    WindowModel onlineModel;
    std::vector<unsigned char> offlineModel;
    Resources resources(api);
    auto begin=Clock::now();
    if(online) {
        report["phase"]="online-model";
        buildWindowOnline(api,resources,onlineModel,device,backend,fixedLength,report);
    } else {
        report["phase"]="read-model";
        offlineModel=read<unsigned char>(directory+"/"+modelName+".om",1024*1024);
        report["phase"]="build";
        buildLinkedSession(resources,device,backend,offlineModel,modelName);
    }
    report["setupMs"]=seconds(begin)*1000;
    report["modelDeviceReadback"]=int(backend);
    report["fallbackModeReadback"]=int(HIAI_FALLBACK_DISABLED);
    size_t *lo=nullptr,*hi=nullptr,rank=0;
    const auto rangeCode=getRange(resources.executor,0,&lo,&hi,&rank);
    report["dimRangeCode"]=int(rangeCode);
    if(rangeCode==0&&lo&&hi&&rank>0&&rank<=8) {
        report["minShape"]=std::vector<size_t>(lo,lo+rank);
        report["maxShape"]=std::vector<size_t>(hi,hi+rank);
    }

    report["phase"]="storage";
    auto* inputDesc=api.OH_NNExecutor_CreateInputTensorDesc(resources.executor,0);
    auto* outDesc=api.OH_NNExecutor_CreateOutputTensorDesc(resources.executor,0);
    if(inputDesc)resources.descriptions.push_back(inputDesc);
    if(outDesc)resources.descriptions.push_back(outDesc);
    require(inputDesc&&outDesc,"Missing window descriptors");
    const auto shape=[](int length){return Shape{1,1,length,windowWidth};};
    const auto initial=shape(fixedLength?fixedLength:513);
    require(setShape(inputDesc,initial.data(),initial.size())==0,"Could not set concrete storage descriptor");
    constexpr size_t bufferBytes=windowStorage*windowWidth*sizeof(float);
    auto* owner=createStorage(device,inputDesc,bufferBytes);
    require(owner,"Could not allocate shared KV buffer");
    resources.tensors.push_back(owner);
    auto* out=api.OH_NNTensor_Create(device,outDesc);
    require(out,"Could not allocate window output");
    resources.tensors.push_back(out);
    size_t outputBytes=0;
    require(api.OH_NNTensorDesc_GetByteSize(outDesc,&outputBytes)==0&&outputBytes==windowWidth*sizeof(float),
            "Unexpected window output size");
    int fd=-1;
    size_t bytes=0,ownerOffset=0;
    require(getFd(owner,&fd)==0&&getSize(owner,&bytes)==0&&getOffset(owner,&ownerOffset)==0&&fd>=0&&
            ownerOffset<=bytes&&bytes-ownerOffset>=bufferBytes,"Could not query KV buffer fd");
    auto* shared=static_cast<float*>(api.OH_NNTensor_GetDataBuffer(owner));
    const auto* result=static_cast<const float*>(api.OH_NNTensor_GetDataBuffer(out));
    require(shared&&result,"Could not map KV buffers");
    std::unique_ptr<MNN::Tensor> view(MNN::Tensor::create<float>(shape(windowStorage),shared,MNN::Tensor::CAFFE));
    require(view&&view->host<float>()==shared,"MNN did not borrow the NNRT storage");
    for(int p=0;p<windowStorage;++p) {
        for(int c=0;c<windowWidth;++c) {
            view->host<float>()[p*windowWidth+c]=float((p*(c+1)+c)%17-8+c%3-1)+
                (p==0?91.f:p==64?131.f:p==512?173.f:0.f);
        }
    }
    report["mnnBorrowedSingleBuffer"]=true;
    report["storageBytes"]=bytes;
    const std::vector<int> lengths=fixedLength==640?std::vector<int>{640,513}:
                                   fixedLength?std::vector<int>{fixedLength}:std::vector<int>{513,514,515,512,640};
    report["windows"]=Json::array();
    report["phase"]="run";
    for(int length:lengths) {
        const auto inputShape=shape(length);
        for(int first:{0,1,64,129}) {
            const size_t byteOffset=ownerOffset+size_t(first)*windowWidth*sizeof(float);
            require(byteOffset<=bytes&&size_t(length)*windowWidth*sizeof(float)<=bytes-byteOffset,
                    "Read window exceeds owner span");
            Json row={{"startToken",first},{"tokens",length},{"byteOffset",byteOffset},{"success",false}};
            const auto shapeCode=setShape(inputDesc,inputShape.data(),inputShape.size());
            row["setShapeCode"]=int(shapeCode);
            if(shapeCode==0) {
                begin=Clock::now();
                auto* input=createView(device,inputDesc,fd,bytes,byteOffset);
                row["createAliasMs"]=seconds(begin)*1000;
                row["aliasCreated"]=input!=nullptr;
                if(input) {
                    std::vector<float> ref(windowWidth),actual(windowWidth);
                    for(int p=first;p<first+length;++p) {
                        for(int c=0;c<windowWidth;++c)ref[c]+=shared[p*windowWidth+c];
                    }
                    std::vector<double> warm;
                    for(int i=0;i<5;++i) {
                        begin=Clock::now();
                        const auto code=api.OH_NNExecutor_RunSync(resources.executor,&input,1,&out,1);
                        const auto ms=seconds(begin)*1000;
                        row["runCode"]=int(code);
                        if(code!=0)break;
                        if(i==0)row["firstRunSyncMs"]=ms;
                        else warm.push_back(ms);
                    }
                    if(warm.size()==4) {
                        std::copy_n(result,windowWidth,actual.data());
                        try {
                            const double error=linkedError(actual,ref);
                            row["relativeL2"]=error;
                            row["maxAbsDiff"]=0.f;
                            for(int c=0;c<windowWidth;++c) {
                                row["maxAbsDiff"]=std::max(row["maxAbsDiff"].get<float>(),std::abs(actual[c]-ref[c]));
                            }
                            row["medianWarmRunSyncMs"]=kvMedian(warm);
                            row["success"]=error<0.01;
                            row["actualFirstValue"]=actual.front();
                            row["expectedFirstValue"]=ref.front();
                        } catch(const std::exception& error) {
                            row["error"]=error.what();
                        }
                    }
                    api.OH_NNTensor_Destroy(&input);
                }
            }
            report["windows"].push_back(std::move(row));
        }
    }
    report["phase"]="done";
}

int runKvWindow(const std::string& directory,const std::string& sink,const std::string& backendName,
                bool online) {
    if(backendName!="cpu"&&backendName!="npu")return 2;
    const auto backend=backendName=="cpu"?HIAI_EXECUTE_DEVICE_CPU:HIAI_EXECUTE_DEVICE_NPU;
    Json report={{"backend",backendName},{"online",online},{"models",Json::array()},{"success",false}};
    try {
        Api api;
        const auto device=hiaiVaeDevice(api);
        for(int fixedLength:{128,640,0}) {
            const std::string modelName="kv-window-"+(fixedLength?std::to_string(fixedLength):"tokens");
            Json row={{"model",modelName}};
            try {
                probeKvWindows(api,device,backend,directory,modelName,fixedLength,online,row);
                for(const auto& result:row.at("windows")) {
                    if(result.at("success")==true)report["success"]=true;
                }
            } catch(const std::exception& error) {
                row["error"]=error.what();
            }
            report["models"].push_back(std::move(row));
        }
    } catch(const std::exception& error) {
        report["error"]=error.what();
    }
    std::ofstream(sink)<<report.dump(2);
    return report["success"]==true?0:1;
}
