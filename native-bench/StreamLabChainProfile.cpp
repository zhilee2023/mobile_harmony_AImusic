// Full real stream chain with opt-in operator callbacks, not a replacement App.
#include "../runtime/include/levo/experimental/StreamLab.hpp"

namespace {
Json profileSmallPrior(const std::string& appRoot, const std::string& output, int tokens, const Json& request) {
    require(tokens >= 2 && tokens <= 6000, "LLM stage test requires 2–6000 music tokens");
    require(LevoStreamLab::inspect(appRoot, 0).at("ready").get<bool>(), "Small model bundle is missing");
    const auto root = appRoot + "/model-bundles/" + LevoStreamLab::modelId(0);
    const auto precision = request.value("lmPrecision", std::string("high"));
    const int threads = request.value("lmThreads", 4);
    const int dynamicOption = request.value("lmDynamicOption", 2);
    const int seed = request.value("seed", 42);
    require(threads >= 2 && threads <= 8 && seed >= 0, "Invalid LLM measurement parameters");
    Trace trace;
    trace.phase(1);
    const auto start = Clock::now();
    LevoStreamLab::Prior prior(root, output, true, request.at("lyrics"), request.at("npy"), false,
                               request.value("croppedLm", std::string()), threads, dynamicOption, true,
                               precision, uint32_t(seed));
    Json regions = Json::array();
    Json checkpoints = Json::array();
    auto last = prior.timings();
    trace.sample();
    const auto prefillPeakMiB = trace.maxRss.load() / 1024.;
    size_t firstPosition = prior.kvPositions();
    for (int i = 0; i < tokens; ++i) {
        if (i % 25 == 0) LevoStreamLab::check();
        require(!prior.next(i).empty(), "Unexpected EOS during LLM measurement");
        if ((i + 1) % 250 != 0 && i + 1 != tokens) continue;
        const auto now = prior.timings();
        const auto forwards = now.at("decodeForwards").get<size_t>() - last.at("decodeForwards").get<size_t>();
        const auto ms = now.at("decodeMs").get<double>() - last.at("decodeMs").get<double>();
        const auto end = prior.kvPositions();
        regions.push_back({{"kvFrom", firstPosition}, {"kvTo", end}, {"decodeForwards", forwards},
                           {"decodeMs", ms}, {"msPerToken", ms / forwards}});
        last = now;
        firstPosition = end;
        const int generated = i + 1;
        if (generated == 750 || generated == 1500 || generated == 2250 || generated == 3000 || generated == tokens) {
            trace.sample();
            checkpoints.push_back({{"musicTokens",generated},{"audioEquivalentSeconds",generated/25.0},
                {"kvPositions",end},{"timing",now},{"rssPeakMiB",trace.maxRss.load()/1024.},
                {"availableMiB",available()/1024.},{"elapsedSeconds",seconds(start)}});
        }
        std::ofstream(output+"/progress.json.tmp")<<Json({{"prefillPeakProcessRssMiB",prefillPeakMiB},
            {"latestBlock",regions.back()},{"checkpoints",checkpoints}}).dump(2);
        std::filesystem::rename(output+"/progress.json.tmp",output+"/progress.json");
    }
    trace.sample();
    std::ofstream(output+"/codes.json")<<Json(prior.codes()).dump()<<'\n';
    return {{"success", true}, {"mode", "llm"}, {"runtime", "MNN CPU"},
            {"timing", prior.timings()}, {"decodeBlocks", regions}, {"checkpoints",checkpoints},
            {"prefillPeakProcessRssMiB",prefillPeakMiB},{"elapsedSeconds", seconds(start)},
            {"musicTokens", prior.codes().size()}, {"kvPositions", prior.kvPositions()},
            {"rssPeakMiB", trace.maxRss.load() / 1024.}, {"precision", precision}, {"threads", threads},
            {"dynamicOption", dynamicOption}, {"seed", seed}};
}
}

int main(int argc, char** argv) {
    if (argc != 7) {
        std::cerr << "appRoot choice frames request.json newOutputDir baseline|operators|llm|latent\n";
        return 2;
    }
    const std::string output = argv[5], mode = argv[6];
    Json report = {{"success", false}, {"mode", mode}, {"scope", "Full CLI generation through the actual Stream Lab runtime; no playback or App foreground timing claim"}};
    try {
        require(mode == "baseline" || mode == "operators" || mode == "llm" || mode == "latent", "Unknown profiling mode");
        require(!std::filesystem::exists(output), "Preserve previous profile output");
        std::filesystem::create_directories(output);
        const auto request = readJson(argv[4]);
        require(!request.value("prefetch", false), "Single-owner profiling requires token prefetch disabled");
        require(!request.value("lyrics", std::string()).empty(), "Use real lyrics, not random-code transport mode");
        if (mode == "llm") {
            require(std::stoi(argv[2]) == 0, "LLM stage probe uses the 0.6B model");
            report = profileSmallPrior(argv[1], output, std::stoi(argv[3]), request);
            std::ofstream(output + "/profile.json") << report.dump(2);
            std::cout << "CHAIN_PROFILE_DONE " << Json({{"success", true}, {"mode", mode}}).dump() << std::endl;
            return 0;
        }
        LevoStreamProfile::Capture capture;
        capture.operators = mode == "operators";
        LevoStreamProfile::active = &capture;
        std::atomic<bool> done{false};
        std::thread observer([&] {
            while (!done.load()) {
                auto state = LevoStreamLab::snapshot();
                std::cout << "CHAIN_PROFILE_PROGRESS " << Json({{"phase", state.value("phase", "idle")},
                    {"frames", state.value("conditionFrames", 0)}, {"chunk", state.value("chunk", 0)},
                    {"status", state.value("status", "idle")}}).dump() << std::endl;
                std::this_thread::sleep_for(std::chrono::seconds(1));
            }
        });
        Json result;
        try {
            result = LevoStreamLab::run(argv[1], std::stoi(argv[2]), std::stoi(argv[3]), false,
                request.at("lyrics"), request.at("npy"), request, mode == "latent");
        } catch (...) {
            done = true; observer.join(); LevoStreamProfile::active = nullptr; throw;
        }
        done = true; observer.join(); LevoStreamProfile::active = nullptr;
        report["generation"] = result;
        report["profile"] = capture.report();
        report["success"] = result.value("status", "error") == "completed" && capture.error.empty() && capture.pending.empty();
        report["timingInterpretation"] = capture.operators
            ? "Instrumented full chain; callback/debug overhead included, not normal production RTF"
            : "Fresh process, original non-debug MNN execution, lightweight stage clocks; OS file cache uncontrolled";
        if (mode == "latent") report["scope"] = "Real LLM and DiT through first latent; the decoder is provided by a separate CLI";
        const auto run = result.value("runId", std::string());
        require(!run.empty(), "Missing actual generation ID");
        const auto source = std::filesystem::path(argv[1]) / "stream-runs" / run;
        for (const auto& name : {"result.json", "codes.json"})
            std::filesystem::copy_file(source / name, std::filesystem::path(output) / name);
        if (mode == "latent" && report["success"] == true)
            std::filesystem::copy_file(source / "first-vae-input.f32", std::filesystem::path(output) / "latent.f32");
        for (const auto& chunk : result.at("chunks")) {
            const auto file = std::filesystem::path(chunk.at("path").get<std::string>());
            std::filesystem::copy_file(file, std::filesystem::path(output) / file.filename());
        }
    } catch (const std::exception& e) { report["success"] = false; report["error"] = e.what(); }
    if (std::filesystem::is_directory(output)) std::ofstream(output + "/profile.json") << report.dump(2);
    std::cout << "CHAIN_PROFILE_DONE " << Json({{"success", report["success"]}, {"mode", mode}}).dump() << std::endl;
    return report["success"] == true ? 0 : 1;
}
