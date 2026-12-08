#include <MNN/Interpreter.hpp>
#include <MNN/Tensor.hpp>
#include <json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

std::vector<float> readFixture(const std::string& path, size_t elements) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const auto bytes = elements * sizeof(float);
    require(file && file.tellg() == std::streamoff(bytes), "Fixture size mismatch");
    std::vector<float> data(elements);
    file.seekg(0);
    require(bool(file.read(reinterpret_cast<char*>(data.data()), bytes)), "Cannot read fixture");
    return data;
}

size_t elementCount(const std::vector<int>& shape) {
    size_t elements = 1;
    for (const int dim : shape) {
        require(dim > 0 && elements <= (16 * 1024 * 1024) / size_t(dim), "Invalid or oversized shape");
        elements *= dim;
    }
    return elements;
}

Json run(const std::string& dir, const Json& item, bool low, int threads) {
    Json row = {{"id", item.at("id")}, {"success", false}, {"runs", Json::array()}};
    try {
        const auto inputShape = item.at("inputShape").get<std::vector<int>>();
        const auto outputShape = item.at("outputShape").get<std::vector<int>>();
        const auto input = readFixture(dir + "/" + item.at("input").get<std::string>(), elementCount(inputShape));
        const auto reference = readFixture(dir + "/" + item.at("reference").get<std::string>(), elementCount(outputShape));
        const auto path = dir + "/" + item.at("cpuModel").get<std::string>();
        auto start = Clock::now();
        std::unique_ptr<MNN::Interpreter> net(MNN::Interpreter::createFromFile(path.c_str()));
        require(bool(net), "Cannot load MNN");
        net->setExternalFile((path + ".weight").c_str());
        MNN::BackendConfig backend;
        backend.precision = low ? MNN::BackendConfig::Precision_Low : MNN::BackendConfig::Precision_High;
        backend.memory = MNN::BackendConfig::Memory_Normal;
        backend.power = MNN::BackendConfig::Power_High;
        MNN::ScheduleConfig schedule;
        schedule.type = MNN_FORWARD_CPU;
        schedule.numThread = threads;
        schedule.backendConfig = &backend;
        auto* session = net->createSession(schedule);
        require(session, "Cannot create CPU session");
        row["setupSeconds"] = elapsed(start);
        auto* x = net->getSessionInput(session, nullptr);
        auto* y = net->getSessionOutput(session, nullptr);
        require(x && y && x->shape() == inputShape && y->shape() == outputShape, "Model I/O shape mismatch");
        MNN::Tensor hostX(x, MNN::Tensor::CAFFE, true);
        MNN::Tensor hostY(y, MNN::Tensor::CAFFE, true);
        require(hostX.getType() == halide_type_of<float>() && hostY.getType() == halide_type_of<float>(), "Expected FP32 host tensors");
        std::vector<float> output(reference.size());
        for (int repeat = 0; repeat < 4; ++repeat) {
            start = Clock::now();
            std::memcpy(hostX.host<float>(), input.data(), input.size() * sizeof(float));
            require(x->copyFromHostTensor(&hostX), "MNN input copy failed");
            const auto upload = elapsed(start);
            start = Clock::now();
            require(net->runSession(session) == MNN::NO_ERROR, "MNN CPU inference failed");
            const auto compute = elapsed(start);
            start = Clock::now();
            require(y->copyToHostTensor(&hostY), "MNN output copy failed");
            std::memcpy(output.data(), hostY.host<float>(), output.size() * sizeof(float));
            const auto download = elapsed(start);
            row["runs"].push_back({{"mode", repeat ? "warm" : "first"}, {"inputSeconds", upload},
                                   {"runSyncSeconds", compute}, {"outputSeconds", download},
                                   {"totalSeconds", upload + compute + download}});
        }
        double error = 0;
        double energy = 0;
        for (size_t i = 0; i < reference.size(); ++i) {
            require(std::isfinite(output[i]) && std::isfinite(reference[i]), "Non-finite output or reference");
            const double delta = double(output[i]) - reference[i];
            error += delta * delta;
            energy += double(reference[i]) * reference[i];
        }
        const double relativeL2 = std::sqrt(error / std::max(energy, 1e-30));
        row["relativeL2"] = relativeL2;
        row["success"] = relativeL2 <= 0.01;
    } catch (const std::exception& error) {
        row["error"] = error.what();
    }
    return row;
}
}

int main(int argc, char** argv) {
    try {
        require(argc == 5, "Usage: levo_stream_cpu_probe FIXTURE_DIR REPORT high|low THREADS");
        const std::string dir = argv[1], precision = argv[3];
        require(precision == "high" || precision == "low", "Expected high or low");
        const int threads = std::stoi(argv[4]);
        require(threads > 0 && threads <= 8, "Thread count out of range");
        Json manifest;
        std::ifstream(dir + "/manifest.json") >> manifest;
        Json report = {{"scope", manifest.at("scope")}, {"backend", "MNN CPU"}, {"precision", precision},
                       {"memory", "normal"}, {"threads", threads}, {"cases", Json::array()}};
        for (const auto& item : manifest.at("cases")) {
            if (!item.contains("cpuModel")) continue;
            report["cases"].push_back(run(dir, item, precision == "low", threads));
        }
        require(!report["cases"].empty(), "No MNN cases");
        require(bool(std::ofstream(argv[2]) << report.dump(2)), "Failed to write report");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
