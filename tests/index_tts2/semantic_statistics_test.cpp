#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/io/safetensors.h"
#include "engine/models/index_tts2/semantic_encoder.h"
#include "../unittests/test_assert.h"

#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using engine::test::require;

constexpr int64_t kHidden = 1024;

engine::io::SafeTensorWriteEntry tensor(const std::string & name, const std::vector<float> & values) {
    std::vector<unsigned char> data(values.size() * sizeof(float));
    std::memcpy(data.data(), values.data(), data.size());
    return {name, "F32", {static_cast<int64_t>(values.size())}, std::move(data)};
}

std::vector<float> read_back(const engine::core::TensorValue & value) {
    require(value.tensor != nullptr, "statistic was created");
    require(value.tensor->type == GGML_TYPE_F32, "statistic is stored as F32");
    std::vector<float> values(static_cast<size_t>(ggml_nelements(value.tensor)));
    ggml_backend_tensor_get(value.tensor, values.data(), 0, values.size() * sizeof(float));
    return values;
}

void run(const std::filesystem::path & root) {
    std::vector<float> mean(static_cast<size_t>(kHidden));
    std::vector<float> var(static_cast<size_t>(kHidden));
    for (int64_t i = 0; i < kHidden; ++i) {
        // Values that neither F16 nor BF16 can hold exactly.
        mean[static_cast<size_t>(i)] = 1.0F / static_cast<float>(i + 3);
        var[static_cast<size_t>(i)] = 1.0F + 1.0F / static_cast<float>(i + 7);
    }
    const auto path = root / "stats.safetensors";
    {
        const auto bytes = engine::io::encode_safetensors({tensor("mean", mean), tensor("var", var)}, {});
        std::ofstream output(path, std::ios::binary);
        output.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        require(static_cast<bool>(output), "test file was written");
    }
    const auto stats = engine::assets::open_tensor_source(path);

    const std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend(
        ggml_backend_cpu_init(),
        &ggml_backend_free);
    require(backend != nullptr, "CPU backend was created");
    engine::models::index_tts2::IndexTTS2Wav2Vec2BertWeights weights;
    weights.store = std::make_shared<engine::core::BackendWeightStore>(
        backend.get(),
        engine::core::BackendType::Cpu,
        "index_tts2.semantic_statistics_test",
        static_cast<size_t>(1024 * 1024));
    engine::models::index_tts2::load_index_tts2_semantic_statistics(weights, *stats);
    weights.store->upload();

    require(read_back(weights.semantic_mean) == mean, "mean is loaded unchanged");
    const auto stddev = read_back(weights.semantic_std);
    require(stddev.size() == var.size(), "std has one value per hidden channel");
    for (size_t i = 0; i < var.size(); ++i) {
        require(std::abs(stddev[i] - std::sqrt(var[i])) < 1.0e-6F, "std is the square root of the variance");
    }
}

}  // namespace

int main() {
    const auto root = std::filesystem::temp_directory_path() / "index_tts2_semantic_statistics_test";
    try {
        std::filesystem::remove_all(root);
        std::filesystem::create_directories(root);
        run(root);
        std::filesystem::remove_all(root);
        std::cout << "index_tts2 semantic statistics test passed\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
