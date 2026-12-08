#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/io/safetensors.h"
#include "engine/models/index_tts2/assets.h"
#include "../unittests/test_assert.h"

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using engine::test::require;

engine::io::SafeTensorWriteEntry tensor(
    const std::string & name,
    const std::vector<int64_t> & shape,
    const std::vector<float> & values) {
    std::vector<unsigned char> data(values.size() * sizeof(float));
    std::memcpy(data.data(), values.data(), data.size());
    return {name, "F32", shape, std::move(data)};
}

std::filesystem::path write_file(
    const std::filesystem::path & path,
    const std::vector<engine::io::SafeTensorWriteEntry> & entries,
    const std::vector<std::pair<std::string, std::string>> & metadata = {}) {
    const auto bytes = engine::io::encode_safetensors(entries, metadata);
    std::ofstream output(path, std::ios::binary);
    output.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    require(static_cast<bool>(output), "test file was written");
    return path;
}

void run(const std::filesystem::path & root) {
    using engine::models::index_tts2::apply_index_tts2_s2mel_lora;
    const std::string wo = "cfm.estimator.transformer.layers.0.attention.wo.weight";
    const std::string w1 = "cfm.estimator.transformer.layers.1.feed_forward.w1.weight";
    const std::vector<float> wo_values = {1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F};
    const std::vector<float> w1_values = {-1.0F, -2.0F, -3.0F, -4.0F, -5.0F, -6.0F};
    const auto base_file = write_file(root / "s2mel.safetensors", {
        tensor(wo, {2, 3}, wo_values),
        tensor(w1, {2, 3}, w1_values),
    });
    const std::shared_ptr<const engine::assets::TensorSource> base = engine::assets::open_tensor_source(base_file);

    // Rank 2: A is [r, in] and B is [out, r].
    const std::vector<float> a = {1.0F, 0.0F, -1.0F, 0.5F, 2.0F, 0.25F};
    const std::vector<float> b = {1.0F, -2.0F, 0.5F, 3.0F};
    const std::vector<engine::io::SafeTensorWriteEntry> factors = {
        tensor("estimator.transformer.layers.0.attention.wo.lora_A", {2, 3}, a),
        tensor("estimator.transformer.layers.0.attention.wo.lora_B", {2, 2}, b),
    };
    const auto adapter = write_file(root / "adapter.safetensors", factors, {{"r", "2"}, {"alpha", "3.0"}});

    const float strength = 0.5F;
    const auto adapted = apply_index_tts2_s2mel_lora(base, adapter, strength);
    const auto merged = adapted->require_f32(wo, {2, 3});
    for (int out = 0; out < 2; ++out) {
        for (int in = 0; in < 3; ++in) {
            const float delta = b[out * 2] * a[in] + b[out * 2 + 1] * a[3 + in];
            const float expected = wo_values[out * 3 + in] + strength * (3.0F / 2.0F) * delta;
            require(std::abs(merged[out * 3 + in] - expected) < 1.0e-6F, "weight is W + scale * alpha/r * B A");
        }
    }
    require(adapted->require_f32(w1, {2, 3}) == w1_values, "untargeted weights are unchanged");
    require(base->require_f32(wo, {2, 3}) == wo_values, "base weights are unchanged");

    const auto rejects = [&](const std::filesystem::path & file, const std::string & label) {
        bool rejected = false;
        try {
            (void)apply_index_tts2_s2mel_lora(base, file, 1.0F);
        } catch (const std::exception &) {
            rejected = true;
        }
        require(rejected, label);
    };
    rejects(write_file(root / "no_alpha.safetensors", factors, {{"r", "2"}}), "alpha is required");
    rejects(write_file(root / "bad_rank.safetensors", factors, {{"r", "4"}, {"alpha", "4"}}), "rank must match");
    rejects(write_file(root / "unknown.safetensors", {
        tensor("estimator.transformer.layers.7.attention.wo.lora_A", {2, 3}, a),
        tensor("estimator.transformer.layers.7.attention.wo.lora_B", {2, 2}, b),
    }, {{"r", "2"}, {"alpha", "2"}}), "every adapter target must exist in the model");
}

}  // namespace

int main() {
    const auto root = std::filesystem::temp_directory_path() / "index_tts2_s2mel_lora_test";
    try {
        std::filesystem::remove_all(root);
        std::filesystem::create_directories(root);
        run(root);
        std::filesystem::remove_all(root);
        std::cout << "index_tts2 s2mel lora test passed\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
