#include "engine/framework/io/safetensors.h"
#include "engine/models/irodori_tts/assets.h"

#include "test_assert.h"

#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using namespace engine::models::irodori_tts;
using engine::test::require;

engine::io::SafeTensorWriteEntry tensor(
    const std::string & name, std::vector<int64_t> shape, const std::vector<float> & values) {
    std::vector<unsigned char> data(values.size() * sizeof(float));
    std::memcpy(data.data(), values.data(), data.size());
    return {name, "F32", std::move(shape), std::move(data)};
}

const std::string kTarget = "blocks.0.attention.wq.weight";
const std::string kConfig = R"({"peft_type":"LORA","r":2,"lora_alpha":4,)"
                            R"("rank_pattern":{},"alpha_pattern":{},"modules_to_save":["duration_predictor"]})";

// W is 3x4 ones. A (2x4) and B (3x2) give B*A = rows {1,2,3,4}, {-2,-1,0,1}, {-1,1,3,5}.
std::vector<engine::io::SafeTensorWriteEntry> adapter_tensors() {
    return {
        tensor("base_model.model.blocks.0.attention.wq.lora_A.weight", {2, 4},
               {1, 2, 3, 4, -2, -1, 0, 1}),
        tensor("base_model.model.blocks.0.attention.wq.lora_B.weight", {3, 2}, {1, 0, 0, 1, 1, 1}),
        tensor("base_model.model.duration_predictor.token_out_proj.weight", {1, 2}, {7, 8}),
        tensor("base_model.model.duration_predictor.token_out_proj.bias", {1}, {9}),
        tensor("base_model.model.duration_predictor.null_speaker", {2}, {5, 6}),
    };
}

std::filesystem::path write_adapter(
    const std::filesystem::path & directory,
    const std::vector<engine::io::SafeTensorWriteEntry> & tensors,
    const std::string & config = kConfig) {
    std::filesystem::create_directories(directory);
    engine::io::write_safetensors_file(directory / "adapter_model.safetensors", tensors);
    std::ofstream(directory / "adapter_config.json") << config;
    return directory;
}

void require_rejected(
    const std::shared_ptr<const IrodoriTTSAssets> & base,
    const std::filesystem::path & adapter,
    const std::string & expected,
    const std::string & label) {
    try {
        apply_irodori_tts_lora(base, {{"irodori_tts.lora", adapter.string()}});
    } catch (const std::runtime_error & error) {
        require(std::string(error.what()).find(expected) != std::string::npos,
                label + ": unexpected error: " + error.what());
        return;
    }
    throw std::runtime_error(label + ": adapter was accepted");
}

void run(const std::filesystem::path & root) {
    const auto base_path = root / "base.safetensors";
    const std::vector<float> ones(12, 1.0F);
    engine::io::write_safetensors_file(base_path, {
        tensor(kTarget, {3, 4}, ones),
        tensor("blocks.0.attention.wk.weight", {3, 4}, ones),
        tensor("duration_predictor.token_out_proj.weight", {1, 2}, {1, 2}),
        tensor("duration_predictor.token_out_proj.bias", {1}, {3}),
        tensor("duration_predictor.null_speaker", {2}, {4, 4}),
    });
    auto loaded = std::make_shared<IrodoriTTSAssets>();
    loaded->model_weights = engine::assets::open_tensor_source(base_path);
    const std::shared_ptr<const IrodoriTTSAssets> base = loaded;

    require(apply_irodori_tts_lora(base, {}) == base, "assets without an adapter must be unchanged");

    const auto directory = write_adapter(root / "adapter", adapter_tensors());
    // alpha / r = 2.
    const std::vector<float> merged{3, 5, 7, 9, -3, -1, 1, 3, -1, 3, 7, 11};
    const auto adapted = apply_irodori_tts_lora(base, {{"irodori_tts.lora", directory.string()}});
    const auto & weights = *adapted->model_weights;
    require(weights.require_f32(kTarget) == merged, "target is not W + alpha/r * B*A");
    require(weights.require_f32("blocks.0.attention.wk.weight") == ones, "untargeted weight changed");
    require(weights.require_f32("duration_predictor.token_out_proj.weight") == std::vector<float>({7, 8}),
            "saved module weight was not replaced");
    require(weights.require_f32("duration_predictor.token_out_proj.bias") == std::vector<float>({9}),
            "saved module bias was not replaced");
    require(weights.require_f32("duration_predictor.null_speaker") == std::vector<float>({5, 6}),
            "saved module parameter was not replaced");
    require(base->model_weights->require_f32(kTarget) == ones, "base weights were modified");

    const auto file = directory / "adapter_model.safetensors";
    const auto half = apply_irodori_tts_lora(
        base, {{"irodori_tts.lora", file.string()}, {"irodori_tts.lora_scale", "0.5"}});
    require(half->model_weights->require_f32(kTarget) ==
                std::vector<float>({2, 3, 4, 5, -1, 0, 1, 2, 0, 2, 4, 6}),
            "lora_scale does not multiply alpha/r");
    require(half->model_weights->require_f32("duration_predictor.null_speaker") == std::vector<float>({5, 6}),
            "saved modules must not be scaled");

    auto wrong_shape = adapter_tensors();
    wrong_shape[1] = tensor("base_model.model.blocks.0.attention.wq.lora_B.weight", {5, 2},
                            std::vector<float>(10, 1.0F));
    require_rejected(base, write_adapter(root / "shape", wrong_shape), "is [3, 4] in the model and [5, 4]",
                     "other architecture");
    auto wrong_layer = adapter_tensors();
    wrong_layer.push_back(tensor("base_model.model.blocks.1.attention.wq.lora_A.weight", {2, 4},
                                 std::vector<float>(8, 1.0F)));
    wrong_layer.push_back(tensor("base_model.model.blocks.1.attention.wq.lora_B.weight", {3, 2},
                                 std::vector<float>(6, 1.0F)));
    require_rejected(base, write_adapter(root / "layer", wrong_layer),
                     "the model has no blocks.1.attention.wq.weight", "missing layer");
    auto partial_module = adapter_tensors();
    partial_module.pop_back();
    require_rejected(base, write_adapter(root / "partial", partial_module),
                     "does not provide duration_predictor.null_speaker", "incomplete saved module");
    auto unpaired = adapter_tensors();
    unpaired.erase(unpaired.begin() + 1);
    require_rejected(base, write_adapter(root / "unpaired", unpaired), "missing an A/B pair", "unpaired factor");
    auto unknown = adapter_tensors();
    unknown.push_back(tensor("base_model.model.blocks.0.attention.wq.dora_scale", {1}, {1}));
    require_rejected(base, write_adapter(root / "unknown", unknown), "unsupported tensor", "unknown tensor");
    require_rejected(base, write_adapter(root / "dora", adapter_tensors(), R"({"r":2,"lora_alpha":4,"use_dora":true})"),
                     "plain PEFT LoRA", "DoRA");
    const auto no_config = root / "no-config";
    std::filesystem::create_directories(no_config);
    engine::io::write_safetensors_file(no_config / "adapter_model.safetensors", adapter_tensors());
    require_rejected(base, no_config, "requires adapter_config.json", "missing config");
}

}  // namespace

int main() {
    const auto root = std::filesystem::temp_directory_path() / "irodori_tts_lora_test";
    std::filesystem::remove_all(root);
    std::filesystem::create_directories(root);
    int status = 0;
    try {
        run(root);
        std::cout << "irodori_lora_test: ok\n";
    } catch (const std::exception & error) {
        std::cerr << "irodori_lora_test: " << error.what() << '\n';
        status = 1;
    }
    std::error_code ignored;
    std::filesystem::remove_all(root, ignored);
    return status;
}
