#include "engine/framework/io/safetensors.h"
#include "engine/framework/runtime/errors.h"
#include "engine/models/irodori_tts/lora.h"

#include "test_assert.h"

#include <cstdint>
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

engine::io::SafeTensorWriteEntry tensor(const std::string & name, std::vector<int64_t> shape,
                                        const std::vector<float> & values) {
    std::vector<unsigned char> data(values.size() * sizeof(float));
    std::memcpy(data.data(), values.data(), data.size());
    return {name, "F32", std::move(shape), std::move(data)};
}

const std::string kTarget = "blocks.0.attention.wk_speaker.weight";
const std::string kConfig = R"({"peft_type":"LORA","r":2,"lora_alpha":4,"modules_to_save":["speaker_encoder"]})";

// W is 3x4 ones. A (2x4) and B (3x2) give B*A = rows {1,2,3,4}, {-2,-1,0,1}, {-1,1,3,5}.
std::vector<engine::io::SafeTensorWriteEntry> adapter_tensors() {
    return {
        tensor("base_model.model.blocks.0.attention.wk_speaker.lora_A.weight", {2, 4}, {1, 2, 3, 4, -2, -1, 0, 1}),
        tensor("base_model.model.blocks.0.attention.wk_speaker.lora_B.weight", {3, 2}, {1, 0, 0, 1, 1, 1}),
        tensor("base_model.model.speaker_encoder.out_proj.weight", {1, 2}, {7, 8}),
        tensor("base_model.model.speaker_encoder.out_proj.bias", {1}, {9}),
    };
}

std::filesystem::path write_adapter(const std::filesystem::path & directory,
                                    const std::vector<engine::io::SafeTensorWriteEntry> & tensors,
                                    const std::string & config = kConfig) {
    std::filesystem::create_directories(directory);
    engine::io::write_safetensors_file(directory / "adapter_model.safetensors", tensors);
    std::ofstream(directory / "adapter_config.json") << config;
    return directory;
}

using Options = std::unordered_map<std::string, std::string>;

// Every adapter the model cannot take is a client error that names the model.
void require_rejected(const std::shared_ptr<const IrodoriTTSAssets> & base, const Options & options,
                      const std::string & expected, const std::string & label) {
    try {
        apply_irodori_tts_lora(base, options);
    } catch (const engine::runtime::InvalidRequestError & error) {
        const std::string message = error.what();
        require(message.rfind("Irodori-TTS LoRA:", 0) == 0, label + ": error does not start with the model name: " + message);
        require(message.find(expected) != std::string::npos, label + ": unexpected error: " + message);
        return;
    }
    throw std::runtime_error(label + ": adapter was accepted");
}

void require_rejected(const std::shared_ptr<const IrodoriTTSAssets> & base, const std::filesystem::path & adapter,
                      const std::string & expected, const std::string & label) {
    require_rejected(base, Options{{"irodori_tts.lora", adapter.string()}}, expected, label);
}

void run(const std::filesystem::path & root) {
    const auto base_path = root / "base.safetensors";
    const std::vector<float> ones(12, 1.0F);
    engine::io::write_safetensors_file(base_path, {
                                                      tensor(kTarget, {3, 4}, ones),
                                                      tensor("blocks.0.attention.wv_speaker.weight", {3, 4}, ones),
                                                      tensor("speaker_encoder.out_proj.weight", {1, 2}, {1, 2}),
                                                      tensor("speaker_encoder.out_proj.bias", {1}, {3}),
                                                  });
    auto loaded = std::make_shared<IrodoriTTSAssets>();
    loaded->model_weights = engine::assets::open_tensor_source(base_path);
    loaded->config.text_encoder_type = "pretrained";
    const std::shared_ptr<const IrodoriTTSAssets> v4 = loaded;

    require(apply_irodori_tts_lora(v4, {}) == v4, "assets without an adapter must be unchanged");

    const auto directory = write_adapter(root / "adapter", adapter_tensors());
    // alpha / r = 2.
    const std::vector<float> merged{3, 5, 7, 9, -3, -1, 1, 3, -1, 3, 7, 11};
    for (const std::string encoder : {"modernbert", "t5gemma2"}) {
        auto checkpoint = std::make_shared<IrodoriTTSAssets>(*v4);
        checkpoint->config.pretrained_text_model_type = encoder;
        const auto adapted = apply_irodori_tts_lora(checkpoint, {{"irodori_tts.lora", directory.string()}});
        const auto & weights = *adapted->model_weights;
        require(weights.require_f32(kTarget) == merged, "v4 checkpoint with " + encoder);
        require(weights.require_f32("blocks.0.attention.wv_speaker.weight") == ones, "untargeted weight changed");
        require(weights.require_f32("speaker_encoder.out_proj.weight") == std::vector<float>({7, 8}),
                "saved module weight was not replaced with " + encoder);
        require(weights.require_f32("speaker_encoder.out_proj.bias") == std::vector<float>({9}),
                "saved module bias was not replaced with " + encoder);
    }
    require(v4->model_weights->require_f32(kTarget) == ones, "base weights were modified");

    const auto file = directory / "adapter_model.safetensors";
    const auto half =
        apply_irodori_tts_lora(v4, {{"irodori_tts.lora", file.string()}, {"irodori_tts.lora_scale", "0.5"}});
    require(half->model_weights->require_f32(kTarget) == std::vector<float>({2, 3, 4, 5, -1, 0, 1, 2, 0, 2, 4, 6}),
            "lora_scale does not multiply alpha/r");
    require(half->model_weights->require_f32("speaker_encoder.out_proj.weight") == std::vector<float>({7, 8}),
            "saved modules must not be scaled");
    const auto off =
        apply_irodori_tts_lora(v4, {{"irodori_tts.lora", file.string()}, {"irodori_tts.lora_scale", "0"}});
    require(off->model_weights->require_f32(kTarget) == ones, "lora_scale 0 must leave the LoRA target unchanged");
    require(off->model_weights->require_f32("speaker_encoder.out_proj.weight") == std::vector<float>({7, 8}),
            "saved modules replace the base ones whatever lora_scale is");
    require_rejected(v4, Options{{"irodori_tts.lora", file.string()}, {"irodori_tts.lora_scale", "nan"}}, "finite",
                     "non-finite lora_scale");

    auto wrong_shape = adapter_tensors();
    wrong_shape[1] =
        tensor("base_model.model.blocks.0.attention.wk_speaker.lora_B.weight", {5, 2}, std::vector<float>(10, 1.0F));
    require_rejected(v4, write_adapter(root / "shape", wrong_shape), "shape mismatch", "other architecture");
    auto wrong_module = adapter_tensors();
    wrong_module.push_back(
        tensor("base_model.model.blocks.0.attention.wk_caption.lora_A.weight", {2, 4}, std::vector<float>(8, 1.0F)));
    wrong_module.push_back(
        tensor("base_model.model.blocks.0.attention.wk_caption.lora_B.weight", {3, 2}, std::vector<float>(6, 1.0F)));
    require_rejected(v4, write_adapter(root / "module", wrong_module),
                     "no model binding: blocks.0.attention.wk_caption", "missing target");
    auto partial_module = adapter_tensors();
    partial_module.pop_back();
    require_rejected(v4, write_adapter(root / "partial", partial_module),
                     "does not provide speaker_encoder.out_proj.bias", "incomplete saved module");
    auto unpaired = adapter_tensors();
    unpaired.erase(unpaired.begin() + 1);
    require_rejected(v4, write_adapter(root / "unpaired", unpaired), "missing an A/B pair", "unpaired factor");
    require_rejected(v4,
                     write_adapter(root / "dora", adapter_tensors(),
                                   R"({"r":2,"lora_alpha":4,"use_dora":true,"modules_to_save":["speaker_encoder"]})"),
                     "DoRA", "DoRA");
    const auto no_config = root / "no-config";
    std::filesystem::create_directories(no_config);
    engine::io::write_safetensors_file(no_config / "adapter_model.safetensors", adapter_tensors());
    require_rejected(v4, no_config, "requires adapter_config.json", "missing config");
    require_rejected(v4, root / "missing", "not found", "missing adapter");

    auto v3 = std::make_shared<IrodoriTTSAssets>(*v4);
    v3->config.text_encoder_type = "scratch";
    require_rejected(v3, directory, "not supported for v3", "v3 checkpoint");
}

}  // namespace

int main() {
    const auto root = std::filesystem::temp_directory_path() / "irodori_lora_test";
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
