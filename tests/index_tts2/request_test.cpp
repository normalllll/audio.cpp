#include "engine/framework/io/safetensors.h"
#include "engine/models/index_tts2/request.h"
#include "../unittests/test_assert.h"

#include <cstring>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::filesystem::path write_tensor(
    const std::string & file,
    const std::string & name,
    const std::vector<int64_t> & shape,
    const std::vector<float> & values) {
    std::vector<unsigned char> data(values.size() * sizeof(float));
    std::memcpy(data.data(), values.data(), data.size());
    const auto path = std::filesystem::temp_directory_path() / file;
    engine::io::write_safetensors_file(path, {{name, "F32", shape, std::move(data)}});
    return path;
}

void test_gpt_condition_file(engine::runtime::TaskRequest request) {
    using engine::models::index_tts2::parse_index_tts2_request;
    using engine::test::require;
    using engine::test::require_eq;

    std::vector<float> values(3 * 1280);
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = static_cast<float>(i) * 0.5F;
    }
    require(parse_index_tts2_request(request).gpt_condition.empty(), "no condition by default");
    request.options["gpt_condition_file"] = "";
    require(parse_index_tts2_request(request).gpt_condition.empty(), "empty path keeps the built prefix");

    const auto good = write_tensor("index_tts2_condition.safetensors", "cond", {3, 1280}, values);
    request.options["gpt_condition_file"] = good.u8string();
    require(parse_index_tts2_request(request).gpt_condition == values, "condition values are read row-major");

    const auto reshaped = write_tensor("index_tts2_condition_shape.safetensors", "cond", {1, 3, 1280}, values);
    const auto renamed = write_tensor("index_tts2_condition_name.safetensors", "other", {3, 1280}, values);
    for (const auto & [path, expected] : std::vector<std::pair<std::filesystem::path, std::string>>{
             {reshaped, "[3, 1280]"},
             {renamed, "no tensor named cond"},
             {good.parent_path() / "index_tts2_condition_missing.safetensors", ""}}) {
        request.options["gpt_condition_file"] = path.u8string();
        std::string message;
        try {
            (void)parse_index_tts2_request(request);
        } catch (const std::exception & error) {
            message = error.what();
        }
        require(!message.empty() && message.find(expected) != std::string::npos,
            "rejected condition file: " + path.filename().string() + " " + message);
    }
    for (const auto & path : {good, reshaped, renamed}) {
        std::filesystem::remove(path);
    }
}

}  // namespace

int main() {
    namespace runtime = engine::runtime;
    using engine::models::index_tts2::parse_index_tts2_request;
    using engine::test::require;
    using engine::test::require_eq;
    try {
        runtime::TaskRequest request;
        request.text_input = runtime::Transcript{"There are 12 items.", "en"};
        request.voice = runtime::VoiceCondition{
            runtime::VoiceReference{runtime::AudioBuffer{24000, 1, {0.25F}}, std::nullopt}, std::nullopt};
        const auto defaults = parse_index_tts2_request(request);
        require_eq(defaults.text_chunk_tokens, 120, "unchanged default segment budget");
        require(defaults.text_normalization, "normalization stays enabled by default");
        request.options["text_chunk_tokens"] = "60";
        request.options["text_normalization"] = "false";
        const auto custom = parse_index_tts2_request(request);
        require_eq(custom.text_chunk_tokens, 60, "custom segment budget");
        require(!custom.text_normalization, "explicit normalization bypass");
        for (const auto & value : {"0", "-1", "601", "1.5", "invalid"}) {
            request.options["text_chunk_tokens"] = value;
            bool rejected = false;
            try { (void)parse_index_tts2_request(request); }
            catch (const std::exception &) { rejected = true; }
            require(rejected, std::string("invalid segment budget: ") + value);
        }
        request.options["text_chunk_tokens"] = "600";
        require_eq(parse_index_tts2_request(request).text_chunk_tokens, 600, "upper segment budget");
        request.options["text_normalization"] = "invalid";
        bool rejected = false;
        try { (void)parse_index_tts2_request(request); }
        catch (const std::exception &) { rejected = true; }
        require(rejected, "invalid normalization boolean");
        request.options.erase("text_normalization");
        test_gpt_condition_file(request);
        std::cout << "index_tts2 request test passed\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
