#include "engine/framework/core/backend.h"
#include "engine/models/qwen3_tts/assets.h"
#include "engine/models/qwen3_tts/talker.h"
#include "engine/models/qwen3_tts/tokenizer_text.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

// The talker keeps its step graphs between requests. A request's codes must
// depend only on its own text, voice, seed and options: the same request run
// again, after another request of similar length (which reuses the kept step
// graph) and after a longer one (which grows it) has to produce identical codes,
// in both compute precisions.
int main(int argc, char ** argv) {
    try {
        std::string model;
        std::vector<std::string> computes;
        engine::core::BackendConfig backend;
        backend.type = engine::core::BackendType::Cuda;
        backend.threads = 8;
        for (int i = 1; i < argc; ++i) {
            const std::string arg(argv[i]);
            if (arg == "--model" && i + 1 < argc) model = argv[++i];
            else if (arg == "--compute" && i + 1 < argc) {
                const std::string value(argv[++i]);
                if (value != "f32" && value != "bf16") throw std::runtime_error("test compute must be f32 or bf16");
                computes.push_back(value);
            } else if (arg == "--backend" && i + 1 < argc) {
                const std::string value(argv[++i]);
                if (value == "cuda") backend.type = engine::core::BackendType::Cuda;
                else if (value == "cpu") backend.type = engine::core::BackendType::Cpu;
                else throw std::runtime_error("test backend must be cpu or cuda");
            } else throw std::runtime_error("unknown test argument: " + arg);
        }
        if (model.empty()) throw std::runtime_error("--model GGUF is required");
        if (computes.empty()) computes = {"f32", "bf16"};
        namespace qwen = engine::models::qwen3_tts;
        auto assets = qwen::load_qwen3_tts_assets(model);
        if (assets->config.variant != qwen::Qwen3TTSVariant::Base) {
            throw std::runtime_error("test requires Base weights");
        }
        const auto & config = assets->config.talker;
        qwen::Qwen3TextTokenizer tokenizer(assets);
        // A fixed x-vector stands in for an encoded reference voice; the test
        // checks determinism, not voice quality.
        qwen::Qwen3SpeakerEmbedding speaker;
        speaker.dims = config.hidden_size;
        for (int64_t i = 0; i < speaker.dims; ++i) {
            speaker.values.push_back(0.02F * std::sin(0.37F * static_cast<float>(i)));
        }
        auto make_prefill = [&](const std::string & text) {
            qwen::Qwen3TalkerPrefill prefill;
            prefill.prompt_mode = qwen::Qwen3TalkerPromptMode::VoiceClone;
            prefill.input_ids = tokenizer.encode(tokenizer.build_assistant_prompt(text));
            prefill.speaker_embedding = speaker;
            prefill.language = "Chinese";
            prefill.x_vector_only_mode = true;
            return prefill;
        };
        const auto short_request = make_prefill("今天天气很好，我们一起去公园散步。");
        const auto similar_request = make_prefill("明天早上八点，我们在学校门口见面。");
        const auto long_request = make_prefill(
            "在这个快速变化的时代，每个人都需要不断学习新的知识和技能，才能跟上社会发展的步伐，"
            "同时也要学会照顾好自己的身体和情绪，保持积极乐观的心态去面对生活中的各种挑战和机遇。");
        qwen::Qwen3TTSGenerationOptions short_options;
        short_options.seed = 7;
        short_options.max_new_tokens = 48;
        qwen::Qwen3TTSGenerationOptions long_options;
        long_options.seed = 11;
        // Past the initial step-cache capacity, so the long request also grows it.
        long_options.max_new_tokens = 200;

        constexpr size_t arena = 32 * 1024 * 1024;
        constexpr size_t constants = 4 * 1024 * 1024;
        qwen::Qwen3Talker talker(config);
        bool failed = false;
        for (const auto & compute : computes) {
            auto weights = talker.create_weights_runtime(
                assets, backend, arena, constants, constants,
                engine::assets::TensorStorageType::Native, qwen::Qwen3TTSPerfMode::Standard,
                1, false, GGML_TYPE_F32, false, compute == "bf16");
            auto step = talker.create_step_runtime(weights, config.max_position_embeddings, assets->config.max_new_tokens);
            auto similar_options = short_options;
            similar_options.seed = 9;
            const auto first = step->generate(short_request, short_options).generated_codes;
            if (first.frames < 8) throw std::runtime_error("short request generated too few frames");
            auto check = [&](const qwen::Qwen3SpeechCodes & repeat, const char * after) {
                int64_t first_difference = -1;
                for (size_t i = 0; i < std::min(first.codes.size(), repeat.codes.size()); ++i) {
                    if (first.codes[i] != repeat.codes[i]) {
                        first_difference = static_cast<int64_t>(i);
                        break;
                    }
                }
                const bool same = first.frames == repeat.frames && first.codes == repeat.codes;
                std::cout << "compute=" << compute << " after " << after << ": frames " << first.frames << " and "
                          << repeat.frames;
                if (!same) {
                    std::cout << ", first difference at frame "
                              << (first_difference < 0 ? first.frames : first_difference / first.code_groups);
                    failed = true;
                }
                std::cout << (same ? " identical" : " DIFFERENT") << '\n';
            };
            check(step->generate(short_request, short_options).generated_codes, "itself");
            const int64_t short_capacity = step->cached_step_capacity();
            const auto similar = step->generate(similar_request, similar_options).generated_codes;
            if (step->cached_step_capacity() != short_capacity) {
                throw std::runtime_error("the similar-length request did not reuse the step graph's capacity");
            }
            check(step->generate(short_request, short_options).generated_codes, "a similar-length request");
            const auto longer = step->generate(long_request, long_options).generated_codes;
            check(step->generate(short_request, short_options).generated_codes, "a longer request");
            std::cout << "compute=" << compute << " similar_frames=" << similar.frames
                      << " long_frames=" << longer.frames << '\n';
        }
        if (failed) throw std::runtime_error("repeated request produced different codes");
        std::cout << "qwen3_tts_seed_reproducibility_test passed\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << "qwen3_tts_seed_reproducibility_test failed: " << error.what() << '\n';
        return 1;
    }
}
