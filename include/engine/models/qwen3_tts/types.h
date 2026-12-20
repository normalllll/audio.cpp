#pragma once

#include "engine/framework/runtime/session.h"
#include "engine/framework/codecs/qwen3_audio_tokenizer_runtime.h"

#include <cstdint>
#include <functional>
#include <optional>
#include <random>
#include <string>
#include <vector>

namespace engine::models::qwen3_tts {

enum class Qwen3TTSVariant {
    Base,
    VoiceDesign,
    CustomVoice,
};

enum class Qwen3TTSPerfMode {
    Standard,
    FlashAttention,
    MixedAttention,
};

// Sampling state owned by the caller. Passing it to Qwen3TTSSession::run makes the talker and
// the code predictor draw from one Torch-compatible stream across all text chunks, so a seed
// selects the same samples as the Python reference.
struct Qwen3TTSGenerationControl {
    explicit Qwen3TTSGenerationControl(uint32_t seed) : rng(seed) {}
    std::mt19937 rng;
    // Position of the stream for the CUDA-compatible sampler.
    uint64_t sample_call_index = 0;
    // Optional, bounded continuation local to one utterance. Never part of the fixed reference cache.
    std::string previous_text;
    codecs::Qwen3SpeechCodes previous_codes;
    std::optional<runtime::AudioBuffer> previous_audio;
    int64_t reference_frames = 0;
    int64_t reference_tokens = 0;
    bool prompt_cache_hit = false;
    // Called with the codes of each generated frame. An exception thrown here stops
    // generation and propagates out of run().
    std::function<void(const std::vector<int32_t> &)> on_frame;
};

struct Qwen3TTSGenerationOptions {
    int64_t max_new_tokens = 2048;
    bool do_sample = true;
    bool subtalker_do_sample = true;
    float temperature = 0.9F;
    int top_k = 50;
    float top_p = 1.0F;
    float repetition_penalty = 1.05F;
    float subtalker_temperature = 0.9F;
    int subtalker_top_k = 50;
    float subtalker_top_p = 1.0F;
    uint32_t seed = 1234;
    Qwen3TTSGenerationControl * control = nullptr;
};

// Where the target text enters the talker for prompts without reference codes: Prefill places the whole
// text in the prompt; Incremental places its first token there and adds one text row to each generated
// frame until the text runs out.
enum class Qwen3TextConditioningMode {
    Prefill,
    Incremental,
};

enum class Qwen3VoiceCloneMode {
    Icl,
    SpeakerEmbeddingOnly,
};

struct Qwen3VoiceCloneInput {
    runtime::AudioBuffer reference_audio;
    std::string reference_text;
    Qwen3VoiceCloneMode mode = Qwen3VoiceCloneMode::Icl;
};

struct Qwen3VoiceDesignInput {
    std::string instruct;
};

struct Qwen3CustomVoiceInput {
    std::string speaker;
    std::string instruct;
};

struct Qwen3TTSRequest {
    std::string text;
    std::string language = "Auto";
    std::optional<Qwen3VoiceCloneInput> voice_clone = std::nullopt;
    std::optional<Qwen3VoiceDesignInput> voice_design = std::nullopt;
    std::optional<Qwen3CustomVoiceInput> custom_voice = std::nullopt;
    Qwen3TextConditioningMode text_conditioning_mode = Qwen3TextConditioningMode::Prefill;
    Qwen3TTSGenerationOptions generation;
};

struct Qwen3TTSResult {
    runtime::AudioBuffer audio;
    std::vector<int32_t> codec_codes;
};

using Qwen3SpeechCodes = codecs::Qwen3SpeechCodes;

struct Qwen3SpeakerEmbedding {
    std::vector<float> values;
    int64_t dims = 0;
};

}  // namespace engine::models::qwen3_tts
