// Component checks of the IndexTTS 2.5 GPT sampler and S2Mel length against the
// reference generate loop (index-tts bc78ffb, transformers 4.52.1). Expected
// values come from tests/index_tts2/sampling_reference.py.
#include "engine/models/index_tts2/gpt.h"
#include "engine/models/index_tts2/request.h"
#include "engine/models/index_tts2/s2mel.h"
#include "../unittests/test_assert.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace index_tts2 = engine::models::index_tts2;
using engine::test::require;
using engine::test::require_close;
using engine::test::require_eq;

constexpr size_t kVocab = 8194;

struct SamplingParams {
    float repetition_penalty = 10.0F;
    int top_k = 30;
    float top_p = 0.8F;
    float temperature = 0.8F;
};

std::vector<float> make_logits(std::initializer_list<std::pair<size_t, float>> peaks) {
    std::vector<float> logits(kVocab, -100.0F);
    for (const auto & [token, value] : peaks) {
        logits[token] = value;
    }
    return logits;
}

std::vector<std::pair<size_t, float>> finite_scores(const std::vector<float> & scores) {
    std::vector<std::pair<size_t, float>> out;
    for (size_t i = 0; i < scores.size(); ++i) {
        if (std::isfinite(scores[i])) {
            out.emplace_back(i, scores[i]);
        }
    }
    return out;
}

size_t argmax(const std::vector<float> & scores) {
    size_t best = 0;
    for (size_t i = 1; i < scores.size(); ++i) {
        if (scores[i] > scores[best]) {
            best = i;
        }
    }
    return best;
}

void require_scores(
    const std::vector<float> & scores,
    const std::vector<std::pair<size_t, float>> & expected,
    const std::string & label) {
    const auto kept = finite_scores(scores);
    require_eq(kept.size(), expected.size(), label + " kept token count");
    for (size_t i = 0; i < expected.size(); ++i) {
        require_eq(kept[i].first, expected[i].first, label + " kept token");
        require_close(kept[i].second, expected[i].second, 1.0e-5F, label + " score");
    }
}

std::vector<float> next_scores(const std::vector<float> & logits, const std::vector<int32_t> & codes, int num_beams) {
    const SamplingParams params;
    return index_tts2::index_tts2_next_token_scores(
        logits, codes, params.repetition_penalty, params.top_k, params.top_p, params.temperature, num_beams);
}

void beam_repetition_penalty_applies_to_log_probs() {
    // Token 10 was generated. The beam loop penalizes its log-probability
    // (-0.41 * 10), so token 11 becomes the best candidate; penalizing the raw
    // logit (0 / 10) would keep token 10 first.
    const auto logits = make_logits({{10, 0.0F}, {11, -1.0F}, {12, -2.0F}});
    const auto scores = next_scores(logits, {10}, 3);
    require_eq(argmax(scores), size_t{11}, "beam penalty best token");
    require_scores(scores, {{11, -1.7595073F}, {12, -3.00950742F}}, "beam penalty");
}

void sampling_keeps_reference_minimum_tokens() {
    const auto logits = make_logits({{20, 5.0F}, {21, 0.0F}});
    // Single sequence: top-p keeps at least one token.
    const auto single = next_scores(logits, {}, 1);
    require_eq(finite_scores(single).size(), size_t{1}, "single sequence kept token count");
    require_eq(argmax(single), size_t{20}, "single sequence best token");
    // Beam sampling: top-p keeps at least two tokens.
    require_scores(next_scores(logits, {}, 3), {{20, -0.00839418638F}, {21, -6.25839424F}}, "beam minimum tokens");
}

void target_mel_frames_match_reference() {
    require_eq(index_tts2::index_tts2_target_mel_frames(110, 1.0 / 1.10), int64_t{171}, "110 frames at 1/1.10");
    require_eq(index_tts2::index_tts2_target_mel_frames(110, 1.0), int64_t{189}, "110 frames at 1.0");
    require_eq(index_tts2::index_tts2_target_mel_frames(57, 1.0 / 0.9), int64_t{108}, "57 frames at 1/0.9");
    require_eq(index_tts2::index_tts2_target_mel_frames(200, 0.75), int64_t{258}, "200 frames at 0.75");

    namespace runtime = engine::runtime;
    runtime::TaskRequest request;
    request.text_input = runtime::Transcript{"Hello.", "en"};
    request.voice = runtime::VoiceCondition{
        runtime::VoiceReference{runtime::AudioBuffer{24000, 1, {0.25F}}, std::nullopt}, std::nullopt};
    request.options["duration_factor"] = "0.9090909090909091";
    const auto parsed = index_tts2::parse_index_tts2_request(request);
    require_eq(
        index_tts2::index_tts2_target_mel_frames(110, parsed.generation.duration_factor),
        int64_t{171},
        "110 frames at parsed duration_factor");
}

void sampling_step_consumes_reference_philox_offset() {
    // Philox counter increment of one CUDA multinomial over num_beams x 8194
    // float32 probabilities; one offset block is four counter steps.
    struct Case {
        int64_t multiprocessors;
        int64_t threads_per_multiprocessor;
        int num_beams;
        uint64_t philox_increment;
    };
    const Case cases[] = {
        {1, 256, 1, 36},
        {1, 256, 3, 100},
        {82, 1536, 1, 4},
        {82, 1536, 3, 4},
        {128, 1536, 3, 4},
        {108, 2048, 3, 4},
    };
    for (const auto & item : cases) {
        engine::sampling::TorchCudaSamplingPolicy policy;
        policy.multiprocessor_count = item.multiprocessors;
        policy.max_threads_per_multiprocessor = item.threads_per_multiprocessor;
        const uint64_t blocks = index_tts2::index_tts2_sampling_step_offset_blocks(item.num_beams, policy);
        require_eq(
            blocks * 4,
            item.philox_increment,
            "philox increment sm=" + std::to_string(item.multiprocessors) + " beams=" +
                std::to_string(item.num_beams));
    }
}

}  // namespace

int main() {
    const std::pair<const char *, void (*)()> checks[] = {
        {"beam repetition penalty", beam_repetition_penalty_applies_to_log_probs},
        {"minimum kept tokens", sampling_keeps_reference_minimum_tokens},
        {"target mel frames", target_mel_frames_match_reference},
        {"sampling philox offset", sampling_step_consumes_reference_philox_offset},
    };
    int failures = 0;
    for (const auto & [name, check] : checks) {
        try {
            check();
            std::cout << "PASS " << name << '\n';
        } catch (const std::exception & error) {
            std::cerr << "FAIL " << name << ": " << error.what() << '\n';
            ++failures;
        }
    }
    return failures == 0 ? 0 : 1;
}
