#include "engine/models/irodori_tts/codec.h"
#include "engine/framework/audio/conversion.h"
#include "engine/framework/audio/loudness.h"
#include "engine/framework/audio/resampling.h"
#include <utility>

namespace engine::models::irodori_tts {
IrodoriCodec::IrodoriCodec(std::shared_ptr<const IrodoriTTSAssets> assets,
    core::ExecutionContext &execution, size_t graph_arena_bytes, size_t weight_context_bytes,
    assets::TensorStorageType weight_storage_type)
    : sample_rate_(assets->codec.sample_rate),
      runtime_(assets->codec_weights, execution, assets->codec,
               {graph_arena_bytes, weight_context_bytes, weight_storage_type}) {}
IrodoriCodec::~IrodoriCodec() = default;

runtime::AudioBuffer IrodoriCodec::decode(const std::vector<float> &latent, int64_t frames,
    int64_t target_samples, const std::function<void(const runtime::AudioBuffer &)> &on_audio, int64_t stream_frames) {
    return runtime_.decode(latent, frames, target_samples, on_audio, stream_frames);
}
std::vector<float> IrodoriCodec::encode_reference(const runtime::AudioBuffer &audio, int64_t &frames) {
    auto mono = engine::audio::mixdown_interleaved_to_mono_average(audio.samples, audio.channels);
    if (audio.sample_rate != sample_rate_) {
        engine::audio::TorchaudioSincHannResampleOptions options;
        options.kernel_mode = engine::audio::TorchaudioSincHannKernelMode::Float32ComputationStoredAsFloat32;
        options.accumulation = engine::audio::TorchaudioSincHannAccumulation::Float32;
        mono = engine::audio::resample_mono_torchaudio_sinc_hann(mono, audio.sample_rate, sample_rate_, options);
    }
    engine::audio::audiotools_normalize_loudness(mono, sample_rate_, -16.0F);
    return runtime_.encode(std::move(mono), frames);
}
void IrodoriCodec::set_decode_chunking(int64_t frames, int64_t overlap) { runtime_.set_decode_chunking(frames, overlap); }
void IrodoriCodec::set_encode_chunking(int64_t frames, int64_t overlap) { runtime_.set_encode_chunking(frames, overlap); }
void IrodoriCodec::release_graphs() { runtime_.release_runtime_graphs(); }

} // namespace engine::models::irodori_tts
