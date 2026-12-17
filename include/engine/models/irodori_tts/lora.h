#pragma once

#include "engine/models/irodori_tts/assets.h"

#include <memory>
#include <string>
#include <unordered_map>

namespace engine::models::irodori_tts {

// Applies the PEFT LoRA adapter named by session option irodori_tts.lora to the
// model weights of a v4, v4.1 or v4 Large checkpoint. Each LoRA pair is merged
// into its target weight with its alpha/r scaling times irodori_tts.lora_scale;
// the modules the adapter saved whole (modules_to_save) replace the base ones
// and are not scaled. The merge happens as the weights are read, so it precedes
// any irodori_tts.weight_type conversion. Returns the given assets when no
// adapter is set. An adapter the checkpoint cannot take, and any adapter on a
// v3 checkpoint, is an InvalidRequestError that begins with the model name.
std::shared_ptr<const IrodoriTTSAssets> apply_irodori_tts_lora(
    std::shared_ptr<const IrodoriTTSAssets> assets, const std::unordered_map<std::string, std::string> & options);

}  // namespace engine::models::irodori_tts
