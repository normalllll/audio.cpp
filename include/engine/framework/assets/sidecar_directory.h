#pragma once

#include <filesystem>

namespace engine::assets {

// The directory this process extracts embedded GGUF sidecars into, created on the first call. It is
// private to the process and removed when the process exits normally. The first call also removes
// the directories of processes that ended without doing so; those of running processes are kept.
// Throws once release_sidecar_directory() has been called.
[[nodiscard]] std::filesystem::path sidecar_directory();

// Removes this process's directory ahead of exit, for a process that is about to be terminated.
// Sidecar files that were not read yet are gone afterwards.
void release_sidecar_directory() noexcept;

}  // namespace engine::assets
