// flock is a Darwin extension hidden by strict POSIX feature flags.
#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE 1
#endif

#include "engine/framework/assets/sidecar_directory.h"

#include <algorithm>
#include <cstdint>
#include <mutex>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

namespace engine::assets {
namespace {

namespace fs = std::filesystem;

// <temp>/audiocpp-sidecars-<16 hex digits>, next to a lock file of the same name plus ".lock".
constexpr std::string_view kPrefix = "audiocpp-sidecars-";
constexpr size_t kIdLength = 16;

// The owner holds the lock from before its directory exists until after it is removed, so a
// directory whose lock is missing or can be taken belongs to no running process. The system drops
// the lock however the process ends.
class LockFile {
public:
    enum class Mode { Create, OpenExisting };

    LockFile() = default;
    LockFile(const LockFile &) = delete;
    LockFile & operator=(const LockFile &) = delete;
    ~LockFile() { release(); }

    // On failure `missing` tells a file that does not exist from one that is held.
    bool acquire(const fs::path & path, Mode mode, bool & missing) {
        missing = false;
#ifdef _WIN32
        handle_ = CreateFileW(path.c_str(), GENERIC_READ | DELETE, 0, nullptr,
            mode == Mode::Create ? CREATE_NEW : OPEN_EXISTING,
            FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE, nullptr);
        if (handle_ != INVALID_HANDLE_VALUE) return true;
        missing = GetLastError() == ERROR_FILE_NOT_FOUND;
        return false;
#else
        const int flags = O_RDWR | O_CLOEXEC | (mode == Mode::Create ? O_CREAT | O_EXCL : 0);
        descriptor_ = ::open(path.c_str(), flags, 0600);
        if (descriptor_ < 0) {
            missing = errno == ENOENT;
            return false;
        }
        if (::flock(descriptor_, LOCK_EX | LOCK_NB) != 0) {
            ::close(descriptor_);
            descriptor_ = -1;
            return false;
        }
        path_ = path;
        return true;
#endif
    }

    // Also deletes the file.
    void release() noexcept {
#ifdef _WIN32
        if (handle_ == INVALID_HANDLE_VALUE) return;
        CloseHandle(handle_);
        handle_ = INVALID_HANDLE_VALUE;
#else
        if (descriptor_ < 0) return;
        ::unlink(path_.c_str());
        ::close(descriptor_);
        descriptor_ = -1;
#endif
    }

private:
#ifdef _WIN32
    HANDLE handle_ = INVALID_HANDLE_VALUE;
#else
    int descriptor_ = -1;
    fs::path path_;
#endif
};

fs::path lock_path(fs::path directory) {
    directory += ".lock";
    return directory;
}

bool is_sidecar_directory(const fs::directory_entry & entry) {
    std::error_code error;
    if (entry.symlink_status(error).type() != fs::file_type::directory) return false;
    const auto name = entry.path().filename().native();
    if (name.size() != kPrefix.size() + kIdLength || !std::equal(kPrefix.begin(), kPrefix.end(), name.begin())) {
        return false;
    }
    return std::all_of(name.begin() + kPrefix.size(), name.end(),
        [](auto c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); });
}

void remove_abandoned(const fs::path & temp) {
    std::vector<fs::path> directories;
    std::error_code error;
    for (fs::directory_iterator entry(temp, error), end; !error && entry != end; entry.increment(error)) {
        if (is_sidecar_directory(*entry)) directories.push_back(entry->path());
    }
    for (const auto & directory : directories) {
        LockFile lock;
        bool missing = false;
        if (!lock.acquire(lock_path(directory), LockFile::Mode::OpenExisting, missing) && !missing) continue;
        std::error_code ignored;
        fs::remove_all(directory, ignored);
    }
}

class SidecarDirectory {
public:
    ~SidecarDirectory() { release(); }

    fs::path get() {
        const std::lock_guard<std::mutex> guard(mutex_);
        if (released_) throw std::runtime_error("the GGUF sidecar directory was released");
        if (path_.empty()) create();
        return path_;
    }

    void release() noexcept {
        try {
            const std::lock_guard<std::mutex> guard(mutex_);
            released_ = true;
            if (path_.empty()) return;
            std::error_code error;
            fs::remove_all(path_, error);
            // A file still open keeps the directory; the destructor or a later process removes it.
            if (error) return;
            path_.clear();
            lock_.release();
        } catch (...) {
        }
    }

private:
    void create() {
        const auto temp = fs::temp_directory_path();
        remove_abandoned(temp);
        std::random_device random;
        const auto value = (static_cast<uint64_t>(random()) << 32) | random();
        std::ostringstream name;
        name << kPrefix << std::hex;
        name.fill('0');
        name.width(kIdLength);
        name << value;
        const auto path = temp / name.str();
        bool missing = false;
        if (!lock_.acquire(lock_path(path), LockFile::Mode::Create, missing)) {
            throw std::runtime_error("failed to lock the GGUF sidecar directory: " + path.string());
        }
        path_ = path;
        fs::create_directory(path);
    }

    std::mutex mutex_;
    LockFile lock_;
    fs::path path_;
    bool released_ = false;
};

SidecarDirectory & process_directory() {
    static SidecarDirectory directory;
    return directory;
}

}  // namespace

std::filesystem::path sidecar_directory() { return process_directory().get(); }

void release_sidecar_directory() noexcept { process_directory().release(); }

}  // namespace engine::assets
