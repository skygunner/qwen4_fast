#pragma once

#include "generation_request.hpp"
#include <csignal>
#include <cstdio>
#ifdef __linux__
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace q4_ipc {
#if defined(SIGUSR1)
inline volatile std::sig_atomic_t legacy_signal = 0;
inline void cancel_signal(int) { legacy_signal = 1; }
#endif

// One stdin generation at a time. Keep partial pipe records across requests.
class Cancellation {
    int fd = -1;
    uint64_t id = 0;
    bool cancelled = false;
#ifdef __linux__
    char record[20];
    size_t used = 0;

    void consume(char c) {
        if (c != '\n') {
            if (used < sizeof(record)) record[used++] = c;
            else used = sizeof(record) + 1;
            return;
        }
        if (used && used <= sizeof(record)) {
            uint64_t value = 0;
            auto r = std::from_chars(record, record + used, value);
            if (r.ec == std::errc{} && r.ptr == record + used && value == id) cancelled = true;
        }
        used = 0;
    }
#endif
public:
    const char* configure() {
#ifdef __linux__
        const char* env = std::getenv("QWEN4_CANCEL_FD");
        if (!env) return "";
        int n = -1;
        const char* end = env + std::char_traits<char>::length(env);
        auto r = std::from_chars(env, end, n);
        if (r.ec != std::errc{} || r.ptr != end || n < 3) return "";
        struct stat st{};
        const int flags = fcntl(n, F_GETFL);
        if (flags < 0 || (flags & O_ACCMODE) != O_RDONLY || !(flags & O_NONBLOCK) ||
            fstat(n, &st) != 0 || !S_ISFIFO(st.st_mode)) return "";
        fd = n;
        return " cancel_id";
#else
        return "";
#endif
    }

    bool unwrap(std::string_view& cmd, Fields& fields, uint64_t& request_id) const {
        request_id = 0;
        if (cmd != "REQ") return true;
        if (fd < 0 || !fields.integer(request_id) || !request_id) return false;
        cmd = fields.next();
        return !cmd.empty(); // GenRequest validates the inner command.
    }

    void begin(uint64_t request_id) {
        id = request_id;
        cancelled = false;
#if defined(SIGUSR1)
        legacy_signal = 0;
#endif
    }

    bool tagged() const { return id != 0; }

    bool pending() {
        if (cancelled) return true;
        if (!id) {
#if defined(SIGUSR1)
            cancelled = legacy_signal != 0;
#endif
            return cancelled;
        }
#ifdef __linux__
        char buf[256];
        while (!cancelled) {
            const ssize_t n = ::read(fd, buf, sizeof(buf));
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) break;
            for (ssize_t i = 0; i < n; ++i) consume(buf[i]);
        }
#endif
        return cancelled;
    }
};
inline Cancellation cancel;
} // namespace q4_ipc
