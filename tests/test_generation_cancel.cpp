// Linux CPU only: g++ -std=c++17 -Icsrc tests/test_generation_cancel.cpp -o test_cancel
#include "generation_cancel.hpp"
#include <cassert>
#ifdef NDEBUG
#error This acceptance test requires assertions
#endif

int main() {
    q4_ipc::Cancellation cancel;
    int p[2];
    assert(pipe(p) == 0);
    auto configure = [&](int fd) {
        assert(setenv("QWEN4_CANCEL_FD", std::to_string(fd).c_str(), 1) == 0);
        return std::string_view(cancel.configure());
    };
    auto start = [&](std::string_view line) {
        q4_ipc::Fields fields{line};
        auto cmd = fields.next();
        uint64_t id;
        if (!cancel.unwrap(cmd, fields, id)) return false;
        q4_ipc::GenRequest req;
        if (req.parse(cmd, fields, {}, {}, true, true)) return false;
        cancel.begin(id);
        return true;
    };
    auto send = [&](std::string_view s) {
        assert(write(p[1], s.data(), s.size()) == (ssize_t)s.size());
    };
    assert(configure(-1).empty());
    assert(configure(p[0]).empty()); // blocking reader
    assert(fcntl(p[1], F_SETFL, O_NONBLOCK) == 0);
    assert(configure(p[1]).empty());
    assert(!start("REQ 42 GEN nospec 1 - 1"));
    assert(fcntl(p[0], F_SETFL, O_NONBLOCK) == 0);
    assert(configure(p[0]) == " cancel_id");
    assert(!start("REQ 0 GEN nospec 1 - 1"));
    assert(!start("REQ -1 GEN nospec 1 - 1"));
    assert(!start("REQ 18446744073709551616 GEN nospec 1 - 1"));
    assert(!start("REQ 42 QUIT"));
    send("41\n42x\n-42\n18446744073709551658\n0000000000000000000042\n4");
    assert(start("REQ 42 GEN nospec 1 - 1"));
    q4_ipc::cancel_signal(SIGUSR1);
    assert(!cancel.pending());
    send("2\n41\n4");
    assert(cancel.pending() && cancel.pending());
    assert(start("REQ 43 GEN hybrid 8 - 1,2"));
    send("2\n42\n");
    assert(!cancel.pending());
    send("43\n");
    assert(cancel.pending());
    assert(start("GEN nospec 1 - 1"));
    assert(!cancel.pending());
    q4_ipc::cancel_signal(SIGUSR1);
    assert(cancel.pending());
    assert(start("REQ 44 GEN dflash2 4 - 1"));
    close(p[1]);
    assert(!cancel.pending());
    close(p[0]);
}
