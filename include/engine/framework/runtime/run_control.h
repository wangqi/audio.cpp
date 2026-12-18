#pragma once

// cancel and progress for app embedding // wangqi modified 2026-12-18
//
// RunControl carries a caller's abort and progress callbacks into model code
// without new parameters on every runtime. The C API installs a Scope for the
// duration of audiocpp_session_run / audiocpp_session_prepare on the calling
// thread; model loops then call RunControl::checkpoint(stage, step, total) at
// their natural boundaries (a decoded token batch, a solver step, a VAE tile).
//
// Without a Scope (the CLI, the server, a worker thread) every call is a
// cheap no-op, so the checkpoints change nothing for existing callers.
//
// A single backend graph cannot be interrupted: cancel latency is bounded by
// the longest graph between two checkpoints.

#include <cstdint>
#include <stdexcept>

namespace engine::runtime {

// Thrown by RunControl::check() once the abort callback asked to stop. It is a
// runtime_error so generic cleanup paths still run; the C API maps it to
// AUDIOCPP_ERR_CANCELLED.
class RunCancelled : public std::runtime_error {
public:
    RunCancelled();
};

struct RunControlCallbacks {
    // Nonzero = stop now.
    int (*abort)(void * user_data) = nullptr;
    void * abort_user_data = nullptr;
    // total 0 = indeterminate.
    void (*progress)(const char * stage, int step, int total, void * user_data) = nullptr;
    void * progress_user_data = nullptr;
};

class RunControl {
public:
    // Installs callbacks for the current thread until destroyed; nests (the
    // previous scope is restored on exit).
    class Scope {
    public:
        explicit Scope(const RunControlCallbacks & callbacks);
        ~Scope();
        Scope(const Scope &) = delete;
        Scope & operator=(const Scope &) = delete;

    private:
        RunControlCallbacks callbacks_;
        bool cancelled_ = false;
        uint64_t uploaded_bytes_ = 0;
        int64_t last_uploaded_mib_ = -1;
        Scope * previous_ = nullptr;
        friend class RunControl;
    };

    // True while a Scope with any callback is installed on this thread.
    static bool active() noexcept;

    // Progress event; never throws (a throwing callback is swallowed).
    static void report(const char * stage, int64_t step, int64_t total) noexcept;

    // Asks the abort callback; throws RunCancelled when it says stop. Sticky:
    // once cancelled, every later check in the same scope throws too.
    static void check();

    // report() then check(): the usual call at a loop boundary.
    static void checkpoint(const char * stage, int64_t step, int64_t total);

    // Weight upload inside a scope: adds bytes to the scope's running total and
    // checkpoints stage "load" with step = MiB uploaded so far, total 0.
    static void add_uploaded_bytes(uint64_t bytes);
};

}  // namespace engine::runtime
