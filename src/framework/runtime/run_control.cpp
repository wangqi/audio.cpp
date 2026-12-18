// cancel and progress for app embedding // wangqi modified 2026-12-18

#include "engine/framework/runtime/run_control.h"

#include <algorithm>
#include <limits>

namespace engine::runtime {

namespace {

thread_local RunControl::Scope * t_scope = nullptr;

int clamp_int(int64_t value) noexcept {
    return static_cast<int>(std::clamp<int64_t>(value, 0, std::numeric_limits<int>::max()));
}

}  // namespace

RunCancelled::RunCancelled() : std::runtime_error("run cancelled") {}

RunControl::Scope::Scope(const RunControlCallbacks & callbacks)
    : callbacks_(callbacks), previous_(t_scope) {
    t_scope = this;
}

RunControl::Scope::~Scope() {
    t_scope = previous_;
}

bool RunControl::active() noexcept {
    return t_scope != nullptr &&
           (t_scope->callbacks_.abort != nullptr || t_scope->callbacks_.progress != nullptr);
}

void RunControl::report(const char * stage, int64_t step, int64_t total) noexcept {
    Scope * scope = t_scope;
    if (scope == nullptr || scope->callbacks_.progress == nullptr) {
        return;
    }
    try {
        scope->callbacks_.progress(stage != nullptr ? stage : "", clamp_int(step), clamp_int(total),
                                   scope->callbacks_.progress_user_data);
    } catch (...) {
        // A C callback cannot throw by contract; never let one unwind the engine.
    }
}

void RunControl::check() {
    Scope * scope = t_scope;
    if (scope == nullptr || scope->callbacks_.abort == nullptr) {
        return;
    }
    if (!scope->cancelled_) {
        int stop = 0;
        try {
            stop = scope->callbacks_.abort(scope->callbacks_.abort_user_data);
        } catch (...) {
            stop = 0;
        }
        scope->cancelled_ = stop != 0;
    }
    if (scope->cancelled_) {
        throw RunCancelled();
    }
}

void RunControl::checkpoint(const char * stage, int64_t step, int64_t total) {
    report(stage, step, total);
    check();
}

void RunControl::add_uploaded_bytes(uint64_t bytes) {
    Scope * scope = t_scope;
    if (scope == nullptr) {
        return;
    }
    scope->uploaded_bytes_ += bytes;
    const int64_t mib = static_cast<int64_t>(scope->uploaded_bytes_ >> 20);
    // One event per MiB at most: small tensors would otherwise flood the callback.
    if (mib != scope->last_uploaded_mib_) {
        scope->last_uploaded_mib_ = mib;
        report("load", mib, 0);
    }
    check();
}

}  // namespace engine::runtime
