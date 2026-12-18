/*
 * cancel and progress for app embedding // wangqi modified 2026-12-18
 *
 * C ABI run-control test (ABI 0.8): audiocpp_session_set_abort_callback and
 * audiocpp_session_set_progress_callback on a real music model.
 *
 *   1. Callback setters reject a NULL session.
 *   2. Abort at the first progress event -> AUDIOCPP_ERR_CANCELLED, no result.
 *   3. A second run on the same session succeeds after the cancel, and its
 *      progress steps are monotonic per stage (with at least one "dit" event).
 *
 * Needs the Stable Audio 3 Small Q8 GGUF; SKIPS (exit 77) without it:
 *   AUDIOCPP_TEST_SA3=/path/stable-audio-3-small-music-q8_0.gguf \
 *       ctest --test-dir build -R audiocpp_c_api_run_control --output-on-failure
 * AUDIOCPP_TEST_BACKEND selects the backend (default "best").
 */

#include "audiocpp.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CTEST_SKIP 77
#define MAX_STAGES 16

static int g_failures = 0;

#define CHECK(cond, ...)                                         \
    do {                                                         \
        if (!(cond)) {                                           \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);  \
            fprintf(stderr, __VA_ARGS__);                        \
            fprintf(stderr, "\n");                               \
            g_failures++;                                        \
        }                                                        \
    } while (0)

typedef struct {
    int abort_on_first_event;
    int abort_now;
    int events;
    int abort_polls;
    int non_monotonic;
    int dit_events;
    char stages[MAX_STAGES][32];
    int last_step[MAX_STAGES];
    int stage_count;
} run_state;

static int abort_cb(void * user_data) {
    run_state * st = (run_state *)user_data;
    st->abort_polls++;
    return st->abort_now;
}

static void progress_cb(const char * stage, int step, int total, void * user_data) {
    run_state * st = (run_state *)user_data;
    st->events++;
    if (st->abort_on_first_event) st->abort_now = 1;
    if (stage == NULL) stage = "";
    if (strcmp(stage, "dit") == 0) st->dit_events++;
    if (total > 0 && step > total) st->non_monotonic++;
    for (int i = 0; i < st->stage_count; i++) {
        if (strcmp(st->stages[i], stage) == 0) {
            if (step < st->last_step[i]) {
                fprintf(stderr, "non-monotonic %s: %d after %d\n", stage, step, st->last_step[i]);
                st->non_monotonic++;
            }
            st->last_step[i] = step;
            return;
        }
    }
    if (st->stage_count < MAX_STAGES) {
        snprintf(st->stages[st->stage_count], sizeof st->stages[0], "%s", stage);
        st->last_step[st->stage_count] = step;
        st->stage_count++;
    }
}

int main(void) {
    const char * model_path = getenv("AUDIOCPP_TEST_SA3");
    if (model_path == NULL || model_path[0] == '\0') {
        fprintf(stderr, "SKIP: AUDIOCPP_TEST_SA3 is not set\n");
        return CTEST_SKIP;
    }
    FILE * probe = fopen(model_path, "rb");
    if (probe == NULL) {
        fprintf(stderr, "SKIP: %s is not readable\n", model_path);
        return CTEST_SKIP;
    }
    fclose(probe);
    const char * backend = getenv("AUDIOCPP_TEST_BACKEND");
    if (backend == NULL || backend[0] == '\0') backend = "best";

    CHECK((audiocpp_abi_version() >> 8 & 0xFF) >= 8, "ABI minor %u < 8", audiocpp_abi_version() >> 8 & 0xFF);
    CHECK(audiocpp_session_set_abort_callback(NULL, abort_cb, NULL) == AUDIOCPP_ERR_INVALID_ARGUMENT,
          "set_abort_callback(NULL session) must be INVALID_ARGUMENT");
    CHECK(audiocpp_session_set_progress_callback(NULL, progress_cb, NULL) == AUDIOCPP_ERR_INVALID_ARGUMENT,
          "set_progress_callback(NULL session) must be INVALID_ARGUMENT");
    CHECK(strcmp(audiocpp_status_string(AUDIOCPP_ERR_CANCELLED), "cancelled") == 0, "status string");

    audiocpp_registry * registry = NULL;
    audiocpp_model * model = NULL;
    audiocpp_session * session = NULL;
    audiocpp_request * request = NULL;
    audiocpp_result * result = NULL;
    audiocpp_status st;

    if ((st = audiocpp_registry_create(NULL, &registry)) != AUDIOCPP_OK) {
        fprintf(stderr, "FAIL registry_create: %s\n", audiocpp_last_error());
        return 1;
    }
    audiocpp_model_config cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.family_hint = "stable_audio";
    if ((st = audiocpp_model_load(registry, model_path, &cfg, NULL, &model)) != AUDIOCPP_OK) {
        fprintf(stderr, "FAIL model_load: %s\n", audiocpp_last_error());
        audiocpp_registry_free(registry);
        return 1;
    }
    audiocpp_backend_config bcfg = {backend, 0, 4};
    if ((st = audiocpp_session_create(model, "gen", "offline", &bcfg, NULL, &session)) != AUDIOCPP_OK) {
        fprintf(stderr, "FAIL session_create: %s\n", audiocpp_last_error());
        audiocpp_model_free(model);
        audiocpp_registry_free(registry);
        return 1;
    }
    request = audiocpp_request_create();
    CHECK(audiocpp_request_set_text(request, "calm piano melody", NULL) == AUDIOCPP_OK, "set_text");
    CHECK(audiocpp_request_set_option(request, "duration_sec", "5") == AUDIOCPP_OK, "duration");
    CHECK(audiocpp_request_set_option(request, "seed", "7") == AUDIOCPP_OK, "seed");

    /* 2. Cancel at the first progress event. */
    run_state cancel_state;
    memset(&cancel_state, 0, sizeof cancel_state);
    cancel_state.abort_on_first_event = 1;
    CHECK(audiocpp_session_set_abort_callback(session, abort_cb, &cancel_state) == AUDIOCPP_OK, "set abort");
    CHECK(audiocpp_session_set_progress_callback(session, progress_cb, &cancel_state) == AUDIOCPP_OK, "set progress");
    st = audiocpp_session_run(session, request, &result);
    CHECK(st == AUDIOCPP_ERR_CANCELLED, "cancelled run returned %s (%s)", audiocpp_status_string(st),
          audiocpp_last_error());
    CHECK(result == NULL, "a cancelled run must not return a result");
    CHECK(cancel_state.events >= 1, "no progress event before the cancel");
    CHECK(cancel_state.abort_polls >= 1, "abort callback never polled");
    audiocpp_result_free(result);
    result = NULL;

    /* 3. The same session runs to completion afterwards. */
    run_state run_state_ok;
    memset(&run_state_ok, 0, sizeof run_state_ok);
    CHECK(audiocpp_session_set_abort_callback(session, abort_cb, &run_state_ok) == AUDIOCPP_OK, "set abort");
    CHECK(audiocpp_session_set_progress_callback(session, progress_cb, &run_state_ok) == AUDIOCPP_OK, "set progress");
    st = audiocpp_session_run(session, request, &result);
    CHECK(st == AUDIOCPP_OK, "run after cancel returned %s (%s)", audiocpp_status_string(st), audiocpp_last_error());
    if (st == AUDIOCPP_OK) {
        const float * samples = NULL;
        size_t frames = 0;
        int sr = 0, ch = 0;
        CHECK(audiocpp_result_audio(result, &samples, &frames, &sr, &ch) == AUDIOCPP_OK && frames > 0,
              "run after cancel produced no audio");
    }
    CHECK(run_state_ok.non_monotonic == 0, "%d non-monotonic progress steps", run_state_ok.non_monotonic);
    CHECK(run_state_ok.dit_events >= 2, "expected per-step dit progress, got %d", run_state_ok.dit_events);
    fprintf(stderr, "run_control: cancel events=%d, full run events=%d over %d stages\n",
            cancel_state.events, run_state_ok.events, run_state_ok.stage_count);

    /* Removing callbacks is allowed. */
    CHECK(audiocpp_session_set_abort_callback(session, NULL, NULL) == AUDIOCPP_OK, "clear abort");
    CHECK(audiocpp_session_set_progress_callback(session, NULL, NULL) == AUDIOCPP_OK, "clear progress");

    audiocpp_result_free(result);
    audiocpp_request_free(request);
    audiocpp_session_free(session);
    audiocpp_model_free(model);
    audiocpp_registry_free(registry);
    if (g_failures == 0) printf("run_control_test OK\n");
    return g_failures == 0 ? 0 : 1;
}
