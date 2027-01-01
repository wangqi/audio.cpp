# audio.cpp Upgrade Notes: fork 9ea06660 -> 9816f3d8

**Merged:** 2027-01-01. **Upstream:** 0xShug0/audio.cpp `main` at `3c49dad0` (219 commits, v0.9.10-preview plus later
commits). **Branch:** `acmeup/musicgen-capi`. **C ABI:** 0.8 -> **0.9**.
**Integration docs (app):** `helper/docs/musicgenkit.md`, `helper/docs/thirdparty_package_dependence.md`.
**Consumers:** `libs/MusicGenAudioCpp`, `helper/scripts/musicgen/`.

## What changes for the app

- Same request and seed give bit-identical audio for every family the app ships, except Stable Audio 3 Small with a
  fractional length: upstream now rounds the conditioning up, which fixes clipping at the end.
- Bad request options return INVALID_ARGUMENT, not RUNTIME. Swift maps both to `.failed`.
- ACE Music: `mem_saver` is a bool again and `mem_saver_level` (0-2) is new. The app passes neither.
- No catalogue row, no model file and no ggml version change.

## Conflicts

| File | Resolution |
|---|---|
| `include/audiocpp.h`, `src/capi/audiocpp.cpp` | Upstream shipped its own ABI 0.8 (`audiocpp_cancel_session`). Both interfaces kept, ABI raised to 0.9. After our abort callback the session stays usable; after `audiocpp_cancel_session` it must be discarded |
| `tensor_source.cpp` | Our chunked conversion runs on upstream's new range view |
| `ace_music/session.cpp` | Upstream's supplied score and `stop_after=abc`, with our single planner bar |

## Fixed beyond the conflicts (marked `wangqi modified 2027-01-01`)

- The ACE Music planner total was wrong for a supplied score and for `stop_after=abc` after a clean merge.
- `compute_backend_graph_sliced` (RMVPE) checks upstream's dispatch refusal before each slice.
- `backend_weight_store.h`: a cancel during a staged re-upload drops the half-written buffer (an old bug of ours).

Absorbed by upstream: the `AUDIOCPP_ERR_CANCELLED` value and its status string. Nothing else of the fork was lost.

## Risks

- **R1 (LOW)** If upstream takes ABI 0.9 for another function set, ours has to move on again. *Verify:* `audiocpp.h` at each merge.
- **R2 (LOW)** Stable Audio with fractional lengths sounds different for the same seed. Intended.
- **R3 (LOW)** Text that is mostly Chinese, Japanese or Korean is aligned per character even when another language is
  declared. *Verify:* `mgen run --route align` on Latin and mixed lyrics.
- Not checked: an iPhone or iPad run (peaks on the Mac did not move).

## Opportunities (not built)

- Cancel between 35 s pieces of `cohere_asr2` (one check per chunk).
- Beat This! (MIT): beats and downbeats for Music Studio.
- ACE Music with the user's own ABC score. MiniMax `perf_mode=cuda_perf` now has Metal settings: measure.
- PersonaPlex and Haru: full-duplex spoken conversation (`docs/models/personaplex.md`, `docs/community_models/haru.md`).

Not usable: DeFormer 12 stems and GroovaMusic (non-commercial licences).

## Verification

| Check | Result |
|---|---|
| Old against new, same seed: Stable Audio, ACE-Step lite and turbo, ACE Music, HeartMuLa, Magenta RT2 and RT3, SoulX SVS and SVC, both splitters | bit-identical; Stable Audio at 10.5 s differs as described |
| Mel-Band RoFormer against the reference | PARITY_OK |
| Exported symbols, three slices | 85, overlap 0 with llama and StableDiffusionCpp |
| Lyrics aligner old against new (English, Chinese with English) | identical word times |
| `mgen selftest`, MusicGenKit package tests | 52 of 52; 183 tests, 0 failures |
| llama, audio.cpp and stable-diffusion.cpp in one process | `COEXIST_OK music=3.6 image=29.0` (with the old stable-diffusion.cpp pin) |
| App suites (music and Music Studio lists) | 101 suites: 1534 passed, 0 failed, 2 skipped |
| iOS and macOS app builds | both succeeded |
