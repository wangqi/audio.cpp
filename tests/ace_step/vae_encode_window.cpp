// encoder window for 8 GB devices // wangqi modified 2026-12-28
// The VAE encoder's latents must not depend on its window: encodes one WAV with the 30 s windows and with each
// given window, both with zero sampling noise, and compares the means frame by frame, at the window joins too.
#include "engine/framework/audio/wav_reader.h"
#include "engine/models/ace_step/vae_encoder.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

using namespace engine;
using namespace engine::models::ace_step;

int main(int argc, char ** argv) {
    try {
        if (argc < 5) throw std::runtime_error("usage: ace_step_vae_encode_window GGUF WAV cpu|metal WINDOW...");
        auto assets = load_ace_step_assets(argv[1], AceStepModelSelection{});
        core::BackendConfig backend;
        backend.type = std::string(argv[3]) == "metal" ? core::BackendType::Metal : core::BackendType::Cpu;
        backend.threads = 8;
        core::ExecutionContext execution(backend);
        const auto wav = audio::read_wav_f32(std::filesystem::path(argv[2]));
        runtime::AudioBuffer audio;
        audio.sample_rate = wav.sample_rate;
        audio.channels = wav.channels;
        audio.samples = wav.samples;

        // A zero noise file makes the encoder return its means.
        const auto noise = std::filesystem::temp_directory_path() / "ace_step_vae_encode_window_noise.f32";
        {
            const size_t frames = audio.samples.size() / static_cast<size_t>(audio.channels) / 1920 + 2;
            const std::vector<float> zeros(frames * 64, 0.0F);
            std::ofstream(noise, std::ios::binary)
                .write(reinterpret_cast<const char *>(zeros.data()), static_cast<std::streamsize>(zeros.size() * 4));
        }
        const auto encode = [&](std::optional<int64_t> window, const std::string & noise_file) {
            AceStepVAEEncoderRuntime encoder(assets, execution, assets::TensorStorageType::Native,
                                             256ull * 1024ull * 1024ull, 64ull * 1024ull * 1024ull, {window});
            const auto start = std::chrono::steady_clock::now();
            auto latents = encoder.encode(audio, 1234, noise_file);
            std::cout << "window=" << window.value_or(750) << " frames=" << latents.frames << " ms="
                      << std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now() - start).count() << "\n";
            return latents;
        };
        // Relative error of the whole take, and the worst single frame against the mean frame energy.
        const auto compare = [](const AceStepLatents & a, const AceStepLatents & b, const char * label) {
            if (a.frames != b.frames || a.channels != b.channels) throw std::runtime_error("latent shapes differ");
            double energy = 0, error = 0, worst = 0;
            int64_t worst_frame = 0;
            for (int64_t f = 0; f < a.frames; ++f) {
                double frame_error = 0;
                for (int64_t c = 0; c < a.channels; ++c) {
                    const auto i = static_cast<size_t>(f * a.channels + c);
                    energy += double(a.values[i]) * a.values[i];
                    frame_error += (double(a.values[i]) - b.values[i]) * (double(a.values[i]) - b.values[i]);
                }
                error += frame_error;
                if (frame_error > worst) { worst = frame_error; worst_frame = f; }
            }
            const double relative = std::sqrt(error / energy);
            const double worst_relative = std::sqrt(worst / (energy / double(a.frames)));
            std::cout << "  " << label << " relative=" << relative << " worst_frame=" << worst_relative
                      << " at " << worst_frame << "\n";
            return worst_relative;
        };
        const auto reference = encode(std::nullopt, noise.string());
        compare(reference, encode(std::nullopt, {}), "sampling noise (30 s windows, for scale):");
        double worst = 0;
        for (int i = 4; i < argc; ++i) {
            worst = std::max(worst, compare(reference, encode(std::atoll(argv[i]), noise.string()), "against 30 s windows:"));
        }
        std::filesystem::remove(noise);
        bool rejected = false;
        try { AceStepVAEEncoderRuntime tiny(assets, execution, assets::TensorStorageType::Native,
                                            256ull << 20, 64ull << 20, {32}); }
        catch (const std::runtime_error &) { rejected = true; }
        if (!rejected) throw std::runtime_error("a window without room for its context was accepted");
        // The scale is the mean energy of a frame; a visible seam is orders of magnitude above this.
        if (worst > 1e-2) throw std::runtime_error("the latents depend on the window");
        std::cout << "PASS\n";
    } catch (const std::exception & error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
