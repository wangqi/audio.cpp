#include "engine/models/roformer/runtime.h"
#include "engine/models/roformer/routing.h"

#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/audio/dsp.h"
#include "engine/framework/audio/fft.h"
#include "engine/framework/core/backend.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/attention/scaled_dot_product_attention.h"
#include "engine/framework/modules/linear_module.h"
#include "engine/framework/modules/norm_modules.h"
#include "engine/framework/modules/positional_modules.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/structural_modules.h"
#include "engine/framework/modules/weight_binding.h"
#include "engine/framework/core/constant_tensor_cache.h"
// cancel and progress for app embedding // wangqi modified 2026-12-28
#include "engine/framework/runtime/run_control.h"
#include <ggml-backend.h>
#include <ggml.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <future>
#include <limits>
#include <map>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace engine::models::roformer {
namespace {

namespace assets_ns = engine::assets;
namespace modules = engine::modules;
namespace binding = engine::modules::binding;

using Clock = std::chrono::steady_clock;
using LinearWeights = modules::LinearWeights;

struct FeedForwardWeights {
    core::TensorValue norm;
    LinearWeights fc1;
    LinearWeights fc2;
};

struct AttentionWeights {
    core::TensorValue norm;
    LinearWeights qkv;
    std::optional<LinearWeights> qkv_gates;
    LinearWeights q;
    LinearWeights k;
    LinearWeights v;
    LinearWeights gates;
    LinearWeights out;
    // Standard rotary frequency / trained one, as ggml_rope_ext wants it. Empty = the standard table
    // wangqi modified 2026-12-29
    std::optional<core::TensorValue> rotary_factors;
};

struct TransformerLayerWeights {
    AttentionWeights attention;
    FeedForwardWeights feed_forward;
};

struct TransformerBranchWeights {
    std::vector<TransformerLayerWeights> layers;
    core::TensorValue norm;
};

struct AxialTransformerWeights {
    TransformerBranchWeights time_branch;
    TransformerBranchWeights freq_branch;
    // band_map: the linear map instead of the band branch; detail: the map of what pooling leaves out
    // wangqi modified 2026-12-29
    std::optional<LinearWeights> band_map;
    std::optional<LinearWeights> detail;
};

struct BandSplitWeights {
    core::TensorValue norm;
    LinearWeights proj;
};

struct MaskBandWeights {
    std::vector<LinearWeights> layers;
    // A low-rank middle layer: this projection down, then layers[1] up // wangqi modified 2026-12-29
    std::optional<LinearWeights> middle_down;
};

struct MaskGroupWeights {
    int64_t first_band = 0;
    int64_t band_count = 0;
    int64_t output_dim = 0;
    LinearWeights projection;
};

struct MaskWeights {
    std::vector<MaskBandWeights> mask_bands;
    std::optional<LinearWeights> mask_first_batched;
    std::vector<MaskGroupWeights> mask_groups;
};

struct MelBandWeights {
    std::shared_ptr<core::BackendWeightStore> store;
    std::vector<BandSplitWeights> band_split;
    std::vector<AxialTransformerWeights> layers;
    std::vector<MaskWeights> masks;
    std::optional<MaskWeights> split;  // the backing mask of a split head // wangqi modified 2026-12-29
    core::TensorValue final_norm;
};

// Some checkpoints trained the rotary frequencies; their package keeps the table. Standard ones have none
// wangqi modified 2026-12-29
std::optional<core::TensorValue> load_rotary_factors(
    core::BackendWeightStore & store,
    const assets_ns::TensorSource & source,
    const std::string & name,
    const RoformerArchitectureConfig & config) {
    if (!source.has_tensor(name)) return std::nullopt;
    const int64_t count = config.dim_head / 2;
    auto factors = source.require_f32(name, {count});
    for (int64_t i = 0; i < count; ++i) {
        auto & value = factors[static_cast<size_t>(i)];
        if (!std::isfinite(value) || value == 0.0f) {
            throw std::runtime_error(name + " has a frequency that is zero or not finite");
        }
        value = std::pow(config.rope_theta, -2.0f * static_cast<float>(i) / static_cast<float>(config.dim_head)) / value;
    }
    return store.make_f32(core::TensorShape::from_dims({count}), std::move(factors));
}

MelBandWeights load_mel_band_weights(
    const RoformerAssets & assets,
    ggml_backend_t backend,
    core::BackendType backend_type,
    assets_ns::TensorStorageType storage_type) {
    validate_roformer_weight_storage_type(storage_type);
    const auto & config = assets.config;
    const auto & source = *assets.tensor_source;

    MelBandWeights weights;
    weights.store = std::make_shared<core::BackendWeightStore>(
        backend,
        backend_type,
        config.family() + ".weights",
        768ull * 1024ull * 1024ull);

    weights.band_split.reserve(static_cast<size_t>(config.band_input_dims.size()));
    for (size_t band = 0; band < config.band_input_dims.size(); ++band) {
        const std::string prefix = "band_split.to_features." + std::to_string(band);
        BandSplitWeights band_weights;
        band_weights.norm = weights.store->load_f32_tensor(source, prefix + ".0.gamma", {config.band_input_dims[band]});
        band_weights.proj = binding::linear_from_source(
            *weights.store,
            source,
            prefix + ".1",
            storage_type,
            config.dim,
            config.band_input_dims[band],
            true);
        weights.band_split.push_back(std::move(band_weights));
    }

    weights.layers.reserve(static_cast<size_t>(config.depth));
    for (int layer = 0; layer < config.depth; ++layer) {
        AxialTransformerWeights axial;
        const auto & shape = config.layers[static_cast<size_t>(layer)];
        for (int branch = 0; branch < 2; ++branch) {
            // the linear map in place of the band branch // wangqi modified 2026-12-29
            if (branch == 1 && shape.band_map) {
                axial.band_map = binding::linear_from_source(
                    *weights.store, source, "layers." + std::to_string(layer) + ".1.linear",
                    storage_type, config.dim, config.dim, true);
                continue;
            }
            const int heads = branch == 0 ? shape.time_heads : config.heads;
            auto & branch_weights = branch == 0 ? axial.time_branch : axial.freq_branch;
            const int depth = branch == 0 ? config.time_transformer_depth : config.freq_transformer_depth;
            const int64_t branch_hidden_dim = shape.ff_hidden;  // wangqi modified 2026-12-29
            branch_weights.layers.reserve(static_cast<size_t>(depth));
            for (int inner = 0; inner < depth; ++inner) {
                const std::string attn_prefix =
                    "layers." + std::to_string(layer) + "." + std::to_string(branch) + ".layers." + std::to_string(inner) + ".0";
                const std::string ff_prefix =
                    "layers." + std::to_string(layer) + "." + std::to_string(branch) + ".layers." + std::to_string(inner) + ".1.net";

                TransformerLayerWeights block;
                block.attention.norm = weights.store->load_f32_tensor(source, attn_prefix + ".norm.gamma", {config.dim});
                block.attention.rotary_factors = load_rotary_factors(
                    *weights.store, source, attn_prefix + ".rotary_embed.freqs", config);  // wangqi modified 2026-12-29
                const bool pack_qkv_gates = backend_type == core::BackendType::Cuda &&
                    config.impl->cuda_packed_qkv_gates && config.fused_qkv &&
                    (storage_type != assets_ns::TensorStorageType::Native ||
                        source.require_metadata(attn_prefix + ".to_qkv.weight").dtype ==
                        source.require_metadata(attn_prefix + ".to_gates.weight").dtype);
                if (pack_qkv_gates) {
                    // These projections share the same normalized input. Append
                    // native weight rows to reuse its CUDA quantization and GEMM
                    // launch, keeping the gate bias separate from Q/K/V.
                    const int64_t qkv_dim = 3 * heads * config.dim_head;
                    auto packed = source.require_tensor(
                        attn_prefix + ".to_qkv.weight", storage_type, {qkv_dim, config.dim});
                    auto gate_weight = source.require_tensor(
                        attn_prefix + ".to_gates.weight", storage_type, {heads, config.dim});
                    packed.bytes.insert(packed.bytes.end(), gate_weight.bytes.begin(), gate_weight.bytes.end());
                    LinearWeights projection;
                    projection.weight = weights.store->make_tensor(
                        core::TensorShape::from_dims({qkv_dim + heads, config.dim}),
                        packed.type, packed.bytes.data(), packed.bytes.size());
                    block.attention.qkv_gates = std::move(projection);
                    block.attention.gates.bias = weights.store->load_f32_tensor(
                        source, attn_prefix + ".to_gates.bias", {heads});
                } else if (config.fused_qkv) {
                    block.attention.qkv = binding::linear_from_source(
                        *weights.store,
                        source,
                        attn_prefix + ".to_qkv",
                        storage_type,
                        3 * heads * config.dim_head,
                        config.dim,
                        false);
                } else {
                    block.attention.q = binding::linear_from_source(*weights.store, source, attn_prefix + ".to_q", storage_type, heads * config.dim_head, config.dim, false);
                    block.attention.k = binding::linear_from_source(*weights.store, source, attn_prefix + ".to_k", storage_type, heads * config.dim_head, config.dim, false);
                    block.attention.v = binding::linear_from_source(*weights.store, source, attn_prefix + ".to_v", storage_type, heads * config.dim_head, config.dim, false);
                }
                if (!pack_qkv_gates) {
                    block.attention.gates = binding::linear_from_source(
                        *weights.store, source, attn_prefix + ".to_gates", storage_type, heads, config.dim, true);
                }
                // Some checkpoints trained this projection with a bias // wangqi modified 2026-12-29
                const bool out_bias = source.has_tensor(attn_prefix + ".to_out.0.bias");
                block.attention.out = binding::linear_from_source(*weights.store, source, attn_prefix + ".to_out.0", storage_type, config.dim, heads * config.dim_head, out_bias);

                block.feed_forward.norm = weights.store->load_f32_tensor(source, ff_prefix + ".0.gamma", {config.dim});
                block.feed_forward.fc1 = binding::linear_from_source(
                    *weights.store,
                    source,
                    ff_prefix + ".1",
                    storage_type,
                    branch_hidden_dim,
                    config.dim,
                    true);
                block.feed_forward.fc2 = binding::linear_from_source(
                    *weights.store,
                    source,
                    ff_prefix + ".4",
                    storage_type,
                    config.dim,
                    branch_hidden_dim,
                    true);
                branch_weights.layers.push_back(std::move(block));
            }
            if (config.transformer_output_norm) {
                branch_weights.norm = weights.store->load_f32_tensor(
                    source,
                    "layers." + std::to_string(layer) + "." + std::to_string(branch) + ".norm.gamma",
                    {config.dim});
            }
        }
        // the detail map of a pooled or merged layer // wangqi modified 2026-12-29
        if (shape.detail) {
            axial.detail = binding::linear_from_source(
                *weights.store, source, "detail." + std::to_string(layer), storage_type, config.dim, config.dim, true);
        }
        weights.layers.push_back(std::move(axial));
    }

    weights.masks.resize(static_cast<size_t>(config.num_stems));
    for (int stem = 0; stem < config.num_stems; ++stem) {
        auto & mask_weights = weights.masks[static_cast<size_t>(stem)];
        const std::string mask_prefix = "mask_estimators." + std::to_string(stem) + ".to_freqs.";
        const int hidden_dim = config.mask_hidden;  // wangqi modified 2026-12-29
        // BS-RoFormer's first mask projection has the same shape for every band.
        // Pack the original weight bytes so one batched matmul can replace the
        // independent per-band matmul launches without requantizing the model.
        bool batch_mask_first = backend_type == core::BackendType::Cuda &&
            config.impl->cuda_batched_mask && config.mask_estimator_linear_layers == 2;
        if (batch_mask_first && storage_type == assets_ns::TensorStorageType::Native) {
            // Mixed-precision GGUFs can choose a different dtype per tensor. Keep
            // their existing per-band path unless each packed group is uniform.
            std::string first_dtype;
            std::string group_dtype;
            int64_t previous_dim = -1;
            for (size_t band = 0; band < config.band_input_dims.size(); ++band) {
                const std::string prefix = mask_prefix + std::to_string(band) + ".0.";
                const auto first = source.require_metadata(prefix + "0.weight").dtype;
                if (band == 0) first_dtype = first;
                if (first != first_dtype) batch_mask_first = false;
                const int64_t dim = config.band_input_dims[band];
                const auto second = source.require_metadata(prefix + "2.weight").dtype;
                if (dim != previous_dim) group_dtype = second;
                if (second != group_dtype) batch_mask_first = false;
                previous_dim = dim;
            }
        }
        if (batch_mask_first) {
            std::vector<std::byte> packed_weights;
            std::vector<float> packed_bias;
            ggml_type weight_type = GGML_TYPE_F32;
            for (size_t band = 0; band < config.band_input_dims.size(); ++band) {
                const std::string prefix = mask_prefix + std::to_string(band) + ".0.0";
                auto tensor = source.require_tensor(
                    prefix + ".weight", storage_type, {hidden_dim, config.dim});
                if (band == 0) {
                    weight_type = tensor.type;
                } else if (tensor.type != weight_type) {
                    throw std::runtime_error("BS-RoFormer batched mask weights must share a dtype");
                }
                packed_weights.insert(packed_weights.end(), tensor.bytes.begin(), tensor.bytes.end());
                auto bias = source.require_f32(prefix + ".bias", {hidden_dim});
                packed_bias.insert(packed_bias.end(), bias.begin(), bias.end());
            }
            LinearWeights first;
            first.weight = weights.store->make_tensor(
                core::TensorShape::from_dims({config.num_bands, hidden_dim, config.dim}),
                weight_type, packed_weights.data(), packed_weights.size());
            first.bias = weights.store->make_f32(
                core::TensorShape::from_dims({config.num_bands, 1, hidden_dim}),
                std::move(packed_bias));
            mask_weights.mask_first_batched = std::move(first);

            for (size_t start = 0; start < config.band_input_dims.size();) {
                const int64_t output_dim = config.band_input_dims[start] * 2;
                size_t end = start + 1;
                while (end < config.band_input_dims.size() &&
                       config.band_input_dims[end] * 2 == output_dim) {
                    ++end;
                }
                std::vector<std::byte> group_weights;
                std::vector<float> group_bias;
                ggml_type group_type = GGML_TYPE_F32;
                for (size_t band = start; band < end; ++band) {
                    const std::string prefix = mask_prefix +
                        std::to_string(band) + ".0.2";
                    auto tensor = source.require_tensor(
                        prefix + ".weight", storage_type, {output_dim, hidden_dim});
                    if (band == start) {
                        group_type = tensor.type;
                    } else if (tensor.type != group_type) {
                        throw std::runtime_error("BS-RoFormer grouped mask weights must share a dtype");
                    }
                    group_weights.insert(group_weights.end(), tensor.bytes.begin(), tensor.bytes.end());
                    auto bias = source.require_f32(prefix + ".bias", {output_dim});
                    group_bias.insert(group_bias.end(), bias.begin(), bias.end());
                }
                MaskGroupWeights group;
                group.first_band = static_cast<int64_t>(start);
                group.band_count = static_cast<int64_t>(end - start);
                group.output_dim = output_dim;
                group.projection.weight = weights.store->make_tensor(
                    core::TensorShape::from_dims({group.band_count, output_dim, hidden_dim}),
                    group_type, group_weights.data(), group_weights.size());
                group.projection.bias = weights.store->make_f32(
                    core::TensorShape::from_dims({group.band_count, 1, output_dim}),
                    std::move(group_bias));
                mask_weights.mask_groups.push_back(std::move(group));
                start = end;
            }
        }
        mask_weights.mask_bands.reserve(static_cast<size_t>(config.band_input_dims.size()));
        for (size_t band = 0; !batch_mask_first && band < config.band_input_dims.size(); ++band) {
            const std::string prefix = mask_prefix + std::to_string(band) + ".0";
            MaskBandWeights band_weights;
            band_weights.layers.reserve(static_cast<size_t>(config.mask_estimator_linear_layers));
            for (int layer = 0; layer < config.mask_estimator_linear_layers; ++layer) {
                const int64_t in_dim = layer == 0 ? config.dim : hidden_dim;
                const int64_t out_dim = layer + 1 == config.mask_estimator_linear_layers
                    ? config.band_input_dims[band] * 2
                    : hidden_dim;
                // a low-rank middle layer: down without tanh, then up without bias // wangqi modified 2026-12-29
                if (layer == 1 && config.mask_rank > 0) {
                    band_weights.middle_down = binding::linear_from_source(
                        *weights.store, source, prefix + ".2.0", storage_type, config.mask_rank, hidden_dim, true);
                    band_weights.layers.push_back(binding::linear_from_source(
                        *weights.store, source, prefix + ".2.1", storage_type, hidden_dim, config.mask_rank, false));
                    continue;
                }
                band_weights.layers.push_back(binding::linear_from_source(
                    *weights.store,
                    source,
                    prefix + "." + std::to_string(2 * layer),
                    storage_type,
                    out_dim,
                    in_dim,
                    true));
            }
            mask_weights.mask_bands.push_back(std::move(band_weights));
        }
    }

    // The split head reads the same band features as the mask estimator // wangqi modified 2026-12-29
    if (config.split_hidden > 0) {
        weights.split.emplace();
        for (size_t band = 0; band < config.band_input_dims.size(); ++band) {
            const std::string prefix = "split_estimator." + std::to_string(band);
            MaskBandWeights band_weights;
            band_weights.layers.push_back(binding::linear_from_source(
                *weights.store, source, prefix + ".0", storage_type, config.split_hidden, config.dim, true));
            band_weights.layers.push_back(binding::linear_from_source(
                *weights.store, source, prefix + ".2", storage_type,
                config.band_input_dims[band] * 2, config.split_hidden, true));
            weights.split->mask_bands.push_back(std::move(band_weights));
        }
    }

    if (config.has_final_norm) {
        weights.final_norm =
            weights.store->load_f32_tensor(source, "final_norm.gamma", {config.dim});
    }
    weights.store->upload();
    return weights;
}

core::TensorValue ensure_contiguous(core::ModuleBuildContext & ctx, const core::TensorValue & value) {
    return core::ensure_backend_addressable_layout(ctx, value);
}

core::TensorValue matmul_f32(
    core::ModuleBuildContext & ctx,
    const core::TensorValue & lhs,
    const core::TensorValue & rhs) {
    core::validate_rank_between(lhs, 2, core::kMaxTensorRank, "lhs");
    core::validate_rank_between(rhs, static_cast<int64_t>(lhs.shape.rank), static_cast<int64_t>(lhs.shape.rank), "rhs");
    const size_t rank = lhs.shape.rank;
    for (size_t i = 0; i + 2 < rank; ++i) {
        if (lhs.shape.dims[i] != rhs.shape.dims[i]) {
            throw std::runtime_error("RoFormer matmul batch dimensions must match");
        }
    }
    if (lhs.shape.dims[rank - 1] != rhs.shape.dims[rank - 2]) {
        throw std::runtime_error("RoFormer matmul inner dimensions must match");
    }

    auto rhs_transposed = modules::TransposeModule({{0, 1, 3, 2}, rhs.shape.rank}).build(ctx, rhs);
    rhs_transposed = ensure_contiguous(ctx, rhs_transposed);
    core::TensorShape output_shape = lhs.shape;
    output_shape.dims[rank - 1] = rhs.shape.dims[rank - 1];
    // HIP's non-contiguous batched GEMM falls back to one launch per head.
    // Pack the left operand without changing its dtype or attention arithmetic.
    const auto lhs_ready = ctx.backend_type == core::BackendType::Hip
        ? ensure_contiguous(ctx, lhs)
        : lhs;
    ggml_tensor * output = ggml_mul_mat(ctx.ggml, rhs_transposed.tensor, lhs_ready.tensor);
    ggml_mul_mat_set_prec(output, GGML_PREC_F32);
    return core::wrap_tensor(output, output_shape, GGML_TYPE_F32);
}

core::TensorValue build_reference_rms_norm(
    core::ModuleBuildContext & ctx,
    const core::TensorValue & input,
    int64_t hidden_size,
    const core::TensorValue & weight,
    bool preserve_input_layout = false) {
    return modules::RMSNormModule({hidden_size, 1e-12f, true, false, preserve_input_layout}).build(
        ctx,
        input,
        binding::norm_data(ctx, weight));
}

core::TensorValue reshape_heads(
    core::ModuleBuildContext & ctx,
    const core::TensorValue & input,
    int64_t heads,
    int64_t dim) {
    if (ctx.backend_type == core::BackendType::Cuda && input.type == GGML_TYPE_F32) {
        core::validate_rank_between(input, 3, 3, "RoFormer head input");
        core::validate_last_dim(input, heads * dim, "RoFormer head input");
        // CUDA RoPE and flash attention accept strided inputs. Split the
        // projection's feature axis without copying each Q/K/V slice of the
        // fused projection; retain its original token and batch strides.
        auto * tensor = input.tensor;
        auto * view = ggml_view_4d(
            ctx.ggml, tensor, dim, heads, tensor->ne[1], tensor->ne[2],
            dim * tensor->nb[0], tensor->nb[1], tensor->nb[2], 0);
        return core::wrap_tensor(
            view,
            core::TensorShape::from_dims({input.shape.dims[0], input.shape.dims[1], heads, dim}),
            input.type);
    }
    return core::reshape_tensor(
        ctx,
        ensure_contiguous(ctx, input),
        core::TensorShape::from_dims({input.shape.dims[0], input.shape.dims[1], heads, dim}));
}

// Layers on fewer frames and bands // wangqi modified 2026-12-29
core::TensorShape grouped_shape(const core::TensorShape & shape, size_t axis, int64_t groups, int64_t size) {
    int64_t before = 1;
    int64_t after = 1;
    for (size_t i = 0; i < shape.rank; ++i) {
        if (i < axis) before *= shape.dims[i];
        if (i > axis) after *= shape.dims[i];
    }
    return core::TensorShape::from_dims({before, groups, size, after});
}

// The mean of every p entries along the axis; the last entry fills up an incomplete group. p = 1 adds no node.
core::TensorValue pool_axis(core::ModuleBuildContext & ctx, const core::TensorValue & input, int p, size_t axis) {
    if (p == 1) return input;
    const int64_t length = input.shape.dims[axis];
    const int64_t groups = (length + p - 1) / p;
    auto x = input;
    if (const int64_t missing = groups * p - length; missing > 0) {
        auto tail = modules::SliceModule({static_cast<int>(axis), length - 1, 1}).build(ctx, x);
        auto tail_shape = tail.shape;
        tail_shape.dims[axis] = missing;
        tail = modules::RepeatModule({tail_shape}).build(ctx, ensure_contiguous(ctx, tail));
        x = modules::ConcatModule({static_cast<int>(axis)}).build(ctx, x, tail);
    }
    x = core::reshape_tensor(ctx, ensure_contiguous(ctx, x), grouped_shape(x.shape, axis, groups, p));
    auto sum = modules::SliceModule({2, 0, 1}).build(ctx, x);
    for (int i = 1; i < p; ++i) {
        sum = modules::AddModule{}.build(ctx, sum, modules::SliceModule({2, i, 1}).build(ctx, x));
    }
    const auto mean = core::wrap_tensor(
        ggml_scale(ctx.ggml, sum.tensor, 1.0f / static_cast<float>(p)), sum.shape, GGML_TYPE_F32);
    auto shape = input.shape;
    shape.dims[axis] = groups;
    return core::reshape_tensor(ctx, mean, shape);
}

// Every entry p times along the axis, cut to length. p = 1 adds no node.
core::TensorValue unpool_axis(
    core::ModuleBuildContext & ctx, const core::TensorValue & input, int p, size_t axis, int64_t length) {
    if (p == 1) return input;
    const int64_t groups = input.shape.dims[axis];
    auto x = core::reshape_tensor(ctx, ensure_contiguous(ctx, input), grouped_shape(input.shape, axis, groups, 1));
    x = modules::RepeatModule({grouped_shape(input.shape, axis, groups, p)}).build(ctx, x);
    auto shape = input.shape;
    shape.dims[axis] = groups * p;
    x = core::reshape_tensor(ctx, x, shape);
    if (groups * p == length) return x;
    return ensure_contiguous(ctx, modules::SliceModule({static_cast<int>(axis), 0, length}).build(ctx, x));
}

// [1, frames, bands, dim]: the bands from `first` up in pairs.
core::TensorValue merge_bands(core::ModuleBuildContext & ctx, const core::TensorValue & input, int64_t first) {
    const auto low = modules::SliceModule({2, 0, first}).build(ctx, input);
    const auto high = modules::SliceModule({2, first, input.shape.dims[2] - first}).build(ctx, input);
    return modules::ConcatModule({2}).build(ctx, low, pool_axis(ctx, high, 2, 2));
}

core::TensorValue unmerge_bands(core::ModuleBuildContext & ctx, const core::TensorValue & input, int64_t first) {
    const int64_t pairs = input.shape.dims[2] - first;
    const auto low = modules::SliceModule({2, 0, first}).build(ctx, input);
    const auto high = modules::SliceModule({2, first, pairs}).build(ctx, input);
    return modules::ConcatModule({2}).build(ctx, low, unpool_axis(ctx, high, 2, 2, 2 * pairs));
}

// What one attention branch does differently from the plain model // wangqi modified 2026-12-29
struct BranchShape {
    int heads = 0;
    int ff_hidden = 0;
    float position_scale = 1.0f;
    const core::TensorValue * mask = nullptr;  // [steps, steps] of 0 and -inf, added to the scores
};

core::TensorValue attention_from_heads(
    core::ModuleBuildContext & ctx,
    const core::TensorValue & q_heads,
    const core::TensorValue & k_heads,
    const core::TensorValue & v_heads,
    int64_t dim,
    const core::TensorValue * mask) {
    // A layer with an attention window takes the explicit path on every backend // wangqi modified 2026-12-29
    if (mask == nullptr &&
        (ctx.backend_type == core::BackendType::Cuda || ctx.backend_type == core::BackendType::Vulkan)) {
        return modules::ScaledDotProductAttentionModule({
            dim,
            modules::ScaledDotProductAttentionLowering::FlashPreserveViews,
            GGML_PREC_F32,
            modules::AttentionCausality::NonCausal,
        }).build(ctx, q_heads, k_heads, v_heads);
    }

    auto scores = matmul_f32(
        ctx,
        q_heads,
        modules::TransposeModule({{0, 1, 3, 2}, k_heads.shape.rank}).build(ctx, k_heads));
    scores = core::wrap_tensor(
        ggml_scale(ctx.ggml, ensure_contiguous(ctx, scores).tensor, 1.0f / std::sqrt(static_cast<float>(dim))),
        scores.shape,
        GGML_TYPE_F32);
    scores = ensure_contiguous(ctx, scores);
    // the attention window // wangqi modified 2026-12-29
    auto attn = mask == nullptr
        ? modules::SoftmaxModule{}.build(ctx, scores)
        : core::wrap_tensor(ggml_soft_max_ext(ctx.ggml, scores.tensor, mask->tensor, 1.0f, 0.0f), scores.shape, GGML_TYPE_F32);
    auto context = matmul_f32(ctx, attn, v_heads);
    return modules::TransposeModule({{0, 2, 1, 3}, context.shape.rank}).build(ctx, context);
}

core::TensorValue build_attention(
    core::ModuleBuildContext & ctx,
    const core::TensorValue & input,
    const core::TensorValue & positions,
    const AttentionWeights & weights,
    const RoformerArchitectureConfig & config,
    const BranchShape & branch) {
    const auto * rotary_factors = weights.rotary_factors ? &*weights.rotary_factors : nullptr;
    const int heads = branch.heads;  // wangqi modified 2026-12-29
    const modules::LinearModule q_proj(binding::linear_config(config.dim, heads * config.dim_head, false));
    const modules::LinearModule k_proj(binding::linear_config(config.dim, heads * config.dim_head, false));
    const modules::LinearModule v_proj(binding::linear_config(config.dim, heads * config.dim_head, false));
    const modules::LinearModule gate_proj(binding::linear_config(config.dim, heads, true));
    const modules::LinearModule out_proj(binding::linear_config(heads * config.dim_head, config.dim, weights.out.bias.has_value()));

    auto x = build_reference_rms_norm(ctx, input, config.dim, weights.norm,
        ctx.backend_type == core::BackendType::Cuda && config.impl->cuda_strided_norm_and_residual);
    core::TensorValue q;
    core::TensorValue k;
    core::TensorValue v;
    core::TensorValue qk;
    core::TensorValue gates;
    const bool packed_qk_rope = ctx.backend_type == core::BackendType::Cuda &&
        config.impl->cuda_packed_qk_rope && config.fused_qkv;
    if (config.fused_qkv) {
        const int64_t inner = heads * config.dim_head;
        const modules::LinearModule qkv_proj(
            binding::linear_config(config.dim, 3 * inner + (weights.qkv_gates ? heads : 0), false));
        const auto & projection = weights.qkv_gates ? *weights.qkv_gates : weights.qkv;
        auto qkv = qkv_proj.build(ctx, x, binding::linear_data(ctx, projection.weight, projection.bias));
        if (weights.qkv_gates) {
            gates = modules::SliceModule({2, 3 * inner, heads}).build(ctx, qkv);
            gates = core::wrap_tensor(ggml_add(ctx.ggml, gates.tensor, weights.gates.bias->tensor), gates.shape, GGML_TYPE_F32);
        }
        v = modules::SliceModule({2, 2 * inner, inner}).build(ctx, qkv);
        if (packed_qk_rope) {
            qk = modules::SliceModule({2, 0, 2 * inner}).build(ctx, qkv);
        } else {
            q = modules::SliceModule({2, 0, inner}).build(ctx, qkv);
            k = modules::SliceModule({2, inner, inner}).build(ctx, qkv);
        }
    } else {
        q = q_proj.build(ctx, x, binding::linear_data(ctx, weights.q.weight, weights.q.bias));
        k = k_proj.build(ctx, x, binding::linear_data(ctx, weights.k.weight, weights.k.bias));
        v = v_proj.build(ctx, x, binding::linear_data(ctx, weights.v.weight, weights.v.bias));
    }
    if (!weights.qkv_gates) {
        gates = gate_proj.build(ctx, x, binding::linear_data(ctx, weights.gates.weight, weights.gates.bias));
    }

    v = reshape_heads(ctx, v, heads, config.dim_head);
    if (packed_qk_rope) {
        // Q and K have identical positions and RoPE parameters. Treat them
        // as twice as many heads, then split the result into strided views.
        qk = reshape_heads(ctx, qk, 2 * heads, config.dim_head);
        qk = modules::RoPEModule({config.dim_head, GGML_ROPE_TYPE_NORMAL, config.rope_theta, branch.position_scale})
            .build(ctx, qk, positions, rotary_factors);
        q = modules::SliceModule({2, 0, heads}).build(ctx, qk);
        k = modules::SliceModule({2, heads, heads}).build(ctx, qk);
    } else {
        q = reshape_heads(ctx, q, heads, config.dim_head);
        k = reshape_heads(ctx, k, heads, config.dim_head);
        q = modules::RoPEModule({config.dim_head, GGML_ROPE_TYPE_NORMAL, config.rope_theta, branch.position_scale}).build(ctx, q, positions, rotary_factors);
        k = modules::RoPEModule({config.dim_head, GGML_ROPE_TYPE_NORMAL, config.rope_theta, branch.position_scale}).build(ctx, k, positions, rotary_factors);
    }

    auto q_heads = modules::TransposeModule({{0, 2, 1, 3}, q.shape.rank}).build(ctx, q);
    auto k_heads = modules::TransposeModule({{0, 2, 1, 3}, k.shape.rank}).build(ctx, k);
    auto v_heads = modules::TransposeModule({{0, 2, 1, 3}, v.shape.rank}).build(ctx, v);
    auto attn = attention_from_heads(ctx, q_heads, k_heads, v_heads, config.dim_head, branch.mask);
    attn = ensure_contiguous(ctx, attn);

    auto gates_sigmoid = modules::SigmoidModule{}.build(ctx, gates);
    gates_sigmoid = core::reshape_tensor(
        ctx,
        ensure_contiguous(ctx, gates_sigmoid),
        core::TensorShape::from_dims({input.shape.dims[0], input.shape.dims[1], heads, 1}));
    attn = core::wrap_tensor(
        ggml_mul(ctx.ggml, attn.tensor, gates_sigmoid.tensor),
        attn.shape,
        GGML_TYPE_F32);
    attn = core::reshape_tensor(
        ctx,
        ensure_contiguous(ctx, attn),
        core::TensorShape::from_dims({input.shape.dims[0], input.shape.dims[1], heads * config.dim_head}));
    return out_proj.build(ctx, attn, binding::linear_data(ctx, weights.out.weight, weights.out.bias));
}

core::TensorValue build_feed_forward(
    core::ModuleBuildContext & ctx,
    const core::TensorValue & input,
    const FeedForwardWeights & weights,
    const RoformerArchitectureConfig & config,
    int64_t hidden_dim) {  // wangqi modified 2026-12-29
    const modules::LinearModule fc1(binding::linear_config(config.dim, hidden_dim, true));
    const modules::LinearModule fc2(binding::linear_config(hidden_dim, config.dim, true));

    auto x = build_reference_rms_norm(ctx, input, config.dim, weights.norm);
    x = fc1.build(ctx, x, binding::linear_data(ctx, weights.fc1.weight, weights.fc1.bias));
    x = modules::GeluModule({modules::GeluApproximation::ExactErf}).build(ctx, x);
    x = fc2.build(ctx, x, binding::linear_data(ctx, weights.fc2.weight, weights.fc2.bias));
    return x;
}

core::TensorValue build_transformer_branch(
    core::ModuleBuildContext & ctx,
    const core::TensorValue & input,
    const core::TensorValue & positions,
    const TransformerBranchWeights & weights,
    const RoformerArchitectureConfig & config,
    const BranchShape & branch) {  // wangqi modified 2026-12-29
    auto x = input;
    for (const auto & layer : weights.layers) {
        auto attention = build_attention(ctx, x, positions, layer.attention, config, branch);
        if (ctx.backend_type == core::BackendType::Cuda && config.impl->cuda_strided_norm_and_residual &&
            !ggml_is_contiguous(x.tensor)) {
            // The CUDA add kernel reads the permuted residual directly. The
            // generic Add module would first materialize another full copy.
            x = core::wrap_tensor(ggml_add(ctx.ggml, x.tensor, attention.tensor), x.shape, GGML_TYPE_F32);
        } else {
            x = modules::AddModule{}.build(ctx, x, attention);
        }
        x = modules::AddModule{}.build(ctx, x, build_feed_forward(ctx, x, layer.feed_forward, config, branch.ff_hidden));
    }
    if (config.transformer_output_norm) {
        return build_reference_rms_norm(ctx, x, config.dim, weights.norm);
    }
    return x;
}

core::TensorValue axial_branch_input(
    core::ModuleBuildContext & ctx,
    const core::TensorValue & input,
    const RoformerArchitectureConfig & config) {
    core::validate_rank_between(input, 4, 4, "RoFormer axial input");
    if (input.shape.dims[0] != 1) {
        throw std::runtime_error("RoFormer axial input requires a singleton leading dimension");
    }
    const auto shape = core::TensorShape::from_dims(
        {input.shape.dims[1], input.shape.dims[2], input.shape.dims[3]});
    if (ctx.backend_type == core::BackendType::Cuda && config.impl->cuda_strided_norm_and_residual) {
        // Remove only the singleton dimension; preserve the time/band strides.
        // CUDA RMSNorm materializes its normalized output in the required order,
        // and the residual add also accepts this view without a preceding copy.
        auto * t = input.tensor;
        auto * view = ggml_view_3d(ctx.ggml, t, t->ne[0], t->ne[1], t->ne[2], t->nb[1], t->nb[2], 0);
        return core::wrap_tensor(view, shape, input.type);
    }
    return core::reshape_tensor(ctx, ensure_contiguous(ctx, input), shape);
}

core::TensorValue build_band_split(
    core::ModuleBuildContext & ctx,
    const core::TensorValue & input,
    const MelBandWeights & weights,
    const RoformerArchitectureConfig & config) {
    std::vector<core::TensorValue> outputs;
    outputs.reserve(weights.band_split.size());
    int64_t offset = 0;
    for (size_t band = 0; band < weights.band_split.size(); ++band) {
        const int64_t dim_in = config.band_input_dims[band];
        auto band_input = modules::SliceModule({2, offset, dim_in}).build(ctx, input);
        // CUDA RMSNorm can also read a band's rows directly from the spectrum.
        band_input = build_reference_rms_norm(ctx, band_input, dim_in, weights.band_split[band].norm,
            ctx.backend_type == core::BackendType::Cuda && config.impl->cuda_strided_norm_and_residual);
        band_input = modules::LinearModule(binding::linear_config(dim_in, config.dim, true))
                         .build(ctx, band_input, binding::linear_data(ctx, weights.band_split[band].proj.weight, weights.band_split[band].proj.bias));
        band_input = core::reshape_tensor(
            ctx,
            ensure_contiguous(ctx, band_input),
            core::TensorShape::from_dims({input.shape.dims[0], input.shape.dims[1], 1, config.dim}));
        outputs.push_back(band_input);
        offset += dim_in;
    }

    while (outputs.size() > 1) {
        std::vector<core::TensorValue> next;
        next.reserve((outputs.size() + 1) / 2);
        for (size_t i = 0; i < outputs.size(); i += 2) {
            if (i + 1 < outputs.size()) {
                next.push_back(modules::ConcatModule({2}).build(ctx, outputs[i], outputs[i + 1]));
            } else {
                next.push_back(outputs[i]);
            }
        }
        outputs = std::move(next);
    }
    return outputs.front();
}

core::TensorValue build_mask_output(
    core::ModuleBuildContext & ctx,
    const core::TensorValue & input,
    const MaskWeights & weights,
    const RoformerArchitectureConfig & config) {
    core::TensorValue batched_hidden;
    if (weights.mask_first_batched.has_value()) {
        auto band_major = modules::TransposeModule({{0, 2, 1, 3}, input.shape.rank}).build(ctx, input);
        band_major = core::reshape_tensor(
            ctx, ensure_contiguous(ctx, band_major),
            core::TensorShape::from_dims({config.num_bands, input.shape.dims[1], config.dim}));
        const auto hidden_shape = core::TensorShape::from_dims({
            config.num_bands, input.shape.dims[1], config.mask_hidden});
        auto * projected = ggml_mul_mat(
            ctx.ggml, weights.mask_first_batched->weight.tensor, band_major.tensor);
        auto * biased = ggml_add(ctx.ggml, projected, weights.mask_first_batched->bias->tensor);
        batched_hidden = modules::TanhModule{}.build(
            ctx, core::wrap_tensor(biased, hidden_shape, GGML_TYPE_F32));
    }
    std::vector<core::TensorValue> outputs;
    outputs.reserve(config.band_input_dims.size());
    if (weights.mask_first_batched.has_value()) {
        for (const auto & group : weights.mask_groups) {
            auto group_input = modules::SliceModule({0, group.first_band, group.band_count})
                .build(ctx, batched_hidden);
            group_input = ensure_contiguous(ctx, group_input);
            const auto projected_shape = core::TensorShape::from_dims({
                group.band_count, input.shape.dims[1], group.output_dim});
            auto * projected = ggml_mul_mat(
                ctx.ggml, group.projection.weight.tensor, group_input.tensor);
            auto * biased = ggml_add(ctx.ggml, projected, group.projection.bias->tensor);
            auto grouped_output = modules::GLUModule{}.build(
                ctx, core::wrap_tensor(biased, projected_shape, GGML_TYPE_F32));
            grouped_output = modules::TransposeModule({{1, 0, 2, 3}, grouped_output.shape.rank})
                .build(ctx, grouped_output);
            grouped_output = core::reshape_tensor(ctx, ensure_contiguous(ctx, grouped_output),
                core::TensorShape::from_dims({1, input.shape.dims[1],
                    group.band_count * group.output_dim / 2}));
            outputs.push_back(grouped_output);
        }
    } else {
        for (size_t band = 0; band < weights.mask_bands.size(); ++band) {
            auto band_input = modules::SliceModule({2, static_cast<int64_t>(band), 1}).build(ctx, input);
            band_input = core::reshape_tensor(
                ctx, ensure_contiguous(ctx, band_input),
                core::TensorShape::from_dims({input.shape.dims[0], input.shape.dims[1], config.dim}));
            const auto & band_weights = weights.mask_bands[band];
            auto hidden = band_input;
            // The widths are those of the weights: the mask estimators and the split head // wangqi modified 2026-12-29
            const auto linear = [&](const LinearWeights & layer) {
                const auto & shape = layer.weight.shape;
                hidden = modules::LinearModule(
                             binding::linear_config(shape.dims[1], shape.dims[0], layer.bias.has_value()))
                             .build(ctx, hidden, binding::linear_data(ctx, layer.weight, layer.bias));
            };
            for (size_t layer = 0; layer < band_weights.layers.size(); ++layer) {
                const bool last = layer + 1 == band_weights.layers.size();
                if (layer == 1 && band_weights.middle_down) linear(*band_weights.middle_down);
                linear(band_weights.layers[layer]);
                if (!last) {
                    hidden = modules::TanhModule{}.build(ctx, hidden);
                }
            }
            hidden = modules::GLUModule{}.build(ctx, hidden);
            outputs.push_back(hidden);
        }
    }

    while (outputs.size() > 1) {
        std::vector<core::TensorValue> next;
        next.reserve((outputs.size() + 1) / 2);
        for (size_t i = 0; i < outputs.size(); i += 2) {
            if (i + 1 < outputs.size()) {
                next.push_back(modules::ConcatModule({2}).build(ctx, outputs[i], outputs[i + 1]));
            } else {
                next.push_back(outputs[i]);
            }
        }
        outputs = std::move(next);
    }
    return outputs.front();
}

int64_t reflect_index(int64_t index, int64_t length) {
    while (index < 0 || index >= length) {
        if (index < 0) {
            index = -index;
        } else {
            index = 2 * length - index - 2;
        }
    }
    return index;
}

std::vector<int32_t> make_positions(int64_t steps) {
    std::vector<int32_t> positions(static_cast<size_t>(steps), 0);
    for (int64_t i = 0; i < steps; ++i) {
        positions[static_cast<size_t>(i)] = static_cast<int32_t>(i);
    }
    return positions;
}

// Merged bands stand halfway between their two bands. ggml positions are integers, so these are doubled and the
// layer's position_scale is 0.5 // wangqi modified 2026-12-29
std::vector<int32_t> make_merged_band_positions(int64_t first, int64_t bands) {
    std::vector<int32_t> positions;
    for (int64_t band = 0; band < first; ++band) positions.push_back(static_cast<int32_t>(2 * band));
    for (int64_t band = first; band < bands; band += 2) positions.push_back(static_cast<int32_t>(2 * band + 1));
    return positions;
}

// 0 where |i - j| <= reach, else -inf // wangqi modified 2026-12-29
std::vector<float> make_window_mask(int64_t steps, int64_t reach) {
    std::vector<float> mask(static_cast<size_t>(steps * steps), -std::numeric_limits<float>::infinity());
    for (int64_t i = 0; i < steps; ++i) {
        const int64_t end = std::min(steps - 1, i + reach);
        for (int64_t j = std::max<int64_t>(0, i - reach); j <= end; ++j) {
            mask[static_cast<size_t>(i * steps + j)] = 0.0f;
        }
    }
    return mask;
}

struct GgmlContextDeleter {
    void operator()(ggml_context * ctx) const noexcept {
        if (ctx != nullptr) {
            ggml_free(ctx);
        }
    }
};

class FixedShapeGraph {
public:
    FixedShapeGraph(
        ggml_backend_t backend,
        int compute_threads,
        std::string log_prefix)
        : backend_(backend),
          compute_threads_(compute_threads),
          log_prefix_(std::move(log_prefix)) {
    }

    virtual ~FixedShapeGraph() {
        if (graph_ != nullptr) {
            engine::core::release_backend_graph_resources(backend_, graph_);
        }
        if (gallocr_ != nullptr) {
            ggml_gallocr_free(gallocr_);
        }
    }

    const std::vector<float> & run(const std::vector<float> & input_values) {
        if (static_cast<int64_t>(input_values.size()) != input_shape_.num_elements()) {
            throw std::runtime_error("roformer graph input size mismatch");
        }
        const auto upload_start = Clock::now();
        ggml_backend_tensor_set(input_, input_values.data(), 0, input_values.size() * sizeof(float));
        engine::debug::timing_log_scalar(
            log_prefix_ + ".graph.input_upload_ms",
            engine::debug::elapsed_ms(upload_start));
        core::set_backend_threads(backend_, compute_threads_);
        const auto compute_start = Clock::now();
        const ggml_status status = engine::core::compute_backend_graph(backend_, graph_);
        ggml_backend_synchronize(backend_);
        engine::debug::timing_log_scalar(
            log_prefix_ + ".graph.compute_ms",
            engine::debug::elapsed_ms(compute_start));
        if (status != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("roformer graph compute failed");
        }
        const auto read_start = Clock::now();
        output_host_.resize(static_cast<size_t>(output_shape_.num_elements()));
        ggml_backend_tensor_get(output_, output_host_.data(), 0, output_host_.size() * sizeof(float));
        engine::debug::timing_log_scalar(
            log_prefix_ + ".graph.output_read_ms",
            engine::debug::elapsed_ms(read_start));
        return output_host_;
    }

protected:
    void init_context(size_t arena_bytes) {
        ggml_init_params params{arena_bytes, nullptr, true};
        ctx_.reset(ggml_init(params));
        if (ctx_ == nullptr) {
            throw std::runtime_error("failed to initialize roformer ggml context");
        }
    }

    core::ModuleBuildContext make_build_context(core::ExecutionContext & execution_context, const char * name) {
        return core::ModuleBuildContext{
            ctx_.get(),
            name,
            execution_context.backend_type(),
        };
    }

    void finalize_graph(size_t max_nodes) {
        graph_ = ggml_new_graph_custom(ctx_.get(), max_nodes, false);
        ggml_build_forward_expand(graph_, output_);
        gallocr_ = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_));
        if (gallocr_ == nullptr || !ggml_gallocr_alloc_graph(gallocr_, graph_)) {
            throw std::runtime_error("failed to allocate roformer graph buffer");
        }
    }

    ggml_backend_t backend_ = nullptr;
    int compute_threads_ = 1;
    std::unique_ptr<ggml_context, GgmlContextDeleter> ctx_;
    core::TensorShape input_shape_;
    core::TensorShape output_shape_;
    ggml_tensor * input_ = nullptr;
    ggml_tensor * output_ = nullptr;
    ggml_cgraph * graph_ = nullptr;
    ggml_gallocr_t gallocr_ = nullptr;
    std::vector<float> output_host_;
    std::string log_prefix_;
};

class MelBandGraph final : public FixedShapeGraph {
public:
    MelBandGraph(
        std::shared_ptr<const RoformerAssets> assets,
        core::ExecutionContext & execution_context,
        assets_ns::TensorStorageType weight_storage_type)
        : FixedShapeGraph(
              execution_context.backend(),
              std::max(1, execution_context.config().threads),
              assets != nullptr ? assets->config.family() : std::string("roformer")) {
        if (assets == nullptr) {
            throw std::runtime_error("RoFormer graph requires assets");
        }
        const auto build_start = Clock::now();
        const auto & config = assets->config;
        weights_ = load_mel_band_weights(*assets, execution_context.backend(), execution_context.backend_type(), weight_storage_type);

        init_context(256ull * 1024ull * 1024ull);
        constants_ = std::make_unique<core::ConstantTensorCache>(
            backend_,
            compute_threads_,
            config.family() + ".constants",
            4ull * 1024ull * 1024ull);
        auto build_ctx = make_build_context(execution_context, config.family().c_str());
        constants_->begin_graph();
        input_shape_ = core::TensorShape::from_dims({1, config.chunk_frames, config.total_band_input_dim});
        // a split head adds one mask // wangqi modified 2026-12-29
        output_shape_ = core::TensorShape::from_dims({config.num_stems + (config.split_hidden > 0 ? 1 : 0), config.chunk_frames, config.total_band_input_dim});

        auto input = core::make_tensor(build_ctx, GGML_TYPE_F32, input_shape_);
        input_ = input.tensor;

        // layers on fewer frames and bands // wangqi modified 2026-12-29
        core::TensorValue x = build_band_split(build_ctx, input, weights_, config);
        for (size_t i = 0; i < weights_.layers.size(); ++i) {
            const auto & shape = config.layers[i];
            if (shape.pool == 1 && shape.merged_bands_from < 0) {
                x = build_layer(build_ctx, x, weights_.layers[i], shape, config);
                continue;
            }
            const int64_t first = shape.merged_bands_from;
            const auto restore = [&](core::TensorValue value) {
                if (first > 0) value = unmerge_bands(build_ctx, value, first);
                return unpool_axis(build_ctx, value, shape.pool, 1, config.chunk_frames);
            };
            auto coarse = pool_axis(build_ctx, x, shape.pool, 1);
            if (first > 0) coarse = merge_bands(build_ctx, coarse, first);
            coarse = ensure_contiguous(build_ctx, coarse);
            const auto out = build_layer(build_ctx, coarse, weights_.layers[i], shape, config);
            auto y = modules::AddModule{}.build(build_ctx, x, restore(subtract(build_ctx, out, coarse)));
            if (weights_.layers[i].detail) {
                const auto & map = *weights_.layers[i].detail;
                y = modules::AddModule{}.build(build_ctx, y,
                    modules::LinearModule(binding::linear_config(config.dim, config.dim, true)).build(
                        build_ctx, subtract(build_ctx, x, restore(coarse)),
                        binding::linear_data(build_ctx, map.weight, map.bias)));
            }
            x = ensure_contiguous(build_ctx, y);
        }

        if (config.has_final_norm) {
            x = build_reference_rms_norm(
                build_ctx, x, config.dim, weights_.final_norm);
        }
        // The mask heads can run on pooled frames too // wangqi modified 2026-12-29
        x = ensure_contiguous(build_ctx, pool_axis(build_ctx, x, config.mask_pool, 1));
        const auto mask_output = [&](const MaskWeights & mask) {
            return unpool_axis(
                build_ctx, build_mask_output(build_ctx, x, mask, config), config.mask_pool, 1, config.chunk_frames);
        };
        auto output = mask_output(weights_.masks.front());
        for (size_t stem = 1; stem < weights_.masks.size(); ++stem) {
            output = modules::ConcatModule({0}).build(build_ctx, output, mask_output(weights_.masks[stem]));
        }
        if (weights_.split) {
            output = modules::ConcatModule({0}).build(build_ctx, output, mask_output(*weights_.split));
        }
        output = ensure_contiguous(build_ctx, output);
        output_ = output.tensor;
        ggml_set_output(output_);
        constants_->finish_graph();
        constants_->ensure_uploaded();
        finalize_graph(131072);
        engine::debug::timing_log_scalar(
            config.family() + ".graph.build_ms",
            engine::debug::elapsed_ms(build_start));
        engine::debug::timing_log_scalar(
            config.family() + ".graph.rebuilt",
            true);
    }

private:
    // the layer body, taken out of the loop because pooled layers call it on their own size // wangqi modified 2026-12-29
    static core::TensorValue subtract(
        core::ModuleBuildContext & ctx, const core::TensorValue & lhs, const core::TensorValue & rhs) {
        return core::wrap_tensor(ggml_sub(ctx.ggml, lhs.tensor, rhs.tensor), lhs.shape, GGML_TYPE_F32);
    }

    // The time branch, then the band branch, on [1, frames, bands, dim] of any frame and band count.
    core::TensorValue build_layer(
        core::ModuleBuildContext & ctx,
        core::TensorValue x,
        const AxialTransformerWeights & layer,
        const RoformerLayerConfig & shape,
        const RoformerArchitectureConfig & config) {
        const int64_t frames = x.shape.dims[1];
        const int64_t bands = x.shape.dims[2];
        const bool merged = shape.merged_bands_from > 0;
        BranchShape time;
        time.heads = shape.time_heads;
        time.ff_hidden = shape.ff_hidden;
        if (shape.time_window > 0) time.mask = &window_mask(frames, std::max(1, shape.time_window / shape.pool));
        BranchShape band;
        band.heads = config.heads;
        band.ff_hidden = shape.ff_hidden;
        if (merged) band.position_scale = 0.5f;

        x = modules::TransposeModule({{0, 2, 1, 3}, x.shape.rank}).build(ctx, x);
        x = axial_branch_input(ctx, x, config);
        x = build_transformer_branch(ctx, x, time_positions(frames, shape.pool), layer.time_branch, config, time);
        x = core::reshape_tensor(
            ctx, ensure_contiguous(ctx, x), core::TensorShape::from_dims({1, bands, frames, config.dim}));
        x = modules::TransposeModule({{0, 2, 1, 3}, x.shape.rank}).build(ctx, x);
        if (layer.band_map) {
            x = ensure_contiguous(ctx, x);
            const auto change = modules::LinearModule(binding::linear_config(config.dim, config.dim, true))
                .build(ctx, x, binding::linear_data(ctx, layer.band_map->weight, layer.band_map->bias));
            return ensure_contiguous(ctx, modules::AddModule{}.build(ctx, x, change));
        }
        x = axial_branch_input(ctx, x, config);
        x = build_transformer_branch(
            ctx, x, band_positions(config.num_bands, shape.merged_bands_from), layer.freq_branch, config, band);
        x = core::reshape_tensor(
            ctx, ensure_contiguous(ctx, x), core::TensorShape::from_dims({1, frames, bands, config.dim}));
        return ensure_contiguous(ctx, x);
    }

    const core::TensorValue & add_positions(
        std::map<int64_t, core::TensorValue> & cache, int64_t key, const std::vector<int32_t> & values) {
        return cache.emplace(key, constants_->make_tensor(
            core::TensorShape::from_dims({static_cast<int64_t>(values.size())}),
            GGML_TYPE_I32, values.data(), values.size() * sizeof(int32_t))).first->second;
    }

    // A pooled frame stands where its first frame stands. The frame count follows from the pool.
    const core::TensorValue & time_positions(int64_t frames, int pool) {
        if (const auto it = time_positions_.find(pool); it != time_positions_.end()) return it->second;
        auto positions = make_positions(frames);
        for (auto & position : positions) position *= pool;
        return add_positions(time_positions_, pool, positions);
    }

    const core::TensorValue & band_positions(int64_t bands, int merged_from) {
        if (const auto it = band_positions_.find(merged_from); it != band_positions_.end()) return it->second;
        return add_positions(band_positions_, merged_from,
            merged_from > 0 ? make_merged_band_positions(merged_from, bands) : make_positions(bands));
    }

    const core::TensorValue & window_mask(int64_t frames, int reach) {
        const auto key = std::make_pair(frames, reach);
        if (const auto it = window_masks_.find(key); it != window_masks_.end()) return it->second;
        const auto values = make_window_mask(frames, reach);
        return window_masks_.emplace(key, constants_->make_tensor(
            core::TensorShape::from_dims({frames, frames}),
            GGML_TYPE_F32, values.data(), values.size() * sizeof(float))).first->second;
    }

    MelBandWeights weights_;
    std::unique_ptr<core::ConstantTensorCache> constants_;
    std::map<int64_t, core::TensorValue> time_positions_;
    std::map<int64_t, core::TensorValue> band_positions_;
    std::map<std::pair<int64_t, int>, core::TensorValue> window_masks_;
};

std::vector<float> build_band_features(
    const engine::audio::AudioTensor & stft,
    const RoformerArchitectureConfig & config) {
    if (stft.shape.size() != 4) {
        throw std::runtime_error("RoFormer STFT tensor must be rank-4");
    }
    const int64_t channels = stft.shape[0];
    const int64_t freq_bins = stft.shape[1];
    const int64_t frames = stft.shape[2];
    if (channels != config.channels || freq_bins != config.stft_freq_bins || frames != config.chunk_frames || stft.shape[3] != 2) {
        throw std::runtime_error("RoFormer STFT tensor shape mismatch");
    }
    std::vector<float> features(static_cast<size_t>(frames * config.total_band_input_dim), 0.0f);
    const int64_t merged = static_cast<int64_t>(config.merged_freq_indices.size());
#ifdef _OPENMP
    #pragma omp parallel for collapse(2) if(frames * merged >= 4096)
#endif
    for (int64_t t = 0; t < frames; ++t) {
        for (int64_t m = 0; m < merged; ++m) {
            const int64_t merged_index = config.merged_freq_indices[static_cast<size_t>(m)];
            const int64_t channel = merged_index % config.channels;
            const int64_t freq = merged_index / config.channels;
            const size_t stft_base = static_cast<size_t>((((channel * freq_bins) + freq) * frames + t) * 2);
            const size_t dst = static_cast<size_t>(t * config.total_band_input_dim + m * 2);
            features[dst] = stft.values[stft_base];
            features[dst + 1] = stft.values[stft_base + 1];
        }
    }
    return features;
}

// One mask per bin and channel: the mean over the bands that share the bin. Split from apply_mask_to_stft, because a
// split head combines two of them first // wangqi modified 2026-12-29
std::vector<float> average_mask(
    const float * raw_masks,
    const RoformerArchitectureConfig & config) {
    const int64_t channels = config.channels;
    const int64_t freq_bins = config.stft_freq_bins;
    const int64_t frames = config.chunk_frames;
    std::vector<float> averaged_masks(static_cast<size_t>(channels * freq_bins * frames * 2), 0.0f);
    const int64_t merged = static_cast<int64_t>(config.merged_freq_indices.size());

#ifdef _OPENMP
    #pragma omp parallel for if(merged * frames >= 4096)
#endif
    for (int64_t m = 0; m < merged; ++m) {
        const int64_t merged_index = config.merged_freq_indices[static_cast<size_t>(m)];
        for (int64_t t = 0; t < frames; ++t) {
            const size_t src = static_cast<size_t>(t * config.total_band_input_dim + m * 2);
            const size_t dst = static_cast<size_t>(((merged_index * frames) + t) * 2);
            averaged_masks[dst] += raw_masks[src];
            averaged_masks[dst + 1] += raw_masks[src + 1];
        }
    }

#ifdef _OPENMP
    #pragma omp parallel for if(channels * freq_bins >= 512)
#endif
    for (int64_t merged_index = 0; merged_index < channels * freq_bins; ++merged_index) {
        const float denom = static_cast<float>(std::max<int64_t>(1, config.merged_band_counts[static_cast<size_t>(merged_index)]));
        for (int64_t t = 0; t < frames; ++t) {
            const size_t base = static_cast<size_t>(((merged_index * frames) + t) * 2);
            averaged_masks[base] /= denom;
            averaged_masks[base + 1] /= denom;
        }
    }

    return averaged_masks;
}

// apply half of the old apply_masks_to_stft // wangqi modified 2026-12-29
std::vector<float> apply_mask_to_stft(
    const std::vector<float> & averaged_masks,
    const engine::audio::AudioTensor & stft,
    const RoformerArchitectureConfig & config) {
    const int64_t channels = config.channels;
    const int64_t freq_bins = config.stft_freq_bins;
    const int64_t frames = config.chunk_frames;
    std::vector<float> modulated = stft.values;
#ifdef _OPENMP
    #pragma omp parallel for collapse(2) if(channels * freq_bins >= 512)
#endif
    for (int ch = 0; ch < channels; ++ch) {
        for (int64_t freq = 0; freq < freq_bins; ++freq) {
            const int64_t merged_index = freq * channels + ch;
            for (int64_t t = 0; t < frames; ++t) {
                const size_t base = static_cast<size_t>((((ch * freq_bins) + freq) * frames + t) * 2);
                const size_t mask_base = static_cast<size_t>(((merged_index * frames) + t) * 2);
                const float a = stft.values[base];
                const float b = stft.values[base + 1];
                const float c = averaged_masks[mask_base];
                const float d = averaged_masks[mask_base + 1];
                modulated[base] = a * c - b * d;
                modulated[base + 1] = a * d + b * c;
            }
        }
    }
    return modulated;
}

engine::audio::AudioTensor compute_roformer_stft(
    const std::vector<float> & waveform,
    const std::vector<float> & window,
    int64_t channels,
    int64_t samples,
    const engine::audio::STFTConfig & config,
    size_t threads) {
    if (static_cast<int64_t>(waveform.size()) != channels * samples ||
        static_cast<int64_t>(window.size()) != config.win_length) {
        throw std::runtime_error("RoFormer local STFT input size mismatch");
    }
    const int64_t pad = config.center ? config.n_fft / 2 : 0;
    const int64_t frames = 1 + (samples + 2 * pad - config.n_fft) / config.hop_length;
    const int64_t freq_bins = (config.n_fft / 2) + 1;
    const int64_t window_offset = (config.n_fft - config.win_length) / 2;

    std::vector<float> framed(static_cast<size_t>(channels * config.n_fft * frames), 0.0f);
#ifdef _OPENMP
    #pragma omp parallel for if(channels * frames >= 8)
#endif
    for (int64_t ch = 0; ch < channels; ++ch) {
        const float * signal = waveform.data() + static_cast<size_t>(ch * samples);
        for (int64_t frame_index = 0; frame_index < frames; ++frame_index) {
            const int64_t start = frame_index * config.hop_length - pad;
            for (int64_t i = 0; i < config.win_length; ++i) {
                const int64_t sample_index = start + window_offset + i;
                float sample = 0.0f;
                if (sample_index >= 0 && sample_index < samples) {
                    sample = signal[sample_index];
                } else if (config.pad_mode == engine::audio::STFTPadMode::Reflect) {
                    sample = signal[reflect_index(sample_index, samples)];
                }
                framed[static_cast<size_t>(((ch * config.n_fft) + (window_offset + i)) * frames + frame_index)] =
                    sample * window[static_cast<size_t>(i)];
            }
        }
    }

    engine::audio::TensorShape input_shape{
        static_cast<size_t>(channels),
        static_cast<size_t>(config.n_fft),
        static_cast<size_t>(frames),
    };
    engine::audio::TensorStrideBytes input_strides{
        static_cast<std::ptrdiff_t>(config.n_fft * frames * static_cast<int64_t>(sizeof(float))),
        static_cast<std::ptrdiff_t>(frames * static_cast<int64_t>(sizeof(float))),
        static_cast<std::ptrdiff_t>(sizeof(float)),
    };
    engine::audio::TensorStrideBytes output_strides{
        static_cast<std::ptrdiff_t>(freq_bins * frames * static_cast<int64_t>(sizeof(std::complex<float>))),
        static_cast<std::ptrdiff_t>(frames * static_cast<int64_t>(sizeof(std::complex<float>))),
        static_cast<std::ptrdiff_t>(sizeof(std::complex<float>)),
    };

    std::vector<std::complex<float>> spectrum(
        static_cast<size_t>(channels * freq_bins * frames),
        std::complex<float>(0.0f, 0.0f));
    engine::audio::real_fft_forward(
        input_shape,
        input_strides,
        output_strides,
        1,
        framed.data(),
        spectrum.data(),
        1.0f,
        threads);

    engine::audio::AudioTensor result;
    result.shape = {channels, freq_bins, frames, 2};
    result.values.assign(static_cast<size_t>(channels * freq_bins * frames * 2), 0.0f);
#ifdef _OPENMP
    #pragma omp parallel for collapse(2) if(channels * freq_bins >= 512)
#endif
    for (int64_t ch = 0; ch < channels; ++ch) {
        for (int64_t freq = 0; freq < freq_bins; ++freq) {
            for (int64_t t = 0; t < frames; ++t) {
                const auto value = spectrum[static_cast<size_t>(((ch * freq_bins) + freq) * frames + t)];
                const size_t base = static_cast<size_t>((((ch * freq_bins) + freq) * frames + t) * 2);
                result.values[base] = value.real();
                result.values[base + 1] = value.imag();
            }
        }
    }
    return result;
}

engine::audio::AudioTensor compute_roformer_istft(
    const std::vector<float> & complex_spec,
    const std::vector<float> & window,
    int64_t channels,
    int64_t freq_bins,
    int64_t frames,
    int64_t samples,
    const engine::audio::STFTConfig & config,
    size_t threads) {
    if (static_cast<int64_t>(complex_spec.size()) != channels * freq_bins * frames * 2 ||
        static_cast<int64_t>(window.size()) != config.win_length) {
        throw std::runtime_error("RoFormer local ISTFT input size mismatch");
    }

    std::vector<std::complex<float>> spectrum(
        static_cast<size_t>(channels * freq_bins * frames),
        std::complex<float>(0.0f, 0.0f));
#ifdef _OPENMP
    #pragma omp parallel for collapse(2) if(channels * freq_bins >= 512)
#endif
    for (int64_t ch = 0; ch < channels; ++ch) {
        for (int64_t freq = 0; freq < freq_bins; ++freq) {
            for (int64_t frame_index = 0; frame_index < frames; ++frame_index) {
                const size_t src = static_cast<size_t>((((ch * freq_bins) + freq) * frames + frame_index) * 2);
                spectrum[static_cast<size_t>(((ch * freq_bins) + freq) * frames + frame_index)] = {
                    complex_spec[src],
                    complex_spec[src + 1],
                };
            }
        }
    }

    engine::audio::TensorShape output_shape{
        static_cast<size_t>(channels),
        static_cast<size_t>(config.n_fft),
        static_cast<size_t>(frames),
    };
    engine::audio::TensorStrideBytes input_strides{
        static_cast<std::ptrdiff_t>(freq_bins * frames * static_cast<int64_t>(sizeof(std::complex<float>))),
        static_cast<std::ptrdiff_t>(frames * static_cast<int64_t>(sizeof(std::complex<float>))),
        static_cast<std::ptrdiff_t>(sizeof(std::complex<float>)),
    };
    engine::audio::TensorStrideBytes output_strides{
        static_cast<std::ptrdiff_t>(config.n_fft * frames * static_cast<int64_t>(sizeof(float))),
        static_cast<std::ptrdiff_t>(frames * static_cast<int64_t>(sizeof(float))),
        static_cast<std::ptrdiff_t>(sizeof(float)),
    };

    std::vector<float> framed(static_cast<size_t>(channels * config.n_fft * frames), 0.0f);
    engine::audio::real_fft_inverse(
        output_shape,
        input_strides,
        output_strides,
        1,
        spectrum.data(),
        framed.data(),
        1.0f / static_cast<float>(config.n_fft),
        threads);

    const int64_t pad = config.center ? config.n_fft / 2 : 0;
    const int64_t padded_samples = samples + 2 * pad;
    const int64_t usable_window = std::min<int64_t>(config.win_length, config.n_fft);
    const int64_t window_offset = (config.n_fft - config.win_length) / 2;
    std::vector<float> window_sq(static_cast<size_t>(usable_window), 0.0f);
#ifdef _OPENMP
    #pragma omp parallel for if(usable_window >= 256)
#endif
    for (int64_t i = 0; i < usable_window; ++i) {
        const float w = window[static_cast<size_t>(i)];
        window_sq[static_cast<size_t>(i)] = w * w;
    }

    std::vector<float> accum(static_cast<size_t>(channels * padded_samples), 0.0f);
    std::vector<float> window_sums(static_cast<size_t>(channels * padded_samples), 0.0f);
#ifdef _OPENMP
    #pragma omp parallel for if(channels >= 2)
#endif
    for (int64_t ch = 0; ch < channels; ++ch) {
        for (int64_t frame_index = 0; frame_index < frames; ++frame_index) {
            const int64_t start = frame_index * config.hop_length;
            const float * frame = framed.data() + static_cast<size_t>((ch * config.n_fft) * frames + frame_index);
            float * accum_row = accum.data() + static_cast<size_t>(ch * padded_samples + start);
            float * window_row = window_sums.data() + static_cast<size_t>(ch * padded_samples + start);
            for (int64_t n = 0; n < usable_window; ++n) {
                const float sample = frame[static_cast<size_t>((window_offset + n) * frames)];
                accum_row[n] += sample * window[static_cast<size_t>(n)];
                window_row[n] += window_sq[static_cast<size_t>(n)];
            }
        }
    }

    engine::audio::AudioTensor result;
    result.shape = {channels, samples};
    result.values.assign(static_cast<size_t>(channels * samples), 0.0f);
#ifdef _OPENMP
    #pragma omp parallel for if(channels >= 2)
#endif
    for (int64_t ch = 0; ch < channels; ++ch) {
        for (int64_t i = 0; i < samples; ++i) {
            const size_t padded_index = static_cast<size_t>(ch * padded_samples + i + pad);
            const float denom = window_sums[padded_index] > 1.0e-8f ? window_sums[padded_index] : 1.0f;
            result.values[static_cast<size_t>(ch * samples + i)] = accum[padded_index] / denom;
        }
    }
    return result;
}

struct PreparedChunk {
    engine::audio::AudioTensor stft;
    std::vector<float> features;
};

PreparedChunk prepare_runtime_chunk(
    const std::vector<float> & chunk_planar,
    const RoformerArchitectureConfig & config,
    size_t fft_threads) {
    const std::string log_prefix = config.family() + ".";
    const engine::audio::STFTConfig stft_config{
        config.n_fft,
        config.hop_length,
        config.win_length,
        true,
        engine::audio::STFTPadMode::Reflect,
        engine::audio::STFTFamily::Kokoro,
    };
    const auto & window = engine::audio::get_cached_stft_window(stft_config);
    const auto stft_start = Clock::now();
    auto stft = compute_roformer_stft(
        chunk_planar,
        window,
        config.channels,
        config.chunk_size,
        stft_config,
        fft_threads);
    engine::debug::timing_log_scalar(
        log_prefix + "stft_ms",
        engine::debug::elapsed_ms(stft_start));
    const auto feature_start = Clock::now();
    auto features = build_band_features(stft, config);
    engine::debug::timing_log_scalar(
        log_prefix + "feature_build_ms",
        engine::debug::elapsed_ms(feature_start));
    return {std::move(stft), std::move(features)};
}

const std::vector<float> & run_runtime_graph(
    MelBandGraph & graph,
    const std::vector<float> & features,
    const RoformerArchitectureConfig & config) {
    const auto graph_start = Clock::now();
    const auto & masks = graph.run(features);
    engine::debug::timing_log_scalar(
        config.family() + ".graph.total_ms",
        engine::debug::elapsed_ms(graph_start));
    return masks;
}

void finish_runtime_chunk(
    const std::vector<float> & raw_masks,
    const PreparedChunk & prepared,
    const RoformerArchitectureConfig & config,
    size_t fft_threads,
    std::vector<float> & output_planar) {
    const std::string log_prefix = config.family() + ".";
    const engine::audio::STFTConfig stft_config{config.n_fft, config.hop_length, config.win_length,
        true, engine::audio::STFTPadMode::Reflect, engine::audio::STFTFamily::Kokoro};
    const auto & window = engine::audio::get_cached_stft_window(stft_config);
    const auto & stft = prepared.stft;
    const auto mask_start = Clock::now();
    const auto mask_samples = static_cast<size_t>(config.chunk_frames) * config.total_band_input_dim;
    auto mask = average_mask(raw_masks.data(), config);
    // vocals = input * V and backing = vocals * B, so the lead, vocals - backing, is input * V * (1 - B)
    // wangqi modified 2026-12-29
    if (config.split_hidden > 0) {
        const auto backing = average_mask(raw_masks.data() + mask_samples, config);
        for (size_t i = 0; i < mask.size(); i += 2) {
            const float a = mask[i];
            const float b = mask[i + 1];
            const float c = 1.0f - backing[i];
            const float d = -backing[i + 1];
            mask[i] = a * c - b * d;
            mask[i + 1] = a * d + b * c;
        }
    }
    auto masked = apply_mask_to_stft(mask, stft, config);
    const auto spectrum_samples = masked.size();
    masked.resize(static_cast<size_t>(config.num_stems) * spectrum_samples);
    for (int stem = 1; stem < config.num_stems; ++stem) {
        auto stem_spectrum = apply_mask_to_stft(
            average_mask(raw_masks.data() + static_cast<size_t>(stem) * mask_samples, config), stft, config);
        std::copy(stem_spectrum.begin(), stem_spectrum.end(),
            masked.begin() + static_cast<size_t>(stem) * spectrum_samples);
    }
    engine::debug::timing_log_scalar(
        log_prefix + "mask_apply_ms",
        engine::debug::elapsed_ms(mask_start));
    const auto istft_start = Clock::now();
    // Fold stems into channels for one batched inverse transform, as upstream
    // does with (batch, stem, channel). Each lane retains its own overlap sum.
    const int output_channels = config.channels * config.num_stems;
    auto separated = compute_roformer_istft(
        masked,
        window,
        output_channels,
        config.stft_freq_bins,
        config.chunk_frames,
        config.chunk_size,
        stft_config,
        fft_threads);
    engine::debug::timing_log_scalar(
        log_prefix + "istft_ms",
        engine::debug::elapsed_ms(istft_start));
    if (separated.shape.size() != 2 || separated.shape[0] != output_channels || separated.shape[1] != config.chunk_size) {
        throw std::runtime_error("RoFormer ISTFT returned an unexpected waveform shape");
    }
    output_planar = std::move(separated.values);
}

}  // namespace
class RoformerRuntime::Impl {
public:
    bool pipeline = false;
    std::unique_ptr<MelBandGraph> mel_graph;
    std::vector<float> chunk_output_planar;
};

RoformerRuntime::RoformerRuntime(
    std::shared_ptr<const RoformerAssets> assets,
    core::ExecutionContext & execution_context,
    assets::TensorStorageType weight_storage_type)
    : assets_(std::move(assets)),
      impl_(std::make_unique<Impl>()) {
    if (assets_ == nullptr) {
        throw std::runtime_error("RoFormer runtime requires assets");
    }
    validate_roformer_weight_storage_type(weight_storage_type);
    fft_threads_ = std::max<size_t>(1, static_cast<size_t>(execution_context.config().threads));
    impl_->pipeline = execution_context.backend_type() == core::BackendType::Cuda;
    impl_->mel_graph = std::make_unique<MelBandGraph>(assets_, execution_context, weight_storage_type);
}

RoformerRuntime::~RoformerRuntime() = default;

const RoformerArchitectureConfig & RoformerRuntime::config() const noexcept {
    return assets_->config;
}

const std::vector<float> & RoformerRuntime::separate_chunk(const std::vector<float> & chunk_planar) {
    if (impl_->mel_graph == nullptr) {
        throw std::runtime_error("mel_band_roformer graph is not initialized");
    }
    auto prepared = prepare_runtime_chunk(chunk_planar, assets_->config, fft_threads_);
    finish_runtime_chunk(
        run_runtime_graph(*impl_->mel_graph, prepared.features, assets_->config),
        prepared,
        assets_->config,
        fft_threads_,
        impl_->chunk_output_planar);
    return impl_->chunk_output_planar;
}

void RoformerRuntime::process_chunks(size_t count,
        const std::function<void(size_t, std::vector<float> &)> & source,
        const std::function<void(size_t, const std::vector<float> &)> & sink) {
    const auto samples = static_cast<size_t>(config().channels * config().chunk_size);
    if (!impl_->pipeline || count < 2) {
        std::vector<float> chunk(samples);
        for (size_t i = 0; i < count; ++i) {
            // progress and cancel between chunks // wangqi modified 2026-12-28
            runtime::RunControl::checkpoint("separate", static_cast<int64_t>(i), static_cast<int64_t>(count));
            source(i, chunk);
            sink(i, separate_chunk(chunk));
        }
        return;
    }
    // CPU preparation and reconstruction overlap GPU inference. Backend calls
    // and ordered overlap-add remain on the caller. Futures own their inputs
    // and join on exception before request buffers can leave scope.
    const auto launch = [&](size_t index) {
        return std::async(std::launch::async, [&, index] {
#ifdef _OPENMP
            omp_set_num_threads(static_cast<int>(fft_threads_));
#endif
            std::vector<float> chunk(samples);
            source(index, chunk);
            return prepare_runtime_chunk(chunk, assets_->config, fft_threads_);
        });
    };
    auto pending = launch(0);
    std::future<std::vector<float>> reconstructed;
    for (size_t i = 0; i < count; ++i) {
        // progress and cancel between chunks, on the calling thread (the scope is thread local); the pending
        // futures join when this throws // wangqi modified 2026-12-28
        runtime::RunControl::checkpoint("separate", static_cast<int64_t>(i), static_cast<int64_t>(count));
        auto prepared = pending.get();
        if (i + 1 < count) pending = launch(i + 1);
        // Copy the reusable graph output before the next inference overwrites it.
        auto masks = run_runtime_graph(*impl_->mel_graph, prepared.features, assets_->config);
        if (reconstructed.valid()) sink(i - 1, reconstructed.get());
        reconstructed = std::async(std::launch::async,
            [this, prepared = std::move(prepared), masks = std::move(masks)] {
#ifdef _OPENMP
                omp_set_num_threads(static_cast<int>(fft_threads_));
#endif
                std::vector<float> output;
                finish_runtime_chunk(masks, prepared, assets_->config, fft_threads_, output);
                return output;
            });
    }
    sink(count - 1, reconstructed.get());
}

}  // namespace engine::models::roformer
