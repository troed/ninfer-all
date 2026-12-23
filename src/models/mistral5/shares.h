#pragma once

// Dense tensor-parallel planning for the Mistral 5 text core. Everything here is CPU-only so
// the loader, executor and their tests share one definition of the shares and state layout.

#include "core/tensor_split.h"
#include "models/mistral5/weights.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::models::mistral5 {

// A dense-parallel call handles at most this many token rows; longer calls stay whole on rank 0.
inline constexpr int kDenseTokens = 64;
// The output head is projected divided only for calls of at most this many token rows.
inline constexpr int kHeadGatherRows = 8;

// One rank's contiguous ranges of each divided dimension. Ends are exclusive.
struct TensorShare {
    int gdn_begin, gdn_end, query_begin, query_end, shared_begin, shared_end, dense_begin,
        dense_end, head_begin, head_end;
};

// Allowed inner ends of each divided dimension as stored weight boundaries: GDN key-head
// positions, query-head positions, shared MLP rows, dense MLP rows and output-head rows.
// GDN ends must be multiples of four key heads (the 256-column projection block) and shared and
// dense MLP ends multiples of 256 rows.
struct ShareCandidates {
    std::vector<std::uint64_t> gdn, query, shared, dense, head;
};

// Per-rank shares of GDN key heads (G::heads), query heads (G::query_heads), shared MLP rows
// (G::width), dense MLP rows (G::mlp) and output-head rows (vocab), in the weights' proportions.
// Requires at least two ranks; throws std::invalid_argument for weights that are not positive and
// finite, too few candidate positions for the ranks, or GDN/MLP candidate ends that break kernel
// geometry.
template <class G>
[[nodiscard]] std::vector<TensorShare> plan_tensor_shares(const ShareCandidates& candidates,
                                                          std::span<const double> weights) {
    if (weights.size() < 2) {
        throw std::invalid_argument("dense tensor parallelism needs at least two ranks");
    }
    const auto require_unit = [](const std::vector<std::uint64_t>& ends, std::uint64_t unit,
                                 const char* what) {
        for (const auto end : ends) {
            if (end % unit != 0) {
                throw std::invalid_argument(std::string(what) + " share end " +
                                            std::to_string(end) + " is not a multiple of " +
                                            std::to_string(unit));
            }
        }
    };
    require_unit(candidates.gdn, 4, "GDN");
    require_unit(candidates.shared, 256, "shared MLP");
    require_unit(candidates.dense, 256, "dense MLP");
    const auto gdn =
        split_shares(static_cast<std::uint64_t>(G::heads), candidates.gdn, weights);
    const auto query =
        split_shares(static_cast<std::uint64_t>(G::query_heads), candidates.query, weights);
    const auto shared =
        split_shares(static_cast<std::uint64_t>(G::width), candidates.shared, weights);
    const auto dense =
        split_shares(static_cast<std::uint64_t>(G::mlp), candidates.dense, weights);
    const auto head = split_shares(static_cast<std::uint64_t>(vocab), candidates.head, weights);
    std::vector<TensorShare> out(weights.size());
    for (std::size_t rank = 0; rank < weights.size(); ++rank) {
        out[rank] = {static_cast<int>(gdn[rank]),    static_cast<int>(gdn[rank + 1]),
                     static_cast<int>(query[rank]),  static_cast<int>(query[rank + 1]),
                     static_cast<int>(shared[rank]), static_cast<int>(shared[rank + 1]),
                     static_cast<int>(dense[rank]),  static_cast<int>(dense[rank + 1]),
                     static_cast<int>(head[rank]),   static_cast<int>(head[rank + 1])};
    }
    return out;
}

// Bytes of one layer's recurrent FP32 state: heads * value * key floats.
constexpr std::size_t gdn_state_bytes(int heads) {
    return static_cast<std::size_t>(heads) * value * key * sizeof(float);
}

// BF16 elements of one layer's convolution history: three rows each of q ([heads][key] per row),
// k ([3 * heads][key] per row) and v ([3 * heads][value] per row).
constexpr std::size_t gdn_history_values(int heads) {
    const auto h = static_cast<std::size_t>(heads);
    return 3 * (h * key + 3 * h * (key + value));
}

// Bytes of one layer's state followed by its BF16 convolution history. Passing a rank's own head
// count gives its compact layer layout; passing the layer's total gives the full layout.
constexpr std::size_t gdn_layer_bytes(int heads) {
    return gdn_state_bytes(heads) + gdn_history_values(heads) * 2;
}

// One copy between a rank's compact GDN layer layout and a full-layer layout.
struct SliceCopy {
    std::size_t compact = 0, full = 0, bytes = 0;
};

// The ten copies that gather or scatter the compact GDN layer state and convolution history of
// heads [first, first + count) of a layer with `heads`: one contiguous state run and three rows
// each of the q, k and v convolution segments.
inline std::array<SliceCopy, 10> gdn_slice_copies(int heads, int first, int count) {
    if (heads <= 0 || first < 0 || count < 0 || first + count > heads) {
        throw std::invalid_argument("GDN head slice must lie inside the layer's heads");
    }
    std::array<SliceCopy, 10> out{};
    const std::size_t state_per_head = std::size_t(value) * key * sizeof(float);
    out[0] = {0, std::size_t(first) * state_per_head, std::size_t(count) * state_per_head};
    const std::size_t per_head[3] = {std::size_t(key), 3 * std::size_t(key),
                                     3 * std::size_t(value)};
    std::size_t full_cursor    = gdn_state_bytes(heads);
    std::size_t compact_cursor = gdn_state_bytes(count);
    for (int segment = 0; segment < 3; ++segment) {
        const std::size_t full_width  = std::size_t(heads) * per_head[segment];
        const std::size_t local_width = std::size_t(count) * per_head[segment];
        for (int row = 0; row < 3; ++row) {
            out[1 + segment * 3 + row] = {
                compact_cursor + std::size_t(row) * local_width * 2,
                full_cursor + std::size_t(row) * full_width * 2 +
                    std::size_t(first) * per_head[segment] * 2,
                local_width * 2};
        }
        full_cursor += 3 * full_width * 2;
        compact_cursor += 3 * local_width * 2;
    }
    return out;
}

// A participating device's dense tensor-parallel identity: replicated arithmetic needs one GPU
// model and compute capability, so mixed devices are refused before loading.
struct DenseDevice {
    std::string name;
    int compute_capability = 0;
};

// True when every device shares device 0's name and compute capability (always true for one
// device). On the first mismatch writes a description to `why`, when given, and returns false.
inline bool dense_devices_compatible(std::span<const DenseDevice> devices,
                                     std::string* why = nullptr) {
    if (devices.size() <= 1) { return true; }
    const DenseDevice& reference = devices.front();
    for (std::size_t i = 1; i < devices.size(); ++i) {
        const DenseDevice& device = devices[i];
        if (device.name == reference.name &&
            device.compute_capability == reference.compute_capability) {
            continue;
        }
        if (why != nullptr) {
            *why = "dense tensor parallelism requires one GPU model and compute capability: device " +
                   std::to_string(i) + " (" + device.name + ", compute capability " +
                   std::to_string(device.compute_capability) + ") differs from device 0 (" +
                   reference.name + ", compute capability " +
                   std::to_string(reference.compute_capability) + ")";
        }
        return false;
    }
    return true;
}

} // namespace ninfer::models::mistral5
