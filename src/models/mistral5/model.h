#pragma once

#include "core/weight.h"
#include "models/mistral5/shares.h"
#include "models/mistral5/weights.h"
#include "models/expert_banks.h"
#include "models/expert_parallel.h"
#include "models/expert_profile.h"
#include "models/qwen3_5/model.h"
#include "models/qwen3_5/frontend/resources.h"
#include "ninfer/model_enums.h"

#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::models::mistral5 {

struct Model {
    artifact::MaterializedArtifact backing;
    qwen3_5::FrontendResources frontend;
    qwen3_5::InstanceInfo identity;
    ExpertResidency placement{};
    std::vector<std::filesystem::path> files;
    Weight embedding{}, readout{}, norm{};
    Matrix head{};
    // Flash's geometry (weights.h), Nano's otherwise.
    bool flash = false;
    bool coded = false; // some matrix is encoded (Matrix::encoded)
    // Values of the largest encoded matrix but the head, which a wide call decodes whole.
    std::int64_t coded_values = 0;

    struct Vision {
        struct Block {
            Matrix q{}, k{}, v{}, out{}, gate{}, up{}, down{};
            Weight attention_norm{}, ffn_norm{};
        };

        Matrix patch{}, merge{}, input{}, output{};
        Weight pre{}, norm{};
        Block blocks[30]{};
        // --vision-residency overlay: the blocks' matrices stay in pinned host memory and pass
        // through two device slots as the tower runs; their norms and the other matrices stay on
        // the device.
        bool streamed = false;
    };

    std::optional<Vision> vision;

    struct Drafter {
        Layer layer;
        Weight norm_e{}, norm_h{}, norm{};
        Matrix linear{};
        // The artifact's draft head (proposal/head, every vocabulary row); without it the drafts
        // take the target's head.
        std::optional<ninfer::Weight> head;
    };

    std::optional<Drafter> mtp;
    std::vector<Layer> layers;
    std::vector<ExpertBanks> banks;
    bool tiled = false; // every bank's w2 in column tiles (Layer::tiled)
    int recurrent = 0, attention = 0, routed = 0;

    // Expert parallelism with the routed experts on the devices: rank r holds owners[bank][r] of
    // every MoE layer (ascending IDs), pieces[r][bank] their rows expert after expert; rank 0's
    // are also the layers' own w1 and w2. Rank r's experts take the routes [ends[r], ends[r + 1])
    // of the placement order: each rank's experts in turn.
    struct Piece {
        Weight w1{}, w2{};
    };

    ExpertOwners owners;
    std::vector<std::uint64_t> ends;
    std::vector<std::vector<Piece>> pieces;

    // Dense tensor parallelism: per-rank shares of the divided dimensions, rank 0's whole
    // target layers kept in `layers` beside each rank's compact dense pieces, the divided output
    // head forms, and device-resident non-expert weight bytes materialized on each rank.
    std::vector<TensorShare> shares;
    std::vector<std::vector<Layer>> rank_layers;
    std::vector<Matrix> head_shares;
    // Target attention layers excluding the MTP block (which runs whole on rank 0).
    int target_attention = 0;
    // Device-resident materialized non-expert weight bytes assigned to each rank, matching
    // dense_weight_bytes for the load's flags: excludes routed expert banks and weights left in
    // host-mapped, pinned or files residency.
    std::vector<std::uint64_t> rank_bytes;
    std::vector<Weight> norm_shares{}, readout_shares{};

    [[nodiscard]] std::size_t rank_weight_bytes(std::size_t rank) const;
    [[nodiscard]] const Layer& dense_layer(std::size_t rank, std::size_t layer) const;
    [[nodiscard]] const Matrix& head_share(std::size_t rank) const;

    int hidden() const { return flash ? Flash::hidden : Nano::hidden; }

    std::string_view pattern() const { return flash ? Flash::pattern : Nano::pattern; }

    const auto& resources() const { return frontend; }

    const auto& info() const { return identity; }

    const auto& storage_stats() const { return backing.stats(); }

    ExpertResidency expert_residency() const { return placement; }
};

bool is_mistral5(const artifact::Reader& reader);
// The stored dense weight boundaries shared by every target layer's divided dimensions:
// GDN key-head ends (multiples of four), attention query-head ends, shared and dense MLP row
// ends (multiples of 256) and output-head row ends, each also on its stored objects' selection
// units. Throws artifact::ArtifactError naming a parameter whose stored object cannot be cut.
ShareCandidates dense_share_candidates(const artifact::Reader& reader);
// True when every device shares device 0's GPU model and compute capability (also true for one
// device); on mismatch writes a description to `why`.
bool dense_parallel_devices_compatible(const DeviceContext& device, std::string* why = nullptr);
// Device-resident materialized bytes of non-expert weights on each rank for the given shares
// under the same optional component flags as load: rank 0's whole target layers and head, plus
// the MTP block, draft head and vision tower when those flags enable them (streamed vision block
// matrices and a host-mapped embedding stay off the device and are excluded), beside every
// rank's replicated weights and divided pieces. Routed expert banks are excluded.
std::vector<std::uint64_t> dense_weight_bytes(const artifact::Reader& reader,
                                              std::span<const TensorShare> shares,
                                              bool mtp = false, bool draft_head = false,
                                              bool vision = false, bool stream_vision = false,
                                              bool host_embedding = false);
std::unique_ptr<Model> load(const artifact::Reader& reader, const std::filesystem::path& path,
                            ExpertResidency placement,
                            const artifact::MaterializeOptions& materialize, bool mtp,
                            bool draft_head, bool vision, bool stream_vision, bool host_embedding,
                            DeviceContext& device,
                            const StartupObserver* observer,
                            std::span<const double> expert_split = {},
                            const ExpertRouteCounts& expert_counts = {},
                            std::span<const double> dense_split     = {},
                            const std::filesystem::path& routing_profile = {},
                            std::optional<std::uint64_t> expert_cache_bytes = std::nullopt,
                            std::uint32_t max_context = 0, bool expert_fxs = false);

} // namespace ninfer::models::mistral5
