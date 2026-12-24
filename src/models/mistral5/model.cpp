#include "models/mistral5/model.h"
#include "artifact/selection.h"
#include "artifact/views.h"
#include "core/qtype.h"
#include "core/tensor_split.h"
#include "core/weight_view.h"
#include "models/expert_pinning.h"
#include "models/qwen3_5/frontend/tokenizer.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <unordered_set>
#include <utility>

namespace ninfer::models::mistral5 {

bool is_mistral5(const artifact::Reader& reader) {
    const auto& parts = reader.directory().components;
    const auto text   = parts.find("text");
    return text != parts.end() && text->second.config.contains("architectures") &&
           text->second.config.at("architectures") ==
               nlohmann::json::array({"Mistral5ForCausalLM"});
}

namespace {

// Whether a layer's stored experts have w2 in column tiles, which only w2 and only the kernels of
// one geometry read.
template <class G>
bool stored_tiles(const artifact::Reader& reader, const std::string& layer,
                  artifact::ObjectHandle w1, artifact::ObjectHandle w2) {
    if (reader.geometry(w1).layout != QuantLayout::GgufBlocks) {
        throw artifact::ArtifactError(layer + "experts/w1 needs rows of MXFP4 blocks");
    }
    if (reader.geometry(w2).layout == QuantLayout::GgufBlocks) { return false; }
    if (!G::down_tiles) {
        throw artifact::ArtifactError(layer + "experts/w2 is stored in column tiles "
                                              "(column_tiles_m64_v1), which " +
                                      G::name + " has no kernels for");
    }
    return true;
}

enum class SplitStorage { Matrix, Weight2D, Weight1D };
enum class SplitDomain { Gdn, Query, Shared, Dense, Head };

// One dense projection or vector a rank divides, its logical stored shape and the candidate
// dimension (`TensorShare` fields) that scales into its rows or columns.
struct SplitFieldSpec {
    std::string_view suffix;
    SplitStorage storage;
    bool rows_axis;
    std::uint64_t rows, cols;
    SplitDomain domain;
    std::uint64_t per_unit;
};

void validate_split_geometry(const SplitFieldSpec& spec, const WeightGeometry& geometry,
                             const std::string& name) {
    if (spec.storage == SplitStorage::Weight1D) {
        if (geometry.shape.size() != 1 || geometry.shape[0] != spec.cols) {
            throw artifact::ArtifactError("Mistral 5 dense tensor parallelism: " + name +
                                          " is not a vector of " + std::to_string(spec.cols) +
                                          " values");
        }
        return;
    }
    if (geometry.shape.size() != 2 || geometry.shape[0] != spec.rows ||
        geometry.shape[1] != spec.cols) {
        throw artifact::ArtifactError("Mistral 5 dense tensor parallelism: " + name +
                                      " is not a " + std::to_string(spec.rows) + "x" +
                                      std::to_string(spec.cols) + " matrix");
    }
}

artifact::ObjectSelection split_selection(const SplitFieldSpec& spec,
                                          const WeightGeometry& geometry,
                                          std::uint64_t begin, std::uint64_t end,
                                          const std::string& name) {
    validate_split_geometry(spec, geometry, name);
    artifact::ObjectSelection selection;
    if (spec.storage == SplitStorage::Weight1D) {
        selection.rows    = {{0, 1}};
        selection.columns = {{begin, end}};
    } else if (spec.rows_axis) {
        selection.rows    = {{begin, end}};
        selection.columns = {{0, spec.cols}};
    } else {
        selection.rows    = {{0, spec.rows}};
        selection.columns = {{begin, end}};
    }
    return selection;
}

artifact::ObjectSelection full_object_selection(const WeightGeometry& geometry) {
    artifact::ObjectSelection selection;
    if (geometry.shape.size() == 1) {
        selection.rows    = {{0, 1}};
        selection.columns = {{0, geometry.shape[0]}};
        return selection;
    }
    if (geometry.shape.size() == 2) {
        selection.rows    = {{0, geometry.shape[0]}};
        selection.columns = {{0, geometry.shape[1]}};
        return selection;
    }
    throw artifact::ArtifactError("Mistral 5 dense tensor parallelism needs vector or matrix "
                                  "objects");
}

artifact::ObjectHandle binding_object_for(const artifact::Reader& reader,
                                          const std::string& name) {
    const auto& bindings = reader.directory().bindings;
    const auto found     = bindings.find(name);
    if (found == bindings.end() || found->second.parts.empty()) {
        throw artifact::ArtifactError("Mistral 5 dense tensor parallelism: missing parameter " +
                                      name);
    }
    return found->second.parts.front().object;
}

template <class G>
std::vector<SplitFieldSpec> split_fields(char kind, bool has_moe) {
    constexpr std::uint64_t hidden = G::hidden, width = G::width, mlp = G::mlp;
    constexpr std::uint64_t heads = G::heads, query_heads = G::query_heads;
    constexpr std::uint64_t gdp_q = heads * key, gdp_k = 3 * gdp_q,
                            gdp_v = 3 * heads * value, gdp_out = heads * value;
    std::vector<SplitFieldSpec> out;
    if (kind == '-') {
        out.push_back({"ffn/ffn/w1/weight", SplitStorage::Matrix, true, mlp, hidden,
                       SplitDomain::Dense, 1});
        out.push_back({"ffn/ffn/w2/weight", SplitStorage::Matrix, false, hidden, mlp,
                       SplitDomain::Dense, 1});
        return out;
    }
    if (kind == 'M') {
        out.push_back({"attention/wq/weight", SplitStorage::Matrix, true, gdp_q, hidden,
                       SplitDomain::Gdn, key});
        out.push_back({"attention/wk/weight", SplitStorage::Matrix, true, gdp_k, hidden,
                       SplitDomain::Gdn, 3 * key});
        out.push_back({"attention/wv/weight", SplitStorage::Matrix, true, gdp_v, hidden,
                       SplitDomain::Gdn, 3 * value});
        out.push_back({"attention/w_decay/weight", SplitStorage::Matrix, true, heads, hidden,
                       SplitDomain::Gdn, 1});
        out.push_back({"attention/w_beta/weight", SplitStorage::Matrix, true, 3 * heads, hidden,
                       SplitDomain::Gdn, 3});
        out.push_back({"attention/wo_gate/weight", SplitStorage::Matrix, true, gdp_out, hidden,
                       SplitDomain::Gdn, value});
        out.push_back({"attention/wo/weight", SplitStorage::Matrix, false, hidden, gdp_out,
                       SplitDomain::Gdn, value});
        out.push_back({"attention/q_conv1d/weight", SplitStorage::Weight2D, true, gdp_q, 4,
                       SplitDomain::Gdn, key});
        out.push_back({"attention/k_conv1d/weight", SplitStorage::Weight2D, true, gdp_k, 4,
                       SplitDomain::Gdn, 3 * key});
        out.push_back({"attention/v_conv1d/weight", SplitStorage::Weight2D, true, gdp_v, 4,
                       SplitDomain::Gdn, 3 * value});
        out.push_back({"attention/decay/A_log", SplitStorage::Weight1D, false, 1, heads,
                       SplitDomain::Gdn, 1});
        out.push_back({"attention/decay/dt_bias", SplitStorage::Weight1D, false, 1, heads,
                       SplitDomain::Gdn, 1});
        out.push_back({"attention/o_norm/weight", SplitStorage::Weight1D, false, 1, gdp_out,
                       SplitDomain::Gdn, value});
    } else {
        out.push_back({"attention/wq/weight", SplitStorage::Matrix, true, query_heads * 256,
                       hidden, SplitDomain::Query, 256});
        out.push_back({"attention/wo/weight", SplitStorage::Matrix, false, hidden,
                       query_heads * 256, SplitDomain::Query, 256});
    }
    if (has_moe) {
        out.push_back({"shared_experts/w1/weight", SplitStorage::Matrix, true, width, hidden,
                       SplitDomain::Shared, 1});
        out.push_back({"shared_experts/w2/weight", SplitStorage::Matrix, false, hidden, width,
                       SplitDomain::Shared, 1});
    }
    return out;
}

std::vector<std::string_view> replicated_fields(char kind, bool has_moe) {
    std::vector<std::string_view> out;
    if (kind == '-') {
        return {"ffn_connection/reader/read_logit",
                "ffn_connection/writer/write_logit",
                "ffn_connection/writer/discount/retention_logit",
                "ffn_norm/weight"};
    }
    out = {"attention_connection/reader/read_logit",
           "attention_connection/writer/write_logit",
           "attention_connection/writer/discount/retention_logit",
           "attention_norm/weight"};
    if (kind != 'M') {
        for (const std::string_view name :
             {"attention/wk/weight", "attention/wv/weight",
              "attention/indexer/wq_b/weight", "attention/indexer/wk/weight",
              "attention/indexer/weights_proj/weight",
              "attention/indexer/q_input_norm/weight", "attention/indexer/q_input_norm/bias",
              "attention/indexer/k_norm/weight", "attention/indexer/k_norm/bias"}) {
            out.push_back(name);
        }
    }
    if (has_moe) {
        for (const std::string_view name :
             {"ffn_connection/reader/read_logit", "ffn_connection/writer/write_logit",
              "ffn_connection/writer/discount/retention_logit", "ffn_norm/weight",
              "shortcut_moe_reader/read_logit", "shortcut_moe_pre_norm/weight",
              "routed_expert_up_proj/weight"}) {
            out.push_back(name);
        }
    }
    return out;
}

Matrix* layer_matrix(Layer& layer, std::string_view name) {
    if (name == "attention/wq/weight") { return &layer.q; }
    if (name == "attention/wk/weight") { return &layer.k; }
    if (name == "attention/wv/weight") { return &layer.v; }
    if (name == "attention/wo/weight") { return &layer.out; }
    if (name == "attention/w_decay/weight") { return &layer.decay; }
    if (name == "attention/w_beta/weight") { return &layer.beta; }
    if (name == "attention/wo_gate/weight") { return &layer.gate; }
    if (name == "attention/indexer/wq_b/weight") { return &layer.idx_q; }
    if (name == "attention/indexer/wk/weight") { return &layer.idx_k; }
    if (name == "attention/indexer/weights_proj/weight") { return &layer.idx_w; }
    if (name == "ffn/ffn/w1/weight" || name == "shared_experts/w1/weight") {
        return &layer.up;
    }
    if (name == "ffn/ffn/w2/weight" || name == "shared_experts/w2/weight") {
        return &layer.down;
    }
    if (name == "routed_expert_up_proj/weight") { return &layer.expand; }
    if (name == "routed_expert_down_proj/weight") { return &layer.compress; }
    if (name == "gate/weight") { return &layer.router; }
    return nullptr;
}

Weight* layer_weight(Layer& layer, std::string_view name) {
    if (name == "attention_connection/reader/read_logit") { return &layer.mixer.read; }
    if (name == "attention_connection/writer/write_logit") { return &layer.mixer.write; }
    if (name == "attention_connection/writer/discount/retention_logit") {
        return &layer.mixer.retention;
    }
    if (name == "attention_norm/weight") { return &layer.mixer.norm; }
    if (name == "ffn_connection/reader/read_logit") { return &layer.ffn.read; }
    if (name == "ffn_connection/writer/write_logit") { return &layer.ffn.write; }
    if (name == "ffn_connection/writer/discount/retention_logit") {
        return &layer.ffn.retention;
    }
    if (name == "ffn_norm/weight") { return &layer.ffn.norm; }
    if (name == "attention/q_conv1d/weight") { return &layer.q_conv; }
    if (name == "attention/k_conv1d/weight") { return &layer.k_conv; }
    if (name == "attention/v_conv1d/weight") { return &layer.v_conv; }
    if (name == "attention/decay/A_log") { return &layer.a_log; }
    if (name == "attention/decay/dt_bias") { return &layer.dt; }
    if (name == "attention/o_norm/weight") { return &layer.o_norm; }
    if (name == "attention/indexer/q_input_norm/weight") { return &layer.idx_norm; }
    if (name == "attention/indexer/q_input_norm/bias") { return &layer.idx_bias; }
    if (name == "attention/indexer/k_norm/weight") { return &layer.idx_k_norm; }
    if (name == "attention/indexer/k_norm/bias") { return &layer.idx_k_bias; }
    if (name == "shortcut_moe_reader/read_logit") { return &layer.shortcut; }
    if (name == "shortcut_moe_pre_norm/weight") { return &layer.pre_norm; }
    if (name == "router_biases") { return &layer.bias; }
    if (name == "routed_expert_norm/weight") { return &layer.latent_norm; }
    return nullptr;
}

std::pair<std::uint64_t, std::uint64_t> share_range(const TensorShare& share,
                                                    SplitDomain domain) {
    switch (domain) {
    case SplitDomain::Gdn: return {share.gdn_begin, share.gdn_end};
    case SplitDomain::Query: return {share.query_begin, share.query_end};
    case SplitDomain::Shared: return {share.shared_begin, share.shared_end};
    case SplitDomain::Dense: return {share.dense_begin, share.dense_end};
    case SplitDomain::Head: return {share.head_begin, share.head_end};
    }
    throw std::logic_error("unknown dense split domain");
}

template <class G>
ShareCandidates dense_share_candidates_as(const artifact::Reader& reader) {
    ShareCandidates out;
    out.gdn    = unit_positions(G::heads, 4);
    out.query  = unit_positions(G::query_heads, 1);
    out.shared = unit_positions(G::width, 256);
    out.dense  = unit_positions(G::mlp, 256);
    out.head   = unit_positions(vocab, 1);
    constexpr int count = int(sizeof(G::pattern)) - 1;
    const auto ends_for = [&](SplitDomain domain) -> std::vector<std::uint64_t>& {
        switch (domain) {
        case SplitDomain::Gdn: return out.gdn;
        case SplitDomain::Query: return out.query;
        case SplitDomain::Shared: return out.shared;
        case SplitDomain::Dense: return out.dense;
        case SplitDomain::Head: return out.head;
        }
        throw std::logic_error("unknown dense split domain");
    };
    const auto constrain = [&](SplitDomain domain, const std::string& name,
                               artifact::ObjectHandle object, const SplitFieldSpec& spec) {
        const auto& geometry = reader.geometry(object);
        validate_split_geometry(spec, geometry, name);
        const auto unit = spec.rows_axis ? artifact::selection_row_unit(geometry)
                                         : artifact::selection_column_unit(geometry);
        auto& ends = ends_for(domain);
        std::erase_if(ends, [&](std::uint64_t end) {
            return (end * spec.per_unit) % unit != 0;
        });
        if (ends.empty()) {
            throw artifact::ArtifactError(
                "Mistral 5 dense tensor parallelism: " + name + " (" +
                reader.directory().tensor(object).id +
                ") cannot be cut into at least two shares on its stored runs");
        }
    };
    for (int i = 0; i < count; ++i) {
        const char kind  = G::pattern[i];
        if (kind == 'E') { continue; }
        const bool has_moe = i + 1 < count && G::pattern[i + 1] == 'E';
        const std::string prefix = "text/layers/" + std::to_string(i) + "/";
        for (const auto& spec : split_fields<G>(kind, has_moe)) {
            const std::string name = prefix + std::string(spec.suffix);
            const auto object      = binding_object_for(reader, name);
            constrain(spec.domain, name, object, spec);
        }
    }
    const std::string head_name = "text/output/weight";
    const auto head_object      = binding_object_for(reader, head_name);
    const SplitFieldSpec head_spec{"output/weight", SplitStorage::Matrix, true, vocab, G::hidden,
                                   SplitDomain::Head, 1};
    constrain(SplitDomain::Head, head_name, head_object, head_spec);
    return out;
}

bool streamed_vision_block_binding(std::string_view name) {
    constexpr std::string_view prefix = "vision/vision_encoder/transformer/layers/";
    if (!name.starts_with(prefix)) { return false; }
    const auto layer = name.substr(prefix.size());
    const auto slash = layer.find('/');
    if (slash == std::string_view::npos) { return false; }
    const auto field = layer.substr(slash + 1);
    return field == "attention/wq/weight" || field == "attention/wk/weight" ||
           field == "attention/wv/weight" || field == "attention/wo/weight" ||
           field == "feed_forward/w1/weight" || field == "feed_forward/w3/weight" ||
           field == "feed_forward/w2/weight";
}

bool rank0_device_binding(std::string_view name, bool mtp, bool draft_head, bool vision,
                          bool stream_vision, bool host_embedding) {
    if (name.find("/experts/w1") != std::string_view::npos ||
        name.find("/experts/w2") != std::string_view::npos) {
        return false;
    }
    if (name.starts_with("mtp/")) { return mtp; }
    if (name.starts_with("vision/")) {
        return vision && !(stream_vision && streamed_vision_block_binding(name));
    }
    if (name == "proposal/head") { return mtp && draft_head; }
    if (name.starts_with("text/")) {
        return name != "text/tok_embeddings/weight" || !host_embedding;
    }
    return false;
}

template <class G>
std::vector<std::uint64_t> dense_weight_bytes_as(const artifact::Reader& reader,
                                                 std::span<const TensorShare> shares, bool mtp,
                                                 bool draft_head, bool vision, bool stream_vision,
                                                 bool host_embedding) {
    std::vector<std::uint64_t> bytes(shares.size(), 0);
    if (shares.empty()) { return bytes; }
    // Rank 0's whole device-resident objects under the load's flags: each object counted once
    // even when bound to several pieces.
    std::unordered_set<std::size_t> counted;
    for (const auto& [name, binding] : reader.directory().bindings) {
        if (!rank0_device_binding(name, mtp, draft_head, vision, stream_vision, host_embedding)) {
            continue;
        }
        for (const auto& part : binding.parts) {
            if (counted.insert(part.object.index).second) {
                bytes[0] += reader.geometry(part.object).bytes;
            }
        }
    }
    std::vector<std::unordered_set<std::size_t>> replicated(shares.size());
    constexpr int count = int(sizeof(G::pattern)) - 1;
    for (int i = 0; i < count; ++i) {
        const char kind  = G::pattern[i];
        if (kind == 'E') { continue; }
        const bool has_moe       = i + 1 < count && G::pattern[i + 1] == 'E';
        const std::string prefix = "text/layers/" + std::to_string(i) + "/";
        for (const std::string_view suffix : replicated_fields(kind, has_moe)) {
            const std::string name = prefix + std::string(suffix);
            const auto object      = binding_object_for(reader, name);
            const auto& geometry   = reader.geometry(object);
            for (std::size_t rank = 1; rank < shares.size(); ++rank) {
                if (replicated[rank].insert(object.index).second) {
                    bytes[rank] += geometry.bytes;
                }
            }
        }
        for (const auto& spec : split_fields<G>(kind, has_moe)) {
            const std::string name = prefix + std::string(spec.suffix);
            const auto object      = binding_object_for(reader, name);
            const auto& geometry   = reader.geometry(object);
            validate_split_geometry(spec, geometry, name);
            for (std::size_t rank = 0; rank < shares.size(); ++rank) {
                // Rank 0's row pieces reuse pointers into its whole matrices; only its column
                // pieces and every peer's pieces are selected objects of their own.
                if (rank == 0 && spec.rows_axis) { continue; }
                const auto [begin_value, end_value] = share_range(shares[rank], spec.domain);
                const auto begin = begin_value * spec.per_unit;
                const auto end   = end_value * spec.per_unit;
                const auto selection = split_selection(spec, geometry, begin, end, name);
                bytes[rank] += artifact::selected_geometry(geometry, selection).bytes;
            }
        }
    }
    const std::string head_name = "text/output/weight";
    const auto head_object      = binding_object_for(reader, head_name);
    const auto& head_geometry   = reader.geometry(head_object);
    const SplitFieldSpec head_spec{"output/weight", SplitStorage::Matrix, true, vocab, G::hidden,
                                   SplitDomain::Head, 1};
    validate_split_geometry(head_spec, head_geometry, head_name);
    for (std::size_t rank = 1; rank < shares.size(); ++rank) {
        const auto [begin_value, end_value] = share_range(shares[rank], SplitDomain::Head);
        const auto selection = split_selection(head_spec, head_geometry, begin_value * 1,
                                               end_value * 1, head_name);
        bytes[rank] += artifact::selected_geometry(head_geometry, selection).bytes;
    }
    for (const std::string_view suffix : {"norm/weight", "wide_residual_readout/read_logit"}) {
        const std::string name = "text/" + std::string(suffix);
        const auto object      = binding_object_for(reader, name);
        const auto& geometry   = reader.geometry(object);
        for (std::size_t rank = 1; rank < shares.size(); ++rank) {
            if (replicated[rank].insert(object.index).second) {
                bytes[rank] += geometry.bytes;
            }
        }
    }
    return bytes;
}

template <class G>
std::unique_ptr<Model> load_as(const artifact::Reader& reader, const std::filesystem::path& path,
                               ExpertResidency placement,
                               const artifact::MaterializeOptions& materialize, bool mtp,
                               bool draft_head, bool vision, bool stream_vision,
                               bool host_embedding, DeviceContext& device,
                               const StartupObserver* observer,
                               std::span<const double> expert_split,
                               const ExpertRouteCounts& expert_counts,
                               std::span<const double> dense_split,
                               const std::filesystem::path& routing_profile,
                               std::optional<std::uint64_t> expert_cache_bytes,
                               std::uint32_t max_context, bool expert_fxs) {
    constexpr int hidden = G::hidden, latent = G::latent, width = G::width, heads = G::heads;
    constexpr const char* pattern = G::pattern;
    constexpr int count = int(sizeof(G::pattern)) - 1;
    // A GDP layer's query, key and value rows and its gated output's width; an attention layer's
    // query rows and its indexer's.
    constexpr int gdp_q = heads * key, gdp_k = 3 * gdp_q, gdp_v = 3 * heads * value,
                  gdp_out = heads * value, attention_width = G::query_heads * 256,
                  index_q = G::index_heads * 128;
    const auto& c     = reader.directory().component("text").config;
    const auto& g     = c.at("gdp");
    const auto& m     = c.at("moe");
    const auto& d     = c.at("dsa");
    const auto& floor = g.at("decay").at("lower_bound");
    if (!is_mistral5(reader) || c.at("hybrid_layer_pattern") != pattern ||
        c.at("n_layers") != count || c.at("dim") != hidden || c.at("vocab_size") != vocab ||
        c.at("hidden_dim") != G::mlp || c.at("n_heads") != G::query_heads ||
        c.at("head_dim") != 256 || c.at("n_kv_heads") != 1 || c.at("nope") != "nope" ||
        c.at("norm_eps") != 1e-5 || c.at("ffn_type") != "squared_relu" ||
        c.at("squared_relu_tanh_clamp_scale") != 16 || g.at("num_householder") != 3 ||
        g.at("n_qk_heads") != heads || g.at("n_v_heads") != heads || g.at("qk_head_dim") != key ||
        g.at("v_head_dim") != value || g.at("conv_kernel_size") != 4 ||
        g.at("output_gate") != "mamba2" || g.at("decay").at("activation") != "softplus" ||
        (G::decay_floor == 0.f ? !floor.is_null() : floor != G::decay_floor) ||
        d.at("topk") != index_top || d.at("head_dim") != 128 || d.at("n_heads") != G::index_heads ||
        d.at("rope_head_dim") != 0 ||
        m.at("expert_latent_dim") != latent || m.at("expert_hidden_dim") != width ||
        m.at("num_experts") != experts || m.at("num_experts_per_tok") != selected ||
        m.at("routed_scale") != 3.16 || m.at("num_shared_experts") != 1 ||
        m.at("router_bias_space") != (G::logit_bias ? "logit" : "score") ||
        m.at("renorm_strategy") != "NORMALIZED_SIGMOID" ||
        !m.at("expert_latent_rms_norm").get<bool>() || !m.at("shortcut_moe_pos1").get<bool>() ||
        c.at("residual").at("wide_residual").at("num_residuals") != 3 ||
        c.at("residual").at("wide_residual").at("retention").at("max_forget") != 0.1) {
        throw artifact::ArtifactError(std::string("Expected the ") + G::name +
                                      " GDP, DSA and shortcut MoE configuration");
    }
    auto model        = std::make_unique<Model>();
    auto& out         = *model;
    out.flash         = std::is_same_v<G, Flash>;
    out.placement     = placement;
    out.identity.name = reader.directory().metadata.value("name", std::string(G::name));
    out.identity.artifact_id      = reader.artifact_id();
    out.identity.base_artifact_id = reader.base_artifact_id();
    const std::size_t dense_ranks = dense_split.size();
    if (dense_ranks) {
        if (dense_ranks < 2 || dense_ranks != device.size()) {
            throw std::invalid_argument(
                "Mistral 5 dense tensor parallelism needs one split weight per device, two or more");
        }
        std::string why;
        if (!dense_parallel_devices_compatible(device, &why)) {
            throw std::invalid_argument(why);
        }
        const auto candidates = dense_share_candidates(reader);
        out.shares            = plan_tensor_shares<G>(candidates, dense_split);
        if (out.shares.size() != device.size()) {
            throw std::invalid_argument(
                "Mistral 5 dense tensor parallelism planned a different number of shares");
        }
        out.rank_bytes.assign(dense_ranks, 0);
    }
    artifact::Binder binder(reader);
    const auto resource = [&](std::string_view role) {
        const auto bytes = binder.host_object(binder.resource("text", role));
        return std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    };
    auto& front                  = out.frontend;
    front.tokenizer_json         = resource("tokenizer.json");
    front.tokenizer_config_json  = resource("tokenizer_config.json");
    front.chat_template_jinja    = resource("chat_template.jinja");
    front.generation_config_json = resource("generation_config.json");
    front.tokenizer =
        std::make_shared<const qwen3_5::frontend::Tokenizer>(qwen3_5::frontend::TokenizerResources{
            front.tokenizer_json, front.tokenizer_config_json, front.generation_config_json});
    if (front.tokenizer->vocab_size() != vocab || !front.tokenizer->has_exact_token_domain(vocab)) {
        throw artifact::ArtifactError("Mistral 5 requires the full Tekken vocabulary");
    }
    front.public_token_count = vocab;
    std::vector<std::pair<Weight*, artifact::ObjectHandle>> pending, pinned;
    std::vector<std::pair<Matrix*, artifact::ObjectHandle>> mxfp8;
    std::vector<std::unordered_set<std::size_t>> rank_handles(dense_ranks);
    const auto add_rank_bytes = [&](std::size_t rank, artifact::ObjectHandle handle,
                                    std::uint64_t bytes) {
        if (rank >= dense_ranks) { return; }
        if (rank_handles[rank].insert(handle.index).second) { out.rank_bytes[rank] += bytes; }
    };
    struct SelectedMatrixAssignment {
        Matrix* target;
        artifact::ObjectHandle handle;
    };
    struct SelectedWeightAssignment {
        Weight* target;
        artifact::ObjectHandle handle;
    };
    struct RowViewMatrixAssignment {
        Matrix* target;
        const Matrix* source;
        std::int64_t row_begin;
        std::int64_t rows;
        int cols;
    };
    struct RowViewWeightAssignment {
        Weight* target;
        const Weight* source;
        std::uint64_t byte_offset;
    };
    struct TargetLayerInfo {
        int index;
        char kind;
        std::string prefix;
        bool has_moe;
    };
    std::vector<SelectedMatrixAssignment> selected_matrices;
    std::vector<SelectedWeightAssignment> selected_weights;
    std::vector<RowViewMatrixAssignment> row_view_matrices;
    std::vector<RowViewWeightAssignment> row_view_weights;
    std::vector<TargetLayerInfo> target_infos;
    target_infos.reserve(std::size_t(count));
    std::string component = "text/";
    // A Matrix takes BF16 words plain, in 12 bits each or as MXFP8 rows, a Weight the one format
    // `type`.
    auto bind = [&](auto& slot, const std::string& name, artifact::Shape shape,
                    QType type                = QType::BF16,
                    artifact::Residency where = artifact::Residency::Device) {
        constexpr bool matrix = std::is_same_v<std::remove_reference_t<decltype(slot)>, Matrix>;
        auto ref = binder.parameter(component + name, shape, where,
                                    matrix ? std::nullopt : std::optional(type));
        if (ref.binding.parts.size() != 1 || ref.binding.parts[0].begin != 0) {
            throw artifact::ArtifactError(name +
                                          " needs a contiguous weight at the start of its object");
        }
        const auto object = ref.binding.parts.front().object;
        if (dense_ranks && where == artifact::Residency::Device &&
            name.find("/experts/w1") == std::string::npos &&
            name.find("/experts/w2") == std::string::npos) {
            add_rank_bytes(0, object, reader.geometry(object).bytes);
        }
        Weight* data      = nullptr;
        if constexpr (matrix) {
            const auto& geometry = reader.geometry(object);
            slot.coded           = geometry.format == QType::BF16_C12_G256;
            slot.values          = std::int64_t(shape[0]) * shape[1];
            if (geometry.format == QType::MXFP8) {
                if (geometry.layout != QuantLayout::RowSplit || shape[1] % 256 ||
                    geometry.padded_columns != shape[1] || where != artifact::Residency::Device) {
                    throw artifact::ArtifactError(name + " needs MXFP8 rows of whole 256 columns");
                }
                mxfp8.emplace_back(&slot, object);
            } else if (!slot.coded && geometry.format != QType::BF16) {
                throw artifact::ArtifactError(
                    name + " needs BF16 words, plain, in 12 bits each or as MXFP8 rows");
            }
            const bool encoded = slot.coded || geometry.format == QType::MXFP8;
            out.coded |= encoded;
            if (encoded && name != "output/weight") {
                out.coded_values = std::max(out.coded_values, slot.values);
            }
            data = &slot.data;
        } else {
            data = &slot;
        }
        if (where == artifact::Residency::Device) { pending.emplace_back(data, object); }
        if (where == artifact::Residency::Pinned) { pinned.emplace_back(data, object); }
        return ref;
    };
    const auto table =
        bind(out.embedding, "tok_embeddings/weight", {vocab, hidden}, QType::BF16,
             host_embedding ? artifact::Residency::Mapped : artifact::Residency::Device);
    bind(out.head, "output/weight", {vocab, hidden});
    bind(out.norm, "norm/weight", {hidden});
    bind(out.readout, "wide_residual_readout/read_logit", {3});
    std::vector<ExpertBankReferences> banks;
    out.layers.reserve(count + 1);
    // Expert parallelism over the devices' own experts: each rank's experts of each MoE layer, the
    // MTP layer's in plain ranges (no profile counts its routes).
    const std::size_t ranks = expert_split.size();
    std::vector<std::tuple<std::size_t, int, bool, artifact::ObjectHandle>> pieces;
    if (ranks) {
        if (placement != ExpertResidency::Device || ranks != device.size() || ranks < 2) {
            throw std::invalid_argument("Mistral 5 divides its device experts over two or more "
                                        "devices, a share each");
        }
        out.ends = split_shares(experts, unit_positions(experts, 1), expert_split);
        if (out.ends[1] == 0) {
            throw std::invalid_argument(
                "Mistral 5: the first device of --tensor-split needs a share of the experts");
        }
        out.owners = place_experts(experts, std::size_t(std::count(pattern, pattern + count, 'E')),
                                   out.ends, expert_counts);
        if (mtp) { out.owners.push_back(place_experts(experts, 1, out.ends, {}).front()); }
    }
    for (int i = 0; i < count + int(mtp); ++i) {
        const bool drafting = i == count;
        if (drafting) {
            const auto& config = reader.directory().component("mtp").config;
            const bool shortcut =
                config.contains("shortcut_moe") && config.at("shortcut_moe").is_boolean() &&
                config.at("shortcut_moe").get<bool>();
            if (config.at("n_layers") != 1 || config.at("depth") != 3 ||
                config.at("norm_strategy") != "megatron" || !config.at("is_moe").get<bool>() ||
                config.at("nope") != "nope" || config.at("dsa").at("topk") != index_top ||
                config.at("dsa").at("n_heads") != G::index_heads || shortcut != G::mtp_shortcut) {
                throw artifact::ArtifactError(std::string("Expected the ") + G::name +
                                              " MTP block");
            }
            component = "mtp/";
            auto& d   = out.mtp.emplace();
            bind(d.norm_e, "norm_e/weight", {hidden});
            bind(d.norm_h, "norm_h/weight", {hidden});
            bind(d.norm, "norm/weight", {hidden});
            bind(d.linear, "linear/weight", {hidden, hidden * 2});
        }
        if (pattern[i] == 'E') { continue; }
        auto& l               = drafting ? out.mtp->layer : out.layers.emplace_back();
        l.kind                = drafting ? '*' : pattern[i];
        const std::string p   = "layers/" + std::to_string(drafting ? 0 : i) + "/";
        if (!drafting) {
            target_infos.push_back(
                {i, l.kind, p, i + 1 < count && pattern[i + 1] == 'E'});
        }
        const auto connection = [&](Connection& x, const std::string& name) {
            const auto base = p + name + "_connection/";
            if (!drafting) {
                bind(x.read, base + "reader/read_logit", {3});
                bind(x.write, base + "writer/write_logit", {3});
                bind(x.retention, base + "writer/discount/retention_logit", {3});
            }
            bind(x.norm, p + name + "_norm/weight", {hidden});
        };
        if (l.kind == '-') {
            connection(l.ffn, "ffn");
            bind(l.up, p + "ffn/ffn/w1/weight", {G::mlp, hidden});
            bind(l.down, p + "ffn/ffn/w2/weight", {hidden, G::mlp});
            continue;
        }
        connection(l.mixer, "attention");
        const auto a = p + "attention/";
        if (l.kind == 'M') {
            l.state = out.recurrent++;
            bind(l.q, a + "wq/weight", {gdp_q, hidden});
            bind(l.k, a + "wk/weight", {gdp_k, hidden});
            bind(l.v, a + "wv/weight", {gdp_v, hidden});
            bind(l.q_conv, a + "q_conv1d/weight", {gdp_q, 4});
            bind(l.k_conv, a + "k_conv1d/weight", {gdp_k, 4});
            bind(l.v_conv, a + "v_conv1d/weight", {gdp_v, 4});
            bind(l.decay, a + "w_decay/weight", {heads, hidden});
            bind(l.beta, a + "w_beta/weight", {3 * heads, hidden});
            bind(l.gate, a + "wo_gate/weight", {gdp_out, hidden});
            bind(l.a_log, a + "decay/A_log", {heads});
            bind(l.dt, a + "decay/dt_bias", {heads});
            bind(l.o_norm, a + "o_norm/weight", {gdp_out});
            bind(l.out, a + "wo/weight", {hidden, gdp_out});
        } else {
            l.state = out.attention++;
            bind(l.q, a + "wq/weight", {attention_width, hidden});
            bind(l.k, a + "wk/weight", {256, hidden});
            bind(l.v, a + "wv/weight", {256, hidden});
            bind(l.out, a + "wo/weight", {hidden, attention_width});
            const auto j = a + "indexer/";
            bind(l.idx_q, j + "wq_b/weight", {index_q, hidden});
            bind(l.idx_k, j + "wk/weight", {128, hidden});
            bind(l.idx_w, j + "weights_proj/weight", {G::index_heads, hidden});
            bind(l.idx_norm, j + "q_input_norm/weight", {hidden});
            bind(l.idx_bias, j + "q_input_norm/bias", {hidden});
            bind(l.idx_k_norm, j + "k_norm/weight", {128});
            bind(l.idx_k_bias, j + "k_norm/bias", {128});
        }
        if (!drafting && pattern[i + 1] != 'E') { continue; }
        l.bank = out.routed++;
        connection(l.ffn, "ffn");
        if (!drafting) { bind(l.shortcut, p + "shortcut_moe_reader/read_logit", {3}); }
        if (!drafting || G::mtp_shortcut) {
            bind(l.pre_norm, p + "shortcut_moe_pre_norm/weight", {hidden});
        }
        bind(l.router, p + "gate/weight", {experts, hidden});
        bind(l.bias, p + "router_biases", {experts}, QType::FP32);
        bind(l.compress, p + "routed_expert_down_proj/weight", {latent, hidden});
        bind(l.latent_norm, p + "routed_expert_norm/weight", {latent});
        bind(l.expand, p + "routed_expert_up_proj/weight", {hidden, latent});
        bind(l.up, p + "shared_experts/w1/weight", {width, hidden});
        bind(l.down, p + "shared_experts/w2/weight", {hidden, width});
        const auto where = placement == ExpertResidency::Device ? artifact::Residency::Device
                           : placement == ExpertResidency::Host ? artifact::Residency::PinnedOrFiles
                                                                : artifact::Residency::Values;
        std::array<artifact::ObjectHandle, 2> stored_as;
        if constexpr (G::down_tiles) { binder.read_column_tiles(component + p + "experts/w2"); }
        if (!out.owners.empty()) {
            // Each rank's rows of the two banks, expert after expert, on its own device.
            for (const auto& [name, rows, columns, second] :
                 {std::tuple{p + "experts/w1", std::uint64_t(width), std::uint64_t(latent), false},
                  std::tuple{p + "experts/w2", std::uint64_t(latent), std::uint64_t(width), true}}) {
                const auto& bindings = reader.directory().bindings;
                const auto found     = bindings.find(component + name);
                if (found == bindings.end() || found->second.parts.size() != 1 ||
                    found->second.parts[0].begin != 0 ||
                    found->second.elements != std::uint64_t(experts) * rows * columns ||
                    reader.geometry(found->second.parts[0].object).format != QType::GGUF_MXFP4) {
                    throw artifact::ArtifactError(name + " needs one MXFP4 object of every expert");
                }
                stored_as[second] = found->second.parts[0].object;
                for (std::size_t r = 0; r < ranks; ++r) {
                    artifact::ObjectSelection selection;
                    for (const std::uint32_t e : out.owners[std::size_t(l.bank)][r]) {
                        const std::uint64_t begin = std::uint64_t(e) * rows;
                        if (!selection.rows.empty() && selection.rows.back().second == begin) {
                            selection.rows.back().second += rows;
                        } else {
                            selection.rows.emplace_back(begin, begin + rows);
                        }
                    }
                    if (selection.rows.empty()) { continue; }
                    selection.columns = {{0, columns}};
                    pieces.emplace_back(r, l.bank, second,
                                        binder.select_device(found->second.parts[0].object,
                                                             std::move(selection), r));
                }
            }
        } else {
            auto w1 = bind(l.w1, p + "experts/w1", {experts * width, latent}, QType::GGUF_MXFP4,
                           where);
            auto w2 = bind(l.w2, p + "experts/w2", {experts * latent, width}, QType::GGUF_MXFP4,
                           where);
            stored_as = {w1.binding.parts[0].object, w2.binding.parts[0].object};
            if (where != artifact::Residency::Device) {
                banks.push_back({std::move(w1), std::move(w2)});
            }
        }
        l.tiled = stored_tiles<G>(reader, p, stored_as[0], stored_as[1]);
        if (l.bank > 0 && l.tiled != out.tiled) {
            throw artifact::ArtifactError(p + "experts/w2 needs the layout of the other layers'");
        }
        out.tiled = l.tiled;
    }
    if (vision) {
        const auto& config = reader.directory().component("vision").config;
        if (config.at("num_hidden_layers") != 30 || config.at("num_attention_heads") != 16 ||
            config.at("patch_size") != 14 || config.at("spatial_merge_size") != 2 ||
            config.at("hidden_size") != 2048 || config.at("max_image_size") != 1540 ||
            config.at("image_token_id") != 10 || config.at("image_break_token_id") != 12 ||
            config.at("image_end_token_id") != 13 || config.at("rope_theta") != 10000 ||
            !config.at("projector_gelu_tanh_approximate").get<bool>()) {
            throw artifact::ArtifactError("Expected the Mistral 5 Pixtral encoder");
        }
        component = "vision/";
        auto& v    = out.vision.emplace();
        v.streamed = stream_vision;
        // Streamed, a block's matrices go to the device as the tower reaches them.
        const auto blocks = stream_vision ? artifact::Residency::Pinned : artifact::Residency::Device;
        bind(v.patch, "vision_encoder/patch_conv/weight", {2048, 588});
        bind(v.pre, "vision_encoder/ln_pre/weight", {2048});
        bind(v.norm, "pre_mm_projector_norm/weight", {2048});
        bind(v.merge, "patch_merger/merging_layer/weight", {2048, 8192});
        bind(v.input, "vision_language_adapter/w_in/weight", {hidden, 2048});
        bind(v.output, "vision_language_adapter/w_out/weight", {hidden, hidden});
        int i = 0;
        for (auto& b : v.blocks) {
            const auto prefix = "vision_encoder/transformer/layers/" + std::to_string(i++) + "/";
            bind(b.attention_norm, prefix + "attention_norm/weight", {2048});
            bind(b.ffn_norm, prefix + "ffn_norm/weight", {2048});
            bind(b.q, prefix + "attention/wq/weight", {2048, 2048}, QType::BF16, blocks);
            bind(b.k, prefix + "attention/wk/weight", {2048, 2048}, QType::BF16, blocks);
            bind(b.v, prefix + "attention/wv/weight", {2048, 2048}, QType::BF16, blocks);
            bind(b.out, prefix + "attention/wo/weight", {2048, 2048}, QType::BF16, blocks);
            bind(b.gate, prefix + "feed_forward/w1/weight", {6144, 2048}, QType::BF16, blocks);
            bind(b.up, prefix + "feed_forward/w3/weight", {6144, 2048}, QType::BF16, blocks);
            bind(b.down, prefix + "feed_forward/w2/weight", {2048, 6144}, QType::BF16, blocks);
        }
    }
    std::optional<artifact::ParameterReference> drafts;
    if (mtp && draft_head) {
        drafts = binder.parameter("proposal/head", {vocab, hidden}, artifact::Residency::Device);
        if (dense_ranks) {
            const auto object = drafts->binding.parts.front().object;
            add_rank_bytes(0, object, reader.geometry(object).bytes);
        }
    }
    if (dense_ranks) {
        const std::size_t layer_count = out.layers.size();
        out.rank_layers.assign(dense_ranks, std::vector<Layer>(layer_count));
        out.head_shares.resize(dense_ranks);
        out.norm_shares.resize(dense_ranks);
        out.readout_shares.resize(dense_ranks);
        std::map<std::pair<std::size_t, std::size_t>, artifact::ObjectHandle> replica_copies;
        const auto replicate_object = [&](const std::string& full_name,
                                          std::size_t rank) -> artifact::ObjectHandle {
            const auto object   = binding_object_for(reader, full_name);
            const auto key      = std::pair<std::size_t, std::size_t>{rank, object.index};
            const auto found    = replica_copies.find(key);
            if (found != replica_copies.end()) { return found->second; }
            const auto& geometry = reader.geometry(object);
            const auto handle =
                binder.select_device(object, full_object_selection(geometry), rank);
            add_rank_bytes(rank, handle, binder.geometry(handle).bytes);
            replica_copies.emplace(key, handle);
            return handle;
        };
        const auto split_matrix = [&](std::size_t rank, const std::string& full_name,
                                      Matrix* target, Matrix* whole, const SplitFieldSpec& spec,
                                      std::uint64_t begin, std::uint64_t end) {
            const auto object    = binding_object_for(reader, full_name);
            const auto& geometry = reader.geometry(object);
            validate_split_geometry(spec, geometry, full_name);
            if (rank == 0 && spec.rows_axis) {
                row_view_matrices.push_back(
                    {target, whole, std::int64_t(begin), std::int64_t(end - begin), int(spec.cols)});
                return;
            }
            const auto selection = split_selection(spec, geometry, begin, end, full_name);
            const auto handle    = binder.select_device(object, selection, rank);
            add_rank_bytes(rank, handle, binder.geometry(handle).bytes);
            selected_matrices.push_back({target, handle});
        };
        const auto split_weight = [&](std::size_t rank, const std::string& full_name,
                                      Weight* target, Weight* whole, const SplitFieldSpec& spec,
                                      std::uint64_t begin, std::uint64_t end) {
            const auto object    = binding_object_for(reader, full_name);
            const auto& geometry = reader.geometry(object);
            validate_split_geometry(spec, geometry, full_name);
            if (rank == 0 && spec.rows_axis) {
                if (geometry.layout != QuantLayout::Contiguous || geometry.code_bytes_per_row == 0) {
                    throw artifact::ArtifactError("Mistral 5 dense tensor parallelism: " +
                                                  full_name +
                                                  " rows need a contiguous stored vector");
                }
                row_view_weights.push_back(
                    {target, whole, begin * geometry.code_bytes_per_row});
                return;
            }
            const auto selection = split_selection(spec, geometry, begin, end, full_name);
            const auto handle    = binder.select_device(object, selection, rank);
            add_rank_bytes(rank, handle, binder.geometry(handle).bytes);
            selected_weights.push_back({target, handle});
        };
        for (std::size_t li = 0; li < target_infos.size() && li < layer_count; ++li) {
            const auto& info  = target_infos[li];
            Layer& whole_layer = out.layers[li];
            for (std::size_t rank = 0; rank < dense_ranks; ++rank) {
                Layer& layer = out.rank_layers[rank][li];
                if (rank != 0) {
                    for (const std::string_view suffix :
                         replicated_fields(info.kind, info.has_moe)) {
                        const std::string full_name =
                            "text/" + info.prefix + std::string(suffix);
                        const auto handle = replicate_object(full_name, rank);
                        if (Matrix* field = layer_matrix(layer, suffix)) {
                            selected_matrices.push_back({field, handle});
                        } else if (Weight* field = layer_weight(layer, suffix)) {
                            selected_weights.push_back({field, handle});
                        } else {
                            throw artifact::ArtifactError(
                                "Mistral 5 dense tensor parallelism: no layer field " +
                                std::string(suffix));
                        }
                    }
                }
                for (const auto& spec : split_fields<G>(info.kind, info.has_moe)) {
                    const std::string full_name =
                        "text/" + info.prefix + std::string(spec.suffix);
                    const auto [begin_value, end_value] =
                        share_range(out.shares[rank], spec.domain);
                    const auto begin = begin_value * spec.per_unit;
                    const auto end   = end_value * spec.per_unit;
                    if (spec.storage == SplitStorage::Matrix) {
                        Matrix* target = layer_matrix(layer, spec.suffix);
                        Matrix* whole  = layer_matrix(whole_layer, spec.suffix);
                        if (target == nullptr || whole == nullptr) {
                            throw artifact::ArtifactError(
                                "Mistral 5 dense tensor parallelism: no matrix field " +
                                std::string(spec.suffix));
                        }
                        split_matrix(rank, full_name, target, whole, spec, begin, end);
                    } else {
                        Weight* target = layer_weight(layer, spec.suffix);
                        Weight* whole  = layer_weight(whole_layer, spec.suffix);
                        if (target == nullptr || whole == nullptr) {
                            throw artifact::ArtifactError(
                                "Mistral 5 dense tensor parallelism: no vector field " +
                                std::string(spec.suffix));
                        }
                        split_weight(rank, full_name, target, whole, spec, begin, end);
                    }
                }
            }
        }
        const std::string head_name = "text/output/weight";
        const auto head_object      = binding_object_for(reader, head_name);
        const auto& head_geometry   = reader.geometry(head_object);
        const SplitFieldSpec head_spec{"output/weight", SplitStorage::Matrix, true, vocab, hidden,
                                       SplitDomain::Head, 1};
        validate_split_geometry(head_spec, head_geometry, head_name);
        for (std::size_t rank = 0; rank < dense_ranks; ++rank) {
            const auto [begin, end] = share_range(out.shares[rank], SplitDomain::Head);
            if (rank == 0) {
                row_view_matrices.push_back({&out.head_shares[rank], &out.head,
                                             std::int64_t(begin), std::int64_t(end - begin),
                                             hidden});
            } else {
                const auto selection =
                    split_selection(head_spec, head_geometry, begin, end, head_name);
                const auto handle = binder.select_device(head_object, selection, rank);
                add_rank_bytes(rank, handle, binder.geometry(handle).bytes);
                selected_matrices.push_back({&out.head_shares[rank], handle});
            }
        }
        for (std::size_t rank = 1; rank < dense_ranks; ++rank) {
            selected_weights.push_back(
                {&out.norm_shares[rank], replicate_object("text/norm/weight", rank)});
            selected_weights.push_back(
                {&out.readout_shares[rank],
                 replicate_object("text/wide_residual_readout/read_logit", rank)});
        }
    }
    StoredExpertBanks stored(reader, banks,
                             {.experts    = experts,
                              .width      = width,
                              .input      = latent,
                              .gated      = false,
                              .down_tiles = G::down_tiles});
    auto plan = std::move(binder).finish();
    if (placement == ExpertResidency::Host && expert_fxs) {
        // FXS builds one raw pinned host slot pool per delivery rank at prime() for the experts
        // its persistent cache leaves out; the materializer keeps every host expert in the
        // artifact's files, and prime() reads each host slot once.
        std::fprintf(stderr,
                     "Mistral 5: FXS exclusive host slots are built by the expert delivery; "
                     "--expert-host-mib and --expert-locked-mib do not apply\n");
    } else if (placement == ExpertResidency::Host) {
        // The device cache the pinning may assume, since it leaves those experts out of host
        // memory: what is free after the plan's device weights, less what the executor then takes
        // (KV, workspace, the layer banks and the cache's reserve). Each device of dense or expert
        // parallelism holds a delivery and a cache of its own, so the assumed slots are summed.
        std::optional<std::uint64_t> assumed;
        if (expert_cache_bytes) {
            // --expert-cache-mib is a budget on each GPU.
            assumed = *expert_cache_bytes * device.size();
        } else {
            // Single device, measured on an RTX 3090: the fixed part (workspace, the layer banks,
            // the cache's reserve) and the sequence state that grows with the context (5248 bytes a
            // token and 54 MiB were 382 MiB at 64K tokens and 1366 MiB at 256K). Each further
            // delivery rank adds its own reserve and workspace, but the layer banks together stay
            // one layer's experts; measured on the three-rank host setup, 800 MiB a further rank
            // keeps the estimate just under the cache the executor gives them.
            constexpr std::uint64_t kFixed = 5304ULL << 20, kStateBytesPerToken = 5248;
            constexpr std::uint64_t kPerExtraRank = 800ULL << 20;
            const std::uint64_t after =
                kFixed + kStateBytesPerToken * max_context +
                (device.size() > 1 ? (device.size() - 1) * kPerExtraRank : 0);
            std::uint64_t total = 0, free_total = 0, planned_total = 0;
            for (std::size_t rank = 0; rank < device.size(); ++rank) {
                const ScopedDeviceRank bound(device, rank);
                std::size_t free = 0, total_bytes = 0;
                CUDA_CHECK(cudaMemGetInfo(&free, &total_bytes));
                const std::uint64_t planned = plan.device_capacity(rank);
                free_total += free;
                planned_total += planned;
            }
            if (free_total > planned_total + after) {
                total = free_total - planned_total - after;
            }
            assumed = total;
            std::fprintf(stderr,
                         "Mistral 5: pinning assumes a %.0f MiB expert cache across %zu device(s) "
                         "(%.0f MiB free, %.0f MiB of device weights planned)\n",
                         double(*assumed) / 1048576, device.size(),
                         double(free_total) / 1048576, double(planned_total) / 1048576);
        }
        // The most routed experts first across every layer, not the artifact's first banks whole.
        order_pinned_experts(plan, device, reader, "mistral5", stored.pieces(),
                             {.profile = routing_profile, .cache_bytes = assumed});
    }
    out.backing = artifact::materialize(reader, std::move(plan), device, observer, nullptr,
                                        materialize);
    for (const auto& [slot, id] : pending) { *slot = out.backing.device_parent(id).data; }
    for (const auto& [matrix, id] : mxfp8) {
        const auto& parent = out.backing.device_parent(id);
        if (parent.geometry.format != QType::MXFP8 || parent.geometry.layout != QuantLayout::RowSplit) {
            throw artifact::ArtifactError("Mistral 5 MXFP8 rows changed their layout at load");
        }
        matrix->scales = parent.data + parent.geometry.scale_offset;
    }
    for (const auto& [slot, id] : pinned) { *slot = out.backing.pinned_parent(id).data; }
    if (!out.owners.empty()) {
        out.pieces.assign(ranks, std::vector<Model::Piece>(std::size_t(out.routed)));
        for (const auto& [rank, bank, second, id] : pieces) {
            auto& piece = out.pieces[rank][std::size_t(bank)];
            (second ? piece.w2 : piece.w1) = out.backing.device_parent(id).data;
        }
        const auto own = [&](Layer& l) {
            if (l.bank < 0) { return; }
            l.w1 = out.pieces[0][std::size_t(l.bank)].w1;
            l.w2 = out.pieces[0][std::size_t(l.bank)].w2;
        };
        for (auto& l : out.layers) { own(l); }
        if (out.mtp) { own(out.mtp->layer); }
    }
    if (host_embedding) {
        out.embedding = out.backing.mapped_parent(table.binding.parts.front().object).data;
    }
    if (drafts) { out.mtp->head = native_weight(artifact::bind_view(*drafts, out.backing)); }
    if (dense_ranks) {
        for (std::size_t rank = 0; rank < dense_ranks; ++rank) {
            for (std::size_t i = 0; i < out.layers.size(); ++i) {
                out.rank_layers[rank][i] = out.layers[i];
            }
        }
        for (const auto& assignment : selected_weights) {
            *assignment.target = out.backing.device_parent(assignment.handle).data;
        }
        for (const auto& assignment : selected_matrices) {
            const auto& parent = out.backing.device_parent(assignment.handle);
            Matrix& matrix     = *assignment.target;
            matrix.data        = parent.data;
            matrix.coded       = parent.geometry.format == QType::BF16_C12_G256;
            matrix.values      = static_cast<std::int64_t>(parent.geometry.elements);
            matrix.scales      = parent.geometry.format == QType::MXFP8
                                     ? parent.data + parent.geometry.scale_offset
                                     : nullptr;
        }
        const auto matrix_row_bytes = [](const Matrix& matrix, std::int64_t rows, int cols) {
            return matrix.coded      ? rows * (cols / 256) * 400
                   : matrix.scales   ? rows * cols
                                     : rows * cols * std::int64_t(sizeof(std::uint16_t));
        };
        for (const auto& assignment : row_view_matrices) {
            const Matrix& source = *assignment.source;
            const auto offset =
                matrix_row_bytes(source, assignment.row_begin, assignment.cols);
            Matrix& matrix = *assignment.target;
            matrix.data    = static_cast<const std::byte*>(source.data) + offset;
            matrix.coded   = source.coded;
            matrix.values  = assignment.rows * assignment.cols;
            matrix.scales  = source.scales != nullptr
                                 ? static_cast<const std::byte*>(source.scales) +
                                       assignment.row_begin * (assignment.cols / 32)
                                 : nullptr;
        }
        for (const auto& assignment : row_view_weights) {
            *assignment.target =
                static_cast<const std::byte*>(*assignment.source) + assignment.byte_offset;
        }
        out.norm_shares[0]    = out.norm;
        out.readout_shares[0] = out.readout;
    }
    out.banks = std::move(stored).resolve(reader, out.backing);
    if (!banks.empty()) {
        for (const auto& file : reader.directory().files) {
            out.files.push_back(file.path ? path.parent_path() / *file.path : path);
        }
    }
    out.target_attention = out.attention - (mtp ? 1 : 0);
    return model;
}

} // namespace

std::size_t Model::rank_weight_bytes(std::size_t rank) const {
    return static_cast<std::size_t>(rank_bytes.at(rank));
}

const Layer& Model::dense_layer(std::size_t rank, std::size_t layer) const {
    return rank_layers.at(rank).at(layer);
}

const Matrix& Model::head_share(std::size_t rank) const { return head_shares.at(rank); }

ShareCandidates dense_share_candidates(const artifact::Reader& reader) {
    const auto& c = reader.directory().component("text").config;
    if (!c.contains("dim")) {
        throw artifact::ArtifactError(
            "Mistral 5 dense tensor parallelism: the text config has no hidden size");
    }
    if (c.at("dim") == Nano::hidden) { return dense_share_candidates_as<Nano>(reader); }
    if (c.at("dim") == Flash::hidden) { return dense_share_candidates_as<Flash>(reader); }
    throw artifact::ArtifactError(
        "Mistral 5 dense tensor parallelism: unrecognized text hidden size");
}

bool dense_parallel_devices_compatible(const DeviceContext& device, std::string* why) {
    std::vector<DenseDevice> devices;
    devices.reserve(device.size());
    for (std::size_t rank = 0; rank < device.size(); ++rank) {
        const auto& context = device.rank(rank);
        devices.push_back({std::string(context.props.name), context.compute_capability()});
    }
    return dense_devices_compatible(devices, why);
}

std::vector<std::uint64_t> dense_weight_bytes(const artifact::Reader& reader,
                                              std::span<const TensorShare> shares, bool mtp,
                                              bool draft_head, bool vision, bool stream_vision,
                                              bool host_embedding) {
    const auto& c = reader.directory().component("text").config;
    if (!c.contains("dim")) {
        throw artifact::ArtifactError(
            "Mistral 5 dense tensor parallelism: the text config has no hidden size");
    }
    if (c.at("dim") == Nano::hidden) {
        return dense_weight_bytes_as<Nano>(reader, shares, mtp, draft_head, vision, stream_vision,
                                           host_embedding);
    }
    if (c.at("dim") == Flash::hidden) {
        return dense_weight_bytes_as<Flash>(reader, shares, mtp, draft_head, vision, stream_vision,
                                            host_embedding);
    }
    throw artifact::ArtifactError(
        "Mistral 5 dense tensor parallelism: unrecognized text hidden size");
}

std::unique_ptr<Model> load(const artifact::Reader& reader, const std::filesystem::path& path,
                            ExpertResidency placement,
                            const artifact::MaterializeOptions& materialize, bool mtp,
                            bool draft_head, bool vision, bool stream_vision, bool host_embedding,
                            DeviceContext& device,
                            const StartupObserver* observer, std::span<const double> expert_split,
                            const ExpertRouteCounts& expert_counts,
                            std::span<const double> dense_split,
                            const std::filesystem::path& routing_profile,
                            std::optional<std::uint64_t> expert_cache_bytes,
                            std::uint32_t max_context, bool expert_fxs) {
    const auto& c = reader.directory().component("text").config;
    const auto as = c.at("dim") == Flash::hidden ? &load_as<Flash> : &load_as<Nano>;
    return as(reader, path, placement, materialize, mtp, draft_head, vision, stream_vision,
              host_embedding, device, observer, expert_split, expert_counts, dense_split,
              routing_profile, expert_cache_bytes, max_context, expert_fxs);
}

} // namespace ninfer::models::mistral5
