// Mistral 5 dense tensor parallelism: load per-rank dense pieces from a real artifact
// (skipped without one):
//   NINFER_MISTRAL5_ARTIFACT        a .ninfer of the family
//   NINFER_MISTRAL5_DENSE_DEVICES   comma-separated device ids (default 0,1)
//   NINFER_MISTRAL5_EXPERTS         device, host or disk places the routed experts (default disk)
#include "core/device.h"
#include "models/mistral5/model.h"
#include "models/mistral5/shares.h"
#include "models/mistral5/weights.h"

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace ninfer;
namespace mistral5 = ninfer::models::mistral5;

std::vector<int> dense_devices() {
    const char* text = std::getenv("NINFER_MISTRAL5_DENSE_DEVICES");
    if (text == nullptr) { return {0, 1}; }
    std::vector<int> out;
    std::string_view remaining(text);
    while (!remaining.empty()) {
        const auto comma = remaining.find(',');
        const auto part  = remaining.substr(0, comma);
        if (part.empty()) { throw std::invalid_argument("NINFER_MISTRAL5_DENSE_DEVICES has an empty id"); }
        out.push_back(std::stoi(std::string(part)));
        if (comma == std::string_view::npos) { break; }
        remaining.remove_prefix(comma + 1);
    }
    if (out.size() < 2) {
        throw std::invalid_argument("NINFER_MISTRAL5_DENSE_DEVICES needs two or more device ids");
    }
    return out;
}

ExpertResidency experts_place() {
    const char* place = std::getenv("NINFER_MISTRAL5_EXPERTS");
    if (place == nullptr || std::string_view(place) == "disk") { return ExpertResidency::Disk; }
    if (std::string_view(place) == "host") { return ExpertResidency::Host; }
    if (std::string_view(place) == "device") { return ExpertResidency::Device; }
    throw std::invalid_argument("NINFER_MISTRAL5_EXPERTS is device, host or disk");
}

bool same_share(const mistral5::TensorShare& a, const mistral5::TensorShare& b) {
    return a.gdn_begin == b.gdn_begin && a.gdn_end == b.gdn_end &&
           a.query_begin == b.query_begin && a.query_end == b.query_end &&
           a.shared_begin == b.shared_begin && a.shared_end == b.shared_end &&
           a.dense_begin == b.dense_begin && a.dense_end == b.dense_end &&
           a.head_begin == b.head_begin && a.head_end == b.head_end;
}

} // namespace

int main() {
    const char* artifact_path = std::getenv("NINFER_MISTRAL5_ARTIFACT");
    if (artifact_path == nullptr) {
        std::cout << "SKIP Mistral 5 dense load: NINFER_MISTRAL5_ARTIFACT unset\n";
        return 77;
    }
    int failures = 0;
    const auto check = [&](bool ok, const std::string& what) {
        if (ok) { return; }
        std::cerr << "FAIL " << what << '\n';
        ++failures;
    };

    std::vector<int> ids;
    ExpertResidency place;
    try {
        ids   = dense_devices();
        place = experts_place();
    } catch (const std::exception& error) {
        std::cerr << "FAIL environment: " << error.what() << '\n';
        return 1;
    }
    const artifact::Reader reader(artifact_path);
    const std::vector<double> split{1.0, 1.0};
    const auto binding_group_bytes = [&](auto&& predicate) {
        std::uint64_t total = 0;
        std::set<std::size_t> seen;
        for (const auto& [name, binding] : reader.directory().bindings) {
            if (!predicate(name)) { continue; }
            for (const auto& part : binding.parts) {
                if (seen.insert(part.object.index).second) {
                    total += reader.geometry(part.object).bytes;
                }
            }
        }
        return total;
    };

    // The split candidate lists obey the plan's rules and plan to the loaded shares.
    {
        DeviceContext device(ids);
        device.bind_to_current_thread();
        auto model = mistral5::load(reader, artifact_path, place, {}, /*mtp*/true, /*draft_head*/false,
                                    /*vision*/false, /*stream_vision*/false, /*host_embedding*/false,
                                    device, nullptr, {}, {}, std::span<const double>(split));
        check(model != nullptr, "split model loads");
        if (model) {
            check(model->shares.size() == 2, "two dense shares");
            check(model->target_attention > 0 && model->target_attention + 1 == model->attention,
                  "target attention layers exclude MTP");
            check(model->rank_bytes.size() == 2, "rank byte entries for both ranks");
            check(model->rank_weight_bytes(0) > model->rank_weight_bytes(1),
                  "rank 0 keeps the whole dense layers, head and MTP");

            const std::span<const mistral5::TensorShare> share_span(model->shares);
            const auto accounted =
                mistral5::dense_weight_bytes(reader, share_span, true, false, false, false, false);
            check(accounted.size() == 2 && accounted[0] == model->rank_bytes[0] &&
                      accounted[1] == model->rank_bytes[1],
                  "dense_weight_bytes matches loaded device rank bytes under the load flags");
            const auto defaults = mistral5::dense_weight_bytes(reader, share_span);
            const auto all_disabled =
                mistral5::dense_weight_bytes(reader, share_span, false, false, false, false, false);
            check(defaults == all_disabled,
                  "dense_weight_bytes default flags disable optional components");
            const std::uint64_t mtp_bytes = binding_group_bytes([](const std::string& name) {
                return name.starts_with("mtp/") && name.find("/experts/w") == std::string::npos;
            });
            check(accounted[0] == defaults[0] + mtp_bytes,
                  "dense_weight_bytes adds MTP only when enabled");
            const std::uint64_t embedding_bytes = binding_group_bytes([](const std::string& name) {
                return name == "text/tok_embeddings/weight";
            });
            if (embedding_bytes > 0) {
                const auto host_mapped = mistral5::dense_weight_bytes(reader, share_span, true,
                                                                      false, false, false, true);
                check(host_mapped[0] + embedding_bytes == accounted[0],
                      "dense_weight_bytes excludes a host-mapped embedding");
            }
            const std::uint64_t proposal_bytes = binding_group_bytes([](const std::string& name) {
                return name == "proposal/head";
            });
            if (proposal_bytes > 0) {
                const auto with_draft_head = mistral5::dense_weight_bytes(
                    reader, share_span, true, true, false, false, false);
                check(with_draft_head[0] == accounted[0] + proposal_bytes,
                      "dense_weight_bytes adds the draft head only when enabled");
                const auto head_without_mtp = mistral5::dense_weight_bytes(
                    reader, share_span, false, true, false, false, false);
                check(head_without_mtp[0] == accounted[0] - mtp_bytes,
                      "dense_weight_bytes requires MTP for the draft head");
            }
            const std::uint64_t vision_bytes = binding_group_bytes([](const std::string& name) {
                return name.starts_with("vision/");
            });
            if (vision_bytes > 0) {
                const auto with_vision = mistral5::dense_weight_bytes(reader, share_span, true,
                                                                      false, true, false, false);
                check(with_vision[0] == accounted[0] + vision_bytes,
                      "dense_weight_bytes adds the vision tower only when enabled");
                const std::uint64_t streamed_bytes =
                    binding_group_bytes([](const std::string& name) {
                        constexpr std::string_view prefix =
                            "vision/vision_encoder/transformer/layers/";
                        if (!name.starts_with(prefix)) { return false; }
                        const auto layer = std::string_view(name).substr(prefix.size());
                        const auto slash = layer.find('/');
                        if (slash == std::string_view::npos) { return false; }
                        const auto field = layer.substr(slash + 1);
                        return field == "attention/wq/weight" ||
                               field == "attention/wk/weight" ||
                               field == "attention/wv/weight" ||
                               field == "attention/wo/weight" ||
                               field == "feed_forward/w1/weight" ||
                               field == "feed_forward/w3/weight" ||
                               field == "feed_forward/w2/weight";
                    });
                const auto streamed = mistral5::dense_weight_bytes(reader, share_span, true,
                                                                   false, true, true, false);
                check(streamed[0] + streamed_bytes == with_vision[0],
                      "dense_weight_bytes excludes streamed vision block matrices");
            }

            const auto candidates = mistral5::dense_share_candidates(reader);
            const auto compare_plan = [&](auto geometry) {
                using G = decltype(geometry);
                check(!candidates.gdn.empty() && !candidates.query.empty() &&
                          !candidates.shared.empty() && !candidates.dense.empty() &&
                          !candidates.head.empty(),
                      "dense candidates are nonempty");
                for (const auto end : candidates.gdn) {
                    check(end % 4 == 0 && end > 0 && end < static_cast<std::uint64_t>(G::heads),
                          "GDN candidate ends on a multiple of four heads");
                }
                for (const auto end : candidates.query) {
                    check(end > 0 && end < static_cast<std::uint64_t>(G::query_heads),
                          "query candidate ends on a query head");
                }
                for (const auto end : candidates.shared) {
                    check(end % 256 == 0 && end > 0 &&
                              end < static_cast<std::uint64_t>(G::width),
                          "shared MLP candidate ends on a 256-row boundary");
                }
                for (const auto end : candidates.dense) {
                    check(end % 256 == 0 && end > 0 &&
                              end < static_cast<std::uint64_t>(G::mlp),
                          "dense MLP candidate ends on a 256-row boundary");
                }
                for (const auto end : candidates.head) {
                    check(end > 0 && end < static_cast<std::uint64_t>(mistral5::vocab),
                          "head candidate ends on a positive stored row");
                }
                const auto planned = mistral5::plan_tensor_shares<G>(candidates, split);
                check(planned.size() == model->shares.size(), "planned share count matches");
                for (std::size_t r = 0; r < planned.size() && r < model->shares.size(); ++r) {
                    check(same_share(planned[r], model->shares[r]),
                          "planned share matches loaded share");
                }
            };
            if (model->flash) {
                compare_plan(mistral5::Flash{});
            } else {
                compare_plan(mistral5::Nano{});
            }

            const int hidden = model->hidden();
            for (int i = 0; i < static_cast<int>(model->layers.size()); ++i) {
                const auto& whole = model->layers[i];
                for (std::size_t r = 0; r < 2; ++r) {
                    const auto& share = model->shares[r];
                    const auto& part  = model->dense_layer(r, i);
                    const std::string where = "layer " + std::to_string(i) + " rank " +
                                              std::to_string(r);
                    check(part.kind == whole.kind, where + " keeps the layer kind");

                    const auto same_weight = [&](mistral5::Weight replica,
                                                 mistral5::Weight original, const char* name) {
                        if (original != nullptr) {
                            check(replica != nullptr, where + " replicates " + name);
                        }
                    };
                    const auto same_matrix = [&](const mistral5::Matrix& replica,
                                                 const mistral5::Matrix& original,
                                                 const char* name) {
                        if (original.data != nullptr) {
                            check(replica.data != nullptr, where + " replicates " + name);
                            check(replica.values == original.values,
                                  where + " replica " + name + " has the whole width");
                            check(replica.coded == original.coded,
                                  where + " replica " + name + " keeps its coding");
                            if (original.scales != nullptr) {
                                check(replica.scales != nullptr,
                                      where + " replica " + name + " keeps its scales");
                            }
                        }
                    };
                    same_weight(part.mixer.read, whole.mixer.read, "mixer read logit");
                    same_weight(part.mixer.write, whole.mixer.write, "mixer write logit");
                    same_weight(part.mixer.retention, whole.mixer.retention,
                                "mixer retention logit");
                    same_weight(part.mixer.norm, whole.mixer.norm, "mixer norm");
                    same_weight(part.ffn.read, whole.ffn.read, "ffn read logit");
                    same_weight(part.ffn.write, whole.ffn.write, "ffn write logit");
                    same_weight(part.ffn.retention, whole.ffn.retention, "ffn retention logit");
                    same_weight(part.ffn.norm, whole.ffn.norm, "ffn norm");
                    same_weight(part.shortcut, whole.shortcut, "shortcut logit");
                    same_weight(part.pre_norm, whole.pre_norm, "shortcut pre norm");
                    same_matrix(part.expand, whole.expand, "expand");

                    if (part.kind == 'M') {
                        const std::int64_t local_heads = share.gdn_end - share.gdn_begin;
                        check(local_heads > 0, where + " owns GDN heads");
                        check(part.q.data != nullptr &&
                                  part.q.values == local_heads * mistral5::key * hidden,
                              where + " q rows match the GDN head share");
                        check(part.k.data != nullptr &&
                                  part.k.values ==
                                      local_heads * 3 * mistral5::key * hidden,
                              where + " k rows match the GDN head share");
                        check(part.v.data != nullptr &&
                                  part.v.values ==
                                      local_heads * 3 * mistral5::value * hidden,
                              where + " v rows match the GDN head share");
                        check(part.decay.data != nullptr &&
                                  part.decay.values == local_heads * hidden,
                              where + " decay rows match the GDN head share");
                        check(part.beta.data != nullptr &&
                                  part.beta.values == local_heads * 3 * hidden,
                              where + " beta rows match the GDN head share");
                        check(part.gate.data != nullptr &&
                                  part.gate.values == local_heads * mistral5::value * hidden,
                              where + " gate rows match the GDN head share");
                        check(part.out.data != nullptr &&
                                  part.out.values ==
                                      static_cast<std::int64_t>(hidden) * local_heads *
                                          mistral5::value,
                              where + " output columns match the GDN head share");
                        check(part.q_conv != nullptr && part.k_conv != nullptr &&
                                  part.v_conv != nullptr && part.a_log != nullptr &&
                                  part.dt != nullptr && part.o_norm != nullptr,
                              where + " has all GDN slice weights");
                        check(model->dense_layer(r, i).q.values <= model->layers[i].q.values,
                              where + " q piece is not wider than the whole matrix");
                    } else if (part.kind != '-') {
                        const std::int64_t local_queries = share.query_end - share.query_begin;
                        check(local_queries > 0, where + " owns query heads");
                        check(part.q.data != nullptr &&
                                  part.q.values == local_queries * 256 * hidden,
                              where + " query rows match the query-head share");
                        check(part.out.data != nullptr &&
                                  part.out.values ==
                                      static_cast<std::int64_t>(hidden) * local_queries * 256,
                              where + " output columns match the query-head share");
                        same_matrix(part.k, whole.k, "attention k");
                        same_matrix(part.v, whole.v, "attention v");
                        same_matrix(part.idx_q, whole.idx_q, "indexer query");
                        same_matrix(part.idx_k, whole.idx_k, "indexer key");
                        same_matrix(part.idx_w, whole.idx_w, "indexer weights");
                        same_weight(part.idx_norm, whole.idx_norm, "indexer input norm");
                        same_weight(part.idx_bias, whole.idx_bias, "indexer input bias");
                        same_weight(part.idx_k_norm, whole.idx_k_norm, "indexer key norm");
                        same_weight(part.idx_k_bias, whole.idx_k_bias, "indexer key bias");
                    }

                    if (whole.up.data != nullptr) {
                        const std::int64_t local_rows =
                            part.kind == '-' ? share.dense_end - share.dense_begin
                                             : share.shared_end - share.shared_begin;
                        check(local_rows > 0, where + " owns MLP rows");
                        check(part.up.data != nullptr &&
                                  part.up.values == local_rows * hidden,
                              where + " up rows match the MLP share");
                        check(part.down.data != nullptr &&
                                  part.down.values == static_cast<std::int64_t>(hidden) * local_rows,
                              where + " down columns match the MLP share");
                    }
                }
            }

            check(model->head_share(0).values > 0 && model->head_share(1).values > 0,
                  "both ranks own head rows");
            check(model->head_share(0).values + model->head_share(1).values ==
                      model->head.values,
                  "head shares cover the whole head");
            for (std::size_t r = 0; r < 2; ++r) {
                const auto& share = model->shares[r];
                const std::int64_t rows = share.head_end - share.head_begin;
                check(model->head_share(r).data != nullptr &&
                          model->head_share(r).values == rows * hidden,
                      "head share rows match the vocabulary share");
            }
            int out_of_range = 0;
            try {
                (void)model->rank_weight_bytes(2);
            } catch (const std::out_of_range&) {
                ++out_of_range;
            }
            try {
                (void)model->dense_layer(2, 0);
            } catch (const std::out_of_range&) {
                ++out_of_range;
            }
            try {
                (void)model->head_share(2);
            } catch (const std::out_of_range&) {
                ++out_of_range;
            }
            check(out_of_range == 3, "absent rank entries throw out_of_range");

            const auto expect_invalid = [&](std::vector<double> weights, const char* what) {
                try {
                    auto bad = mistral5::load(
                        reader, artifact_path, place, {}, /*mtp*/true, false, false, false, false,
                        device, nullptr, {}, {}, std::span<const double>(weights));
                    (void)bad;
                    check(false, std::string("invalid split loads: ") + what);
                } catch (const std::invalid_argument&) {
                } catch (const std::exception& error) {
                    check(false, std::string("invalid split threw a different exception: ") +
                                     what + " (" + error.what() + ")");
                }
            };
            expect_invalid({1.0}, "wrong split size");
            expect_invalid({1.0, 0.0}, "zero split weight");
        }
    }

    // Single-device load with an empty dense split keeps today's whole path.
    {
        DeviceContext single(ids.front());
        single.bind_to_current_thread();
        auto model = mistral5::load(reader, artifact_path, place, {}, /*mtp*/false, false,
                                    false, false, false, single, nullptr);
        check(model != nullptr, "single-device model loads");
        if (model) {
            check(model->shares.empty(), "single-device shares are empty");
            check(model->rank_layers.empty(), "single-device rank layers are empty");
            check(model->head_shares.empty(), "single-device head shares are empty");
            check(model->rank_bytes.empty(), "single-device rank bytes are empty");
            check(!model->layers.empty() && model->target_attention > 0,
                  "single-device whole layers load");
        }
    }

    if (failures != 0) {
        std::cerr << "FAIL Mistral 5 dense load: " << failures << " checks\n";
        return 1;
    }
    std::cout << "PASS Mistral 5 dense load\n";
    return 0;
}
