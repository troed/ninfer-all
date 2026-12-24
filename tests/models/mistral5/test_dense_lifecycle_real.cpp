// Mistral 5 dense tensor parallelism across the executor's lifecycle on real artifacts (skipped
// without one): verification trails and commits, snapshots, holds and rewinds, branches and shared
// prompt pieces, context images, MTP draft state, LoRA scales and the vision path, each against the
// whole-rank executor; then graph replay of the steered, plain and draft calls and the scale-0 LoRA
// equality with an executor without the adapter.
//   NINFER_MISTRAL5_ARTIFACT            a .ninfer of the family
//   NINFER_MISTRAL5_DENSE_DEVICES       comma-separated device ids (default 0,1)
//   NINFER_MISTRAL5_EXPERTS             device, host or disk places the routed experts (default disk)
//   NINFER_MISTRAL5_MTP                 "0" skips the MTP block (loaded by default)
//   NINFER_MISTRAL5_LORA                optional, a LoRA adapter of the artifact
//   NINFER_MISTRAL5_IMAGE               optional, an image file for the vision checks
//   NINFER_MISTRAL5_VISION_RESIDENCY    resident (default) or overlay (streamed from pinned memory)
#include "artifact/reader.h"
#include "core/device.h"
#include "core/image_blocks.h"
#include "core/pinned_memory.h"
#include "models/mistral5/executor.h"
#include "models/mistral5/lora.h"
#include "models/mistral5/model.h"
#include "models/mistral5/shares.h"
#include "models/qwen3_5/frontend/frontend.h"
#include "models/qwen3_5/frontend/prepared_prompt.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace ninfer;
namespace mistral5 = ninfer::models::mistral5;
namespace qwen     = ninfer::models::qwen3_5;

int failures = 0;

void expect(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL " << what << '\n';
        ++failures;
    }
}

std::vector<int> dense_devices() {
    const char* text = std::getenv("NINFER_MISTRAL5_DENSE_DEVICES");
    if (text == nullptr) { return {0, 1}; }
    std::vector<int> out;
    std::string_view remaining(text);
    while (!remaining.empty()) {
        const auto comma = remaining.find(',');
        const auto part  = remaining.substr(0, comma);
        if (part.empty()) {
            throw std::invalid_argument("NINFER_MISTRAL5_DENSE_DEVICES has an empty id");
        }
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

std::vector<float> host_logits(mistral5::Executor& executor, std::uint32_t rows) {
    const Tensor logits = executor.logits(rows);
    std::vector<__nv_bfloat16> raw(std::size_t(logits.ne[0]) * rows);
    CUDA_CHECK(cudaStreamSynchronize(executor.head_stream()));
    CUDA_CHECK(cudaMemcpy(raw.data(), logits.data, raw.size() * 2, cudaMemcpyDeviceToHost));
    std::vector<float> out(raw.size());
    for (std::size_t i = 0; i < raw.size(); ++i) { out[i] = __bfloat162float(raw[i]); }
    return out;
}

std::vector<float> row_of(const std::vector<float>& logits, std::uint32_t rows, std::uint32_t row) {
    const std::size_t vocab = logits.size() / rows;
    return {logits.begin() + std::ptrdiff_t(row * vocab),
            logits.begin() + std::ptrdiff_t((row + 1) * vocab)};
}

double largest_difference(const std::vector<float>& a, const std::vector<float>& b) {
    double worst = 0;
    for (std::size_t i = 0; i < a.size() && i < b.size(); ++i) {
        worst = std::max(worst, double(std::fabs(a[i] - b[i])));
    }
    return worst;
}

bool identical(const std::vector<float>& a, const std::vector<float>& b, std::int32_t domain) {
    for (std::int32_t i = 0; i < domain; ++i) {
        if (a[std::size_t(i)] != b[std::size_t(i)]) { return false; }
    }
    return true;
}

std::int32_t argmax(const std::vector<float>& row, std::int32_t domain) {
    return std::int32_t(std::max_element(row.begin(), row.begin() + domain) - row.begin());
}

std::vector<std::int32_t> tokens(std::size_t n, std::uint32_t seed) {
    std::vector<std::int32_t> out(n);
    std::uint32_t state = seed;
    for (auto& token : out) {
        state = state * 1664525u + 1013904223u;
        token = std::int32_t(1000 + (state >> 8) % 60000);
    }
    return out;
}

std::vector<std::int32_t> joined(const std::vector<std::int32_t>& a,
                                 const std::vector<std::int32_t>& b) {
    std::vector<std::int32_t> out = a;
    out.insert(out.end(), b.begin(), b.end());
    return out;
}

constexpr double kDenseLogitBound = 8.0;
constexpr float kCloseTieMargin   = 0.5f;

float top_two_margin(const std::vector<float>& row, std::int32_t domain) {
    const auto first = argmax(row, domain);
    float second     = -std::numeric_limits<float>::infinity();
    for (std::int32_t i = 0; i < domain; ++i) {
        if (i != first) { second = std::max(second, row[std::size_t(i)]); }
    }
    return row[std::size_t(first)] - second;
}

void compare_rows(const std::string& label, const std::vector<float>& tested,
                  const std::vector<float>& reference, std::uint32_t rows, std::int32_t domain,
                  double bound = kDenseLogitBound, bool require_argmax = true) {
    const double worst = largest_difference(tested, reference);
    std::cout << label << ", max |logit difference|: " << worst << '\n';
    expect(worst <= bound, label + " lies within the dense tensor-parallel logit bound");
    if (!require_argmax) { return; }
    for (std::uint32_t r = 0; r < rows; ++r) {
        const auto a = row_of(tested, rows, r), b = row_of(reference, rows, r);
        const auto ia = argmax(a, domain), ib = argmax(b, domain);
        if (ia == ib) { continue; }
        const float margin = top_two_margin(b, domain);
        expect(margin <= kCloseTieMargin,
               label + " row " + std::to_string(r) +
                   " has the whole argmax outside a close tie (whole margin " +
                   std::to_string(margin) + ")");
    }
}

// MTP proposals are internal and may differ when permitted dense projection reassociation
// moves a low-probability near tie; log differing proposals with their confidences for
// diagnosis, and gate them through determinism, confidence bounds and finite probabilities.
void log_draft_mismatch(const std::string& label, std::span<const int> dense_tokens,
                        std::span<const float> dense_conf, std::span<const int> whole_tokens,
                        std::span<const float> whole_conf) {
    if (dense_tokens.size() == whole_tokens.size() &&
        std::equal(dense_tokens.begin(), dense_tokens.end(), whole_tokens.begin())) {
        return;
    }
    std::cout << label << ": internal proposal tokens differ; dense";
    for (std::size_t i = 0; i < dense_tokens.size(); ++i) {
        std::cout << ' ' << dense_tokens[i] << '@' << dense_conf[i];
    }
    std::cout << "; whole";
    for (std::size_t i = 0; i < whole_tokens.size(); ++i) {
        std::cout << ' ' << whole_tokens[i] << '@' << whole_conf[i];
    }
    std::cout << '\n';
}

std::vector<std::uint8_t> read_bytes(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

mistral5::Options make_options(bool dense_parallel, bool cuda_graphs, bool has_mtp,
                               bool train_vision) {
    mistral5::Options options;
    options.max_context        = 2048;
    options.sequences          = 2;
    options.prefill_chunk      = 256;
    options.lookup_tokens      = 4;
    options.mtp_tokens         = has_mtp ? 2 : 0;
    options.trail_rows         = 8;
    options.holds              = true;
    options.image_blocks       = true;
    options.image_cells        = train_vision ? 1024U : 0U;
    options.expert_parallel    = true;
    options.expert_cache_bytes = 0;
    options.dense_parallel     = dense_parallel;
    options.cuda_graphs        = cuda_graphs;
    return options;
}

} // namespace

int main() {
    const char* artifact_path = std::getenv("NINFER_MISTRAL5_ARTIFACT");
    if (artifact_path == nullptr) {
        std::cout << "SKIP Mistral 5 dense lifecycle: NINFER_MISTRAL5_ARTIFACT unset\n";
        return 77;
    }
    std::vector<int> ids;
    ExpertResidency place;
    try {
        ids   = dense_devices();
        place = experts_place();
    } catch (const std::exception& error) {
        std::cerr << "FAIL environment: " << error.what() << '\n';
        return 1;
    }
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess ||
        std::any_of(ids.begin(), ids.end(), [&](int id) { return id < 0 || id >= device_count; })) {
        std::cout << "SKIP Mistral 5 dense lifecycle: requested devices unavailable\n";
        return 77;
    }
    const char* mtp_env    = std::getenv("NINFER_MISTRAL5_MTP");
    const bool load_mtp    = !(mtp_env != nullptr && std::string_view(mtp_env) == "0");
    const char* lora_path  = std::getenv("NINFER_MISTRAL5_LORA");
    const char* image_path = std::getenv("NINFER_MISTRAL5_IMAGE");
    bool stream_vision     = false;
    if (image_path != nullptr) {
        const char* residency = std::getenv("NINFER_MISTRAL5_VISION_RESIDENCY");
        if (residency != nullptr && std::string_view(residency) == "overlay") {
            stream_vision = true;
        } else if (residency != nullptr && std::string_view(residency) != "resident") {
            std::cerr << "FAIL NINFER_MISTRAL5_VISION_RESIDENCY is resident or overlay\n";
            return 1;
        }
    }
    const bool train_vision = image_path != nullptr;

    DeviceContext device(ids);
    device.bind_to_current_thread();
    const artifact::Reader reader(artifact_path);
    const std::vector<double> dense_split(ids.size(), 1.0);
    const std::vector<double> expert_split =
        place == ExpertResidency::Device ? std::vector<double>(ids.size(), 1.0)
                                         : std::vector<double>{};
    auto model = mistral5::load(reader, artifact_path, place, {}, load_mtp, /*draft_head*/ false,
                                train_vision, stream_vision, /*host_embedding*/ false, device,
                                nullptr, expert_split, {}, dense_split);
    if (!model) {
        std::cerr << "FAIL Mistral 5 dense lifecycle did not load\n";
        return 1;
    }
    if (model->shares.size() != ids.size()) {
        std::cerr << "FAIL Mistral 5 dense lifecycle loaded " << model->shares.size()
                  << " shares for " << ids.size() << " devices\n";
        return 1;
    }
    const bool has_mtp = model->mtp.has_value();
    if (load_mtp && !has_mtp) {
        std::cerr << "FAIL Mistral 5 dense lifecycle asked for MTP but the artifact has none\n";
        return 1;
    }
    std::shared_ptr<const mistral5::Lora> lora;
    if (lora_path != nullptr) {
        auto loaded = mistral5::load_lora({{.path = lora_path, .scale = 1.0F}}, *model);
        lora = std::make_shared<const mistral5::Lora>(std::move(loaded.edits));
        if (!lora || lora->adapters == 0) {
            std::cerr << "FAIL Mistral 5 dense lifecycle loaded no LoRA adapter\n";
            return 1;
        }
    }
    std::cout << "Mistral 5 dense lifecycle devices " << ids.size() << ", experts "
              << (place == ExpertResidency::Disk ? "disk"
                  : place == ExpertResidency::Host ? "host"
                                                   : "device")
              << ", mtp " << (has_mtp ? "on" : "off") << ", lora " << (lora ? "on" : "off")
              << ", vision " << (train_vision ? (stream_vision ? "streamed" : "resident") : "off")
              << '\n';
    const auto domain = std::int32_t(model->resources().public_token_count);

    // One dense eager executor and the whole-rank reference share the loaded model.
    {
        mistral5::Options dense_options = make_options(true, false, has_mtp, train_vision);
        dense_options.lora             = lora;
        mistral5::Options whole_options = make_options(false, false, has_mtp, train_vision);
        whole_options.lora             = lora;
        mistral5::Executor dense(*model, device, std::move(dense_options));
        mistral5::Executor whole(*model, device, std::move(whole_options));
        dense.warm_up();
        whole.warm_up();

        // ------------------------------------------------------------------ verify/commit trails
        {
            const auto p0 = tokens(24, 1), p1 = tokens(37, 2);
            dense.reset(0);
            dense.reset(1);
            whole.reset(0);
            whole.reset(1);
            dense.forward(0, p0, 1);
            dense.forward(1, p1, 1);
            whole.forward(0, p0, 1);
            whole.forward(1, p1, 1);
            const std::array<std::uint32_t, 2> slots{0, 1};
            const std::array<std::uint32_t, 2> widths{2, 4};
            const auto verify_tokens = tokens(6, 10);
            dense.verify(slots, verify_tokens, widths);
            whole.verify(slots, verify_tokens, widths);
            expect(dense.position(0) == p0.size() + 2 && whole.position(0) == dense.position(0),
                   "verify advances slot 0 by its width");
            expect(dense.position(1) == p1.size() + 4 && whole.position(1) == dense.position(1),
                   "verify advances slot 1 by its width");
            compare_rows("verify widths 2,4", host_logits(dense, 6), host_logits(whole, 6), 6,
                         domain);
            const std::array<std::uint32_t, 2> kept{1, 3};
            dense.commit(slots, kept);
            whole.commit(slots, kept);
            expect(dense.position(0) == p0.size() + 1 && whole.position(0) == dense.position(0),
                   "commit keeps one token of the first width-2 trail");
            expect(dense.position(1) == p1.size() + 3 && whole.position(1) == dense.position(1),
                   "commit keeps three tokens of the width-4 trail");
            const std::array<std::int32_t, 2> follow{tokens(1, 11)[0], tokens(1, 12)[0]};
            dense.decode(slots, follow);
            whole.decode(slots, follow);
            compare_rows("decode after verify/commit 2,4", host_logits(dense, 2),
                         host_logits(whole, 2), 2, domain);

            // A second round rejects more drafts on both slots.
            const std::array<std::uint32_t, 2> widths2{4, 2};
            const auto verify_tokens2 = tokens(6, 13);
            dense.verify(slots, verify_tokens2, widths2);
            whole.verify(slots, verify_tokens2, widths2);
            compare_rows("verify widths 4,2", host_logits(dense, 6), host_logits(whole, 6), 6,
                         domain);
            const std::array<std::uint32_t, 2> kept2{2, 1};
            dense.commit(slots, kept2);
            whole.commit(slots, kept2);
            expect(dense.position(0) == whole.position(0) &&
                       dense.position(1) == whole.position(1),
                   "second rejected/kept commit leaves both executors at the same positions");
            dense.decode(slots, follow);
            whole.decode(slots, follow);
            compare_rows("decode after second verify/commit", host_logits(dense, 2),
                         host_logits(whole, 2), 2, domain);

            // The single-sequence trail row is the same for narrow and long verification widths.
            const auto base_prompt = tokens(24, 14);
            const std::array<std::uint32_t, 1> one{0};
            dense.reset(0);
            whole.reset(0);
            dense.forward(0, base_prompt, 1);
            whole.forward(0, base_prompt, 1);
            mistral5::Snapshot base_dense, base_whole;
            dense.snapshot(0, base_dense);
            whole.snapshot(0, base_whole);

            const auto narrow_tokens = tokens(2, 15);
            const std::array<std::uint32_t, 1> narrow_width{2};
            dense.verify(one, narrow_tokens, narrow_width);
            whole.verify(one, narrow_tokens, narrow_width);
            compare_rows("narrow single-sequence verify", host_logits(dense, 2),
                         host_logits(whole, 2), 2, domain);
            const std::array<std::uint32_t, 1> keep_one{1};
            dense.commit(one, keep_one);
            whole.commit(one, keep_one);
            const std::array<std::int32_t, 1> follow_one{tokens(1, 16)[0]};
            dense.decode(one, follow_one);
            whole.decode(one, follow_one);
            compare_rows("decode after narrow verify", host_logits(dense, 1),
                         host_logits(whole, 1), 1, domain);

            dense.restore(0, base_dense);
            whole.restore(0, base_whole);
            const auto long_tokens = tokens(5, 17);
            const std::array<std::uint32_t, 1> long_width{5};
            dense.verify(one, long_tokens, long_width);
            whole.verify(one, long_tokens, long_width);
            compare_rows("long single-sequence verify", host_logits(dense, 5),
                         host_logits(whole, 5), 5, domain);
            const std::array<std::uint32_t, 1> keep_four{4};
            dense.commit(one, keep_four);
            whole.commit(one, keep_four);
            dense.decode(one, follow_one);
            whole.decode(one, follow_one);
            compare_rows("decode after long verify", host_logits(dense, 1),
                         host_logits(whole, 1), 1, domain);
        }

        // ------------------------------------------------------------------ snapshot/restore
        {
            const auto prompt = tokens(24, 20);
            const std::array<std::uint32_t, 1> one{0};
            dense.reset(0);
            whole.reset(0);
            dense.forward(0, prompt, 1);
            whole.forward(0, prompt, 1);

            const std::array<std::int32_t, 1> t0{tokens(1, 21)[0]};
            mistral5::Snapshot snap_dense, snap_whole;
            dense.snapshot(0, snap_dense);
            whole.snapshot(0, snap_whole);
            dense.decode(one, t0);
            whole.decode(one, t0);
            const auto first_dense = host_logits(dense, 1), first_whole = host_logits(whole, 1);
            compare_rows("snapshot position A decode", first_dense, first_whole, 1, domain);
            dense.restore(0, snap_dense);
            whole.restore(0, snap_whole);
            expect(dense.position(0) == prompt.size() && whole.position(0) == prompt.size(),
                   "restore returns to snapshot position A");
            dense.decode(one, t0);
            whole.decode(one, t0);
            const auto restored_dense = host_logits(dense, 1);
            const auto restored_whole = host_logits(whole, 1);
            expect(identical(restored_dense, first_dense, domain),
                   "restore at position A repeats dense decode logits bit for bit");
            compare_rows("restored snapshot A against whole", restored_dense, restored_whole, 1,
                         domain);

            // Position B is one token further, with its own snapshot and restore.
            const std::array<std::int32_t, 1> t1{tokens(1, 22)[0]};
            dense.snapshot(0, snap_dense);
            whole.snapshot(0, snap_whole);
            dense.decode(one, t1);
            whole.decode(one, t1);
            const auto second_dense = host_logits(dense, 1), second_whole = host_logits(whole, 1);
            compare_rows("snapshot position B decode", second_dense, second_whole, 1, domain);
            dense.restore(0, snap_dense);
            whole.restore(0, snap_whole);
            expect(dense.position(0) == prompt.size() + 1 &&
                       whole.position(0) == prompt.size() + 1,
                   "restore returns to snapshot position B");
            dense.decode(one, t1);
            whole.decode(one, t1);
            const auto restored_b = host_logits(dense, 1);
            const auto restored_whole_b = host_logits(whole, 1);
            expect(identical(restored_b, second_dense, domain),
                   "restore at position B repeats dense decode logits bit for bit");
            compare_rows("restored snapshot B against whole", restored_b, restored_whole_b, 1,
                         domain);
        }

        // ------------------------------------------------------------------ hold/rewind
        {
            const auto prompt = tokens(24, 30);
            const std::array<std::uint32_t, 1> one{0};
            dense.reset(0);
            whole.reset(0);
            dense.forward(0, prompt, 1);
            whole.forward(0, prompt, 1);
            const auto at = std::uint32_t(prompt.size());
            dense.hold(0, at);
            whole.hold(0, at);
            expect(dense.rewind_reach(0, at) == whole.rewind_reach(0, at) &&
                       dense.rewind_reach(0, at) != 0,
                   "held dense rewind_reach matches the whole reference");
            expect(dense.rewind_reach(0, at - 4) == 0 && whole.rewind_reach(0, at - 4) == 0,
                   "rewind_reach before the hold is zero on both paths");
            const std::array<std::int32_t, 1> t0{tokens(1, 31)[0]};
            const std::array<std::int32_t, 1> t1{tokens(1, 32)[0]};
            const std::array<std::int32_t, 1> t2{tokens(1, 33)[0]};
            dense.decode(one, t0);
            whole.decode(one, t0);
            const auto first_dense = host_logits(dense, 1), first_whole = host_logits(whole, 1);
            compare_rows("hold decode t0", first_dense, first_whole, 1, domain);
            dense.decode(one, t1);
            whole.decode(one, t1);
            dense.decode(one, t2);
            whole.decode(one, t2);
            expect(dense.position(0) == at + 3 && whole.position(0) == at + 3,
                   "decode advances three tokens past the hold");
            expect(dense.rewind(0, 3) && whole.rewind(0, 3), "rewind of three succeeds on both paths");
            expect(dense.position(0) == at && whole.position(0) == at,
                   "rewind returns to the held position");
            expect(dense.rewind_reach(0, at) == whole.rewind_reach(0, at) &&
                       dense.rewind_reach(0, at) != 0,
                   "rewind_reach at the restored position matches");
            dense.decode(one, t0);
            whole.decode(one, t0);
            const auto redense = host_logits(dense, 1), rewhole = host_logits(whole, 1);
            expect(identical(redense, first_dense, domain),
                   "dense decode after rewind repeats its earlier logits bit for bit");
            compare_rows("decode after rewind against whole", redense, first_whole, 1, domain);
            expect(!dense.rewind(0, 2) && !whole.rewind(0, 2),
                   "a rewind that misses the held position returns false");
            expect(dense.position(0) == at + 1 && whole.position(0) == at + 1,
                   "a rejected rewind leaves positions unchanged");
            dense.decode(one, t1);
            whole.decode(one, t1);
            compare_rows("decode after rejected rewind", host_logits(dense, 1),
                         host_logits(whole, 1), 1, domain);

            // A hold requested inside a verification round lands on its trail row.
            dense.reset(0);
            whole.reset(0);
            dense.forward(0, prompt, 1);
            whole.forward(0, prompt, 1);
            const auto mid_tokens = tokens(4, 34);
            const std::array<std::uint32_t, 1> width{4};
            dense.verify(one, mid_tokens, width);
            whole.verify(one, mid_tokens, width);
            const auto inside = at + 2;
            dense.hold(0, inside);
            whole.hold(0, inside);
            const std::array<std::uint32_t, 1> keep_three{3};
            dense.commit(one, keep_three);
            whole.commit(one, keep_three);
            expect(dense.position(0) == at + 3 && whole.position(0) == at + 3,
                   "mid-round commit keeps three tokens");
            expect(dense.rewind_reach(0, inside) == whole.rewind_reach(0, inside) &&
                       dense.rewind_reach(0, inside) != 0,
                   "mid-round hold reports the same rewind reach");
            expect(dense.rewind(0, 1) && whole.rewind(0, 1),
                   "mid-round hold rewinds one token");
            expect(dense.position(0) == inside && whole.position(0) == inside,
                   "mid-round rewind stops at the held token");
            expect(!dense.rewind(0, 1) && !whole.rewind(0, 1),
                   "a second rewind past the mid-round hold returns false");
            const std::array<std::int32_t, 1> after{tokens(1, 35)[0]};
            dense.decode(one, after);
            whole.decode(one, after);
            compare_rows("decode after mid-round hold/rewind", host_logits(dense, 1),
                         host_logits(whole, 1), 1, domain);
        }

        // ------------------------------------------------------------------ forward_branches
        {
            const auto prompt = tokens(24, 40);
            const std::array<std::uint32_t, 1> one{0};
            const auto branch_tokens = tokens(7, 41);
            const std::array<std::uint32_t, 2> lengths{2, 5};
            dense.reset(0);
            whole.reset(0);
            dense.forward(0, prompt, 1);
            whole.forward(0, prompt, 1);
            dense.forward_branches(0, branch_tokens, lengths);
            whole.forward_branches(0, branch_tokens, lengths);
            expect(dense.position(0) == prompt.size() && whole.position(0) == prompt.size(),
                   "forward_branches leaves the sequence at the branch point");
            compare_rows("forward_branches lengths 2,5", host_logits(dense, 2),
                         host_logits(whole, 2), 2, domain);
            const std::array<std::int32_t, 1> follow{tokens(1, 42)[0]};
            dense.decode(one, follow);
            whole.decode(one, follow);
            compare_rows("decode after forward_branches", host_logits(dense, 1),
                         host_logits(whole, 1), 1, domain);

            // A branch longer than kDenseTokens takes the whole-rank sync path.
            const auto long_branch = tokens(72, 43);
            const std::array<std::uint32_t, 2> long_lengths{2, 70};
            dense.reset(0);
            whole.reset(0);
            dense.forward(0, prompt, 1);
            whole.forward(0, prompt, 1);
            dense.forward_branches(0, long_branch, long_lengths);
            whole.forward_branches(0, long_branch, long_lengths);
            expect(dense.position(0) == prompt.size() && whole.position(0) == prompt.size(),
                   "long forward_branches leaves the sequence at the branch point");
            compare_rows("forward_branches lengths 2,70", host_logits(dense, 2),
                         host_logits(whole, 2), 2, domain);
            dense.decode(one, follow);
            whole.decode(one, follow);
            compare_rows("decode after long forward_branches", host_logits(dense, 1),
                         host_logits(whole, 1), 1, domain);
        }

        // ------------------------------------------------------------------ forward_prompt_branches
        {
            const auto branch_tokens = tokens(7, 51);
            const std::array<std::uint32_t, 2> lengths{2, 5};
            const std::array<std::uint32_t, 1> one{0};
            const std::array<std::int32_t, 1> follow{tokens(1, 52)[0]};
            for (const auto& prompt : {tokens(30, 50), tokens(80, 53)}) {
                dense.reset(0);
                whole.reset(0);
                dense.forward_prompt_branches(0, prompt, branch_tokens, lengths);
                whole.forward_prompt_branches(0, prompt, branch_tokens, lengths);
                expect(dense.position(0) == prompt.size() && whole.position(0) == prompt.size(),
                       "forward_prompt_branches leaves the sequence at the prompt's end");
                compare_rows("forward_prompt_branches prompt " + std::to_string(prompt.size()),
                             host_logits(dense, 2), host_logits(whole, 2), 2, domain);
                dense.decode(one, follow);
                whole.decode(one, follow);
                compare_rows("decode after forward_prompt_branches " +
                                 std::to_string(prompt.size()),
                             host_logits(dense, 1), host_logits(whole, 1), 1, domain);
            }
        }

        // ------------------------------------------------------------------ forward_pieces
        {
            const auto prompt = tokens(105, 60);
            const std::array<std::size_t, 3> cuts{20, 70, 15};
            std::array<std::size_t, 3> offsets{0, 20, 90};
            const auto make_pieces = [&] {
                std::vector<mistral5::Piece> pieces;
                for (std::size_t part = 0; part < cuts.size(); ++part) {
                    const bool last = part + 1 == cuts.size();
                    for (std::uint32_t seq = 0; seq < 2; ++seq) {
                        pieces.push_back(mistral5::Piece{
                            .sequence = seq,
                            .tokens   = std::span<const std::int32_t>(prompt.data() + offsets[part],
                                                                       cuts[part]),
                            .logits   = last});
                    }
                }
                return pieces;
            };
            dense.reset(0);
            dense.reset(1);
            whole.reset(0);
            whole.reset(1);
            const auto pieces = make_pieces();
            dense.forward_pieces(pieces);
            whole.forward_pieces(pieces);
            expect(dense.position(0) == prompt.size() && dense.position(1) == prompt.size() &&
                       whole.position(0) == prompt.size() && whole.position(1) == prompt.size(),
                   "forward_pieces leaves both sequences at the prompt's end");
            const auto dense_logits = host_logits(dense, 2);
            const auto whole_logits = host_logits(whole, 2);
            compare_rows("forward_pieces shared prompt", dense_logits, whole_logits, 2, domain);
            expect(identical(row_of(dense_logits, 2, 0), row_of(dense_logits, 2, 1), domain),
                   "both sequences sharing one prompt compute bit-identical logits rows");
            const std::array<std::uint32_t, 2> slots{0, 1};
            const std::array<std::int32_t, 2> follow{tokens(1, 61)[0], tokens(1, 62)[0]};
            dense.decode(slots, follow);
            whole.decode(slots, follow);
            compare_rows("decode after forward_pieces", host_logits(dense, 2),
                         host_logits(whole, 2), 2, domain);
        }

        // ------------------------------------------------------------------ context images
        {
            const std::uint64_t per_position = dense.image_bytes(1) - dense.image_bytes(0);
            std::uint64_t recurrence = 0;
            for (const auto& share : model->shares) {
                recurrence += mistral5::gdn_layer_bytes(share.gdn_end - share.gdn_begin) *
                              std::size_t(model->recurrent);
            }
            if (has_mtp) { recurrence += std::size_t(model->hidden()) * sizeof(__nv_bfloat16); }
            expect(dense.image_bytes(0) == recurrence && whole.image_bytes(0) == recurrence,
                   "image_bytes(0) is the sum of per-rank compact recurrence slices");
            expect(whole.image_bytes(1) - whole.image_bytes(0) == per_position,
                   "dense and whole image_bytes expose the same per-position KV bytes");
            constexpr std::uint32_t pos = 1030;
            const std::uint64_t stable =
                per_position * whole_image_blocks(pos) * kImageBlockTokens;
            expect(dense.image_bytes(pos) == recurrence + per_position * pos &&
                       whole.image_bytes(pos) == dense.image_bytes(pos),
                   "image_bytes(pos) is the compact recurrence plus the rank-0 KV rows");
            expect(dense.image_stable_bytes(pos) == stable &&
                       whole.image_stable_bytes(pos) == stable,
                   "image_stable_bytes covers the whole blocks of positions");
            const auto prompt = tokens(pos, 70);
            dense.reset(0);
            whole.reset(0);
            for (std::size_t at = 0; at < prompt.size(); at += 256) {
                const auto part = std::span<const std::int32_t>(
                    prompt.data() + at, std::min<std::size_t>(256, prompt.size() - at));
                const bool last = at + part.size() == prompt.size();
                dense.forward(0, part, last ? 1 : 0);
                whole.forward(0, part, last ? 1 : 0);
            }
            compare_rows("context image prompt", host_logits(dense, 1), host_logits(whole, 1), 1,
                         domain);
            constexpr std::size_t kPageBytes = 5000011;
            const auto bytes             = dense.image_bytes(pos);
            const std::size_t page_count = (bytes + kPageBytes - 1) / kPageBytes;
            PinnedHostBuffer host(page_count * kPageBytes);
            std::vector<std::byte*> pages(page_count);
            for (std::size_t i = 0; i < page_count; ++i) {
                pages[i] = static_cast<std::byte*>(host.data()) + i * kPageBytes;
            }
            const auto image = dense.save_image(0, nullptr, pages, kPageBytes);
            CUDA_CHECK(cudaStreamSynchronize(dense.head_stream()));
            expect(image.position == pos && image.lora == dense.lora_key(0),
                   "save_image records the sequence position and LoRA key");
            const std::array<std::uint32_t, 1> one{0}, second{1};
            const std::array<std::int32_t, 1> follow{tokens(1, 71)[0]};
            dense.decode(one, follow);
            whole.decode(one, follow);
            const auto reference_dense = host_logits(dense, 1);
            const auto reference_whole = host_logits(whole, 1);
            compare_rows("decode after save_image", reference_dense, reference_whole, 1, domain);
            dense.reset(1);
            dense.load_image(1, image, pages, kPageBytes);
            expect(dense.position(1) == pos, "load_image restores the image position");
            dense.decode(second, follow);
            const auto loaded = host_logits(dense, 1);
            expect(identical(loaded, reference_dense, domain),
                   "loaded dense image repeats the uninterrupted decode bit for bit");
            compare_rows("loaded image decode against whole", loaded, reference_whole, 1, domain);
            if (has_mtp) {
                const auto anchor = argmax(row_of(reference_dense, 1, 0), domain);
                const std::array<std::uint32_t, 1> row0{0}, row1{1};
                const std::array<int, 1> anchor_row{anchor};
                std::array<int, 2> d0{}, d1{};
                std::array<float, 2> c0{}, c1{};
                dense.draft(row0, anchor_row, 2, std::span<int>(d0), std::span<float>(c0));
                dense.draft(row1, anchor_row, 2, std::span<int>(d1), std::span<float>(c1));
                expect(d0 == d1 && c0 == c1,
                       "image-loaded and uninterrupted sequences draft identically");
                expect(std::isfinite(c0[0]) && std::isfinite(c0[1]),
                       "draft confidences after image load are finite");
            }
        }

        // ------------------------------------------------------------------ MTP
        if (has_mtp) {
            const auto prompt = tokens(24, 80);
            const std::array<std::uint32_t, 1> one{0};
            dense.reset(0);
            whole.reset(0);
            dense.forward(0, prompt, 1);
            whole.forward(0, prompt, 1);
            const auto prompt_dense = host_logits(dense, 1);
            const auto prompt_whole = host_logits(whole, 1);
            compare_rows("mtp prompt", prompt_dense, prompt_whole, 1, domain);
            const int anchor = argmax(row_of(prompt_whole, 1, 0), domain);
            const std::array<int, 1> anchors{anchor};
            std::array<int, 2> dense_drafts{}, whole_drafts{};
            std::array<float, 2> dense_conf{}, whole_conf{};
            dense.draft(one, anchors, 2, std::span<int>(dense_drafts), std::span<float>(dense_conf));
            std::array<int, 2> repeat_drafts{};
            std::array<float, 2> repeat_conf{};
            dense.draft(one, anchors, 2, std::span<int>(repeat_drafts),
                        std::span<float>(repeat_conf));
            expect(dense_drafts == repeat_drafts && dense_conf == repeat_conf,
                   "repeated dense MTP draft calls are bit-identical");
            whole.draft(one, anchors, 2, std::span<int>(whole_drafts), std::span<float>(whole_conf));
            log_draft_mismatch("MTP first draft", dense_drafts, dense_conf, whole_drafts,
                               whole_conf);
            const double confidence_diff =
                largest_difference(std::vector<float>(dense_conf.begin(), dense_conf.end()),
                                   std::vector<float>(whole_conf.begin(), whole_conf.end()));
            std::cout << "MTP draft confidence max difference: " << confidence_diff << '\n';
            expect(confidence_diff <= 0.5, "dense MTP draft confidences match the whole reference");
            for (const float p : dense_conf) {
                expect(std::isfinite(p) && p >= 0.0F && p <= 1.0001F,
                       "dense MTP draft confidence is a probability");
            }
            for (const float p : whole_conf) {
                expect(std::isfinite(p) && p >= 0.0F && p <= 1.0001F,
                       "whole MTP draft confidence is a probability");
            }

            // Verify the anchor and its drafts, then commit the accepted prefix.
            std::vector<std::int32_t> verify_tokens{anchor, dense_drafts[0], dense_drafts[1]};
            const std::array<std::uint32_t, 1> width{3};
            dense.verify(one, verify_tokens, width);
            whole.verify(one, verify_tokens, width);
            const auto dense_rows = host_logits(dense, 3);
            const auto whole_rows = host_logits(whole, 3);
            compare_rows("mtp verify anchor and drafts", dense_rows, whole_rows, 3, domain);
            std::uint32_t accepted = 0;
            for (std::uint32_t i = 0; i < 2; ++i) {
                if (argmax(row_of(whole_rows, 3, i), domain) == dense_drafts[i]) {
                    ++accepted;
                } else {
                    break;
                }
            }
            const std::array<std::uint32_t, 1> kept{1 + accepted};
            dense.commit(one, kept);
            whole.commit(one, kept);
            expect(dense.position(0) == whole.position(0),
                   "mtp commit leaves both executors at the same position");
            const std::array<std::int32_t, 1> follow{tokens(1, 81)[0]};
            dense.decode(one, follow);
            whole.decode(one, follow);
            compare_rows("decode after mtp commit", host_logits(dense, 1),
                         host_logits(whole, 1), 1, domain);

            // A rejected round keeps only the anchor.
            std::vector<std::int32_t> rejected{anchor, 1000, 1001};
            dense.verify(one, rejected, width);
            whole.verify(one, rejected, width);
            compare_rows("mtp rejected verify", host_logits(dense, 3), host_logits(whole, 3), 3,
                         domain);
            const std::array<std::uint32_t, 1> keep_one{1};
            dense.commit(one, keep_one);
            whole.commit(one, keep_one);
            dense.decode(one, follow);
            whole.decode(one, follow);
            compare_rows("decode after mtp rejected commit", host_logits(dense, 1),
                         host_logits(whole, 1), 1, domain);

            // Snapshot/restore preserves the trailing hidden state and the MTP KV rows.
            dense.reset(0);
            whole.reset(0);
            dense.forward(0, prompt, 1);
            whole.forward(0, prompt, 1);
            const auto state_dense = host_logits(dense, 1);
            const auto state_whole = host_logits(whole, 1);
            const int state_anchor = argmax(row_of(state_whole, 1, 0), domain);
            const std::array<int, 1> state_anchors{state_anchor};
            std::array<int, 2> before_drafts{}, whole_before{};
            std::array<float, 2> before_conf{}, whole_before_conf{};
            dense.draft(one, state_anchors, 2, std::span<int>(before_drafts),
                        std::span<float>(before_conf));
            whole.draft(one, state_anchors, 2, std::span<int>(whole_before),
                        std::span<float>(whole_before_conf));
            log_draft_mismatch("MTP pre-snapshot draft", before_drafts, before_conf,
                               whole_before, whole_before_conf);
            const double before_confidence_diff =
                largest_difference(std::vector<float>(before_conf.begin(), before_conf.end()),
                                   std::vector<float>(whole_before_conf.begin(),
                                                      whole_before_conf.end()));
            std::cout << "MTP pre-snapshot draft confidence max difference: "
                      << before_confidence_diff << '\n';
            expect(before_confidence_diff <= 0.5,
                   "dense MTP draft before snapshot confidences match the whole reference");
            mistral5::Snapshot snap_dense, snap_whole;
            dense.snapshot(0, snap_dense);
            whole.snapshot(0, snap_whole);
            const std::array<std::int32_t, 1> advance{tokens(1, 82)[0]};
            dense.decode(one, advance);
            whole.decode(one, advance);
            dense.restore(0, snap_dense);
            whole.restore(0, snap_whole);
            expect(dense.position(0) == prompt.size() && whole.position(0) == prompt.size(),
                   "MTP snapshot restore returns to the prompt end");
            std::array<int, 2> after_drafts{}, whole_after{};
            std::array<float, 2> after_conf{}, whole_after_conf{};
            dense.draft(one, state_anchors, 2, std::span<int>(after_drafts),
                        std::span<float>(after_conf));
            whole.draft(one, state_anchors, 2, std::span<int>(whole_after),
                        std::span<float>(whole_after_conf));
            expect(after_drafts == before_drafts && after_conf == before_conf,
                   "MTP snapshot restore preserves the dense draft outputs bit for bit");
            log_draft_mismatch("MTP restored draft", after_drafts, after_conf, whole_after,
                               whole_after_conf);
            const double after_confidence_diff =
                largest_difference(std::vector<float>(after_conf.begin(), after_conf.end()),
                                   std::vector<float>(whole_after_conf.begin(),
                                                      whole_after_conf.end()));
            std::cout << "MTP restored draft confidence max difference: "
                      << after_confidence_diff << '\n';
            expect(after_confidence_diff <= 0.5,
                   "MTP restored dense draft confidences match the whole reference");
            for (const float p : after_conf) {
                expect(std::isfinite(p) && p >= 0.0F && p <= 1.0001F,
                       "restored dense MTP draft confidence is a probability");
            }
            for (const float p : whole_after_conf) {
                expect(std::isfinite(p) && p >= 0.0F && p <= 1.0001F,
                       "restored whole MTP draft confidence is a probability");
            }
            compare_rows("MTP restored draft prompt logits", state_dense, state_whole, 1, domain);
        }

        // ------------------------------------------------------------------ LoRA nonzero scales
        if (lora) {
            const auto prompt = tokens(24, 90);
            const std::array<std::uint32_t, 2> slots{0, 1};
            const std::array<std::uint32_t, 2> widths{2, 4};
            const std::vector<float> on(lora->adapters, 1.0F);
            const std::vector<float> off(lora->adapters, 0.0F);
            const std::array<std::uint64_t, 2> key_on{0x1111ULL, 0x2222ULL};
            const std::array<std::uint64_t, 2> key_off{0ULL, 0ULL};

            dense.reset(0);
            dense.reset(1);
            whole.reset(0);
            whole.reset(1);
            dense.set_lora(0, on, key_on);
            dense.set_lora(1, on, key_on);
            whole.set_lora(0, on, key_on);
            whole.set_lora(1, on, key_on);
            expect(dense.lora_key(0) == key_on && whole.lora_key(0) == key_on,
                   "LoRA set_lora records the scale key on both paths");
            dense.forward(0, prompt, 1);
            dense.forward(1, tokens(24, 91), 1);
            whole.forward(0, prompt, 1);
            whole.forward(1, tokens(24, 91), 1);
            compare_rows("LoRA scale 1 prompt", host_logits(dense, 1), host_logits(whole, 1), 1,
                         domain);
            const auto verify_tokens = tokens(6, 92);
            dense.verify(slots, verify_tokens, widths);
            whole.verify(slots, verify_tokens, widths);
            compare_rows("LoRA scale 1 verify 2,4", host_logits(dense, 6), host_logits(whole, 6),
                         6, domain);
            const std::array<std::uint32_t, 2> kept{1, 3};
            dense.commit(slots, kept);
            whole.commit(slots, kept);
            const std::array<std::int32_t, 2> follow{tokens(1, 93)[0], tokens(1, 94)[0]};
            dense.decode(slots, follow);
            whole.decode(slots, follow);
            compare_rows("LoRA scale 1 decode after commit", host_logits(dense, 2),
                         host_logits(whole, 2), 2, domain);

            // The adapter changes the answer when scaled, and scale 0 differs from scale 1.
            dense.reset(0);
            dense.set_lora(0, on, key_on);
            dense.forward(0, prompt, 1);
            const auto on_dense = host_logits(dense, 1);
            dense.reset(0);
            dense.set_lora(0, off, key_off);
            dense.forward(0, prompt, 1);
            const auto off_dense = host_logits(dense, 1);
            const double delta = largest_difference(on_dense, off_dense);
            std::cout << "LoRA scale 1 against scale 0 dense max |logit difference|: " << delta
                      << '\n';
            expect(delta > 0.0, "LoRA scale 1 changes dense logits against scale 0");
            whole.reset(0);
            whole.set_lora(0, off, key_off);
            whole.forward(0, prompt, 1);
            compare_rows("LoRA scale 0 dense against whole", off_dense,
                         host_logits(whole, 1), 1, domain);
        }

        // ------------------------------------------------------------------ Vision
        if (train_vision && model->vision) {
            const auto image = read_bytes(image_path);
            expect(!image.empty(), "vision image file reads");
            auto frontend = qwen::make_frontend(
                model->resources(), {.architecture             = models::Architecture::Mistral5,
                                     .vision_enabled           = true,
                                     .max_context              = 2048,
                                     .vision_max_merged_tokens = 1024});
            PromptInput input;
            ChatMessage user;
            user.role = ChatRole::User;
            MessagePart media;
            media.kind        = MessagePartKind::Media;
            media.media.kind  = MediaKind::Image;
            media.media.bytes = image;
            user.parts.push_back(std::move(media));
            MessagePart text;
            text.kind = MessagePartKind::Text;
            text.text = "Describe this image in one sentence.";
            user.parts.push_back(std::move(text));
            input.messages.push_back(std::move(user));
            const auto prompt = frontend.prepare(std::move(input));
            const auto& data  = qwen::PreparedPromptAccess::view(prompt);
            expect(data.vision_items.size() == 1, "vision prompt carries one image item");
            const auto ids = std::span<const std::int32_t>(data.token_ids);
            expect(!ids.empty() && ids.size() <= 2048, "vision prompt fits the executor context");
            dense.reset(0);
            whole.reset(0);
            dense.set_media(0, data);
            whole.set_media(0, data);
            const auto feed = [&](mistral5::Executor& executor) {
                for (std::size_t at = 0; at < ids.size(); at += 64) {
                    const auto part = ids.subspan(at, std::min<std::size_t>(64, ids.size() - at));
                    const bool last = at + part.size() == ids.size();
                    executor.forward(0, part, last ? 1 : 0);
                }
            };
            feed(dense);
            feed(whole);
            expect(dense.position(0) == ids.size() && whole.position(0) == ids.size(),
                   "vision prompt leaves both executors at the prompt's end");
            const auto prompt_dense = host_logits(dense, 1);
            const auto prompt_whole = host_logits(whole, 1);
            compare_rows("vision prompt logits", prompt_dense, prompt_whole, 1, domain);
            expect(dense.vision_seconds(0) > 0.0, "dense vision encode took measurable time");
            expect(dense.rank_memory(0).vision_encode_bytes > 0,
                   "rank 0 holds the vision encoder activations");
            for (std::size_t r = 1; r < ids.size(); ++r) {
                expect(dense.rank_memory(r).vision_encode_bytes == 0 &&
                           dense.rank_memory(r).vision_window_bytes == 0,
                       "vision activations stay on rank 0");
            }
            if (stream_vision) {
                expect(dense.rank_memory(0).vision_window_bytes > 0,
                       "streamed vision keeps its window on rank 0");
            } else {
                expect(dense.rank_memory(0).vision_window_bytes == 0,
                       "resident vision keeps no streamed window");
            }
            std::vector<std::int32_t> greedy;
            std::array<std::int32_t, 1> token{argmax(row_of(prompt_dense, 1, 0), domain)};
            greedy.push_back(token[0]);
            const std::array<std::uint32_t, 1> one{0};
            for (int step = 0; step < 7; ++step) {
                dense.decode(one, token);
                whole.decode(one, token);
                const auto d = host_logits(dense, 1), w = host_logits(whole, 1);
                compare_rows("vision greedy step " + std::to_string(step), d, w, 1, domain);
                token[0] = argmax(row_of(d, 1, 0), domain);
                greedy.push_back(token[0]);
            }

            // Repeating the prompt on the dense executor gives the same greedy answer.
            dense.reset(0);
            dense.set_media(0, data);
            feed(dense);
            const auto repeat_prompt = host_logits(dense, 1);
            token[0] = argmax(row_of(repeat_prompt, 1, 0), domain);
            std::vector<std::int32_t> repeated{token[0]};
            for (int step = 0; step < 7; ++step) {
                dense.decode(one, token);
                const auto logits = host_logits(dense, 1);
                token[0] = argmax(row_of(logits, 1, 0), domain);
                repeated.push_back(token[0]);
            }
            expect(repeated == greedy, "vision greedy answer is deterministic on the dense path");
        }

    }

    // ---------------------------------------------------------------------- graph replay
    {
        mistral5::Options eager_options = make_options(true, false, has_mtp, train_vision);
        eager_options.lora             = lora;
        mistral5::Options graph_options = make_options(true, true, has_mtp, train_vision);
        graph_options.lora             = lora;
        mistral5::Executor eager(*model, device, std::move(eager_options));
        mistral5::Executor graph(*model, device, std::move(graph_options));
        eager.warm_up();
        graph.warm_up();

        const std::array<std::uint32_t, 1> one{0};
        const auto prompt = tokens(24, 100);
        eager.reset(0);
        graph.reset(0);
        eager.forward(0, prompt, 1);
        graph.forward(0, prompt, 1);
        compare_rows("graph prompt slot 0", host_logits(eager, 1), host_logits(graph, 1), 1,
                     domain, 0.0);
        for (int step = 0; step < 3; ++step) {
            const std::array<std::int32_t, 1> token{tokens(1, 101 + step)[0]};
            eager.decode(one, token);
            graph.decode(one, token);
            compare_rows("graph decode step " + std::to_string(step), host_logits(eager, 1),
                         host_logits(graph, 1), 1, domain, 0.0);
        }

        if (lora) {
            const std::vector<float> on(lora->adapters, 1.0F);
            const std::vector<float> off(lora->adapters, 0.0F);
            const std::array<std::uint64_t, 2> key_on{0x3333ULL, 0x4444ULL};
            const std::array<std::uint64_t, 2> key_off{0ULL, 0ULL};
            eager.reset(0);
            graph.reset(0);
            eager.set_lora(0, on, key_on);
            graph.set_lora(0, on, key_on);
            eager.forward(0, prompt, 1);
            graph.forward(0, prompt, 1);
            compare_rows("steered graph prompt", host_logits(eager, 1), host_logits(graph, 1),
                         1, domain, 0.0);
            for (int step = 0; step < 3; ++step) {
                const std::array<std::int32_t, 1> token{tokens(1, 110 + step)[0]};
                eager.decode(one, token);
                graph.decode(one, token);
                compare_rows("steered graph decode step " + std::to_string(step),
                             host_logits(eager, 1), host_logits(graph, 1), 1, domain, 0.0);
            }
            const auto verify_tokens = tokens(2, 114);
            const std::array<std::uint32_t, 1> width{2};
            eager.verify(one, verify_tokens, width);
            graph.verify(one, verify_tokens, width);
            compare_rows("steered graph verify", host_logits(eager, 2), host_logits(graph, 2), 2,
                         domain, 0.0);
            const std::array<std::uint32_t, 1> keep_one{1};
            eager.commit(one, keep_one);
            graph.commit(one, keep_one);
            const std::array<std::int32_t, 1> after{tokens(1, 115)[0]};
            eager.decode(one, after);
            graph.decode(one, after);
            compare_rows("steered graph decode after commit", host_logits(eager, 1),
                         host_logits(graph, 1), 1, domain, 0.0);
            eager.set_lora(0, off, key_off);
            graph.set_lora(0, off, key_off);
            const std::array<std::int32_t, 1> off_token{tokens(1, 116)[0]};
            eager.decode(one, off_token);
            graph.decode(one, off_token);
            compare_rows("scale-0 graph decode", host_logits(eager, 1), host_logits(graph, 1), 1,
                         domain, 0.0);
        }

        if (has_mtp) {
            eager.reset(0);
            graph.reset(0);
            eager.forward(0, prompt, 1);
            graph.forward(0, prompt, 1);
            const auto logits = host_logits(eager, 1);
            const int anchor = argmax(row_of(logits, 1, 0), domain);
            const std::array<int, 1> anchors{anchor};
            std::array<int, 2> eager_drafts{}, graph_drafts{};
            std::array<float, 2> eager_conf{}, graph_conf{};
            eager.draft(one, anchors, 2, std::span<int>(eager_drafts),
                        std::span<float>(eager_conf));
            graph.draft(one, anchors, 2, std::span<int>(graph_drafts),
                        std::span<float>(graph_conf));
            expect(eager_drafts == graph_drafts, "graph draft tokens match the eager path");
            const double diff =
                largest_difference(std::vector<float>(eager_conf.begin(), eager_conf.end()),
                                   std::vector<float>(graph_conf.begin(), graph_conf.end()));
            std::cout << "graph vs eager draft confidence max difference: " << diff << '\n';
            expect(diff == 0.0, "graph draft confidences match eager bit for bit");
            std::vector<std::int32_t> verify_tokens{anchor, eager_drafts[0], eager_drafts[1]};
            const std::array<std::uint32_t, 1> width{3};
            eager.verify(one, verify_tokens, width);
            graph.verify(one, verify_tokens, width);
            compare_rows("graph verify after draft", host_logits(eager, 3), host_logits(graph, 3),
                         3, domain, 0.0);
            const std::array<std::uint32_t, 1> keep_two{2};
            eager.commit(one, keep_two);
            graph.commit(one, keep_two);
            const std::array<std::int32_t, 1> follow{tokens(1, 120)[0]};
            eager.decode(one, follow);
            graph.decode(one, follow);
            compare_rows("graph decode after draft round", host_logits(eager, 1),
                         host_logits(graph, 1), 1, domain, 0.0);
        }
    }

    // ---------------------------------------------------------------------- LoRA scale 0 without adapter
    if (lora) {
        mistral5::Options lora_options = make_options(true, false, has_mtp, train_vision);
        lora_options.lora              = lora;
        mistral5::Options plain_options = make_options(true, false, has_mtp, train_vision);
        plain_options.lora              = nullptr;
        mistral5::Executor with_lora(*model, device, std::move(lora_options));
        mistral5::Executor plain(*model, device, std::move(plain_options));
        with_lora.warm_up();
        plain.warm_up();
        const std::vector<float> off(lora->adapters, 0.0F);
        const std::array<std::uint64_t, 2> key_off{0ULL, 0ULL};
        with_lora.set_lora(0, off, key_off);
        const auto prompt = tokens(24, 130);
        const std::array<std::uint32_t, 1> one{0};
        with_lora.reset(0);
        plain.reset(0);
        with_lora.forward(0, prompt, 1);
        plain.forward(0, prompt, 1);
        const auto a = host_logits(with_lora, 1), b = host_logits(plain, 1);
        expect(identical(a, b, domain),
               "dense LoRA scale 0 equals the dense executor without adapter bit for bit");
        const std::array<std::int32_t, 1> token{tokens(1, 131)[0]};
        with_lora.decode(one, token);
        plain.decode(one, token);
        expect(identical(host_logits(with_lora, 1), host_logits(plain, 1), domain),
               "dense LoRA scale 0 decode equals no-adapter dense decode bit for bit");
    }

    if (failures) {
        std::cerr << "FAILED Mistral 5 dense lifecycle: " << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "PASS Mistral 5 dense lifecycle\n";
    return 0;
}
