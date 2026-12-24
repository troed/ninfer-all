// Mistral 5 dense tensor parallelism inside the executor on real artifacts (skipped without
// one), against the whole-rank path and between graph replay and eager dense calls:
//   NINFER_MISTRAL5_ARTIFACT        a .ninfer of the family
//   NINFER_MISTRAL5_DENSE_DEVICES   comma-separated device ids (default 0,1)
//   NINFER_MISTRAL5_EXPERTS         device, host or disk places the routed experts (default disk)
#include "artifact/reader.h"
#include "core/device.h"
#include "models/mistral5/executor.h"
#include "models/mistral5/model.h"
#include "models/mistral5/shares.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace ninfer;
namespace mistral5 = ninfer::models::mistral5;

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

mistral5::Options make_options(bool dense_parallel, bool cuda_graphs) {
    mistral5::Options options;
    options.max_context       = 512;
    options.sequences         = 2;
    options.prefill_chunk     = 128;
    options.lookup_tokens     = 4;
    options.mtp_tokens        = 0;
    options.trail_rows        = 4;
    options.expert_parallel   = true;
    options.expert_cache_bytes = 0;
    options.dense_parallel    = dense_parallel;
    options.cuda_graphs       = cuda_graphs;
    return options;
}

// Compares a call's logit rows against the whole reference. Permitted FP32 projection
// reassociation with one BF16 rounding per dense exchange propagates through the layers to
// deterministic logit drift: on the NemoChonk Nano real artifact the measured maximum is 3.877,
// so 8.0 gives about 2x headroom while still catching wrong weights, missing layers or math
// regressions. Where the call is a decode or verification row whose argmax the test relies on,
// the whole argmax must match unless the whole reference's top-1/top-2 margin is a close tie
// (the measured lone flip had a whole margin of 0.125). Graph replay vs eager calls pass a zero
// bound and stay bit-identical.
constexpr double kDenseLogitBound = 8.0;
constexpr float kCloseTieMargin   = 0.5f;

// Margin between a logit row's largest and second-largest values.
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

} // namespace

int main() {
    const char* artifact_path = std::getenv("NINFER_MISTRAL5_ARTIFACT");
    if (artifact_path == nullptr) {
        std::cout << "SKIP Mistral 5 dense TP: NINFER_MISTRAL5_ARTIFACT unset\n";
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
        std::cout << "SKIP Mistral 5 dense TP: requested devices unavailable\n";
        return 77;
    }

    DeviceContext device(ids);
    device.bind_to_current_thread();
    const artifact::Reader reader(artifact_path);
    const std::vector<double> dense_split{1.0, 1.0};
    const std::vector<double> expert_split =
        place == ExpertResidency::Device ? std::vector<double>{1.0, 1.0} : std::vector<double>{};
    auto model = mistral5::load(reader, artifact_path, place, {}, /*mtp*/ false, /*draft_head*/ false,
                                /*vision*/ false, /*stream_vision*/ false, /*host_embedding*/ false,
                                device, nullptr, expert_split, {}, dense_split);
    if (!model) {
        std::cerr << "FAIL Mistral 5 dense TP did not load\n";
        return 1;
    }
    if (model->shares.size() != ids.size()) {
        std::cerr << "FAIL Mistral 5 dense TP loaded " << model->shares.size()
                  << " shares for " << ids.size() << " devices\n";
        return 1;
    }
    std::cout << "Mistral 5 dense TP devices " << ids.size() << ", experts "
              << (place == ExpertResidency::Disk ? "disk"
                  : place == ExpertResidency::Host ? "host" : "device")
              << '\n';
    const auto domain = std::int32_t(model->resources().public_token_count);

    mistral5::Executor dense(*model, device, make_options(true, true));
    dense.warm_up();
    // On a 12 GiB card the loaded model plus two executors' expert banks fit, three do not; the
    // whole-rank reference runs against `dense` here and is released before the eager dense
    // executor is constructed for graph replay.
    {
        mistral5::Executor whole(*model, device, make_options(false, false));
        whole.warm_up();

        // Short prompt on the dense path, then greedy decode beside the whole-rank path.
        {
            const auto prompt = tokens(32, 1);
            dense.reset(0);
            whole.reset(0);
            dense.forward(0, prompt, 1);
            whole.forward(0, prompt, 1);
            const auto dense_logits = host_logits(dense, 1);
            const auto whole_logits = host_logits(whole, 1);
            compare_rows("short prompt", dense_logits, whole_logits, 1, domain, kDenseLogitBound, false);
            std::int32_t next = argmax(row_of(whole_logits, 1, 0), domain);
            for (int step = 0; step < 24; ++step) {
                const std::array<std::uint32_t, 1> slots{0};
                const std::array<std::int32_t, 1> token{next};
                dense.decode(slots, token);
                whole.decode(slots, token);
                const auto tested = host_logits(dense, 1), reference = host_logits(whole, 1);
                compare_rows("short decode step " + std::to_string(step), tested, reference, 1, domain);
                next = argmax(row_of(reference, 1, 0), domain);
            }
        }

        // Long prompt: the dense executor gathers its replicated state, runs the whole rank-0 path
        // and scatters it back, so the prompt logits are bit-identical to the whole executor's.
        {
            const auto prompt = tokens(128, 2);
            dense.reset(0);
            whole.reset(0);
            dense.forward(0, prompt, 1);
            whole.forward(0, prompt, 1);
            const auto tested = host_logits(dense, 1), reference = host_logits(whole, 1);
            std::cout << "long prompt max |logit difference|: "
                      << largest_difference(tested, reference) << '\n';
            expect(identical(tested, reference, domain),
                   "long prompt logits are bit-identical to the whole path");
            std::int32_t next = argmax(row_of(reference, 1, 0), domain);
            for (int step = 0; step < 12; ++step) {
                const std::array<std::uint32_t, 1> slots{0};
                const std::array<std::int32_t, 1> token{next};
                dense.decode(slots, token);
                whole.decode(slots, token);
                const auto a = host_logits(dense, 1), b = host_logits(whole, 1);
                compare_rows("long decode step " + std::to_string(step), a, b, 1, domain);
                next = argmax(row_of(b, 1, 0), domain);
            }
        }

        // A second whole-path prompt after dense decode, then transitions between dense short chunks
        // and whole long chunks on one sequence.
        {
            const auto second = tokens(96, 3);
            dense.reset(0);
            whole.reset(0);
            dense.forward(0, second, 1);
            whole.forward(0, second, 1);
            const auto a = host_logits(dense, 1), b = host_logits(whole, 1);
            expect(identical(a, b, domain), "second long prompt logits are bit-identical");
            std::int32_t next = argmax(row_of(b, 1, 0), domain);
            for (int step = 0; step < 4; ++step) {
                const std::array<std::uint32_t, 1> slots{0};
                const std::array<std::int32_t, 1> token{next};
                dense.decode(slots, token);
                whole.decode(slots, token);
                const auto x = host_logits(dense, 1), y = host_logits(whole, 1);
                compare_rows("second prompt decode " + std::to_string(step), x, y, 1, domain);
                next = argmax(row_of(y, 1, 0), domain);
            }

            const auto head  = tokens(32, 4);
            const auto tail  = tokens(96, 5);
            dense.reset(0);
            whole.reset(0);
            dense.forward(0, head, 1);
            whole.forward(0, head, 1);
            compare_rows("short then long head", host_logits(dense, 1), host_logits(whole, 1), 1,
                         domain, kDenseLogitBound, false);
            dense.forward(0, tail, 1);
            whole.forward(0, tail, 1);
            compare_rows("short then long tail", host_logits(dense, 1), host_logits(whole, 1), 1,
                         domain, kDenseLogitBound, false);
            next = argmax(row_of(host_logits(whole, 1), 1, 0), domain);
            for (int step = 0; step < 4; ++step) {
                const std::array<std::uint32_t, 1> slots{0};
                const std::array<std::int32_t, 1> token{next};
                dense.decode(slots, token);
                whole.decode(slots, token);
                const auto x = host_logits(dense, 1), y = host_logits(whole, 1);
                compare_rows("short-long decode " + std::to_string(step), x, y, 1, domain);
                next = argmax(row_of(y, 1, 0), domain);
            }

            dense.reset(0);
            whole.reset(0);
            dense.forward(0, tokens(128, 6), 1);
            whole.forward(0, tokens(128, 6), 1);
            expect(identical(host_logits(dense, 1), host_logits(whole, 1), domain),
                   "long then short prompt starts from identical state");
            dense.forward(0, tokens(32, 7), 1);
            whole.forward(0, tokens(32, 7), 1);
            compare_rows("long then short tail", host_logits(dense, 1), host_logits(whole, 1), 1,
                         domain, kDenseLogitBound, false);
        }

        // Two sequence slots decoded together in both orders, then verified with mixed widths.
        {
            const auto p0 = tokens(24, 11), p1 = tokens(37, 17);
            dense.reset(0);
            dense.reset(1);
            whole.reset(0);
            whole.reset(1);
            dense.forward(0, p0, 1);
            dense.forward(1, p1, 1);
            whole.forward(0, p0, 1);
            whole.forward(1, p1, 1);

            const std::array<std::uint32_t, 2> slots{0, 1};
            const auto first_tokens = tokens(2, 40);
            dense.decode(slots, first_tokens);
            whole.decode(slots, first_tokens);
            compare_rows("together decode 0,1", host_logits(dense, 2), host_logits(whole, 2), 2, domain);
            const auto whole_a = host_logits(whole, 2);
            const std::int32_t next0 = argmax(row_of(whole_a, 2, 0), domain);
            const std::int32_t next1 = argmax(row_of(whole_a, 2, 1), domain);

            const std::array<std::uint32_t, 2> reversed{1, 0};
            const std::array<std::int32_t, 2> reverse_tokens{next1, next0};
            dense.decode(reversed, reverse_tokens);
            whole.decode(reversed, reverse_tokens);
            compare_rows("together decode 1,0", host_logits(dense, 2), host_logits(whole, 2), 2,
                         domain);
            const auto whole_b = host_logits(whole, 2);
            const std::int32_t n0 = argmax(row_of(whole_b, 2, 1), domain);
            const std::int32_t n1 = argmax(row_of(whole_b, 2, 0), domain);

            dense.reset(0);
            dense.reset(1);
            whole.reset(0);
            whole.reset(1);
            dense.forward(0, p0, 1);
            dense.forward(1, p1, 1);
            whole.forward(0, p0, 1);
            whole.forward(1, p1, 1);
            const auto verify_tokens = tokens(6, 50);
            const std::array<std::uint32_t, 2> widths{2, 4};
            dense.verify(slots, verify_tokens, widths);
            whole.verify(slots, verify_tokens, widths);
            expect(dense.position(0) == whole.position(0) && dense.position(0) == p0.size() + 2,
                   "verify advances the first slot by its width");
            expect(dense.position(1) == whole.position(1) && dense.position(1) == p1.size() + 4,
                   "verify advances the second slot by its width");
            compare_rows("together verify 2,4", host_logits(dense, 6), host_logits(whole, 6), 6,
                         domain);
            const std::array<std::uint32_t, 2> kept{1, 3};
            dense.commit(slots, kept);
            whole.commit(slots, kept);
            expect(dense.position(0) == whole.position(0) && dense.position(1) == whole.position(1),
                   "commit leaves both executors at the same positions");
            const std::array<std::int32_t, 2> follow{n0, n1};
            dense.decode(slots, follow);
            whole.decode(slots, follow);
            compare_rows("decode after verify/commit", host_logits(dense, 2), host_logits(whole, 2), 2,
                         domain);
        }

        // Repeated identical dense calls are bit-identical, including across snapshot/restore.
        {
            const auto prompt = tokens(16, 8);
            dense.reset(0);
            whole.reset(0);
            dense.forward(0, prompt, 1);
            whole.forward(0, prompt, 1);
            mistral5::Snapshot snapshot;
            dense.snapshot(0, snapshot);
            const std::array<std::uint32_t, 1> slots{0};
            const std::array<std::int32_t, 1> token{tokens(1, 60)[0]};
            dense.decode(slots, token);
            whole.decode(slots, token);
            const auto first = host_logits(dense, 1);
            compare_rows("deterministic dense reference", first, host_logits(whole, 1), 1, domain);
            dense.restore(0, snapshot);
            dense.decode(slots, token);
            const auto again = host_logits(dense, 1);
            expect(identical(first, again, domain), "restored dense call repeats bit for bit");
        }
    }

    // Graph replay against eager dense calls: decode, pair decode in both orders, pair verify,
    // commit and positions all advance without stale inputs. Replay stays bit-identical to eager
    // (zero logit bound).
    {
        mistral5::Executor dense_eager(*model, device, make_options(true, false));
        dense_eager.warm_up();
        const auto p0 = tokens(32, 21), p1 = tokens(17, 31);
        dense.reset(0);
        dense.reset(1);
        dense_eager.reset(0);
        dense_eager.reset(1);
        dense.forward(0, p0, 1);
        dense_eager.forward(0, p0, 1);
        compare_rows("graph prompt slot 0", host_logits(dense, 1), host_logits(dense_eager, 1), 1,
                     domain, 0.0);
        dense.forward(1, p1, 1);
        dense_eager.forward(1, p1, 1);
        compare_rows("graph prompt slot 1", host_logits(dense, 1), host_logits(dense_eager, 1), 1,
                     domain, 0.0);

        const std::array<std::uint32_t, 1> one{0};
        for (int step = 0; step < 3; ++step) {
            const std::array<std::int32_t, 1> token{tokens(1, 70 + step)[0]};
            dense.decode(one, token);
            dense_eager.decode(one, token);
            const auto a = host_logits(dense, 1), b = host_logits(dense_eager, 1);
            compare_rows("graph single decode " + std::to_string(step), a, b, 1, domain, 0.0);
            expect(dense.position(0) == dense_eager.position(0) &&
                       dense.position(0) == p0.size() + step + 1,
                   "graph single decode advances position " + std::to_string(step));
        }

        const std::array<std::uint32_t, 2> both{0, 1};
        const auto pair_tokens = tokens(2, 80);
        dense.decode(both, pair_tokens);
        dense_eager.decode(both, pair_tokens);
        compare_rows("graph pair decode 0,1", host_logits(dense, 2), host_logits(dense_eager, 2),
                     2, domain, 0.0);
        expect(dense.position(0) == dense_eager.position(0) &&
                   dense.position(1) == dense_eager.position(1),
               "graph pair decode advances both positions");

        const std::array<std::uint32_t, 2> reverse{1, 0};
        const auto reverse_tokens = tokens(2, 81);
        dense.decode(reverse, reverse_tokens);
        dense_eager.decode(reverse, reverse_tokens);
        compare_rows("graph pair decode 1,0", host_logits(dense, 2), host_logits(dense_eager, 2),
                     2, domain, 0.0);
        expect(dense.position(0) == dense_eager.position(0) &&
                   dense.position(1) == dense_eager.position(1),
               "graph reversed pair decode advances both positions");

        const auto verify_tokens = tokens(4, 82);
        const std::array<std::uint32_t, 2> widths{2, 2};
        const auto before0 = dense.position(0), before1 = dense.position(1);
        dense.verify(both, verify_tokens, widths);
        dense_eager.verify(both, verify_tokens, widths);
        compare_rows("graph pair verify 2,2", host_logits(dense, 4),
                     host_logits(dense_eager, 4), 4, domain, 0.0);
        expect(dense.position(0) == before0 + 2 && dense.position(1) == before1 + 2 &&
                   dense.position(0) == dense_eager.position(0) &&
                   dense.position(1) == dense_eager.position(1),
               "graph pair verify advances positions by width");
        const std::array<std::uint32_t, 2> kept{1, 2};
        dense.commit(both, kept);
        dense_eager.commit(both, kept);
        expect(dense.position(0) == dense_eager.position(0) &&
                   dense.position(1) == dense_eager.position(1),
               "graph commit leaves the same positions as eager");
        const auto follow_tokens = tokens(2, 83);
        dense.decode(both, follow_tokens);
        dense_eager.decode(both, follow_tokens);
        compare_rows("graph decode after commit", host_logits(dense, 2),
                     host_logits(dense_eager, 2), 2, domain, 0.0);
        expect(dense.position(0) == dense_eager.position(0) &&
                   dense.position(1) == dense_eager.position(1),
               "graph follow-up decode advances both positions");

        const auto verify_reverse_tokens = tokens(4, 84);
        dense.verify(reverse, verify_reverse_tokens, widths);
        dense_eager.verify(reverse, verify_reverse_tokens, widths);
        compare_rows("graph reversed pair verify", host_logits(dense, 4),
                     host_logits(dense_eager, 4), 4, domain, 0.0);
    }

    if (failures) {
        std::cerr << "FAILED Mistral 5 dense TP: " << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "PASS Mistral 5 dense TP\n";
    return 0;
}
