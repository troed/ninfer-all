#pragma once

// Header-only harness shared by the standalone Mistral 5 dense tensor-parallel tests: environment
// parsing, host-logit extraction, deterministic token prompts and the dense-vs-whole comparison
// helpers and tolerances (`tests/cuda_availability.h` is the analogous shared header).

#include "core/device.h"
#include "models/mistral5/executor.h"
#include "ninfer/model_enums.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::dense_test {

inline int failures = 0;

inline void expect(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL " << what << '\n';
        ++failures;
    }
}

inline std::vector<int> dense_devices() {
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

inline ExpertResidency experts_place() {
    const char* place = std::getenv("NINFER_MISTRAL5_EXPERTS");
    if (place == nullptr || std::string_view(place) == "disk") { return ExpertResidency::Disk; }
    if (std::string_view(place) == "host") { return ExpertResidency::Host; }
    if (std::string_view(place) == "device") { return ExpertResidency::Device; }
    throw std::invalid_argument("NINFER_MISTRAL5_EXPERTS is device, host or disk");
}

inline std::vector<float> host_logits(models::mistral5::Executor& executor, std::uint32_t rows) {
    const Tensor logits = executor.logits(rows);
    std::vector<__nv_bfloat16> raw(std::size_t(logits.ne[0]) * rows);
    CUDA_CHECK(cudaStreamSynchronize(executor.head_stream()));
    CUDA_CHECK(cudaMemcpy(raw.data(), logits.data, raw.size() * 2, cudaMemcpyDeviceToHost));
    std::vector<float> out(raw.size());
    for (std::size_t i = 0; i < raw.size(); ++i) { out[i] = __bfloat162float(raw[i]); }
    return out;
}

inline std::vector<float> row_of(const std::vector<float>& logits, std::uint32_t rows,
                                 std::uint32_t row) {
    const std::size_t vocab = logits.size() / rows;
    return {logits.begin() + std::ptrdiff_t(row * vocab),
            logits.begin() + std::ptrdiff_t((row + 1) * vocab)};
}

inline double largest_difference(const std::vector<float>& a, const std::vector<float>& b) {
    double worst = 0;
    for (std::size_t i = 0; i < a.size() && i < b.size(); ++i) {
        worst = std::max(worst, double(std::fabs(a[i] - b[i])));
    }
    return worst;
}

inline bool identical(const std::vector<float>& a, const std::vector<float>& b,
                      std::int32_t domain) {
    for (std::int32_t i = 0; i < domain; ++i) {
        if (a[std::size_t(i)] != b[std::size_t(i)]) { return false; }
    }
    return true;
}

inline std::int32_t argmax(const std::vector<float>& row, std::int32_t domain) {
    return std::int32_t(std::max_element(row.begin(), row.begin() + domain) - row.begin());
}

inline std::vector<std::int32_t> tokens(std::size_t n, std::uint32_t seed) {
    std::vector<std::int32_t> out(n);
    std::uint32_t state = seed;
    for (auto& token : out) {
        state = state * 1664525u + 1013904223u;
        token = std::int32_t(1000 + (state >> 8) % 60000);
    }
    return out;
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
inline float top_two_margin(const std::vector<float>& row, std::int32_t domain) {
    const auto first = argmax(row, domain);
    float second     = -std::numeric_limits<float>::infinity();
    for (std::int32_t i = 0; i < domain; ++i) {
        if (i != first) { second = std::max(second, row[std::size_t(i)]); }
    }
    return row[std::size_t(first)] - second;
}

inline void compare_rows(const std::string& label, const std::vector<float>& tested,
                         const std::vector<float>& reference, std::uint32_t rows,
                         std::int32_t domain, double bound = kDenseLogitBound,
                         bool require_argmax = true) {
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

} // namespace ninfer::dense_test
