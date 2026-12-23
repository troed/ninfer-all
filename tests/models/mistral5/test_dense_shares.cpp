// Mistral 5 dense tensor-parallel planning on the CPU: per-rank shares of GDN key heads, query
// heads, shared and dense MLP rows and output-head rows, the compact GDN state layout that a
// head-sliced rank keeps beside a full layer's state, and the same-GPU-model check for dense TP.
#include "models/mistral5/shares.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace m = ninfer::models::mistral5;
using m::Flash;
using m::Nano;

static_assert(m::kDenseTokens == 64, "dense TP threshold");
static_assert(m::kHeadGatherRows == 8, "divided head threshold");

int failures = 0;

void check(bool condition, const std::string& what) {
    if (condition) { return; }
    std::cerr << "FAIL: " << what << '\n';
    ++failures;
}

template <class Fn>
void expect_throws_invalid(Fn&& fn, const std::string& what) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << what << " (threw a different exception: " << error.what() << ")\n";
        ++failures;
        return;
    }
    std::cerr << "FAIL: " << what << " (nothing was thrown)\n";
    ++failures;
}

m::ShareCandidates candidates_nano() {
    m::ShareCandidates out;
    out.gdn    = ninfer::unit_positions(Nano::heads, 4);
    out.query  = ninfer::unit_positions(Nano::query_heads, 1);
    out.shared = ninfer::unit_positions(Nano::width, 256);
    out.dense  = ninfer::unit_positions(Nano::mlp, 256);
    out.head   = ninfer::unit_positions(m::vocab, 1);
    return out;
}

m::ShareCandidates candidates_flash() {
    m::ShareCandidates out;
    out.gdn    = ninfer::unit_positions(Flash::heads, 4);
    out.query  = ninfer::unit_positions(Flash::query_heads, 1);
    out.shared = ninfer::unit_positions(Flash::width, 256);
    out.dense  = ninfer::unit_positions(Flash::mlp, 256);
    out.head   = ninfer::unit_positions(m::vocab, 1);
    return out;
}

m::ShareCandidates bad_gdn_candidate() {
    auto out   = candidates_nano();
    out.gdn    = {6, 12};
    return out;
}

void share_cases() {
    const std::vector<double> equal3{1.0, 1.0, 1.0};
    // Nano 3 ranks, equal weights: gdn 8/8/8, query 5/6/5, shared rows from 256-units, dense
    // rows and head rows.
    auto nano = m::plan_tensor_shares<Nano>(candidates_nano(), equal3);
    check(nano.size() == 3, "Nano has one share per rank");
    check(nano[0].gdn_begin == 0 && nano[0].gdn_end == 8 && nano[1].gdn_begin == 8 &&
              nano[1].gdn_end == 16 && nano[2].gdn_begin == 16 && nano[2].gdn_end == 24,
          "Nano GDN shares are 8/8/8");
    check(nano[0].query_end == 5 && nano[1].query_end == 11 && nano[2].query_end == 16,
          "Nano query shares are 5/6/5");
    check(nano[0].query_begin == 0 && nano[1].query_begin == 5 && nano[2].query_begin == 11,
          "Nano query shares are contiguous");
    check(nano[0].shared_begin == 0 && nano[0].shared_end == 1280 &&
              nano[1].shared_begin == 1280 && nano[1].shared_end == 2816 &&
              nano[2].shared_begin == 2816 && nano[2].shared_end == 4096,
          "Nano shared MLP rows split on 256-row units");
    check(nano[0].dense_begin == 0 && nano[0].dense_end == 4096 &&
              nano[1].dense_begin == 4096 && nano[1].dense_end == 8192 &&
              nano[2].dense_begin == 8192 && nano[2].dense_end == 12288,
          "Nano dense MLP rows split on 256-row units");
    check(nano[0].head_begin == 0 && nano[0].head_end == 87381 &&
              nano[1].head_begin == 87381 && nano[1].head_end == 174763 &&
              nano[2].head_begin == 174763 && nano[2].head_end == 262144,
          "Nano head rows split evenly");

    // Flash 3 ranks: gdn 12/16/12, query 11/10/11.
    auto flash = m::plan_tensor_shares<Flash>(candidates_flash(), equal3);
    check(flash.size() == 3, "Flash has one share per rank");
    check(flash[0].gdn_begin == 0 && flash[0].gdn_end == 12 && flash[1].gdn_begin == 12 &&
              flash[1].gdn_end == 28 && flash[2].gdn_begin == 28 && flash[2].gdn_end == 40,
          "Flash GDN shares are 12/16/12");
    check(flash[0].query_begin == 0 && flash[0].query_end == 11 &&
              flash[1].query_begin == 11 && flash[1].query_end == 21 &&
              flash[2].query_begin == 21 && flash[2].query_end == 32,
          "Flash query shares are 11/10/11");
    check(flash[0].shared_begin == 0 && flash[0].shared_end == 2304 &&
              flash[1].shared_begin == 2304 && flash[1].shared_end == 4864 &&
              flash[2].shared_begin == 4864 && flash[2].shared_end == 7168,
          "Flash shared MLP rows split on 256-row units");
    check(flash[0].dense_begin == 0 && flash[0].dense_end == 7424 &&
              flash[1].dense_begin == 7424 && flash[1].dense_end == 15104 &&
              flash[2].dense_begin == 15104 && flash[2].dense_end == 22528,
          "Flash dense MLP rows split on 256-row units");
    check(flash[0].head_begin == 0 && flash[0].head_end == 87381 &&
              flash[1].head_begin == 87381 && flash[1].head_end == 174763 &&
              flash[2].head_begin == 174763 && flash[2].head_end == 262144,
          "Flash head rows split evenly");

    // Unequal weights move the shares.
    auto weighted = m::plan_tensor_shares<Nano>(candidates_nano(), std::vector<double>{1.0, 2.0, 1.0});
    check(weighted[0].gdn_begin == 0 && weighted[0].gdn_end == 4 &&
              weighted[1].gdn_begin == 4 && weighted[1].gdn_end == 16 &&
              weighted[2].gdn_begin == 16 && weighted[2].gdn_end == 24,
          "unequal weights move the GDN ends");
    check(weighted[0].query_end == 4 && weighted[1].query_end == 12 &&
              weighted[2].query_end == 16,
          "unequal weights move the query ends");
}

void validation_cases() {
    const std::vector<double> equal3{1.0, 1.0, 1.0};
    expect_throws_invalid(
        [&] { (void)m::plan_tensor_shares<Nano>(bad_gdn_candidate(), equal3); },
        "a GDN inner end not a multiple of 4");
    expect_throws_invalid(
        [&] {
            auto candidates = candidates_nano();
            candidates.gdn  = {5, 8, 16};
            (void)m::plan_tensor_shares<Nano>(candidates, equal3);
        },
        "an unaligned allowed GDN inner end");
    expect_throws_invalid(
        [&] {
            auto candidates = candidates_nano();
            candidates.shared = {128, 2048};
            (void)m::plan_tensor_shares<Nano>(candidates, equal3);
        },
        "a shared MLP inner end not a multiple of 256");
    expect_throws_invalid(
        [&] {
            auto candidates = candidates_nano();
            candidates.dense = {512, 1000};
            (void)m::plan_tensor_shares<Nano>(candidates, equal3);
        },
        "a dense MLP inner end not a multiple of 256");
    expect_throws_invalid(
        [&] {
            auto candidates = candidates_nano();
            candidates.gdn.clear();
            (void)m::plan_tensor_shares<Nano>(candidates, equal3);
        },
        "an empty GDN candidate list");
    expect_throws_invalid(
        [&] {
            auto candidates = candidates_nano();
            candidates.query.clear();
            (void)m::plan_tensor_shares<Nano>(candidates, equal3);
        },
        "an empty query candidate list");
    expect_throws_invalid(
        [&] {
            auto candidates = candidates_nano();
            candidates.shared.clear();
            (void)m::plan_tensor_shares<Nano>(candidates, equal3);
        },
        "an empty shared MLP candidate list");
    expect_throws_invalid(
        [&] {
            auto candidates = candidates_nano();
            candidates.dense.clear();
            (void)m::plan_tensor_shares<Nano>(candidates, equal3);
        },
        "an empty dense MLP candidate list");
    expect_throws_invalid(
        [&] {
            auto candidates = candidates_nano();
            candidates.head.clear();
            (void)m::plan_tensor_shares<Nano>(candidates, equal3);
        },
        "an empty head candidate list");
    expect_throws_invalid(
        [&] {
            auto candidates = candidates_nano();
            candidates.gdn  = {8};
            (void)m::plan_tensor_shares<Nano>(candidates, equal3);
        },
        "too few allowed positions for three ranks");
    expect_throws_invalid(
        [&] { (void)m::plan_tensor_shares<Nano>(candidates_nano(), std::vector<double>{}); },
        "no weights");
    expect_throws_invalid(
        [&] { (void)m::plan_tensor_shares<Nano>(candidates_nano(), std::vector<double>{1.0}); },
        "one weight for dense TP");
    expect_throws_invalid(
        [&] { (void)m::plan_tensor_shares<Nano>(candidates_nano(), std::vector<double>{1.0, 0.0, 1.0}); },
        "a zero weight");
    expect_throws_invalid(
        [&] { (void)m::plan_tensor_shares<Nano>(candidates_nano(), std::vector<double>{1.0, -1.0, 1.0}); },
        "a negative weight");
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    expect_throws_invalid(
        [&] { (void)m::plan_tensor_shares<Nano>(candidates_nano(), std::vector<double>{1.0, nan, 1.0}); },
        "a non-finite (NaN) weight");
    expect_throws_invalid(
        [&] { (void)m::plan_tensor_shares<Nano>(candidates_nano(), std::vector<double>{1.0, inf, 1.0}); },
        "a non-finite (infinite) weight");
}

struct ExpectedSlice {
    std::size_t compact = 0, full = 0, bytes = 0;
};

std::vector<ExpectedSlice> expected_slices(int heads, int first, int count) {
    const std::size_t state_per_head = std::size_t(m::key) * m::value * sizeof(float);
    std::vector<ExpectedSlice> out;
    out.push_back({0, std::size_t(first) * state_per_head,
                   std::size_t(count) * state_per_head});
    const std::size_t full_state    = std::size_t(heads) * state_per_head;
    const std::size_t compact_state = std::size_t(count) * state_per_head;
    const std::size_t per_head[3]   = {std::size_t(m::key), 3 * std::size_t(m::key),
                                       3 * std::size_t(m::value)};
    const std::size_t full_width[3] = {std::size_t(heads) * per_head[0],
                                       std::size_t(heads) * per_head[1],
                                       std::size_t(heads) * per_head[2]};
    const std::size_t local_width[3] = {std::size_t(count) * per_head[0],
                                        std::size_t(count) * per_head[1],
                                        std::size_t(count) * per_head[2]};
    std::size_t full_cursor    = full_state;
    std::size_t compact_cursor = compact_state;
    for (int segment = 0; segment < 3; ++segment) {
        for (int row = 0; row < 3; ++row) {
            out.push_back({compact_cursor + std::size_t(row) * local_width[segment] * 2,
                           full_cursor + std::size_t(row) * full_width[segment] * 2 +
                               std::size_t(first) * per_head[segment] * 2,
                           local_width[segment] * 2});
        }
        full_cursor += 3 * full_width[segment] * 2;
        compact_cursor += 3 * local_width[segment] * 2;
    }
    return out;
}

std::vector<std::uint8_t> seed_bytes(std::size_t size) {
    std::vector<std::uint8_t> out(size);
    for (std::size_t i = 0; i < size; ++i) {
        out[i] = static_cast<std::uint8_t>(1 + (i * 37 + 11) % 251);
    }
    return out;
}

void check_slice_round_trip(int heads, int first, int count) {
    const std::string label =
        "heads=" + std::to_string(heads) + " first=" + std::to_string(first) +
        " count=" + std::to_string(count);
    const auto copies   = m::gdn_slice_copies(heads, first, count);
    const auto expected = expected_slices(heads, first, count);
    check(copies.size() == 10, label + ": ten slice copies");
    const std::size_t full_size    = m::gdn_layer_bytes(heads);
    const std::size_t compact_size = m::gdn_layer_bytes(count);
    check(expected.size() == copies.size(), label + ": expected ten slices");
    for (std::size_t i = 0; i < std::min(copies.size(), expected.size()); ++i) {
        check(copies[i].compact == expected[i].compact && copies[i].full == expected[i].full &&
                  copies[i].bytes == expected[i].bytes,
              label + ": slice " + std::to_string(i) + " maps the owned head range");
        check(copies[i].bytes > 0, label + ": slice " + std::to_string(i) + " copies bytes");
        check(copies[i].compact + copies[i].bytes <= compact_size,
              label + ": slice " + std::to_string(i) + " stays inside compact layer");
        check(copies[i].full + copies[i].bytes <= full_size,
              label + ": slice " + std::to_string(i) + " stays inside full layer");
    }
    std::size_t compact_end = 0;
    for (std::size_t i = 0; i < copies.size(); ++i) {
        check(copies[i].compact == compact_end,
              label + ": compact offsets are contiguous at slice " + std::to_string(i));
        compact_end = copies[i].compact + copies[i].bytes;
    }
    check(compact_end == compact_size, label + ": compact slices end at gdn_layer_bytes(count)");

    auto seed    = seed_bytes(full_size);
    auto compact = std::vector<std::uint8_t>(compact_size, 0xAA);
    for (const auto& copy : copies) {
        std::copy_n(seed.begin() + static_cast<std::ptrdiff_t>(copy.full), copy.bytes,
                    compact.begin() + static_cast<std::ptrdiff_t>(copy.compact));
    }
    auto full = std::vector<std::uint8_t>(full_size, 0);
    for (const auto& copy : copies) {
        std::copy_n(compact.begin() + static_cast<std::ptrdiff_t>(copy.compact), copy.bytes,
                    full.begin() + static_cast<std::ptrdiff_t>(copy.full));
    }
    std::vector<bool> owned(full_size, false);
    for (const auto& slice : expected) {
        for (std::size_t i = 0; i < slice.bytes; ++i) { owned[slice.full + i] = true; }
    }
    bool owned_ok = true, unowned_ok = true;
    for (std::size_t i = 0; i < full_size; ++i) {
        if (owned[i]) {
            owned_ok = owned_ok && full[i] == seed[i];
        } else {
            unowned_ok = unowned_ok && full[i] == 0;
        }
    }
    check(owned_ok, label + ": owned head regions equal the seed");
    check(unowned_ok, label + ": unowned regions stay zero");
}

void slice_cases() {
    check(m::gdn_state_bytes(Nano::heads) == 786432, "Nano state bytes");
    check(m::gdn_history_values(Nano::heads) == 50688, "Nano history values");
    check(m::gdn_layer_bytes(Nano::heads) == 887808, "Nano layer bytes");
    check(m::gdn_state_bytes(Flash::heads) == 1310720, "Flash state bytes");
    check(m::gdn_history_values(Flash::heads) == 84480, "Flash history values");
    check(m::gdn_layer_bytes(Flash::heads) == 1479680, "Flash layer bytes");

    for (const auto& [first, count] : std::vector<std::pair<int, int>>{{0, 8}, {8, 8}, {16, 8}}) {
        check_slice_round_trip(Nano::heads, first, count);
    }
    for (const auto& [first, count] : std::vector<std::pair<int, int>>{{0, 12}, {12, 16}, {28, 12}}) {
        check_slice_round_trip(Flash::heads, first, count);
    }
}

void concatenation_cases() {
    const auto geometry = [&](int heads, const std::vector<std::pair<int, int>>& ranks) {
        const std::string label = "concatenated GDN slices for heads=" + std::to_string(heads);
        const std::size_t full_size = m::gdn_layer_bytes(heads);
        const auto seed             = seed_bytes(full_size);
        std::vector<std::uint8_t> compact_all;
        compact_all.reserve(full_size);
        std::vector<std::size_t> offsets;
        for (const auto& [first, count] : ranks) {
            offsets.push_back(compact_all.size());
            const auto copies = m::gdn_slice_copies(heads, first, count);
            auto compact      = std::vector<std::uint8_t>(m::gdn_layer_bytes(count), 0xAA);
            for (const auto& copy : copies) {
                std::copy_n(seed.begin() + static_cast<std::ptrdiff_t>(copy.full), copy.bytes,
                            compact.begin() + static_cast<std::ptrdiff_t>(copy.compact));
            }
            compact_all.insert(compact_all.end(), compact.begin(), compact.end());
        }
        check(compact_all.size() == full_size,
              label + ": compact slices add up to the full layer bytes");
        auto rebuilt = std::vector<std::uint8_t>(full_size, 0);
        for (std::size_t r = 0; r < ranks.size(); ++r) {
            const auto [first, count] = ranks[r];
            const auto copies         = m::gdn_slice_copies(heads, first, count);
            for (const auto& copy : copies) {
                std::copy_n(compact_all.begin() +
                                static_cast<std::ptrdiff_t>(offsets[r] + copy.compact),
                            copy.bytes,
                            rebuilt.begin() + static_cast<std::ptrdiff_t>(copy.full));
            }
        }
        check(rebuilt == seed, label + ": reordering reconstructs the full layer bytes");
    };
    geometry(Nano::heads, {{0, 8}, {8, 8}, {16, 8}});
    geometry(Flash::heads, {{0, 12}, {12, 16}, {28, 12}});
}

void compatibility_cases() {
    const m::DenseDevice first{"NVIDIA GeForce RTX 3090", 86};
    const m::DenseDevice same{"NVIDIA GeForce RTX 3090", 86};
    std::string why;

    check(m::dense_devices_compatible(std::span<const m::DenseDevice>(&first, 1)),
          "single device is compatible");
    check(m::dense_devices_compatible(std::span<const m::DenseDevice>(&first, 1), &why),
          "single device is compatible with a why out parameter");

    const std::array<m::DenseDevice, 2> matching{first, same};
    check(m::dense_devices_compatible(
              std::span<const m::DenseDevice>(matching.data(), matching.size()), &why),
          "same name and compute capability is compatible");

    const m::DenseDevice other_name{"NVIDIA RTX A2000", 86};
    const std::array<m::DenseDevice, 2> name_mismatch{first, other_name};
    why.clear();
    check(!m::dense_devices_compatible(
              std::span<const m::DenseDevice>(name_mismatch.data(), name_mismatch.size()), &why),
          "name mismatch is refused");
    check(!why.empty(), "name mismatch explains why");

    const m::DenseDevice other_cc{"NVIDIA GeForce RTX 3090", 89};
    const std::array<m::DenseDevice, 2> cc_mismatch{first, other_cc};
    why.clear();
    check(!m::dense_devices_compatible(
              std::span<const m::DenseDevice>(cc_mismatch.data(), cc_mismatch.size()), &why),
          "compute capability mismatch is refused");
    check(!why.empty(), "compute capability mismatch explains why");

    const std::array<m::DenseDevice, 3> late_mismatch{first, same, other_cc};
    why.clear();
    check(!m::dense_devices_compatible(
              std::span<const m::DenseDevice>(late_mismatch.data(), late_mismatch.size()), &why),
          "a mismatch later in the list is refused");
    check(!why.empty(), "a later mismatch explains why");
    check(!m::dense_devices_compatible(
              std::span<const m::DenseDevice>(late_mismatch.data(), late_mismatch.size())),
          "a mismatch is refused without a why out parameter");
}

} // namespace

int main() {
    share_cases();
    validation_cases();
    slice_cases();
    concatenation_cases();
    compatibility_cases();
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    return 0;
}
