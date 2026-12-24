// Mistral 5 through the public Engine with dense tensor parallelism on real artifacts (skipped
// without one or the requested devices):
//   NINFER_MISTRAL5_ARTIFACT            a .ninfer of the family
//   NINFER_MISTRAL5_DENSE_DEVICES       comma-separated device ids (default 0,1)
//   NINFER_MISTRAL5_EXPERTS             device, host or disk places the routed experts (default disk)
//   NINFER_MISTRAL5_TENSOR_SPLIT        optional comma-separated split weights (one per device)
//   NINFER_MISTRAL5_MTP                 "0" disables MTP drafting (MTP drafts by default)
//   NINFER_MISTRAL5_LORA                optional, a LoRA adapter of the artifact
//   NINFER_MISTRAL5_IMAGE               optional, an image file for the vision request
//   NINFER_MISTRAL5_VISION_RESIDENCY    auto (default), resident or overlay
// The test serves a deterministic greedy prompt, a streaming request and a group of two requests
// concurrently, checks the dense-options refusals and the wrong or infeasible tensor splits,
// compares the dense answer with a single-device Engine when it fits, and checks that the
// single-device routes still accept the options dense TP refuses. With the optional image and
// adapter environments it checks an image request and LoRA scale 0 against the plain Engine.
#include "ninfer/engine.h"

#include "cuda_availability.h"

#include <nlohmann/json.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace ninfer;

namespace {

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

std::vector<double> tensor_split_from_env() {
    const char* text = std::getenv("NINFER_MISTRAL5_TENSOR_SPLIT");
    if (text == nullptr) { return {}; }
    std::vector<double> out;
    std::stringstream in(text);
    for (std::string part; std::getline(in, part, ',');) {
        if (part.empty()) { throw std::invalid_argument("NINFER_MISTRAL5_TENSOR_SPLIT is empty"); }
        std::size_t used = 0;
        const double value = std::stod(part, &used);
        if (used != part.size()) {
            throw std::invalid_argument("NINFER_MISTRAL5_TENSOR_SPLIT is not a weight list");
        }
        out.push_back(value);
    }
    return out;
}

VisionResidency vision_residency_from_env() {
    const char* name = std::getenv("NINFER_MISTRAL5_VISION_RESIDENCY");
    if (name == nullptr || std::string_view(name) == "auto") { return VisionResidency::Auto; }
    if (std::string_view(name) == "resident") { return VisionResidency::Resident; }
    if (std::string_view(name) == "overlay" || std::string_view(name) == "streamed") {
        return VisionResidency::Overlay;
    }
    throw std::invalid_argument("NINFER_MISTRAL5_VISION_RESIDENCY is auto, resident or overlay");
}

std::vector<TokenId> raw_prompt(std::size_t n, std::uint32_t seed) {
    std::vector<TokenId> out{1};
    std::uint32_t state = seed;
    while (out.size() < n) {
        state = state * 1664525u + 1013904223u;
        out.push_back(TokenId(1000 + (state >> 8) % 60000));
    }
    return out;
}

PromptInput chat(std::string text, bool thinking, const std::vector<std::uint8_t>* image = nullptr) {
    PromptInput input;
    ChatMessage user;
    user.role = ChatRole::User;
    if (image != nullptr) {
        MessagePart part;
        part.kind        = MessagePartKind::Media;
        part.media.kind  = MediaKind::Image;
        part.media.bytes = *image;
        user.parts.push_back(std::move(part));
    }
    MessagePart part;
    part.kind = MessagePartKind::Text;
    part.text = std::move(text);
    user.parts.push_back(std::move(part));
    input.messages.push_back(std::move(user));
    input.options.continuation    = PromptContinuationMode::NewAssistantTurn;
    input.options.enable_thinking = thinking;
    return input;
}

RequestOptions greedy(std::uint32_t tokens, bool raw) {
    RequestOptions request;
    request.execution.requested_output_tokens = tokens;
    request.execution.sampling.temperature    = 0.0F;
    request.execution.allow_prefix_reuse      = false;
    request.stop.include_model_defaults       = !raw;
    request.output.raw                        = raw;
    return request;
}

std::vector<std::uint8_t> read_bytes(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

struct CollectingSink final : OutputSink {
    std::size_t starts = 0, progress_count = 0, timings = 0, deltas = 0, bytes = 0;
    void start(GenerationStart) override { ++starts; }
    void progress(PromptProgress) override { ++progress_count; }
    void timing(GenerationTimingObservation) override { ++timings; }
    void publish(OutputDelta delta) override {
        ++deltas;
        bytes += delta.text.size();
    }
};

bool same_reply(const GenerationResult& a, const GenerationResult& b) {
    if (a.generated_token_ids != b.generated_token_ids ||
        a.content_logprobs.size() != b.content_logprobs.size()) {
        return false;
    }
    for (std::size_t i = 0; i < a.content_logprobs.size(); ++i) {
        if (a.content_logprobs[i].logprob != b.content_logprobs[i].logprob ||
            a.content_logprobs[i].top_ids != b.content_logprobs[i].top_ids ||
            a.content_logprobs[i].top_values != b.content_logprobs[i].top_values) {
            return false;
        }
    }
    return true;
}

// Maps each generated token position of a reply to its content-logprob record. Records cover the
// generated content tokens in order; tokens whose bytes publish nothing (special controls) are
// skipped. This keeps the close-tie check aligned without assuming every generated token has a
// content record.
std::vector<std::optional<std::size_t>> content_record_positions(const GenerationResult& result) {
    std::vector<std::optional<std::size_t>> at(result.generated_token_ids.size());
    std::size_t record = 0;
    for (std::size_t pos = 0;
         pos < result.generated_token_ids.size() && record < result.content_logprobs.size(); ++pos) {
        if (result.content_logprobs[record].id == result.generated_token_ids[pos]) {
            at[pos] = record;
            ++record;
        }
    }
    return at;
}

// Top-1 minus top-2 log probability at a generated token position, when the public logprob record
// exposes both alternatives. For a fixed softmax denominator this equals the top-two logit margin.
std::optional<float> top_two_logprob_margin(const GenerationResult& result,
                                            const std::vector<std::optional<std::size_t>>& at,
                                            std::size_t position) {
    if (position >= at.size() || !at[position]) { return std::nullopt; }
    const TokenLogprob& record = result.content_logprobs[*at[position]];
    if (record.top_ids[0] < 0 || record.top_ids[1] < 0 ||
        !std::isfinite(record.top_values[0]) || !std::isfinite(record.top_values[1])) {
        return std::nullopt;
    }
    return record.top_values[0] - record.top_values[1];
}

GenerationResult ask_question(Engine& engine, const std::string& text,
                              std::optional<std::vector<LoraScale>> lora, std::uint32_t tokens) {
    PromptInput input  = chat(text, false);
    input.options.lora = std::move(lora);
    RequestOptions request               = greedy(tokens, false);
    request.execution.logprobs           = true;
    request.execution.allow_prefix_reuse = false;
    return engine.generate(engine.prepare(std::move(input)), request);
}

EngineOptions make_base(const char* artifact, const std::vector<int>& ids, ExpertResidency place,
                        bool load_mtp, bool enable_vision, VisionResidency residency,
                        const std::vector<double>& split) {
    EngineOptions options;
    options.artifact_path                = artifact;
    options.devices                      = ids;
    options.tensor_parallel              = true;
    options.tensor_split                 = split;
    options.max_context                  = enable_vision ? 2048 : 1024;
    options.prefill_chunk                = 256;
    options.max_concurrency              = 2;
    options.expert_residency             = place;
    options.context_cache.enabled        = false;
    options.speculative.automatic        = false;
    options.enable_vision                = enable_vision;
    options.vision_residency             = residency;
    options.vision_max_merged_tokens     = 1024;
    if (load_mtp) {
        options.speculative.backend      = SpeculativeBackend::Mtp;
        options.speculative.draft_tokens = 2;
    }
    return options;
}

std::string tokens_text(const std::vector<TokenId>& tokens) {
    std::string out;
    for (const TokenId token : tokens) { out += std::to_string(token) + ' '; }
    return out;
}

} // namespace

int main() {
    const char* artifact = std::getenv("NINFER_MISTRAL5_ARTIFACT");
    if (artifact == nullptr) {
        std::cout << "SKIP Mistral 5 dense Engine: NINFER_MISTRAL5_ARTIFACT unset\n";
        return 77;
    }
    std::vector<int> ids;
    ExpertResidency place;
    std::vector<double> split;
    VisionResidency residency = VisionResidency::Auto;
    try {
        ids       = dense_devices();
        place     = experts_place();
        split     = tensor_split_from_env();
        residency = vision_residency_from_env();
    } catch (const std::exception& error) {
        std::cerr << "FAIL environment: " << error.what() << '\n';
        return 1;
    }
    int device_count = 0;
    const cudaError_t count_error = cudaGetDeviceCount(&device_count);
    if (count_error != cudaSuccess) {
        if (ninfer::test::cuda_unavailable(count_error)) {
            std::cout << "SKIP Mistral 5 dense Engine: CUDA unavailable\n";
            return 77;
        }
        std::cerr << "FAIL cudaGetDeviceCount: " << cudaGetErrorString(count_error) << '\n';
        return 1;
    }
    if (std::any_of(ids.begin(), ids.end(), [&](int id) { return id < 0 || id >= device_count; })) {
        std::cout << "SKIP Mistral 5 dense Engine: requested devices unavailable\n";
        return 77;
    }
    const char* mtp_env    = std::getenv("NINFER_MISTRAL5_MTP");
    const bool load_mtp    = !(mtp_env != nullptr && std::string_view(mtp_env) == "0");
    const char* lora_path  = std::getenv("NINFER_MISTRAL5_LORA");
    const char* image_path = std::getenv("NINFER_MISTRAL5_IMAGE");
    const bool enable_vision = image_path != nullptr;
    const EngineOptions base =
        make_base(artifact, ids, place, load_mtp, enable_vision, residency, split);
    std::cout << "Mistral 5 dense Engine devices " << ids.size() << ", experts "
              << (place == ExpertResidency::Device ? "device"
                  : place == ExpertResidency::Host ? "host"
                                                   : "disk")
              << ", mtp " << (load_mtp ? "on" : "off")
              << ", lora " << (lora_path ? "on" : "off")
              << ", vision " << (enable_vision ? "on" : "off") << '\n';

    try {
        // Refusals happen before any weight materialization.
        const auto expect_invalid = [&](const EngineOptions& bad, std::string_view needed,
                                        const char* what) {
            try {
                Engine engine(bad);
                std::cerr << "FAIL " << what << " constructed an Engine\n";
                ++failures;
            } catch (const std::invalid_argument& error) {
                const std::string message = error.what();
                std::cout << what << ": " << message << '\n';
                expect(message.find(needed) != std::string::npos,
                       std::string(what) + " names " + std::string(needed));
            } catch (const std::exception& error) {
                std::cerr << "FAIL " << what << " threw the wrong exception: " << error.what()
                          << '\n';
                ++failures;
            }
        };
        {
            EngineOptions bad = base;
            bad.fast_prefill  = true;
            expect_invalid(bad, "--fast-prefill", "fast prefill refusal");
        }
        for (const TensorParallelPartials partials :
             {TensorParallelPartials::Bf16, TensorParallelPartials::Int8}) {
            EngineOptions bad             = base;
            bad.tensor_parallel_prompt_partials = partials;
            expect_invalid(bad, "--tensor-parallel-prompt-partials", "prompt partials refusal");
        }
        for (const KvCacheStorage storage :
             {KvCacheStorage::SealedK4V4, KvCacheStorage::SealedK4V2, KvCacheStorage::SealedK2V2}) {
            EngineOptions bad       = base;
            bad.kv_cache            = storage;
            bad.kv_cache_automatic  = false;
            expect_invalid(bad, "--kv-dtype", "sealed KV refusal");
        }
        {
            EngineOptions bad      = base;
            bad.kv_page_budget_mib = 1;
            expect_invalid(bad, "--kv-page-budget", "kv page budget refusal");
        }
        {
            EngineOptions bad = base;
            bad.tensor_split  = {1.0};
            expect_invalid(bad, "--tensor-split", "short tensor split refusal");
            bad.tensor_split = std::vector<double>(ids.size() + 1, 1.0);
            expect_invalid(bad, "--tensor-split", "long tensor split refusal");
            for (const double weight :
                 {0.0, -2.0, std::numeric_limits<double>::infinity(),
                  std::numeric_limits<double>::quiet_NaN()}) {
                bad.tensor_split.assign(ids.size(), 1.0);
                bad.tensor_split[0] = weight;
                expect_invalid(bad, "--tensor-split", "non-positive or non-finite tensor split");
            }
        }
        {
            EngineOptions bad = base;
            bad.devices.clear();
            for (int i = 0; i < 7; ++i) { bad.devices.push_back(ids[std::size_t(i) % ids.size()]); }
            bad.device       = bad.devices.front();
            bad.tensor_split = std::vector<double>(7, 1.0);
            expect_invalid(bad, "fewer than the 7 ranks", "infeasible tensor split refusal");
        }

        std::vector<TokenId> dense_raw_tokens;
        GenerationResult plain_question;
        {
            Engine engine(base);
            const auto req = greedy(12, true);
            const auto prompt = raw_prompt(24, 7);
            const auto first = engine.generate(engine.prepare_tokens(prompt, false), req);
            const auto second = engine.generate(engine.prepare_tokens(prompt, false), req);
            expect(first.generated_token_ids.size() == 12 &&
                       first.finish_reason == FinishReason::OutputLimit,
                   "dense Engine completes 12 greedy raw tokens");
            expect(first.generated_token_ids == second.generated_token_ids,
                   "dense Engine greedy raw answer is deterministic");
            expect(!engine.has_failed(), "dense Engine has not failed after raw answers");
            dense_raw_tokens = first.generated_token_ids;
            std::cout << nlohmann::json{
                {"kind", "raw"},
                {"tokens", tokens_text(first.generated_token_ids)}}.dump()
                      << std::endl;

            const auto stream_prompt = raw_prompt(24, 11);
            CollectingSink sink;
            auto handle = engine.submit(engine.prepare_tokens(stream_prompt, false), greedy(8, true),
                                        OutputConsumerMode::Streaming, {.prompt_progress = true});
            const auto streamed = handle.wait(&sink);
            const auto aggregate =
                engine.generate(engine.prepare_tokens(stream_prompt, false), greedy(8, true));
            expect(streamed.generated_token_ids.size() == 8 &&
                       streamed.finish_reason == FinishReason::OutputLimit,
                   "dense Engine streaming request completes 8 tokens");
            expect(streamed.generated_token_ids == aggregate.generated_token_ids,
                   "dense Engine streaming request matches its aggregate answer");
            expect(sink.starts == 1, "streaming sink receives one start event");
            expect(sink.deltas > 0 || sink.bytes > 0,
                   "streaming sink receives output deltas");
            std::cout << nlohmann::json{
                {"kind", "streaming"},
                {"starts", sink.starts},
                {"progress", sink.progress_count},
                {"timings", sink.timings},
                {"deltas", sink.deltas},
                {"bytes", sink.bytes},
                {"tokens", tokens_text(streamed.generated_token_ids)}}.dump()
                      << std::endl;

            std::vector<GenerationSubmission> group;
            for (std::uint32_t row = 0; row < 2; ++row) {
                group.push_back({.prompt  = engine.prepare_tokens(raw_prompt(17 + row, 21 + row),
                                                                  false),
                                 .options = greedy(8, true)});
            }
            auto handles = engine.submit_group(std::move(group));
            std::vector<std::vector<TokenId>> group_tokens;
            for (auto& grouped : handles) {
                auto result = grouped.wait();
                expect(result.generated_token_ids.size() == 8 &&
                           result.finish_reason == FinishReason::OutputLimit,
                       "a concurrent group request completes 8 tokens");
                group_tokens.push_back(std::move(result.generated_token_ids));
            }
            expect(!engine.has_failed(), "dense Engine has not failed after a concurrent group");
            std::cout << nlohmann::json{
                {"kind", "group"},
                {"tokens", {tokens_text(group_tokens[0]), tokens_text(group_tokens[1])}}}.dump()
                      << std::endl;

            const std::string question_text = "Explain how a refrigerator keeps food cold.";
            plain_question = ask_question(engine, question_text, std::nullopt, 32);
            expect(!plain_question.generated_token_ids.empty(),
                   "dense Engine answers a plain chat question");
            const auto repeated_question =
                ask_question(engine, question_text, std::nullopt, 32);
            expect(same_reply(plain_question, repeated_question),
                   "dense Engine plain chat question is deterministic");
            expect(!engine.has_failed(), "dense Engine has not failed after the chat question");
            std::cout << nlohmann::json{
                {"kind", "question"},
                {"tokens", tokens_text(plain_question.generated_token_ids)}}.dump()
                      << std::endl;

            if (enable_vision) {
                const auto image = read_bytes(image_path);
                expect(!image.empty(), "the vision image file reads");
                const auto request = greedy(48, false);
                const auto prompt  = [&] {
                    return chat("Describe this image in one sentence.", false, &image);
                };
                const auto first_image = engine.generate(engine.prepare(prompt()), request);
                const auto second_image = engine.generate(engine.prepare(prompt()), request);
                expect(first_image.prompt.has_media, "dense vision request carries the image");
                expect(!first_image.generated_token_ids.empty() &&
                           (!first_image.content.empty() || !first_image.reasoning.empty()),
                       "dense vision request gets a reply");
                expect(first_image.generated_token_ids == second_image.generated_token_ids,
                       "dense vision request is deterministic");
                std::cout << nlohmann::json{
                    {"kind", "vision"},
                    {"tokens", first_image.generated_token_ids.size()},
                    {"content_head", first_image.content.substr(0, 80)},
                    {"reasoning_head", first_image.reasoning.substr(0, 80)}}.dump()
                          << std::endl;
            }
        }

        if (lora_path != nullptr) {
            EngineOptions lora_options = base;
            lora_options.lora_adapters.push_back({.path = lora_path, .scale = 1.0F});
            Engine engine(lora_options);
            const std::vector<LoraScale> scale_zero{{.id = 0, .scale = 0.0F}};
            const auto reply = ask_question(engine, "Explain how a refrigerator keeps food cold.",
                                            scale_zero, 32);
            expect(same_reply(reply, plain_question),
                   "dense Engine LoRA scale 0 equals the plain Engine bit for bit");
            expect(!engine.has_failed(), "dense Engine has not failed with the LoRA adapter");
            std::cout << nlohmann::json{
                {"kind", "lora_scale0"},
                {"same_as_plain", same_reply(reply, plain_question)}}.dump()
                      << std::endl;
        }

        EngineOptions single = base;
        single.tensor_parallel = false;
        single.tensor_split.clear();
        single.devices.clear();
        single.device            = ids.front();
        single.max_concurrency   = 1;
        single.enable_vision     = false;
        try {
            Engine engine(single);
            const auto question = ask_question(
                engine, "Explain how a refrigerator keeps food cold.", std::nullopt, 32);
            expect(!question.generated_token_ids.empty(),
                   "single-device Engine answers the plain chat question");
            const bool question_same =
                question.generated_token_ids == plain_question.generated_token_ids;
            std::size_t question_first_mismatch = 0;
            std::optional<float> question_margin;
            if (!question_same) {
                while (question_first_mismatch < question.generated_token_ids.size() &&
                       question_first_mismatch < plain_question.generated_token_ids.size() &&
                       question.generated_token_ids[question_first_mismatch] ==
                           plain_question.generated_token_ids[question_first_mismatch]) {
                    ++question_first_mismatch;
                }
                const auto dense_at = content_record_positions(plain_question);
                const auto single_at = content_record_positions(question);
                const auto dense_margin =
                    top_two_logprob_margin(plain_question, dense_at, question_first_mismatch);
                const auto single_margin =
                    top_two_logprob_margin(question, single_at, question_first_mismatch);
                // The single-device whole path is the reference; fall back to the dense reply's
                // own margin only if the reference token has no public content record.
                question_margin = single_margin ? single_margin : dense_margin;
                std::cout << nlohmann::json{
                    {"kind", "question_divergence"},
                    {"dense_tokens", plain_question.generated_token_ids.size()},
                    {"single_tokens", question.generated_token_ids.size()},
                    {"first_mismatch", question_first_mismatch},
                    {"dense_at_first", question_first_mismatch <
                                               plain_question.generated_token_ids.size()
                                           ? plain_question.generated_token_ids[question_first_mismatch]
                                           : -1},
                    {"single_at_first", question_first_mismatch <
                                                question.generated_token_ids.size()
                                            ? question.generated_token_ids[question_first_mismatch]
                                            : -1},
                    {"dense_margin", dense_margin ? *dense_margin : -1.0F},
                    {"single_margin", single_margin ? *single_margin : -1.0F},
                    {"dense_tokens_text", tokens_text(plain_question.generated_token_ids)},
                    {"single_tokens_text", tokens_text(question.generated_token_ids)}}.dump()
                          << std::endl;
                const auto log_record = [&](const char* name, const GenerationResult& result,
                                            const std::vector<std::optional<std::size_t>>& at) {
                    if (question_first_mismatch >= at.size() || !at[question_first_mismatch]) {
                        std::cout << name << " has no content logprob record at position "
                                  << question_first_mismatch << '\n';
                        return;
                    }
                    const TokenLogprob& record =
                        result.content_logprobs[*at[question_first_mismatch]];
                    std::cout << name << " top values at position " << question_first_mismatch
                              << ":";
                    for (std::size_t j = 0; j < kMaximumTokenLogprobs; ++j) {
                        std::cout << ' ' << record.top_ids[j] << ':' << record.top_values[j];
                    }
                    std::cout << '\n';
                };
                log_record("dense", plain_question, dense_at);
                log_record("single", question, single_at);
                // Only the first divergent position predicts from the same context; later positions
                // condition on different prefixes. Under the Task 5/6 numeric ruling a flip there
                // is permitted when the reference top-two logit margin is a close tie (<= 0.5).
                if (question_margin) {
                    expect(*question_margin <= 0.5F,
                           "single-device question divergence at position " +
                               std::to_string(question_first_mismatch) +
                               " has a close top-two logit margin (" +
                               std::to_string(*question_margin) + ")");
                } else {
                    expect(question_first_mismatch > 0,
                           "single-device question divergence without a public top-two margin "
                           "follows a shared prefix");
                }
            }
            const auto raw = engine.generate(engine.prepare_tokens(raw_prompt(24, 7), false),
                                             greedy(12, true));
            expect(raw.generated_token_ids == dense_raw_tokens,
                   "single-device Engine raw tokens match the dense Engine");
            std::cout << nlohmann::json{
                {"kind", "single_device"},
                {"question_same", question_same},
                {"question_first_mismatch", question_first_mismatch},
                {"question_close_margin", question_margin ? *question_margin : -1.0F},
                {"raw_same", raw.generated_token_ids == dense_raw_tokens},
                {"raw_tokens", tokens_text(raw.generated_token_ids)}}.dump()
                      << std::endl;
        } catch (const std::exception& error) {
            std::cout << "SINGLE_DEVICE unavailable: " << error.what() << '\n';
        }

        EngineOptions flags = single;
        flags.tensor_parallel_prompt_partials = TensorParallelPartials::Bf16;
        flags.fast_prefill                    = true;
        flags.kv_cache                        = KvCacheStorage::SealedK4V4;
        flags.kv_cache_automatic              = false;
        flags.max_context                     = 512;
        flags.prefill_chunk                   = 256;
        flags.speculative                     = SpeculativeOptions{};
        flags.speculative.automatic           = false;
        flags.lora_adapters.clear();
        Engine engine(flags);
        const auto result = engine.generate(engine.prepare_tokens(raw_prompt(24, 55), false),
                                            greedy(8, true));
        expect(result.generated_token_ids.size() == 8 &&
                   result.finish_reason == FinishReason::OutputLimit,
               "single-device fast prefill, sealed KV and prompt-partial options still run");
        expect(!engine.has_failed(), "single-device flagged Engine has not failed");
        std::cout << nlohmann::json{
            {"kind", "single_device_flags"},
            {"tokens", tokens_text(result.generated_token_ids)}}.dump()
                  << std::endl;
    } catch (const std::exception& error) {
        std::cerr << "FAIL Mistral 5 dense Engine: " << error.what() << '\n';
        return 1;
    }

    if (failures) {
        std::cerr << "FAILED Mistral 5 dense Engine: " << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "PASS Mistral 5 dense Engine\n";
    return 0;
}
