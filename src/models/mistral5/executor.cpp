#include "models/mistral5/executor.h"

#include "core/decode_graph.h"
#include "models/weight_read_ahead.h"
#include "core/device_buffer.h"
#include "core/device_wait.h"
#include "core/expert_parallel.h"
#include "core/growable_region.h"
#include "core/image_blocks.h"
#include "core/sealed_kv.h"
#include "core/stage_link.h"
#include "core/pinned_memory.h"
#include "core/tensor_parallel.h"
#include "core/tensor_split.h"
#include "core/cpu_spin_pool.h"
#include "core/vmm.h"
#include "models/kv_page_pool.h"
#include "models/mistral5/cpu_experts.h"
#include "models/mistral5/kernels.h"

#include "ninfer/ops/argmax.h"
#include "ninfer/ops/kv_cache_seal.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/softmax_attention.h"
#include "ops/common/device_route_lookup.h"
#include "ops/common/device_tier.h"
#include "ops/linear/gguf/ggml_bridge.h"
#include "ops/softmax_attention/dense/sealed/sealed_attention.h"
#include "ops/sparse_attention/sealed.h"
#include <cublas_v2.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <numeric>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>

namespace ninfer::models::mistral5 {
namespace {

using kernels::B;
using Tokens  = std::span<const std::int32_t>;
using Indices = std::span<const std::uint32_t>;

void check_blas(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("Mistral 5 projection failed, ") +
                                 cublasGetStatusString(status));
    }
}

struct Blas {
    cublasHandle_t handle{};

    Blas() { check_blas(cublasCreate(&handle)); }

    ~Blas() { cublasDestroy(handle); }

    Blas(const Blas&)            = delete;
    Blas& operator=(const Blas&) = delete;
};

// A sequence's attention caches, each layer's rows for every position of the context: owned whole,
// or, beside an elastic expert cache, a growable region whose rows are backed only as far as the
// sequence has reached (Core::back), so that the expert cache holds the rest of the device until
// then.
struct Caches {
    DeviceBuffer owned;
    GrowableRegion region;
    void* p = nullptr;
    std::size_t bytes = 0;
    std::uint32_t backed = 0; // positions backed in every layer
};

struct RankStorage {
    Caches kv;
    DeviceBuffer recurrence, checkpoint, held;
    DeviceBuffer residual, update, extra, latent, head_part, positions, scratch, scores, top;
};

struct Sequence {
    std::uint32_t position{};
    std::uint32_t proposed{};
    std::size_t trail_row{};
    std::vector<RankStorage> ranks;
    DeviceBuffer image;
    // Banned words (Options::holds): the state after the first `held_at` tokens, where a hold
    // began; hold_wanted, the position whose state the round that commit() keeps is to leave there.
    std::optional<std::uint32_t> held_at, hold_wanted;
    // A sealed cache's edge store, Core::edge_slot a layer, the checkpoint's and, with holds, the
    // one where the hold began. Pages [1, sealed) of every target layer are sealed, and pages
    // [1, checkpoint_sealed) of the checkpoint's.
    DeviceBuffer edges, checkpoint_edges, held_edges;
    std::uint32_t sealed = 0, checkpoint_sealed = 0;
    std::vector<qwen3_5::VisionItem> items;
    std::vector<std::shared_ptr<const qwen3_5::PreparedMediaPayload>> payloads;
    std::size_t next_image = 0;
    bool encoded           = false;
    std::optional<CudaEventTimer> vision_timer;
    double prior_vision_ms = 0;
    bool timed             = false;
    bool steered           = false; // a nonzero scale of Executor::set_lora
    std::array<std::uint64_t, 2> lora{};
};

// A recurrent layer's state and convolution history in a sequence's recurrence buffer.
template <class G>
constexpr std::size_t stride_of =
    kernels::state_values<G> * sizeof(float) + kernels::history<G> * sizeof(B);

// One geometry's executor (weights.h): Nano's or Flash's widths, fixed at compile time.
template <class G>
struct Core {
    static constexpr int hidden = G::hidden, latent = G::latent, width = G::width, heads = G::heads;
    // A GDP layer's projections, an attention layer's query and output width, its indexer's
    // query rows.
    static constexpr int gdp_q = heads * key, gdp_k = 3 * gdp_q, gdp_v = 3 * heads * value,
                         gdp_beta = 3 * heads, gdp_out = heads * value,
                         attention_width = G::query_heads * 256, index_q = G::index_heads * 128;
    static constexpr std::size_t state_stride = stride_of<G>;
    const Model& model;
    DeviceContext& device;
    Options options;
    // Routed experts a token: the trained ten, or --experts-per-token's.
    const int routes = options.experts_per_token ? int(options.experts_per_token) : selected;
    cudaStream_t stream;
    bool tensor_cores;
    bool fp16; // wide calls on FP16 tensor cores (Volta, Turing)
    Memory memory;
    std::vector<Memory> peer_mems; // by rank; rank 0 unused
    std::vector<std::uint64_t> rank_kv_fixed; // by rank; the bytes that do not grow
    std::vector<std::unique_ptr<Blas>> peer_blas;
    std::vector<RankStorage> dense_ranks; // global dense buffers per rank
    DeviceBuffer full_recurrence; // rank 0's full-head target GDN states for whole calls
    std::vector<DeviceBuffer> verification_trails; // by rank
    // Each rank's branch save buffer, shared by the sequences (forward_branches() serializes the
    // slots), so a per-rank workspace does not multiply with --max-concurrency.
    std::vector<DeviceBuffer> branch_buffers;
    Blas blas;
    // Beside an automatic cache of host or disk experts the attention caches grow with their
    // sequences, and the expert cache is elastic (ExpertDeliveryOptions::elastic): it gives memory
    // back when a sequence needs more rows and takes it again when one is reset.
    bool growing = false;
    // Where the sequences' caches cannot all reach max_context, the device bytes they share
    // (Options::share_context); 0 otherwise.
    std::uint64_t shared = 0;
    static constexpr std::size_t kKvHeadroom = std::size_t(256) << 20;
    // What the device keeps free beside the planned memory, as the other own families do: room for
    // the CUDA graphs where this run captures them, else for the kernels CUDA loads at their first
    // launch (lazy module loading), which a prompt or reply reaches after startup.
    static constexpr std::size_t kGraphReserve  = std::size_t(320) << 20;
    static constexpr std::size_t kKernelReserve = std::size_t(256) << 20;
    [[nodiscard]] std::size_t launch_reserve() const {
        return options.cuda_graphs ? kGraphReserve : kKernelReserve;
    }
    std::uint64_t kv_fixed = 0; // the bytes that do not grow
    std::atomic<std::uint64_t> kv_backed{0};
    // The shared KV page pool (Options::kv_page_budget_bytes) behind the sequences' caches, which
    // give their granules back to it before it goes.
    std::unique_ptr<KvPagePool> pages;
    std::vector<Sequence> sequences;
    ImageFloors image_floors;
    DeviceBuffer products32; // linear_fp32()'s, on a card without tensor cores for BF16
    // The BF16 words of a coded matrix for a wide call's products: the whole matrix, or a band of
    // the head's rows; FP16 ones on a card whose wide calls take linear_fp16() (`fp16`). In a span
    // of several chunks the coded matrices of the layer that runs stay there after its first chunk
    // (`decoded`, their offsets), so each is decoded and converted once a span.
    DeviceBuffer words;
    std::vector<std::pair<Weight, std::int64_t>> decoded;
    std::int64_t decoded_end = 0;
    bool keeps_decoded       = false;
    // --fast-prefill: a prompt's wide products of the text layers' matrices with BF16 outputs (not
    // the router's FP32 ones) in integer arithmetic on the MMQ kernels, the weights rounded to
    // ggml Q8_0 rows (`rounded`, each matrix once a layer) and the inputs to Q8_1. The products of
    // a band of q8_band rows pass through an FP32 plane.
    DeviceBuffer q8_weights, q8_input, q8_plane, q8_fixup;
    std::vector<std::pair<Weight, std::int64_t>> rounded;
    std::int64_t rounded_end = 0;
    int q8_band              = 0;
    bool integer_layers      = false;
    // --fast-prefill: a prompt's grouped expert calls in E4M3 where the card has its tensor cores,
    // in int8 on the other cards of the Ampere tier.
    bool fast_experts = false;
    static constexpr std::size_t kPlaneBytes = std::size_t(64) << 20;
    static constexpr std::int64_t rounded_bytes(std::int64_t values) {
        return (values / 32 * 34 + 255) / 256 * 256;
    }
    // A wide call multiplies the head a band of rows at a time, either form, so that a 12-bit head
    // gives the products of the BF16 one.
    static constexpr int kHeadRows = 8192;
    DeviceBuffer handle_workspace, scratch, logits, tokens, position, streams, indices, scores, top;
    DeviceBuffer router, weights, routing;
    // Rank 0's decoded words and cuBLAS workspace for the dense path's expert branch on side.stream
    // (device experts only; a host/disk delivery serves rank 0's main stream).
    DeviceBuffer expert_workspace, expert_words, expert_products32;
    std::unique_ptr<Blas> expert_blas;
    int index_rows = 0;
    std::unique_ptr<CpuExperts> cpu_experts; // outlives `delivery`, whose service calls it
    std::unique_ptr<ExpertDelivery> delivery;
    // Expert parallelism: device r serves experts [ranges[r].first, ranges[r].second) of every MoE
    // layer, from a delivery and cache of its own or, with the experts on the devices, from its
    // piece of the banks (Model::pieces). Rank 0 routes a call, sends its latent inputs and routes
    // to the others (route()), which reply with the product rows of their pairs, and takes those
    // rows beside its own before combine(): every pair's row is the one a single device computes.
    // A hot placement (Model::owners) first numbers the routes in its order (`place`).
    struct Peer {
        cudaStream_t stream = nullptr; // expert work
        cudaStream_t dense  = nullptr; // dense TP's stream
        // Its CPU share of a narrow call's misses (outlives `delivery`, whose service calls it).
        std::unique_ptr<CpuExperts> cpu;
        std::unique_ptr<ExpertDelivery> delivery;
        // Deferred delivery call (dense TP and whole-run prompts): begin() and cached pairs are
        // queued on `stream`; the rank's other work follows, then await() and the missing pairs
        // complete in finish_peer_expert() on that caller's stream. Delivery uses one stream per
        // rank (stream aliases dense, mapped_host_copy.h's single-stream graph contract); device
        // experts keep distinct streams joined before the dense work continues.
        bool expert_pending = false;
        ExpertDelivery::Call expert_call;
        const int* expert_ids = nullptr;
        const B* expert_x     = nullptr;
        DeviceBuffer local, intermediate, workspace; // its pairs' IDs, up products, grouping
        // Dense tensor parallelism on this rank: its own projection resources and decoded words,
        // plus its staging region of the output head on rank 0.
        std::unique_ptr<Blas> blas;
        DeviceBuffer handle_workspace, words, products32;
        DeviceBuffer head_stage;
        // Beside an elastic expert cache the three hold kept_tokens' pairs, enough for decoding and
        // verification; a wider prompt call borrows them for its chunk from this device's own
        // cache (lend_peers(), give_back_peers()), `lent` while it runs.
        bool elastic = false; // its expert cache gives memory back (peer_elastic())
        DeviceBuffer lent;
        int* lent_local       = nullptr;
        B* lent_intermediate  = nullptr;
        void* lent_workspace  = nullptr;
        [[nodiscard]] int* ids() const {
            return lent.p ? lent_local : static_cast<int*>(local.p);
        }
        [[nodiscard]] B* products() const {
            return lent.p ? lent_intermediate : static_cast<B*>(intermediate.p);
        }
        [[nodiscard]] void* grouping() const { return lent.p ? lent_workspace : workspace.p; }
    };
    std::vector<std::pair<std::uint32_t, std::uint32_t>> ranges;
    std::vector<Peer> peers; // by rank; rank 0's is unused
    std::unique_ptr<ExpertParallelExchange> exchange;
    DeviceBuffer pack, local; // rank 0's input of a call and its pairs' IDs
    DeviceBuffer place;       // a hot placement's position of every expert of every MoE layer
    std::size_t slot = 0;     // the exchange's, of the call that runs
    // Per-slot and ordered pair graphs, adapted from Kim OpenSourcer's E2 and B2
    // (2026 Nano graph recipe contributors, #1170). Bound graph storage independently
    // of the request limit. The two orders bind different KV and recurrence pointers.
    static constexpr std::uint32_t kGraphTokens = 4;
    struct SlotGraphs {
        std::vector<DecodeGraphExecutable> plain, steered, draft;
        DecodeGraphExecutable pair_decode, pair_verify; // this slot first, its peer second
    };
    std::array<SlotGraphs, 2> graphs;
    // The LoRA adapters (Options::lora, kernels::Directions): their directions, factors and
    // owners, each sequence's scales, the sequence numbers and the sequence of each row of a call
    // of several sequences.
    // Dense tensor parallelism replicates the LoRA buffers on every rank.
    std::vector<DeviceBuffer> lora_units_r, lora_factors_r, lora_owners_r, lora_scales_r,
        lora_sequences_r, lora_rows_r;
    // Reads a narrow call's weights into the L2 cache beside the kernels before those that take
    // them. Null where the device's cache is too small (ops::weight_read_ahead_budget).
    std::unique_ptr<models::WeightReadAhead> ahead;
    bool reads_ahead = false; // the call that runs
    bool prompting   = false; // the call that runs is a prompt's (forward(), forward_pieces())

    // The side stream of fork_experts() and dense TP's device-expert branch.
    struct Side {
        cudaStream_t stream = nullptr;

        ~Side() {
            if (stream) { (void)cudaStreamDestroy(stream); }
        }
    } side;

    struct Mark {
        cudaEvent_t event = nullptr;

        Mark() { CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming)); }

        ~Mark() { (void)cudaEventDestroy(event); }
    } forked, joined;
    // Dense tensor parallelism's stream fork and joins: rank 0's dense stream forks every peer's
    // dense stream and joins it back; state copies record a join event per peer.
    Mark dense_fork;
    std::vector<std::unique_ptr<Mark>> peer_dense_join, peer_expert_join, state_join;
    std::unique_ptr<TensorParallelExchange> dense_exchange;
    std::vector<std::unique_ptr<StageLink>> down_links, up_links; // by destination peer rank
    std::vector<std::size_t> down_slots, up_slots;
    std::size_t dense_slot = 0;

    ExpertDelivery::Call call; // of the MoE layer that runs
    DeviceBuffer draft_ids, draft_probs, draft_state, image_input;
    std::unique_ptr<PinnedHostBuffer> drafted; // the drafts and then their log-probabilities
    DeviceBuffer pixels;
    // A streamed tower's window (Model::Vision::streamed): block i's matrices go to slot i % 2 on
    // `copy` while block i - 1 computes from the other.
    struct Window {
        DeviceBuffer slot[2];
        std::size_t bytes = 0;
        cudaStream_t copy = nullptr;
        Mark copied[2], used[2];

        ~Window() {
            if (copy) { (void)cudaStreamDestroy(copy); }
        }
    };
    std::unique_ptr<Window> window;
    std::unique_ptr<WorkspaceArena> head_space;
    // A prompt step (prompt_step()): one chunk, or a span of up to kSpanChunks of them that run
    // layer by layer: with host or disk experts, so that a layer's missing experts cross the bus
    // once for the span, and with device experts beside 12-bit matrices, decoded once for it
    // (coded_span()). Every chunk computes the bits it would alone.
    static constexpr std::uint32_t kSpanChunks = 8;
    std::uint32_t span_tokens                  = 0;
    // Beside an elastic expert cache the workspace and residual rows of kept_tokens stay reserved,
    // enough for decoding and verification; a prompt call of more tokens borrows its residual rows
    // and, past kept_tokens, the workspace of its chunk from the cache (borrow(), give_back()), so
    // that the cache keeps that memory while the sequences decode. A fixed cache leaves all of them
    // in the workspace. `span_rows` and `prompt_scratch`: the borrowed memory of the call that runs.
    static constexpr std::uint32_t kKeptTokens = 2048;
    std::uint32_t kept_tokens                  = 0;
    bool borrows                               = false;
    float* span_rows                           = nullptr;
    B* prompt_scratch                          = nullptr;
    // One verification is live until commit. Its sequences use disjoint ranges, in input
    // order, for all but their last states (which are already in recurrence).
    // verification_trails above holds one buffer per rank (row stride recurrence_bytes(r)).
    // A sealed cache (KvForm::Index, docs/maintainer/sealed-kv.md): a target layer's cache holds the
    // rows of its index keys, then the pages of its keys, then those of its values, context_rows
    // positions each; a sequence's edge store holds each layer's first page and its last three. A
    // call of more than kSealedKVStoreColumns tokens seals the pages it completes; the pages a
    // narrower one completes are sealed before a later call reads past them (back()).
    bool sealed_kv = false;
    std::uint32_t context_rows = 0;  // a plane's positions: max_context, to whole pages if sealed
    std::size_t key_row = 0, value_row = 0, edge_slot = 0; // a position's, a layer's edge store
    DeviceBuffer page_table, masks, counts, list_positions, key_window, value_window;
    DeviceBuffer branch_edges; // a sequence's edge store before its branches
    std::unique_ptr<WorkspaceArena> sealed_space;

    // One sequence's rows of a call: all of them, or beside other sequences' a few from `first` on.
    struct Part {
        Sequence* sequence;
        int first, n;
        kernels::Trail trail;
    };

    using Parts = std::span<const Part>;

    // Dense tensor parallelism is active when the model carries per-rank dense pieces for every
    // device and the executor is not the whole-rank reference.
    [[nodiscard]] bool replicated() const {
        return options.dense_parallel && model.shares.size() >= 2 &&
               model.shares.size() == device.size();
    }
    [[nodiscard]] bool dense_call(int n) const {
        return replicated() && n > 0 && n <= kDenseTokens && n <= int(options.prefill_chunk);
    }
    [[nodiscard]] std::size_t rank_count() const { return replicated() ? device.size() : 1; }
    [[nodiscard]] std::size_t local_heads(std::size_t r) const {
        return replicated() ? std::size_t(model.shares.at(r).gdn_end - model.shares.at(r).gdn_begin)
                            : std::size_t(heads);
    }
    [[nodiscard]] std::size_t local_layer_bytes(std::size_t r) const {
        return gdn_layer_bytes(int(local_heads(r)));
    }
    [[nodiscard]] std::size_t recurrence_bytes(std::size_t r) const {
        return local_layer_bytes(r) * model.recurrent + (r == 0 && model.mtp ? hidden * sizeof(B) : 0);
    }
    [[nodiscard]] std::size_t total_recurrence_bytes() const {
        std::size_t bytes = 0;
        for (std::size_t r = 0; r < rank_count(); ++r) { bytes += recurrence_bytes(r); }
        return bytes;
    }
    [[nodiscard]] std::size_t local_head_rows(std::size_t r) const {
        return replicated() ? std::size_t(model.shares.at(r).head_end - model.shares.at(r).head_begin)
                            : std::size_t(vocab);
    }
    [[nodiscard]] std::size_t recurrent_bytes() const { return recurrence_bytes(0); }
    [[nodiscard]] cudaStream_t rank_stream(std::size_t r) const {
        return r == 0 ? stream : peers.at(r).dense;
    }


    // The target layers keep their caches in the rows of --kv-dtype (kv_rows.h); the MTP layer,
    // whose keys and values are not rounded, in BF16 rows after them.
    KvForm form(int state) const {
        return model.mtp && state == model.mtp->layer.state ? KvForm::Bf16 : options.kv_form;
    }
    std::size_t row_bytes(int state) const {
        return row_layout(form(state)).bytes +
               (form(state) == KvForm::Index ? key_row + value_row : 0);
    }
    // Calls fn(offset, bytes) for each plane of layer `state`'s cache: its offset in the layer's
    // and the bytes a position takes, of the rows and of a sealed layer's pages of keys and values.
    template <class Fn>
    void each_plane(int state, Fn&& fn) const {
        if (form(state) != KvForm::Index) {
            fn(std::size_t(0), row_bytes(state));
            return;
        }
        constexpr std::size_t index = row_layout(KvForm::Index).bytes;
        fn(std::size_t(0), index);
        fn(index * context_rows, key_row);
        fn((index + key_row) * context_rows, value_row);
    }
    // The bytes of a sequence's edge stores of the sealed layers.
    std::size_t edge_bytes() const {
        std::size_t bytes = 0;
        for (int i = 0; i < model.attention; ++i) {
            if (form(i) == KvForm::Index) { bytes += edge_slot; }
        }
        return bytes;
    }
    // The bytes of a position in the caches of the layers before `state`, of all of them by default.
    std::size_t position_bytes(int state = -1) const {
        std::size_t bytes = 0;
        for (int i = 0; i < (state < 0 ? model.attention : state); ++i) { bytes += row_bytes(i); }
        return bytes;
    }
    // The whole blocks of positions an image at `position` starts with.
    std::uint32_t image_blocks(std::uint32_t position) const {
        return options.image_blocks ? whole_image_blocks(position) : 0;
    }

    void* layer_cache(const Sequence& s, std::size_t r, int state) const {
        return static_cast<std::byte*>(s.ranks.at(r).kv.p) + position_bytes(state) * context_rows;
    }

    void* layer_cache(const Sequence& s, int state) const { return layer_cache(s, 0, state); }

    // A sealed layer's pages and edge store of `s` for a call of n tokens.
    PagedKVLayerView sealed_view(const Sequence& s, int state, int n) const {
        auto* base             = static_cast<std::uint8_t*>(layer_cache(s, state));
        constexpr auto index   = std::size_t(row_layout(KvForm::Index).bytes);
        const int pages        = int(context_rows / kPagedKVPageSize);
        PagedKVLayerView view;
        view.k_pages      = Tensor(base + index * context_rows, DType::U8,
                                   {int(key_row), kPagedKVPageSize, 1, pages});
        view.v_pages      = Tensor(base + (index + key_row) * context_rows, DType::U8,
                                   {int(value_row), kPagedKVPageSize, 1, pages});
        view.block_table  = Tensor(page_table.p, DType::I32, {pages});
        view.head_dim     = 256;
        view.num_kv_heads = 1;
        view.storage      = options.sealed_kv;
        auto* edges       = static_cast<std::uint8_t*>(s.edges.p) + edge_slot * state;
        view.edges.keys       = edges;
        view.edges.values     = edges + edge_slot / 2;
        view.edges.slot_bytes = std::int64_t(edge_slot);
        if (n > kSealedKVStoreColumns) {
            view.edges.key_window   = static_cast<std::uint8_t*>(key_window.p);
            view.edges.value_window = static_cast<std::uint8_t*>(value_window.p);
        }
        return view;
    }

    // Seals pages [max(1, from), end / 64) of every sealed layer of `s` from `edges`, its edge
    // store or its checkpoint's.
    void seal(const Sequence& s, std::uint32_t from, std::uint32_t end, const DeviceBuffer& edges) {
        const std::uint32_t first = std::max(1U, from), last = end / kPagedKVPageSize;
        if (!sealed_kv || first >= last) { return; }
        constexpr auto index    = std::size_t(row_layout(KvForm::Index).bytes);
        const auto page_bytes   = std::size_t(sealed_kv_edge_page_bytes(256));
        std::vector<ops::SealedKVPage> pages;
        for (int i = 0; i < model.attention; ++i) {
            if (form(i) != KvForm::Index) { continue; }
            auto* base       = static_cast<std::uint8_t*>(layer_cache(s, i));
            const auto* edge = static_cast<const std::uint8_t*>(edges.p) + edge_slot * i;
            for (std::uint32_t page = first; page < last; ++page) {
                const std::size_t at = page_bytes * std::size_t(sealed_kv_edge_index(int(page)));
                const std::size_t row = std::size_t(page) * kPagedKVPageSize;
                pages.push_back({.key_edges   = edge + at,
                                 .value_edges = edge + edge_slot / 2 + at,
                                 .key_page    = base + index * context_rows + row * key_row,
                                 .value_page  = base + (index + key_row) * context_rows +
                                               row * value_row});
            }
        }
        ops::kv_cache_seal(pages, options.sealed_kv, 256, 1, stream,
                           ops::SealedKVReader::SelectedBlocks);
    }

    // Before a call of `s`: the pages its kept positions complete.
    void seal(Sequence& s) {
        seal(s, s.sealed, s.position, s.edges);
        s.sealed = std::max(s.sealed, s.position / kPagedKVPageSize);
    }

    // After a call of n positions of `s` from `first`: the pages its chunks of more than
    // kSealedKVStoreColumns tokens sealed, each the pages it completed.
    void sealed_by(Sequence& s, std::uint32_t first, std::uint32_t n) {
        if (!sealed_kv || !n) { return; }
        const std::uint32_t chunk = std::min(n, options.prefill_chunk);
        const std::uint32_t last  = (n - 1) / chunk * chunk;
        if (n - last > std::uint32_t(kSealedKVStoreColumns)) {
            s.sealed = (first + n) / kPagedKVPageSize;
        } else if (last) {
            s.sealed = std::max(s.sealed, (first + last) / kPagedKVPageSize);
        }
    }

    B* last_hidden(Sequence& s) const {
        return reinterpret_cast<B*>(static_cast<std::byte*>(s.ranks.at(0).recurrence.p) +
                                    model.recurrent * local_layer_bytes(0));
    }

    Core(const Model& m, DeviceContext& context, Options opt)
        : model(m), device(context), options(std::move(opt)), stream(context.entry().stream),
          tensor_cores(device.entry().compute_capability() >= 80),
          fp16(!tensor_cores && kernels::fp16_products()),
          growing(!m.banks.empty() && !options.expert_cache_bytes && !options.kv_page_budget_bytes &&
                  vmm::granularity(context.rank(0).device) != 0),
          sequences(options.sequences) {
        sealed_kv    = options.kv_form == KvForm::Index;
        context_rows = options.max_context;
        if (sealed_kv) {
            if (std::max(options.lookup_tokens, options.mtp_tokens) >= kSealedKVStoreColumns ||
                options.prefill_chunk <= kSealedKVStoreColumns) {
                throw std::invalid_argument("Mistral 5: a sealed cache takes verifications of up "
                                            "to 64 tokens and prompt chunks of more");
            }
            const auto bits = [&](bool values) {
                switch (options.sealed_kv) {
                case KvCacheStorage::SealedK4V4: return 4;
                case KvCacheStorage::SealedK4V2: return values ? 2 : 4;
                case KvCacheStorage::SealedK2V2: return 2;
                default: throw std::invalid_argument("Mistral 5: not a sealed KV format");
                }
            };
            context_rows = (options.max_context + kPagedKVPageSize - 1) / kPagedKVPageSize *
                           kPagedKVPageSize;
            key_row   = std::size_t(sealed_kv_row_bytes(bits(false), 256));
            value_row = std::size_t(sealed_kv_row_bytes(bits(true), 256));
            edge_slot = 2 * std::size_t(sealed_kv_edge_role_bytes(256, 1));
            ops::sealed::load_selected(256, options.sealed_kv);
            ops::sealed::load_sparse(options.sealed_kv);
        }
        if (replicated() && (sealed_kv || options.kv_page_budget_bytes || options.fast_prefill)) {
            throw std::invalid_argument(
                "Mistral 5 dense tensor parallelism runs without sealed KV, --kv-page-budget or "
                "--fast-prefill");
        }
        peer_mems.assign(device.size(), Memory{});
        rank_kv_fixed.assign(device.size(), 0);
        auto note_workspace = [&](std::size_t r, std::size_t bytes) {
            if (r == 0) {
                memory.workspace_bytes += bytes;
            } else {
                peer_mems[r].workspace_bytes += bytes;
            }
        };
        if (replicated()) {
            peers.resize(device.size());
            peer_dense_join.resize(device.size());
            peer_expert_join.resize(device.size());
            state_join.resize(device.size());
            peer_blas.resize(device.size());
            dense_ranks.resize(device.size());
            for (std::size_t r = 1; r < device.size(); ++r) {
                RankBinding bind(device, r);
                Peer& peer = peers[r];
                CUDA_CHECK(cudaStreamCreateWithFlags(&peer.dense, cudaStreamNonBlocking));
                // Host/disk delivery keeps one stream per rank: a replayed graph with a branch
                // beside a delivery device-side wait can leave the host service's copies
                // unfinished (mapped_host_copy.h). Device experts have no such wait and may
                // overlap on a separate expert stream.
                if (m.banks.empty()) {
                    CUDA_CHECK(cudaStreamCreateWithFlags(&peer.stream, cudaStreamNonBlocking));
                } else {
                    peer.stream = peer.dense;
                }
                peer_dense_join[r]  = std::make_unique<Mark>();
                peer_expert_join[r] = std::make_unique<Mark>();
                state_join[r]       = std::make_unique<Mark>();
            }
        }
        if (options.trail_rows) {
            verification_trails.resize(rank_count());
            for (std::size_t r = 0; r < rank_count(); ++r) {
                RankBinding bind(device, r);
                verification_trails[r] =
                    DeviceBuffer(std::size_t(options.trail_rows) * recurrence_bytes(r));
                if (r == 0) {
                    memory.trail_bytes = verification_trails[r].bytes;
                    memory.kv_bytes += memory.trail_bytes;
                    kv_fixed += memory.trail_bytes;
                } else {
                    peer_mems[r].trail_bytes = verification_trails[r].bytes;
                    peer_mems[r].kv_bytes += peer_mems[r].trail_bytes;
                    rank_kv_fixed[r] += peer_mems[r].trail_bytes;
                }
            }
        }
        image_floors.assign(options.sequences);
        if (options.kv_page_budget_bytes) {
            pages = std::make_unique<KvPagePool>(options.kv_page_budget_bytes,
                                                 device.rank(0).device, options.sequences, 256);
        }
        for (auto& s : sequences) {
            s.ranks.resize(rank_count());
            for (std::size_t r = 0; r < rank_count(); ++r) {
                RankBinding bind(device, r);
                auto& rs = s.ranks[r];
                rs.recurrence = DeviceBuffer(recurrence_bytes(r));
                CUDA_CHECK(cudaMemsetAsync(rs.recurrence.p, 0, rs.recurrence.bytes,
                                           rank_stream(r)));
                rs.checkpoint = DeviceBuffer(rs.recurrence.bytes);
                if (options.holds) { rs.held = DeviceBuffer(rs.recurrence.bytes); }
                rs.kv.bytes = (r == 0 ? position_bytes() : position_bytes(model.target_attention)) *
                              context_rows;
                if (r == 0) {
                    if (pages) {
                        // The pool's granules, as far as the sequence's grant reaches in every layer.
                        rs.kv.region     = GrowableRegion(rs.kv.bytes, pages->region_options());
                        rs.kv.p          = rs.kv.region.data();
                        const auto slot = std::uint32_t(&s - sequences.data());
                        for (int i = 0; i < model.attention; ++i) {
                            each_plane(i, [&](std::size_t plane, std::size_t row) {
                                pages->add(slot, rs.kv.region,
                                           position_bytes(i) * context_rows + plane, 1, 0, row,
                                           context_rows);
                            });
                        }
                    } else if (growing) {
                        rs.kv.region = GrowableRegion(rs.kv.bytes, {.device = device.rank(0).device});
                        rs.kv.p      = rs.kv.region.data();
                    } else {
                        rs.kv.owned = DeviceBuffer(rs.kv.bytes);
                        rs.kv.p     = rs.kv.owned.p;
                    }
                } else if (growing) {
                    rs.kv.region = GrowableRegion(rs.kv.bytes, {.device = device.rank(r).device});
                    rs.kv.p      = rs.kv.region.data();
                } else {
                    rs.kv.owned = DeviceBuffer(rs.kv.bytes);
                    rs.kv.p     = rs.kv.owned.p;
                }
            }
            if (sealed_kv) {
                for (DeviceBuffer* edges : {&s.edges, &s.checkpoint_edges, &s.held_edges}) {
                    if (edges == &s.held_edges && !options.holds) { continue; }
                    *edges = DeviceBuffer(edge_slot * model.attention);
                    CUDA_CHECK(cudaMemsetAsync(edges->p, 0, edges->bytes, stream));
                }
            }
            for (std::size_t r = 0; r < rank_count(); ++r) {
                const auto& rs = s.ranks[r];
                const std::size_t fixed =
                    rs.recurrence.bytes + rs.checkpoint.bytes + rs.held.bytes +
                    (r == 0 ? s.edges.bytes + s.checkpoint_edges.bytes + s.held_edges.bytes : 0);
                if (r == 0) {
                    memory.kv_bytes += fixed + (pages ? 0 : rs.kv.bytes);
                    kv_fixed += fixed + (growing || pages ? 0 : rs.kv.bytes);
                } else {
                    peer_mems[r].kv_bytes += fixed + rs.kv.bytes;
                    rank_kv_fixed[r] += fixed + (growing ? 0 : rs.kv.bytes);
                }
            }
        }
        branch_buffers.resize(rank_count());
        for (std::size_t r = 0; r < rank_count(); ++r) {
            RankBinding bind(device, r);
            branch_buffers[r] = DeviceBuffer(recurrence_bytes(r));
            note_workspace(r, branch_buffers[r].bytes);
        }
        if (pages) {
            pages->require_sequence("Mistral 5");
            const std::uint64_t pool = std::uint64_t(pages->pages()) * pages->page_bytes();
            memory.kv_bytes += pool;
            kv_fixed += pool;
            memory.kv_pages          = pages->pages();
            memory.kv_page_bytes     = pages->page_bytes();
            memory.kv_page_positions = pages->positions(0);
        }
        memory.kv_grows = growing;
        kv_backed       = kv_fixed;
        rank_kv_fixed[0] = kv_fixed;
        for (std::size_t r = 1; r < rank_count(); ++r) {
            peer_mems[r].kv_grows        = growing;
            peer_mems[r].kv_backed_bytes = rank_kv_fixed[r];
        }
        const std::size_t n    = options.prefill_chunk;
        auto reserve           = [&](DeviceBuffer& block, std::size_t bytes) {
            block = DeviceBuffer(bytes);
            memory.workspace_bytes += bytes;
        };
        auto reserve_at = [&](std::size_t r, DeviceBuffer& block, std::size_t bytes) {
            RankBinding bind(device, r);
            block = DeviceBuffer(bytes);
            note_workspace(r, bytes);
        };
        reserve(handle_workspace, 8U << 20);
        check_blas(cublasSetStream(blas.handle, stream));
        check_blas(cublasSetWorkspace(blas.handle, handle_workspace.p, handle_workspace.bytes));
        if (!tensor_cores) { reserve(products32, kernels::product_space * sizeof(float)); }
        if (options.fast_prefill && integer_dense()) {
            std::int64_t most = 0;
            for (const Layer& l : model.layers) {
                std::int64_t sum = 0;
                for (const Matrix* w : {&l.q, &l.k, &l.v, &l.out, &l.decay, &l.beta, &l.gate,
                                        &l.idx_q, &l.idx_k, &l.idx_w, &l.up, &l.down, &l.compress,
                                        &l.expand}) {
                    sum += *w ? rounded_bytes(w->values) : 0;
                }
                most = std::max(most, sum);
            }
            constexpr int widest =
                std::max({hidden, gdp_out, attention_width, G::mlp, width, latent});
            q8_band = std::max(128, int(kPlaneBytes / (n * sizeof(float))) / 128 * 128);
            reserve(q8_weights, std::size_t(most));
            reserve(q8_input, ops::gguf::matrix_activation_bytes(widest, int(n)));
            reserve(q8_plane, std::size_t(q8_band) * n * sizeof(float));
            reserve(q8_fixup, ops::gguf::matrix_fixup_capacity_bytes());
        }
        reserve(logits, std::size_t(Executor::kMaxLogitRows) * vocab * sizeof(B));
        reserve(position, kSpanChunks * sizeof(int));
        reserve(router, n * experts * sizeof(float));
        reserve(indices, n * routes * sizeof(int));
        reserve(weights, n * routes * sizeof(float));
        if (options.max_context > index_top) {
            index_rows = kernels::index_rows(options.max_context, n);
            reserve(scores, index_rows * std::size_t(kernels::index_stride(options.max_context)) *
                                sizeof(unsigned));
            reserve(top, n * index_top * sizeof(int));
        }
        if (sealed_kv) {
            if (!top.p) { reserve(top, n * index_top * sizeof(int)); }
            reserve(masks, n * index_top);
            reserve(counts, n * sizeof(int));
            reserve(list_positions, n * sizeof(int));
            const auto window = std::size_t(sealed_kv_window_bytes(256, 1, int(n)));
            reserve(key_window, window);
            reserve(value_window, window);
            std::vector<std::int32_t> identity(context_rows / kPagedKVPageSize);
            std::iota(identity.begin(), identity.end(), 0);
            reserve(page_table, identity.size() * sizeof(std::int32_t));
            page_table.copy_from_host(identity.data(), page_table.bytes);
            reserve(branch_edges, edge_slot * model.attention);
            const std::size_t space = std::max<std::size_t>(
                256, ops::sealed::sparse_attention_workspace_bytes(G::query_heads, int(n)));
            sealed_space = std::make_unique<WorkspaceArena>(space);
            memory.workspace_bytes += space;
        }
        kept_tokens = growing ? std::min<std::uint32_t>(std::uint32_t(n), kKeptTokens)
                              : std::uint32_t(n);
        reserve(scratch, scratch_bytes(kept_tokens));
        reserve(routing, kernels::expert_workspace_bytes<G>(int(n), routes));
        if (m.vision) {
            const std::size_t cells = options.image_cells;
            // Patches, residual and projected activations share storage over disjoint lifetimes.
            reserve(pixels, 4 * cells * 8 * 2048 * sizeof(B));
            if (m.mtp) { reserve(image_input, n * hidden * sizeof(B)); }
            memory.vision_encode_bytes = pixels.bytes;
            for (auto& seq : sequences) {
                reserve(seq.image, cells * hidden * sizeof(B));
                seq.vision_timer.emplace(device, stream);
            }
            if (m.vision->streamed) {
                window = std::make_unique<Window>();
                for (const Matrix* w : block_matrices(m.vision->blocks[0])) {
                    window->bytes += slot_bytes(*w);
                }
                memory.vision_pinned_bytes = window->bytes * std::size(m.vision->blocks);
                for (auto& slot : window->slot) { reserve(slot, window->bytes); }
                memory.vision_window_bytes = 2 * window->bytes;
                CUDA_CHECK(cudaStreamCreateWithFlags(&window->copy, cudaStreamNonBlocking));
            }
        }
        if (m.mtp) {
            draft_ids   = DeviceBuffer((1 + options.mtp_tokens) * sizeof(int));
            draft_probs = DeviceBuffer(options.mtp_tokens * sizeof(float));
            draft_state = DeviceBuffer(hidden * sizeof(B));
            auto bytes  = ops::argmax_logprobs_workspace_bytes(vocab, 1);
            if (const auto& head = m.mtp->head) {
                bytes = std::max(
                    bytes, ops::linear_workspace_capacity_bytes(head->qtype, vocab, hidden,
                                                                ops::LinearPolicy::AllowA8, 1, 1));
            }
            head_space = std::make_unique<WorkspaceArena>(bytes);
            drafted    = std::make_unique<PinnedHostBuffer>(options.mtp_tokens * 2 * sizeof(float));
            memory.drafter_bytes = draft_ids.bytes + draft_probs.bytes + draft_state.bytes + bytes;
        }
        if (tensor_cores) { ahead = std::make_unique<models::WeightReadAhead>(); }
        if (ahead && !ahead->active()) { ahead.reset(); }
        // A side stream only for device experts: single-device fork_experts() and dense TP's
        // rank 0 expert branch (no host-service device wait, mapped_host_copy.h). Host/disk
        // delivery keeps one stream per rank.
        if (m.banks.empty() && (replicated() || n >= 64)) {
            CUDA_CHECK(cudaStreamCreateWithFlags(&side.stream, cudaStreamNonBlocking));
        }
        if (replicated() && m.banks.empty() && side.stream) {
            // Rank 0's device-expert branch runs on side.stream beside its dense stream, so it has
            // its own cuBLAS handle, workspace and decoded router/compress rows.
            RankBinding bind(device, 0);
            expert_blas = std::make_unique<Blas>();
            reserve_at(0, expert_workspace, 8U << 20);
            check_blas(cublasSetStream(expert_blas->handle, side.stream));
            check_blas(cublasSetWorkspace(expert_blas->handle, expert_workspace.p,
                                          expert_workspace.bytes));
            if (!tensor_cores) {
                reserve_at(0, expert_products32, kernels::product_space * sizeof(float));
            }
            if (m.coded) {
                std::int64_t coded_values = 0;
                for (const Layer& l : model.layers) {
                    for (const Matrix* w : {&l.router, &l.compress}) {
                        if (w->encoded()) { coded_values = std::max(coded_values, w->values); }
                    }
                }
                if (coded_values > 0) {
                    reserve_at(0, expert_words, std::size_t(coded_values) * sizeof(B));
                }
            }
        }
        if (const auto& lora = options.lora) {
            if (lora->sites.size() != model.layers.size() || lora->adapters == 0 ||
                lora->adapters > kMaximumLoraAdapters ||
                lora->directions.size() != lora->factors.size() * hidden ||
                lora->owners.size() != lora->factors.size()) {
                throw std::invalid_argument("Mistral 5: LoRA adapters of another model");
            }
            for (const auto& sites : lora->sites) {
                for (const LoraSite& site : sites) {
                    if (site.count > std::uint32_t(kernels::write_directions)) {
                        throw std::invalid_argument("Mistral 5: a LoRA site removes more than " +
                                                    std::to_string(kernels::write_directions) +
                                                    " directions");
                    }
                }
            }
            const std::size_t directions = std::max<std::size_t>(lora->factors.size(), 1);
            lora_units_r.resize(rank_count());
            lora_factors_r.resize(rank_count());
            lora_owners_r.resize(rank_count());
            lora_scales_r.resize(rank_count());
            lora_sequences_r.resize(rank_count());
            lora_rows_r.resize(rank_count());
            for (std::size_t r = 0; r < rank_count(); ++r) {
                RankBinding bind(device, r);
                reserve_at(r, lora_units_r[r], directions * hidden * sizeof(float));
                reserve_at(r, lora_factors_r[r], directions * sizeof(float));
                reserve_at(r, lora_owners_r[r], directions * sizeof(std::int32_t));
                reserve_at(r, lora_scales_r[r], sequences.size() * lora->adapters * sizeof(float));
                reserve_at(r, lora_sequences_r[r], sequences.size() * sizeof(std::int32_t));
                reserve_at(r, lora_rows_r[r], kernels::projection_tokens * sizeof(std::int32_t));
                if (!lora->factors.empty()) {
                    lora_units_r[r].copy_from_host(lora->directions.data(),
                                                   lora->directions.size() * sizeof(float));
                    lora_factors_r[r].copy_from_host(lora->factors.data(),
                                                     lora->factors.size() * sizeof(float));
                    lora_owners_r[r].copy_from_host(lora->owners.data(),
                                                    lora->owners.size() * sizeof(std::int32_t));
                }
                const std::vector<float> none(sequences.size() * lora->adapters, 0.f);
                lora_scales_r[r].copy_from_host(none.data(), none.size() * sizeof(float));
                std::vector<std::int32_t> numbers(sequences.size());
                std::iota(numbers.begin(), numbers.end(), 0);
                lora_sequences_r[r].copy_from_host(numbers.data(),
                                                   numbers.size() * sizeof(std::int32_t));
            }
        }
        if (replicated()) {
            const std::size_t dense_tokens = std::size_t(kDenseTokens);
            for (std::size_t r = 0; r < rank_count(); ++r) {
                RankBinding bind(device, r);
                auto& dr = dense_ranks[r];
                reserve_at(r, dr.residual, dense_tokens * 3 * hidden * sizeof(float));
                reserve_at(r, dr.update, dense_tokens * hidden * sizeof(B));
                reserve_at(r, dr.extra, dense_tokens * hidden * sizeof(B));
                reserve_at(r, dr.latent, dense_tokens * latent * sizeof(B));
                reserve_at(r, dr.head_part,
                           std::size_t(kHeadGatherRows) * local_head_rows(r) * sizeof(B));
                reserve_at(r, dr.positions, kSpanChunks * sizeof(int));
                reserve_at(r, dr.scratch, scratch_bytes(dense_tokens));
                if (options.max_context > index_top) {
                    // Rank 0 keeps full-call-scale dense buffers; a peer only runs dense
                    // calls of at most kDenseTokens rows.
                    const std::size_t score_rows =
                        r == 0 ? std::max<std::size_t>(std::size_t(index_rows), dense_tokens)
                               : dense_tokens;
                    reserve_at(r, dr.scores,
                               score_rows *
                                   std::size_t(kernels::index_stride(options.max_context)) *
                                   sizeof(unsigned));
                    reserve_at(r, dr.top, score_rows * index_top * sizeof(int));
                }
            }
            // Every peer's dense stream has its own cuBLAS handle, workspace and decoded words.
            for (std::size_t r = 1; r < rank_count(); ++r) {
                RankBinding bind(device, r);
                Peer& peer = peers[r];
                peer.blas  = std::make_unique<Blas>();
                reserve_at(r, peer.handle_workspace, 8U << 20);
                check_blas(cublasSetStream(peer.blas->handle, peer.dense));
                check_blas(cublasSetWorkspace(peer.blas->handle, peer.handle_workspace.p,
                                              peer.handle_workspace.bytes));
                if (!tensor_cores) {
                    reserve_at(r, peer.products32, kernels::product_space * sizeof(float));
                }
                if (m.coded) {
                    // Enough decoded words for the largest encoded matrix this rank projects whole,
                    // so a wide call does not split it into extra cuBLAS row bands.
                    std::int64_t coded_values = 0;
                    for (std::size_t i = 0; i < model.layers.size(); ++i) {
                        const Layer& l = model.dense_layer(r, i);
                        for (const Matrix* w :
                             {&l.q, &l.k, &l.v, &l.out, &l.decay, &l.beta, &l.gate, &l.idx_q,
                              &l.idx_k, &l.idx_w, &l.up, &l.down, &l.router, &l.compress,
                              &l.expand}) {
                            if (w->encoded()) {
                                coded_values = std::max(coded_values, w->values);
                            }
                        }
                    }
                    if (coded_values > 0) {
                        reserve_at(r, peer.words, std::size_t(coded_values) * sizeof(B));
                    }
                }
                reserve_at(0, peer.head_stage,
                           std::size_t(kHeadGatherRows) * local_head_rows(r) * sizeof(B));
            }
            std::size_t max_head_rows = 0;
            for (std::size_t r = 0; r < rank_count(); ++r) {
                max_head_rows = std::max(max_head_rows, local_head_rows(r));
            }
            StageLinkOptions link_options;
            link_options.slot_bytes =
                std::max({std::size_t(3) * hidden * dense_tokens * sizeof(float),
                          std::size_t(latent) * dense_tokens * sizeof(B),
                          max_head_rows * std::size_t(kHeadGatherRows) * sizeof(B),
                          std::size_t{1} << 20});
            link_options.slots = 2;
            down_links.resize(device.size());
            up_links.resize(device.size());
            down_slots.assign(device.size(), 0);
            up_slots.assign(device.size(), 0);
            for (std::size_t r = 1; r < device.size(); ++r) {
                down_links[r] = std::make_unique<StageLink>(device, 0, r, link_options);
                up_links[r]   = std::make_unique<StageLink>(device, r, 0, link_options);
                if (down_links[r]->transport() == LinkTransport::Local) {
                    note_workspace(0, link_options.slot_bytes * link_options.slots);
                    note_workspace(r, link_options.slot_bytes * link_options.slots);
                }
            }
            dense_exchange = std::make_unique<TensorParallelExchange>(
                device, TensorParallelExchangeOptions{
                            .slot_bytes = dense_tokens * hidden * sizeof(float),
                            .transport  = options.tensor_transport});
            reserve(full_recurrence, state_stride * model.recurrent);
            CUDA_CHECK(cudaMemsetAsync(full_recurrence.p, 0, full_recurrence.bytes, stream));
        }
        if (options.expert_parallel) { plan_ranges(); }
        span_tokens = plan_span();
        borrows     = growing && (span_tokens > n || kept_tokens < n);
        if (m.coded) {
            const std::int64_t band = m.head.coded ? std::int64_t(kHeadRows) * hidden : 0;
            const std::int64_t span = span_tokens > n ? layer_values() : 0;
            reserve(words, std::max({m.coded_values, band, span}) * sizeof(B));
        }
        reserve(tokens, span_tokens * sizeof(int));
        reserve(streams, std::size_t(borrows ? kept_tokens : span_tokens) * span_row);
        if (!ranges.empty()) {
            reserve(pack, input_bytes(int(n)));
            reserve(local, n * routes * sizeof(int));
            exchange = std::make_unique<ExpertParallelExchange>(device, input_bytes(int(n)),
                                                                n * routes * latent * sizeof(B));
            peers.resize(device.size());
            for (std::size_t r = 1; r < peers.size(); ++r) {
                RankBinding bind(device, r);
                Peer& peer = peers[r];
                if (!peer.stream) {
                    CUDA_CHECK(cudaStreamCreateWithFlags(&peer.stream, cudaStreamNonBlocking));
                }
                // Beside an elastic cache, kept_tokens' pairs; a wider chunk borrows its own.
                peer.elastic           = peer_elastic(r);
                const std::size_t kept = peer.elastic ? std::size_t(kept_tokens) : n;
                peer.local        = DeviceBuffer(kept * routes * sizeof(int));
                peer.intermediate = DeviceBuffer(kept * routes * width * sizeof(B));
                peer.workspace = DeviceBuffer(kernels::expert_workspace_bytes<G>(int(kept), routes));
                note_workspace(r, peer.local.bytes + peer.intermediate.bytes + peer.workspace.bytes);
            }
            plan_place();
        }
        if (!replicated()) {
            // The rows that grow later need their memory too (the elastic cache gives it back,
            // but what else the device holds must leave room for all of them), and the device
            // keeps launch_reserve() free beside the workspace, with every expert on it too.
            std::size_t free = 0, total = 0;
            CUDA_CHECK(cudaMemGetInfo(&free, &total));
            const std::uint64_t keep = launch_reserve() + (growing ? kKvHeadroom : 0);
            // The widest prompt call borrows its memory from a cache that can give back every slot
            // but the delivery's two transfer banks.
            const std::uint64_t held = ranges.empty() ? experts : ranges[0].second;
            const std::uint64_t lent =
                borrows ? borrowed_bytes(span_tokens) + 2 * expert_slot() * held : 0;
            // Where the sequences' caches cannot all reach max_context, they share the room there
            // is, when it holds one sequence's whole context: the Engine core admits a request
            // when the rows of its prompt and output fit beside the running requests'.
            if (growing && options.share_context && options.sequences > 1 &&
                unbacked() + keep + lent > free && free > keep + lent &&
                context_bytes(options.max_context) <= free - keep - lent) {
                shared          = free - keep - lent;
                memory.kv_bytes = kv_fixed + shared;
            } else if (unbacked() + keep > free) {
                throw DeviceMemoryExhausted(
                    "Mistral 5: " + std::to_string(unbacked() >> 20) +
                    " MiB of growing attention caches and " + std::to_string(keep >> 20) +
                    " MiB kept free for CUDA graphs and kernel loading need more than the " +
                    std::to_string(free >> 20) +
                    " MiB free beside the workspace; lower --max-concurrency or --max-context");
            }
            if (!shared && unbacked() + keep + lent > free) {
                throw DeviceMemoryExhausted("Mistral 5: a prompt span of " +
                                            std::to_string(span_tokens) +
                                            " tokens needs more memory than the device keeps " +
                                            "beside the workspace; lower --prefill-chunk");
            }
        } else {
            const std::uint64_t keep = launch_reserve() + (growing ? kKvHeadroom : 0);
            const std::uint64_t held = ranges.empty() ? experts : ranges[0].second;
            const std::uint64_t lent0 =
                borrows ? borrowed_bytes(span_tokens) + 2 * expert_slot() * held : 0;
            std::vector<std::uint64_t> free_rank(rank_count(), 0);
            std::vector<std::uint64_t> unbacked_rank(rank_count(), 0);
            for (std::size_t r = 0; r < rank_count(); ++r) {
                RankBinding bind(device, r);
                std::size_t free = 0, total = 0;
                CUDA_CHECK(cudaMemGetInfo(&free, &total));
                free_rank[r]     = free;
                unbacked_rank[r] = unbacked(r);
            }
            bool over_max = false;
            for (std::size_t r = 0; r < rank_count(); ++r) {
                const std::uint64_t lent = r == 0 ? lent0 : 0;
                over_max = over_max || unbacked_rank[r] + keep + lent > free_rank[r];
            }
            std::uint64_t share_room = std::numeric_limits<std::uint64_t>::max();
            for (std::size_t r = 0; r < rank_count(); ++r) {
                const std::uint64_t lent = r == 0 ? lent0 : 0;
                share_room = std::min(share_room, free_rank[r] > keep + lent
                                                      ? free_rank[r] - keep - lent
                                                      : 0);
            }
            if (growing && options.share_context && options.sequences > 1 && over_max &&
                share_room > 0 && context_bytes(options.max_context) <= share_room) {
                shared          = share_room;
                memory.kv_bytes = kv_fixed + shared;
            } else if (over_max) {
                for (std::size_t r = 0; r < rank_count(); ++r) {
                    if (unbacked_rank[r] + keep > free_rank[r]) {
                        throw DeviceMemoryExhausted(
                            "Mistral 5: rank " + std::to_string(r) + " needs " +
                            std::to_string((unbacked_rank[r] + keep - free_rank[r]) >> 20) +
                            " MiB more for growing attention caches and headroom; lower "
                            "--max-concurrency or --max-context");
                    }
                }
            }
            if (!shared) {
                for (std::size_t r = 0; r < rank_count(); ++r) {
                    const std::uint64_t lent = r == 0 ? lent0 : 0;
                    if (unbacked_rank[r] + keep + lent > free_rank[r]) {
                        throw DeviceMemoryExhausted(
                            "Mistral 5: rank " + std::to_string(r) + " cannot hold a prompt span of " +
                            std::to_string(span_tokens) + " tokens; lower --prefill-chunk");
                    }
                }
            }
        }
        if (!m.banks.empty()) {
            const std::uint32_t held = ranges.empty() ? experts : ranges[0].second;
            std::vector<ExpertDeliveryLayer> sources = delivery_sources(0, held);
            ExpertDeliveryOptions transport;
            transport.pair_capacity = options.prefill_chunk * routes;
            transport.top_k         = routes;
            // Nano's cache halves its counts every four decode passes where the other families keep
            // 95% of them, so a reply's routes displace a long prompt's sooner. RTX 3090, host
            // experts, two drafts a round: 91.5 -> 100.2 tok/s over 256 new tokens after 64,000
            // prompt tokens, 101.9 -> 105.6 over 512 after 4,096; the same answers and rounds, 14%
            // fewer admissions, 2-3% fewer bytes copied. Flash keeps 95%: not measured.
            if constexpr (std::is_same_v<G, Nano>) { transport.tier.decay = 0.5F; }
            transport.cache_bytes   = options.expert_cache_bytes;
            transport.lock_primed   = options.expert_lock;
            transport.fxs           = options.expert_fxs;
            if (transport.fxs) { transport.lend_banks = false; }
            // A growing cache's next positions come from the headroom before the expert cache has
            // to give memory back.
            transport.keep_free_bytes = launch_reserve() + (growing ? kKvHeadroom : 0);
            transport.residents =
                expert_residents(m.storage_stats().device_bytes(0), kv_fixed, memory.workspace_bytes);
            transport.elastic = growing;
            transport.disk          = options.disk;
            transport.device_waits  = options.cuda_graphs;
            const float dma_share   = options.expert_dma_share.value_or(0.F);
            if (!(dma_share >= 0 && dma_share <= 1) || options.expert_cpu_threads > 256) {
                throw std::invalid_argument(
                    "Mistral 5: the DMA share must be 0..1 and CPU threads 0..256");
            }
            // Under expert parallelism every device leaves a share of a narrow call's misses to
            // CPU threads too, each with a pool of its own on cores of its own: the pools divide
            // the threads one device's pool takes alone (shared_pool_threads()), and a device
            // past them copies all its misses.
            const std::uint32_t pools = std::uint32_t(std::max<std::size_t>(peers.size(), 1));
            const std::vector<std::uint32_t> threads =
                pools > 1 ? shared_pool_threads(pools, options.expert_cpu_threads)
                          : std::vector<std::uint32_t>{options.expert_cpu_threads};
            if (dma_share < 1) {
                const int most              = (kernels::grouped_pairs - 1) / routes;
                cpu_experts = std::make_unique<CpuExperts>(latent, width, routes, model.tiled);
                transport.cpu.products      = cpu_experts.get();
                transport.cpu.input_bytes   = CpuExperts::input_bytes(latent, most);
                transport.cpu.product_bytes = CpuExperts::product_bytes(latent, most, routes);
                transport.cpu.share         = 1.0 - double(dma_share);
                transport.cpu.balance       = !options.expert_dma_share;
                transport.cpu.threads       = threads[0];
            }
            delivery = std::make_unique<ExpertDelivery>(device.entry(), m.files, std::move(sources),
                                                        transport);
            for (std::size_t r = 1; r < peers.size(); ++r) {
                RankBinding bind(device, r);
                ExpertDeliveryOptions peer = transport;
                peer.cpu                   = {};
                if (dma_share < 1 && threads[r] != 0) {
                    const int most       = (kernels::grouped_pairs - 1) / routes;
                    peers[r].cpu = std::make_unique<CpuExperts>(latent, width, routes, model.tiled);
                    peer.cpu.products      = peers[r].cpu.get();
                    peer.cpu.input_bytes   = CpuExperts::input_bytes(latent, most);
                    peer.cpu.product_bytes = CpuExperts::product_bytes(latent, most, routes);
                    peer.cpu.share         = 1.0 - double(dma_share);
                    peer.cpu.balance       = !options.expert_dma_share;
                    peer.cpu.threads       = threads[r];
                    // Each pool on cores of its own, the first device's first.
                    peer.cpu.first_core =
                        std::accumulate(threads.begin(), threads.begin() + std::ptrdiff_t(r), 0U);
                }
                // The attention caches live on the first device: no headroom for their growth
                // here, and the cache gives memory back only to a prompt chunk's pair buffers.
                peer.elastic         = peers[r].elastic;
                peer.keep_free_bytes = launch_reserve() + (growing ? kKvHeadroom : 0);
                peer.residents =
                    expert_residents(m.storage_stats().device_bytes(r), rank_kv_fixed[r],
                                     peer_mems[r].workspace_bytes);
                // The delivery serves the calls on the rank's own stream.
                RankContext rank   = device.rank(r);
                rank.stream        = peers[r].stream;
                peers[r].delivery  = std::make_unique<ExpertDelivery>(
                    rank, m.files, delivery_sources(ranges[r].first, ranges[r].second), peer);
            }
        }
    }

    ~Core() {
        if (growing || replicated()) { (void)ninfer::wait_for_stream(stream); }
        if (side.stream) {
            RankBinding bind(device, 0);
            (void)ninfer::wait_for_stream(side.stream);
        }
        for (std::size_t r = 1; r < peers.size(); ++r) {
            Peer& peer = peers[r];
            if (!peer.stream && !peer.dense) { continue; }
            RankBinding bind(device, r);
            if (peer.stream) { (void)ninfer::wait_for_stream(peer.stream); }
            if (peer.dense && peer.dense != peer.stream) {
                (void)ninfer::wait_for_stream(peer.dense);
            }
            peer.delivery.reset();
            peer.cpu.reset();
            peer.blas.reset();
            peer.local           = {};
            peer.intermediate    = {};
            peer.workspace       = {};
            peer.lent            = {};
            peer.handle_workspace = {};
            peer.words           = {};
            peer.products32      = {};
            if (r < peer_dense_join.size()) { peer_dense_join[r].reset(); }
            if (r < peer_expert_join.size()) { peer_expert_join[r].reset(); }
            if (r < state_join.size()) { state_join[r].reset(); }
            if (r < dense_ranks.size()) { dense_ranks[r] = RankStorage{}; }
            if (r < verification_trails.size()) { verification_trails[r] = DeviceBuffer{}; }
            for (auto& seq : sequences) {
                if (r < seq.ranks.size()) { seq.ranks[r] = RankStorage{}; }
            }
            if (peer.dense) {
                (void)cudaStreamDestroy(peer.dense);
                if (peer.stream == peer.dense) { peer.stream = nullptr; }
                peer.dense = nullptr;
            }
            if (peer.stream) {
                (void)cudaStreamDestroy(peer.stream);
                peer.stream = nullptr;
            }
        }
        {
            RankBinding bind(device, 0);
            for (Peer& peer : peers) { peer.head_stage = {}; }
            expert_blas.reset();
            expert_workspace  = {};
            expert_words      = {};
            expert_products32 = {};
            dense_exchange.reset();
            down_links.clear();
            up_links.clear();
            peer_blas.clear();
        }
        exchange.reset();
    }

    Core(const Core&)            = delete;
    Core& operator=(const Core&) = delete;

    // The banks' experts [first, last) of every layer: one device's delivery sources.
    std::vector<ExpertDeliveryLayer> delivery_sources(std::uint32_t first,
                                                      std::uint32_t last) const {
        std::vector<ExpertDeliveryLayer> sources;
        for (const auto& bank : model.banks) {
            ExpertDeliveryLayer layer;
            layer.aliases = bank.delivery.aliases;
            layer.experts.assign(bank.delivery.experts.begin() + first,
                                 bank.delivery.experts.begin() + last);
            sources.push_back(std::move(layer));
        }
        return sources;
    }

    // ---- Growing caches -----------------------------------------------------------------------

    // Calls fn(offset, bytes) for each plane of layer i's rows of positions [0, positions) in a
    // sequence's caches.
    template <class Fn>
    void layer_rows(int i, std::uint32_t positions, Fn&& fn) const {
        each_plane(i, [&](std::size_t plane, std::size_t row) {
            fn(position_bytes(i) * context_rows + plane, std::size_t(positions) * row);
        });
    }

    // Device bytes the growing caches may still take, per rank.
    std::size_t unbacked(std::size_t r) const {
        if (r == 0 && pages) { return 0; } // the pool's granules exist already
        std::size_t bytes = 0;
        for (const Sequence& s : sequences) {
            const auto& kv = s.ranks.at(r).kv;
            if (kv.region) { bytes += kv.region.bytes() - kv.region.mapped_bytes(); }
        }
        return bytes;
    }
    std::size_t unbacked() const { return unbacked(0); }

    // The device bytes of a sequence's caches backed to `positions`, to the 256-position tile that
    // holds them as back() maps them: the granules each layer's planes touch.
    std::uint64_t context_bytes(std::uint32_t positions) const {
        if (!growing || positions == 0) { return 0; }
        const auto tile =
            std::min<std::uint32_t>(options.max_context, (positions + 255) / 256 * 256);
        const std::size_t granule = sequences.front().ranks.at(0).kv.region.granule();
        std::uint64_t bytes       = 0;
        for (int i = 0; i < model.attention; ++i) {
            layer_rows(i, tile, [&](std::size_t at, std::size_t n) {
                if (n) { bytes += ((at + n + granule - 1) / granule - at / granule) * granule; }
            });
        }
        return bytes;
    }

    void count_backed() {
        std::uint64_t bytes = kv_fixed;
        if (pages) {
            kv_backed.store(bytes, std::memory_order_relaxed);
        } else {
            for (const Sequence& s : sequences) {
                bytes += s.ranks.at(0).kv.region.mapped_bytes();
            }
            kv_backed.store(bytes, std::memory_order_relaxed);
        }
        for (std::size_t r = 1; r < rank_count(); ++r) {
            std::uint64_t peer = rank_kv_fixed[r];
            if (growing) {
                for (const Sequence& s : sequences) {
                    peer += s.ranks.at(r).kv.region.mapped_bytes();
                }
            }
            peer_mems[r].kv_backed_bytes = peer;
        }
    }

    // Before a call that writes or reads positions of `s` below `end`: every layer's rows are
    // backed up to the 256-position tile that holds `end`, the expert cache giving memory back when
    // the device keeps less than its headroom beside them. Outside capture.
    void back(Sequence& s, std::uint32_t end) {
        if (sealed_kv) { seal(s); }
        if (pages) {
            const auto slot = std::uint32_t(&s - sequences.data());
            if (!pages->reserve(slot, end, stream)) {
                throw DeviceMemoryExhausted("Mistral 5: the KV page pool has no pages left for " +
                                            std::to_string(end) + " positions of sequence " +
                                            std::to_string(slot) + "; raise --kv-page-budget");
            }
            return;
        }
        if (!growing) { return; }
        const auto positions =
            std::min<std::uint32_t>(options.max_context, (end + 255) / 256 * 256);
        bool touched_peer = false;
        for (std::size_t r = 0; r < rank_count(); ++r) {
            auto& kv = s.ranks[r].kv;
            if (!kv.region || positions <= kv.backed) { continue; }
            RankBinding bind(device, r);
            const int layers = r == 0 ? model.attention : model.target_attention;
            const auto rows_at = [&](int i, std::uint32_t rows, auto&& fn) {
                each_plane(i, [&](std::size_t plane, std::size_t row) {
                    fn(position_bytes(i) * context_rows + plane, std::size_t(rows) * row);
                });
            };
            std::size_t need = 0;
            for (int i = 0; i < layers; ++i) {
                rows_at(i, positions, [&](std::size_t at, std::size_t bytes) {
                    need += kv.region.unmapped_bytes(at, bytes);
                });
            }
            auto* cache = r == 0 ? delivery.get() : peers[r].delivery.get();
            const auto apply = [&] {
                bool mapped = true;
                for (int i = 0; i < layers && mapped; ++i) {
                    rows_at(i, positions, [&](std::size_t at, std::size_t bytes) {
                        mapped = mapped && kv.region.map(at, bytes, rank_stream(r));
                    });
                }
                return mapped;
            };
            if (need) {
                const std::uint64_t keep = launch_reserve();
                std::size_t free = 0, total = 0;
                CUDA_CHECK(cudaMemGetInfo(&free, &total));
                if (cache && free < need + keep) { cache->shrink_cache(need + keep - free); }
                while (!apply()) {
                    if (!cache ||
                        cache->shrink_cache(std::max(need, std::size_t(64) << 20)) == 0) {
                        count_backed();
                        throw DeviceMemoryExhausted(
                            "Mistral 5: rank " + std::to_string(r) +
                            " has no device memory left to grow the attention caches to " +
                            std::to_string(positions) + " positions");
                    }
                }
            }
            kv.backed = positions;
            touched_peer = touched_peer || r > 0;
        }
        count_backed();
        if (touched_peer) { sync_peer_streams(); }
    }

    // A reset sequence's rows go back to the device, and the expert cache takes what is free beyond
    // its headroom.
    void release(Sequence& s) {
        if (pages) {
            trim_pages(std::uint32_t(&s - sequences.data()), 0);
            return;
        }
        if (!growing) { return; }
        bool touched_peer = false;
        for (std::size_t r = 0; r < rank_count(); ++r) {
            auto& kv = s.ranks[r].kv;
            if (!kv.backed) { continue; }
            RankBinding bind(device, r);
            CUDA_CHECK(ninfer::wait_for_stream(rank_stream(r)));
            kv.region.unmap(0, kv.bytes);
            kv.backed = 0;
            auto* cache = r == 0 ? delivery.get() : peers[r].delivery.get();
            if (cache) { cache->grow_cache(); }
            touched_peer = touched_peer || r > 0;
        }
        count_backed();
        if (touched_peer) { sync_peer_streams(); }
    }

    // The pages of sequence `slot` past `tokens` (never past its position) go back to the pool once
    // the stream has finished with them.
    void trim_pages(std::uint32_t slot, std::uint32_t tokens) {
        if (!pages) { return; }
        CUDA_CHECK(ninfer::wait_for_stream(stream));
        pages->trim(slot, std::max(tokens, sequences.at(slot).position));
    }

    // An expert's bytes in a device slot.
    std::uint64_t expert_slot() const {
        std::uint64_t slot = 0;
        for (const auto& blob : model.banks.front().delivery.experts.front()) {
            slot += (blob.bytes + blob.zero_tail + 255) / 256 * 256;
        }
        return slot;
    }

    // A call's input to the other devices: its latent rows, then its routes.
    std::size_t input_bytes(int n) const {
        return std::size_t(n) * (latent * sizeof(B) + routes * sizeof(int));
    }

    // Each device's experts: in proportion to --tensor-split, or so that every device's misses
    // take the same time, its cache holding what its room beside its own buffers allows and its
    // bus copying the rest (delivery_shares).
    void plan_ranges() {
        if (!model.pieces.empty()) {
            for (std::size_t r = 0; r + 1 < model.ends.size(); ++r) {
                ranges.emplace_back(std::uint32_t(model.ends[r]), std::uint32_t(model.ends[r + 1]));
            }
            return;
        }
        if (model.banks.empty() || device.size() < 2) {
            throw std::invalid_argument("Mistral 5 divides host or disk experts over two or "
                                        "more devices");
        }
        std::vector<double> weights = options.expert_split;
        if (weights.empty()) {
            // A peer's own buffers: the exchange's for a whole chunk, its pair buffers for
            // kept_tokens (a wider chunk borrows them from its elastic cache, lend_peers()).
            const std::size_t n = options.prefill_chunk;
            const auto own = [&](std::size_t r) -> std::uint64_t {
                const std::size_t kept = peer_elastic(r) ? std::size_t(kept_tokens) : n;
                return n * routes * latent * sizeof(B) + input_bytes(int(n)) +
                       kept * routes * width * sizeof(B) +
                       kernels::expert_workspace_bytes<G>(int(kept), routes) +
                       ExpertDeliveryOptions{}.keep_free_bytes;
            };
            const auto free = rank_free_bytes(device);
            std::vector<double> room(device.size());
            for (std::size_t r = 0; r < device.size(); ++r) {
                const std::uint64_t peer = own(r);
                // Rank 0 keeps an eighth of its memory for the prompt's spans and workspace.
                const std::uint64_t keep = r ? peer : peer + free[0] / 8;
                room[r] = options.expert_cache_bytes ? double(*options.expert_cache_bytes)
                          : free[r] > keep           ? double(free[r] - keep)
                                                     : 0.0;
            }
            const double all = double(expert_slot()) * experts * double(model.banks.size());
            weights = rank_delivery_shares(device, room, all);
        }
        if (weights.size() != device.size()) {
            throw std::invalid_argument("--tensor-split needs a weight for every device");
        }
        const auto ends = split_experts(experts, weights);
        for (std::size_t r = 0; r + 1 < ends.size(); ++r) {
            ranges.emplace_back(std::uint32_t(ends[r]), std::uint32_t(ends[r + 1]));
        }
        if (ranges[0].second == 0) {
            throw std::invalid_argument(
                "Mistral 5: the first device of --tensor-split needs a share of the experts");
        }
    }

    // A placement whose ranks hold other than consecutive experts: every expert's position in the
    // order of each rank's experts in turn, which route() numbers the routes by.
    void plan_place() {
        std::vector<int> order(model.owners.size() * experts);
        bool plain = true;
        for (std::size_t bank = 0; bank < model.owners.size(); ++bank) {
            for (std::size_t r = 0; r < model.owners[bank].size(); ++r) {
                const auto& held = model.owners[bank][r];
                for (std::size_t j = 0; j < held.size(); ++j) {
                    const auto at = model.ends[r] + j;
                    order[bank * experts + held[j]] = int(at);
                    plain &= held[j] == at;
                }
            }
        }
        if (plain) { return; }
        place = DeviceBuffer(order.size() * sizeof(int));
        CUDA_CHECK(cudaMemcpy(place.p, order.data(), place.bytes, cudaMemcpyHostToDevice));
    }

    struct Rows {
        const Matrix& weights;
        int rows, cols = hidden;
    };

    void read_ahead(std::initializer_list<Rows> matrices) {
        if (!reads_ahead) { return; }
        models::WeightSpans spans;
        for (const Rows& m : matrices) {
            spans.add(m.weights.data, kernels::matrix_bytes(m.weights, m.rows, m.cols));
            if (m.weights.scales) { spans.add(m.weights.scales, std::int64_t(m.rows) * m.cols / 32); }
        }
        ahead->launch(spans, stream);
    }

    static constexpr std::size_t span_row = 3 * hidden * sizeof(float); // a token's residual

    // The most chunks (kSpanChunks, 4 or 2, within the context) whose residual rows fit beside two
    // whole-layer banks: beside an automatic expert cache in an eighth of its memory, which the
    // span's other chunks must save in copies, beside a fixed one in half the memory left.
    std::uint32_t plan_span() const {
        const std::uint32_t chunk = options.prefill_chunk;
        if (chunk < 64) { return chunk; }
        if (model.banks.empty()) { return coded_span(); }
        const std::uint64_t held = ranges.empty() ? experts : ranges[0].second;
        const std::uint64_t bank = expert_slot() * held, all = bank * model.banks.size();
        std::size_t free = 0, total = 0;
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        const std::uint64_t fixed = launch_reserve() + (growing ? kKvHeadroom : 0) +
                                    chunk * span_row + 2 * bank +
                                    options.expert_cache_bytes.value_or(0);
        if (free <= fixed) { return chunk; }
        const std::uint64_t room = free - fixed, cache = options.expert_cache_bytes.value_or(room);
        if (cache >= all) { return chunk; }
        for (std::uint32_t chunks = kSpanChunks; chunks >= 2; chunks /= 2) {
            const std::uint32_t tokens = std::min(options.max_context, chunks * chunk);
            if (tokens <= chunk) { continue; }
            const std::uint64_t extra  = std::uint64_t(tokens - chunk) * span_row;
            const std::uint64_t others = (tokens + chunk - 1) / chunk - 1;
            if (options.expert_cache_bytes ? 2 * extra <= room
                                           : 8 * extra <= room && others * (all - cache) > extra) {
                return tokens;
            }
        }
        return chunk;
    }

    // Three independent hidden-width slots, a latent vector and the larger of the mixer, dense and
    // routed MLP workspaces of a call of `tokens`. Reuse starts at a stream boundary. The mixer
    // rounds its projections' tokens up to whole spans.
    std::size_t scratch_bytes(std::size_t tokens) const {
        return tokens * (3 * hidden + latent + routes * (width + latent)) * sizeof(B) +
               kernels::span_workspace_bytes<G>(1);
    }

    // What a prompt call of `n` tokens borrows: its residual rows and, for a chunk wider than
    // kept_tokens, the chunk's workspace after them.
    std::size_t borrowed_bytes(std::uint32_t n) const {
        const std::uint32_t chunk = std::min(n, options.prefill_chunk);
        return std::size_t(n) * span_row + (chunk > kept_tokens ? scratch_bytes(chunk) : 0);
    }

    // Before a prompt call of `n` tokens, beside an elastic expert cache: its borrowed_bytes(), the
    // cache giving memory back when the device keeps less than them and launch_reserve(), as Gemma
    // 4's and DeepSeek-V4.1's spans borrow their rows. Empty, the cache whole again, when the cache
    // has no more to give. Outside capture.
    DeviceBuffer borrow(std::uint32_t n) {
        const std::size_t bytes = borrowed_bytes(n), need = bytes + launch_reserve();
        std::size_t free = 0, total = 0;
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        while (free < need &&
               delivery->shrink_cache(std::max(need - free, std::size_t(64) << 20)) != 0) {
            CUDA_CHECK(cudaMemGetInfo(&free, &total));
        }
        if (free >= need) {
            try {
                return DeviceBuffer(bytes);
            } catch (const DeviceMemoryExhausted&) {
                (void)cudaGetLastError(); // the failed allocation's error
            }
        }
        delivery->grow_cache();
        return {};
    }

    // A prompt call's borrowed memory, the first device's and every other device's, given back
    // when the call ends, also by an error: the next call finds every expert cache whole and no
    // pointer into memory given back. The call gives it back itself when it completes, so that
    // an error there reaches it.
    struct Loan {
        Core& core;
        DeviceBuffer& borrowed;
        ~Loan() {
            core.span_rows      = nullptr;
            core.prompt_scratch = nullptr;
            try {
                core.give_back(borrowed);
            } catch (...) {} // a failed wait, under the error that ends the call
        }
    };

    // After the call: its memory back to the expert cache, once the call's work is done.
    void give_back(DeviceBuffer& borrowed) {
        give_back_peers();
        if (!borrowed.p) { return; }
        CUDA_CHECK(ninfer::wait_for_stream(stream));
        borrowed = DeviceBuffer();
        delivery->grow_cache();
    }

    // Whether device rank r's expert cache is elastic: beside rank 0's, where the rank's device
    // maps VMM granules.
    [[nodiscard]] bool peer_elastic(std::size_t r) const {
        return growing && vmm::granularity(device.rank(r).device) != 0;
    }

    // A peer's pair buffers for a call of `n` tokens: the pairs' IDs, up products and grouping.
    static std::size_t aligned(std::size_t bytes) { return (bytes + 255) / 256 * 256; }
    std::size_t peer_bytes(int n) const {
        const std::size_t pairs = std::size_t(n) * routes;
        return aligned(pairs * sizeof(int)) + aligned(pairs * width * sizeof(B)) +
               kernels::expert_workspace_bytes<G>(n, routes);
    }

    // Under expert parallelism beside an elastic expert cache, before a prompt call of `n` tokens
    // whose chunk is wider than kept_tokens: every other device's pair buffers for the chunk, its
    // own cache giving memory back as borrow() does on the first device, so that those caches keep
    // the memory while the sequences decode. False, every cache whole again, when one has no more
    // to give. Outside capture.
    bool lend_peers(std::uint32_t n) {
        const int chunk = int(std::min(n, options.prefill_chunk));
        if (!growing || chunk <= int(kept_tokens)) { return true; }
        const std::size_t bytes = peer_bytes(chunk), need = bytes + launch_reserve();
        for (std::size_t r = 1; r < peers.size(); ++r) {
            Peer& peer = peers[r];
            if (!peer.elastic || !peer.delivery || peer.lent.p) { continue; }
            RankBinding bind(device, r);
            CUDA_CHECK(ninfer::wait_for_stream(peer.stream));
            std::size_t free = 0, total = 0;
            CUDA_CHECK(cudaMemGetInfo(&free, &total));
            while (free < need && peer.delivery->shrink_cache(
                                      std::max(need - free, std::size_t(64) << 20)) != 0) {
                CUDA_CHECK(cudaMemGetInfo(&free, &total));
            }
            if (free >= need) {
                try {
                    peer.lent = DeviceBuffer(bytes);
                } catch (const DeviceMemoryExhausted&) {
                    (void)cudaGetLastError(); // the failed allocation's error
                }
            }
            if (!peer.lent.p) {
                peer.delivery->grow_cache();
                give_back_peers();
                return false;
            }
            const std::size_t pairs = std::size_t(chunk) * routes;
            auto* at                = static_cast<std::byte*>(peer.lent.p);
            peer.lent_local         = reinterpret_cast<int*>(at);
            at += aligned(pairs * sizeof(int));
            peer.lent_intermediate = reinterpret_cast<B*>(at);
            at += aligned(pairs * width * sizeof(B));
            peer.lent_workspace = at;
        }
        return true;
    }

    // After the call: every peer's borrowed pair buffers back to its expert cache.
    void give_back_peers() {
        for (std::size_t r = 1; r < peers.size(); ++r) {
            Peer& peer = peers[r];
            if (!peer.lent.p) { continue; }
            RankBinding bind(device, r);
            CUDA_CHECK(ninfer::wait_for_stream(peer.stream));
            peer.lent              = DeviceBuffer();
            peer.lent_local        = nullptr;
            peer.lent_intermediate = nullptr;
            peer.lent_workspace    = nullptr;
            peer.delivery->grow_cache();
        }
    }

    // The most values of one layer's coded matrices.
    std::int64_t layer_values() const {
        std::int64_t most = 0;
        for (const Layer& l : model.layers) {
            std::int64_t sum = 0;
            for (const Matrix* w : {&l.q, &l.k, &l.v, &l.out, &l.decay, &l.beta, &l.gate, &l.idx_q,
                                    &l.idx_k, &l.idx_w, &l.up, &l.down, &l.router, &l.compress,
                                    &l.expand}) {
                sum += w->encoded() ? w->values : 0;
            }
            most = std::max(most, sum);
        }
        return most;
    }

    // With device experts, coded matrices take spans of up to kSpanChunks chunks layer by layer,
    // so that a long prompt decodes each matrix once a span and not once a chunk; the span's
    // residual rows and a layer's words take at most half the free memory.
    std::uint32_t coded_span() const {
        const std::uint32_t chunk = options.prefill_chunk;
        if (!model.coded) { return chunk; }
        std::size_t free = 0, total = 0;
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        const std::uint64_t words = std::uint64_t(layer_values()) * sizeof(B);
        for (std::uint32_t chunks = kSpanChunks; chunks >= 2; chunks /= 2) {
            const std::uint32_t tokens = std::min(options.max_context, chunks * chunk);
            if (tokens <= chunk) { continue; }
            const std::uint64_t extra = std::uint64_t(tokens - chunk) * span_row + words;
            if (2 * (extra + launch_reserve()) <= free) { return tokens; }
        }
        return chunk;
    }

    // The words of encoded rows first .. first + rows - 1 of `w` for a wide call: BF16, or FP16
    // where wide calls take linear_fp16() (`fp16`, which leaves --fast-prefill's rounding off).
    const B* words_of(const Matrix& w, int first, int rows, int cols) {
        auto* base                = static_cast<B*>(words.p);
        const std::int64_t values = std::int64_t(rows) * cols;
        const auto decode         = [&](B* to) {
            kernels::decode(w, first, rows, cols, to, stream);
            if (fp16) { kernels::to_half(to, values, stream); }
        };
        if (!keeps_decoded) {
            decode(base);
            return base;
        }
        for (const auto& [data, at] : decoded) {
            if (data == w.data) { return base + at; }
        }
        if ((decoded_end + values) * std::int64_t(sizeof(B)) > std::int64_t(words.bytes)) {
            decoded.clear();
            decoded_end = 0;
        }
        decode(base + decoded_end);
        decoded.emplace_back(w.data, decoded_end);
        decoded_end += values;
        return base + decoded.back().second;
    }

    // Dense projections run on the entry device. Volta and Turing keep FP16, and the A100 class
    // keeps BF16, as does a card whose profile measured BF16 faster.
    bool integer_dense() const {
        const auto& rank = device.entry();
        return !fp16 && rank.compute_capability() != 80 &&
               ops::device_route_schedule("mistral5_fast_prefill/dense", 1) != "bf16" &&
               ops::gguf::has_matrix_kernel(ops::gguf::GgmlType::Q8_0);
    }

    // The Q8_0 rows of matrix `w`, rounded at its first wide call of the layer.
    const void* rounded_of(const Matrix& w, int rows, int cols) {
        auto* base = static_cast<std::byte*>(q8_weights.p);
        for (const auto& [data, at] : rounded) {
            if (data == w.data) { return base + at; }
        }
        const std::int64_t values = std::int64_t(rows) * cols, bytes = rounded_bytes(values);
        if (rounded_end + bytes > std::int64_t(q8_weights.bytes)) {
            rounded.clear();
            rounded_end = 0;
        }
        const B* words = w.encoded() ? words_of(w, 0, rows, cols) : static_cast<const B*>(w.data);
        kernels::round_q8_0(words, values, base + rounded_end, stream);
        rounded.emplace_back(w.data, rounded_end);
        rounded_end += bytes;
        return base + rounded.back().second;
    }

    // --fast-prefill's product of a text layer's matrix: Q8_0 weights and Q8_1 inputs, chunk by
    // chunk of tokens and band by band of rows.
    void integer_linear(const Matrix& w, const B* x, B* out, int rows, int cols, int n) {
        using ops::gguf::GgmlType;
        const auto* weights          = static_cast<const std::byte*>(rounded_of(w, rows, cols));
        const std::int64_t row_bytes = cols / 32 * 34;
        const int columns            = int(options.prefill_chunk);
        for (int first = 0; first < n; first += columns) {
            const int m = std::min(columns, n - first);
            ops::gguf::quantize_matrix_activation(GgmlType::Q8_0, x + std::int64_t(first) * cols,
                                                  cols, m, nullptr, q8_input.p, stream);
            for (int row = 0; row < rows; row += q8_band) {
                ops::gguf::matrix_product_bf16(
                    GgmlType::Q8_0, weights + row * row_bytes, row_bytes,
                    std::min(q8_band, rows - row), cols, q8_input.p, m,
                    out + std::int64_t(first) * rows + row, rows,
                    static_cast<float*>(q8_plane.p), q8_fixup.p, stream);
            }
        }
    }

    void linear(const Matrix& w, const B* x, void* out, int rows, int cols, int n,
                bool fp32 = false) {
        if (n <= kernels::projection_tokens && cols % 256 == 0) {
            const kernels::Projection one{w, out, rows, fp32};
            kernels::project(&one, 1, x, cols, n, stream);
            return;
        }
        if (integer_layers && !fp32 && rows % 128 == 0 && cols % 512 == 0) {
            integer_linear(w, x, static_cast<B*>(out), rows, cols, n);
            return;
        }
        const int band = &w == &model.head ? kHeadRows : rows;
        for (int first = 0; first < rows; first += band) {
            const int count = std::min(band, rows - first);
            Weight weights  = static_cast<const B*>(w.data) + std::int64_t(first) * cols;
            if (w.encoded()) { weights = words_of(w, first, count, cols); }
            wide_linear(weights, w.encoded(), x,
                        static_cast<std::byte*>(out) + first * (fp32 ? sizeof(float) : sizeof(B)),
                        rows, count, cols, n, fp32);
        }
    }

    // Token t's `rows` products start at value t * stride of `out`. `decoded_words`: w comes from
    // words_of(), in FP16 where fp16 holds.
    void wide_linear(Weight w, bool decoded_words, const B* x, void* out, int stride, int rows,
                     int cols, int n, bool fp32) {
        if (fp16) {
            kernels::linear_fp16(w, decoded_words, x, out, stride, rows, cols, n, fp32,
                                 products32.p, stream);
            return;
        }
        if (!tensor_cores) {
            kernels::linear_fp32(w, x, out, stride, rows, cols, n, fp32,
                                 static_cast<float*>(products32.p), blas.handle, stream);
            return;
        }
        const float alpha = 1.f, beta = 0.f;
        check_blas(cublasGemmEx(blas.handle, CUBLAS_OP_T, CUBLAS_OP_N, rows, n, cols, &alpha, w,
                                CUDA_R_16BF, cols, x, CUDA_R_16BF, cols, &beta, out,
                                fp32 ? CUDA_R_32F : CUDA_R_16BF, stride, CUBLAS_COMPUTE_32F,
                                CUBLAS_GEMM_DEFAULT));
    }

    // Several matrices over one input: in one launch for a few tokens.
    void linears(std::span<const kernels::Projection> parts, const B* x, int cols, int n) {
        if (n <= kernels::projection_tokens) {
            kernels::project(parts.data(), int(parts.size()), x, cols, n, stream);
            return;
        }
        for (const auto& p : parts) { linear(p.weights, x, p.out, p.rows, cols, n, p.fp32); }
    }

    // Dense tensor parallelism's per-rank projection resources: rank 0's dense stream uses its
    // whole-path handle and words; every peer's dense stream has its own handle, workspace and
    // decoded words.
    struct LinearResources {
        Blas* blas           = nullptr;
        DeviceBuffer* words  = nullptr;
        DeviceBuffer* products32 = nullptr;
        cudaStream_t stream  = nullptr;
    };

    LinearResources dense_resources(std::size_t r) {
        if (r == 0) {
            return {&blas, &words, &products32, stream};
        }
        Peer& peer = peers.at(r);
        return {peer.blas.get(), &peer.words, &peer.products32, peer.dense};
    }

    LinearResources expert_resources() {
        return {expert_blas.get(), &expert_words, &expert_products32, side.stream};
    }

    void linear_with(const LinearResources& lr, const Matrix& w, const B* x, void* out, int rows,
                     int cols, int n, bool fp32 = false) {
        if (n <= kernels::projection_tokens && cols % 256 == 0) {
            const kernels::Projection one{w, out, rows, fp32};
            kernels::project(&one, 1, x, cols, n, lr.stream);
            return;
        }
        int band = &w == &model.head ? kHeadRows : rows;
        if (w.encoded()) {
            const std::size_t capacity =
                lr.words ? lr.words->bytes / (std::size_t(cols) * sizeof(B)) : 0;
            if (capacity > 0) { band = std::min(band, std::max(1, int(capacity))); }
        }
        for (int first = 0; first < rows; first += band) {
            const int count = std::min(band, rows - first);
            const B* weights = static_cast<const B*>(w.data) + std::int64_t(first) * cols;
            bool decoded     = false;
            if (w.encoded()) {
                auto* to = static_cast<B*>(lr.words->p);
                kernels::decode(w, first, count, cols, to, lr.stream);
                if (fp16) { kernels::to_half(to, std::int64_t(count) * cols, lr.stream); }
                weights = to;
                decoded = true;
            }
            void* dst = static_cast<std::byte*>(out) +
                        first * (fp32 ? sizeof(float) : sizeof(B));
            if (fp16) {
                kernels::linear_fp16(weights, decoded, x, dst, rows, count, cols, n, fp32,
                                     lr.products32 ? lr.products32->p : nullptr, lr.stream);
                continue;
            }
            if (!tensor_cores) {
                kernels::linear_fp32(weights, x, dst, rows, count, cols, n, fp32,
                                     static_cast<float*>(lr.products32->p), lr.blas->handle,
                                     lr.stream);
                continue;
            }
            const float alpha = 1.f, beta = 0.f;
            check_blas(cublasGemmEx(lr.blas->handle, CUBLAS_OP_T, CUBLAS_OP_N, count, n, cols,
                                    &alpha, weights, CUDA_R_16BF, cols, x, CUDA_R_16BF, cols,
                                    &beta, dst, fp32 ? CUDA_R_32F : CUDA_R_16BF, rows,
                                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        }
    }

    void linears_with(const LinearResources& lr, std::span<const kernels::Projection> parts,
                      const B* x, int cols, int n) {
        if (n <= kernels::projection_tokens) {
            kernels::project(parts.data(), int(parts.size()), x, cols, n, lr.stream);
            return;
        }
        for (const auto& p : parts) {
            linear_with(lr, p.weights, x, p.out, p.rows, cols, n, p.fp32);
        }
    }

    void dense_linear_on(std::size_t r, const Matrix& w, const B* x, void* out, int rows,
                         int cols, int n, bool fp32 = false) {
        linear_with(dense_resources(r), w, x, out, rows, cols, n, fp32);
    }

    void dense_linears(std::size_t r, std::span<const kernels::Projection> parts, const B* x,
                       int cols, int n) {
        linears_with(dense_resources(r), parts, x, cols, n);
    }

    [[nodiscard]] float* dense_partial(std::size_t r) const {
        return dense_exchange->partial(r, dense_slot);
    }

    void copy_on(cudaStream_t on, void* dst, const void* src, std::size_t bytes,
                 std::size_t src_offset = 0) {
        if (!bytes) { return; }
        CUDA_CHECK(cudaMemcpyAsync(dst, static_cast<const std::byte*>(src) + src_offset, bytes,
                                   cudaMemcpyDeviceToDevice, on));
    }

    // Records an event on every peer's dense stream and makes rank 0's stream wait for it, so
    // state operations visible on the peer streams complete before the next rank-0 call or capture.
    void sync_peer_streams() {
        if (!replicated()) { return; }
        for (std::size_t r = 1; r < device.size(); ++r) {
            {
                RankBinding bind(device, r);
                CUDA_CHECK(cudaEventRecord(state_join[r]->event, peers[r].dense));
            }
            {
                RankBinding bind(device, 0);
                CUDA_CHECK(cudaStreamWaitEvent(stream, state_join[r]->event, 0));
            }
        }
    }

    template <class Fn>
    void for_ranks(Fn&& fn) {
        for (std::size_t r = 0; r < rank_count(); ++r) {
            RankBinding bind(device, r);
            fn(r, rank_stream(r));
        }
        sync_peer_streams();
    }

    void dense_prologue() {
        dense_slot = 0;
        std::fill(down_slots.begin(), down_slots.end(), 0);
        std::fill(up_slots.begin(), up_slots.end(), 0);
        RankBinding bind(device, 0);
        CUDA_CHECK(cudaEventRecord(dense_fork.event, stream));
        for (std::size_t r = 1; r < device.size(); ++r) {
            RankBinding peer_bind(device, r);
            CUDA_CHECK(cudaStreamWaitEvent(peers[r].dense, dense_fork.event, 0));
            if (peers[r].stream && peers[r].stream != peers[r].dense) {
                CUDA_CHECK(cudaStreamWaitEvent(peers[r].stream, dense_fork.event, 0));
            }
        }
    }

    void dense_epilogue() {
        if (!replicated()) { return; }
        for (std::size_t r = 1; r < device.size(); ++r) {
            RankBinding bind(device, r);
            CUDA_CHECK(cudaEventRecord(peer_dense_join[r]->event, peers[r].dense));
        }
        RankBinding bind(device, 0);
        for (std::size_t r = 1; r < device.size(); ++r) {
            CUDA_CHECK(cudaStreamWaitEvent(stream, peer_dense_join[r]->event, 0));
        }
    }

    void dense_sum(std::span<void*> outs, std::int64_t count) {
        if (!dense_exchange) { return; }
        const std::size_t bytes = std::size_t(count) * sizeof(float);
        const std::size_t slot  = dense_slot;
        const std::size_t ranks = device.size();
        for (std::size_t r = 0; r < ranks; ++r) {
            RankBinding bind(device, r);
            dense_exchange->publish(r, slot, bytes, outs[r], rank_stream(r),
                                    TensorParallelSum::StoreBf16);
        }
        for (std::size_t r = 0; r < ranks; ++r) {
            RankBinding bind(device, r);
            dense_exchange->reduce(r, slot, outs[r], count, ranks, rank_stream(r),
                                   TensorParallelSum::StoreBf16);
        }
        for (std::size_t r = 0; r < ranks; ++r) {
            RankBinding bind(device, r);
            dense_exchange->complete(r, slot, outs[r], count, rank_stream(r),
                                     TensorParallelSum::StoreBf16);
        }
        dense_slot ^= 1;
    }

    void rank0_to_peer(std::size_t r, const void* src, void* dst, std::size_t bytes) {
        if (!bytes) { return; }
        if (r == 0) {
            copy_on(stream, dst, src, bytes);
            return;
        }
        auto& link        = *down_links.at(r);
        const auto chunk  = link.slot_bytes();
        for (std::size_t off = 0; off < bytes; off += chunk) {
            const auto len  = std::min(chunk, bytes - off);
            const auto slot = down_slots[r]++ % link.slots();
            {
                RankBinding bind(device, 0);
                link.send(static_cast<const std::byte*>(src) + off, len, slot, stream);
            }
            {
                RankBinding bind(device, r);
                link.recv(static_cast<std::byte*>(dst) + off, len, slot, peers[r].dense);
            }
        }
    }

    void peer_to_rank0(std::size_t r, const void* src, void* dst, std::size_t bytes) {
        if (!bytes || r == 0) { return; }
        auto& link       = *up_links.at(r);
        const auto chunk = link.slot_bytes();
        for (std::size_t off = 0; off < bytes; off += chunk) {
            const auto len  = std::min(chunk, bytes - off);
            const auto slot = up_slots[r]++ % link.slots();
            {
                RankBinding bind(device, r);
                link.send(static_cast<const std::byte*>(src) + off, len, slot, peers[r].dense);
            }
            {
                RankBinding bind(device, 0);
                link.recv(static_cast<std::byte*>(dst) + off, len, slot, stream);
            }
        }
    }

    // The tower's attention: every patch of the image attends all n patches in 16 heads of 128,
    // in the dense flash Op, without a score matrix.
    void vision_attention(B* q, B* k, B* v, B* out, int n) {
        constexpr int d = 128, heads = 16;
        const auto heads_of = [&](B* p) { return Tensor(p, DType::BF16, {d, heads, n}); };
        const Tensor tq = heads_of(q), tk = heads_of(k), tv = heads_of(v);
        Tensor attended = heads_of(out);
        ops::packed_softmax_attention(tq, tk, tv, {d, heads, heads}, 1.f / std::sqrt(float(d)), n,
                                      attended, stream);
    }

    using Block = Model::Vision::Block;

    // A tower block's matrices, in their order in a window slot.
    static std::array<const Matrix*, 7> block_matrices(const Block& b) {
        return {&b.q, &b.k, &b.v, &b.out, &b.gate, &b.up, &b.down};
    }
    static std::array<Matrix*, 7> block_matrices(Block& b) {
        return {&b.q, &b.k, &b.v, &b.out, &b.gate, &b.up, &b.down};
    }

    // A block matrix's bytes in a window slot: 2048 x 2048, or 6144 x 2048 and 2048 x 6144 for the
    // MLP, rounded up to 256.
    static std::size_t slot_bytes(const Matrix& w) {
        return (std::size_t(w.values) / 2048 * (w.coded ? 400 * 8 : 2048 * sizeof(B)) + 255) / 256 *
               256;
    }

    // Block i's matrices in window slot `s`.
    Block staged(int i, int s) const {
        Block block  = model.vision->blocks[i];
        auto* cursor = static_cast<std::byte*>(window->slot[s].p);
        for (Matrix* w : block_matrices(block)) {
            w->data = cursor;
            cursor += slot_bytes(*w);
        }
        return block;
    }

    // Copies block i to slot `s` once the slot's last block has run; the slot's next user waits
    // for `copied`.
    void upload(int i, int s) {
        CUDA_CHECK(cudaStreamWaitEvent(window->copy, window->used[s].event, 0));
        auto* cursor = static_cast<std::byte*>(window->slot[s].p);
        for (const Matrix* w : block_matrices(model.vision->blocks[i])) {
            CUDA_CHECK(cudaMemcpyAsync(
                cursor, w->data, std::size_t(kernels::matrix_bytes(*w, w->values / 2048, 2048)),
                cudaMemcpyHostToDevice, window->copy));
            cursor += slot_bytes(*w);
        }
        CUDA_CHECK(cudaEventRecord(window->copied[s].event, window->copy));
    }

    // The image's embeddings in seq.image: from the cache of encoded images when it holds them,
    // else encoded, and then kept there.
    void encode_image(Sequence& seq, const qwen3_5::VisionItem& item) {
        const int n          = item.grid.height * item.grid.width;
        const auto& payload  = *seq.payloads.at(seq.next_image);
        const auto& cache    = options.embeddings;
        const auto key       = cache.key(item, payload, 0, std::uint64_t(n / 4), hidden);
        const auto elements  = std::size_t(n / 4) * hidden;
        const bool keyed     = cache.cache && key.elements() == elements;
        if (keyed) {
            if (const auto hit = cache.cache->lookup(key); hit && hit.elements == elements) {
                CUDA_CHECK(cudaMemcpyAsync(seq.image.p, hit.span().data(), hit.span().size_bytes(),
                                           cudaMemcpyHostToDevice, stream));
                // The lease keeps the cached rows until the copy has read them.
                CUDA_CHECK(ninfer::wait_for_stream(stream));
                return;
            }
        }
        encode_tower(seq, item);
        if (keyed) {
            (void)cache.cache->capture(key, [&](std::span<std::uint16_t> output) {
                CUDA_CHECK(cudaMemcpyAsync(output.data(), seq.image.p, output.size_bytes(),
                                           cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(ninfer::wait_for_stream(stream));
            });
        }
    }

    void encode_tower(Sequence& seq, const qwen3_5::VisionItem& item) {
        constexpr int h = 2048;
        int n           = item.grid.height * item.grid.width;
        const auto data = seq.payloads.at(seq.next_image)->span();
        if (!model.vision || !n || item.grid.height % 2 || item.grid.width % 2 ||
            data.size() != std::size_t(n) * 588 || std::size_t(n) > 4 * options.image_cells) {
            throw std::invalid_argument("Invalid Mistral 5 image grid");
        }
        auto& tower    = *model.vision;
        auto* residual = static_cast<B*>(pixels.p);
        B* x           = residual + n * h;
        B* a           = x + n * h;
        B* b           = a + 3 * n * h;
        CUDA_CHECK(
            cudaMemcpyAsync(x, data.data(), data.size_bytes(), cudaMemcpyHostToDevice, stream));
        linear(tower.patch, x, residual, h, 588, n);
        kernels::vision_norm(residual, nullptr, tower.pre, residual, n, stream);
        B* update           = nullptr;
        const int count     = int(std::size(tower.blocks));
        const bool streamed = window != nullptr;
        if (streamed) { upload(0, 0); }
        for (int i = 0; i < count; ++i) {
            if (streamed) {
                // The next block goes to the other slot while this one computes.
                if (i + 1 < count) { upload(i + 1, 1 - i % 2); }
                CUDA_CHECK(cudaStreamWaitEvent(stream, window->copied[i % 2].event, 0));
            }
            const Block block = streamed ? staged(i, i % 2) : tower.blocks[i];
            kernels::vision_norm(residual, update, block.attention_norm, x, n, stream);
            B* q = a;
            B* k = a + n * h;
            B* v = k + n * h;
            linear(block.q, x, q, h, h, n);
            linear(block.k, x, k, h, h, n);
            linear(block.v, x, v, h, h, n);
            kernels::vision_rope(q, k, n, item.grid.width, stream);
            vision_attention(q, k, v, b, n);
            linear(block.out, b, a, h, h, n);
            kernels::vision_norm(residual, a, block.ffn_norm, x, n, stream);
            linear(block.gate, x, a, 3 * h, h, n);
            linear(block.up, x, b, 3 * h, h, n);
            kernels::vision_activation(a, b, 3 * n * h, stream);
            linear(block.down, a, x, h, 3 * h, n);
            update = x;
            if (streamed) { CUDA_CHECK(cudaEventRecord(window->used[i % 2].event, stream)); }
        }
        kernels::vision_norm(residual, update, tower.norm, b, n, stream);
        kernels::vision_merge(b, x, n, item.grid.width, stream);
        linear(tower.merge, x, a, h, 4 * h, n / 4);
        linear(tower.input, a, b, hidden, h, n / 4);
        kernels::vision_activation(b, nullptr, hidden * (n / 4), stream);
        linear(tower.output, b, static_cast<B*>(seq.image.p), hidden, hidden, n / 4);
    }

    // Only the cells occupy image embeddings. Row separators and the image end
    // use their normal token vectors, even when a chunk ends in an image.
    bool inject(Sequence& seq, int n, float* residual) {
        const auto from = std::size_t(seq.position), until = from + n;
        bool injected = false;
        bool started  = false;
        while (seq.next_image < seq.items.size()) {
            const auto& item = seq.items[seq.next_image];
            if (item.token_spans.front().begin >= until) { break; }
            // An image wholly before the position the sequence resumes at is in its state.
            if (const auto last = item.token_spans.back();
                !seq.encoded && last.begin + last.count <= from) {
                seq.payloads[seq.next_image++].reset();
                continue;
            }
            if (!seq.encoded) {
                // One event pair per sequence. Read it at the prompt fence, or before
                // another chunk with a new image needs to use the same pair.
                if (!started) {
                    if (seq.timed) {
                        CUDA_CHECK(ninfer::wait_for_stream(stream));
                        seq.prior_vision_ms += seq.vision_timer->elapsed_ms();
                    }
                    seq.vision_timer->start();
                    started = true;
                }
                encode_image(seq, item);
                seq.encoded = true;
            }
            std::size_t offset = 0;
            for (auto span : item.token_spans) {
                auto start = std::max(from, span.begin),
                     end   = std::min(until, span.begin + span.count);
                if (start < end) {
                    auto* embeddings =
                        static_cast<B*>(seq.image.p) + (offset + start - span.begin) * hidden;
                    kernels::overlay<G>(residual + (start - from) * 3 * hidden, embeddings,
                                     int(end - start), stream);
                    injected = true;
                }
                offset += span.count;
            }
            const auto last = item.token_spans.back();
            if (last.begin + last.count > until) { break; }
            seq.payloads[seq.next_image++].reset();
            seq.encoded = false;
        }
        if (started) {
            seq.vision_timer->record_stop();
            seq.timed = true;
        }
        return injected;
    }

    // `at`: the device cell with the rows' first position, one a part; `limit`: the longest context
    // after them.
    void mixer(const Layer& l, Parts parts, const B* x, B* y, B* tmp, int n, const int* at,
               int limit) {
        // Each sequence's rows advance its own state. One sequence's are the call's n, which may be
        // a chunk of its part.
        const auto each = [&](auto&& advance) {
            if (parts.size() == 1) { return advance(parts.front(), 0, n, at); }
            for (std::size_t i = 0; i < parts.size(); ++i) {
                advance(parts[i], parts[i].first, parts[i].n, at + i);
            }
        };
        std::array<kernels::Projection, kernels::projection_parts> matrices;
        int count    = 0;
        auto project = [&](const Matrix& w, int dim) {
            B* out = tmp;
            tmp += (dim * n + 15) / 16 * 16; // the kernels load 16 bytes at once
            matrices[count++] = {w, out, dim, false};
            return out;
        };
        const auto run_projections = [&] {
            linears(std::span(std::as_const(matrices)).first(count), x, hidden, n);
        };
        if (l.kind == 'M') {
            kernels::Delta d{project(l.q, gdp_q),
                             project(l.k, gdp_k),
                             project(l.v, gdp_v),
                             project(l.beta, gdp_beta),
                             project(l.decay, heads),
                             project(l.gate, gdp_out),
                             tmp};
            run_projections();
            read_ahead({{l.out, hidden, gdp_out}, {l.up, width}, {l.down, hidden, width}});
            each([&](const Part& part, int row, int m, const int*) {
                const bool mtp_layer = model.mtp && &l == &model.mtp->layer;
                auto* base = static_cast<std::byte*>(
                    replicated() && !mtp_layer ? full_recurrence.p
                                               : part.sequence->ranks.at(0).recurrence.p);
                auto* state = reinterpret_cast<float*>(base + l.state * state_stride);
                auto* conv = reinterpret_cast<B*>(state + kernels::state_values<G>);
                kernels::Trail kept;
                if (part.trail.p) {
                    if (replicated()) {
                        throw std::logic_error(
                            "Mistral 5 verification wider than one dense call is not supported with "
                            "dense tensor parallelism");
                    }
                    kept = {part.trail.p + l.state * state_stride, part.trail.stride};
                }
                const kernels::Delta rows{
                    d.q + row * gdp_q,     d.k + row * gdp_k,       d.v + row * gdp_v,
                    d.beta + row * gdp_beta, d.decay + row * heads, d.gate + row * gdp_out,
                    d.out + row * gdp_out};
                kernels::delta<G>(l, rows, conv, state, d.out + n * heads * value, m, kept, stream);
            });
            linear(l.out, d.out, y, hidden, gdp_out, n);
            return;
        }
        kernels::Attention a{};
        a.form             = form(l.state);
        a.round_kv         = !model.mtp || &l != &model.mtp->layer;
        const bool indexed = options.max_context > index_top,
                   selects = indexed && limit > index_top;
        a.q                = project(l.q, attention_width);
        a.k                = project(l.k, 256);
        a.v                = project(l.v, 256);
        if (indexed) { a.idx_k = project(l.idx_k, 128); }
        if (selects) { a.idx_weight = project(l.idx_w, G::index_heads); }
        run_projections();
        read_ahead({{l.out, hidden, attention_width}, {l.up, width}, {l.down, hidden, width}});
        if (indexed) {
            kernels::norm(a.idx_k, l.idx_k_norm, l.idx_k_bias, a.idx_k, 128, n, stream);
        }
        if (selects) {
            kernels::norm(x, l.idx_norm, l.idx_bias, y, hidden, n, stream);
            a.idx_q = tmp;
            tmp += index_q * n;
            linear(l.idx_q, y, a.idx_q, index_q, hidden, n);
        }
        a.out    = tmp;
        a.scores = static_cast<unsigned*>(scores.p);
        a.top    = static_cast<int*>(top.p);
        tmp += attention_width * n;
        // The partial results of a few tokens; a wide call leaves none.
        auto* results =
            reinterpret_cast<float*>((reinterpret_cast<std::uintptr_t>(tmp) + 15) / 16 * 16);
        each([&](const Part& part, int row, int m, const int* at) {
            kernels::Attention rows = a;
            rows.q += row * attention_width, rows.k += row * 256, rows.v += row * 256,
            rows.out += row * attention_width;
            if (indexed) { rows.idx_k += row * 128; }
            if (selects) { rows.idx_weight += row * G::index_heads, rows.idx_q += row * index_q; }
            if (a.form == KvForm::Index) {
                const kernels::SealedLists lists{
                    static_cast<int*>(top.p), static_cast<unsigned char*>(masks.p),
                    static_cast<int*>(counts.p), static_cast<int*>(list_positions.p)};
                kernels::attend_sealed<G>(rows, layer_cache(*part.sequence, l.state),
                                          sealed_view(*part.sequence, l.state, m), at, limit,
                                          index_rows, lists, *sealed_space, m, stream);
            } else {
                kernels::attend<G>(rows, layer_cache(*part.sequence, l.state), at, limit,
                                   index_rows, results, m, stream);
            }
        });
        linear(l.out, a.out, y, hidden, attention_width, n);
    }

    // A call whose pairs run one by one, in two stages around the transfer of missing experts.
    bool narrow(int n) const { return n * routes < kernels::grouped_pairs; }

    void route_with(const Layer& l, const B* in, B* down, int n, cudaStream_t on,
                    const LinearResources& lr, bool defer_peers = false) {
        auto* ids  = static_cast<int*>(indices.p);
        auto* gate = static_cast<float*>(router.p);
        linears_with(lr,
                     std::array<kernels::Projection, 2>{{{l.router, gate, experts, true},
                                                        {l.compress, down, latent, false}}},
                     in, hidden, n);
        const bool biased = delivery && options.expert_route_bias != 0.0F &&
                            (!prompting || options.expert_route_bias_prompts);
        kernels::route<G>(gate, l.bias, ids, static_cast<float*>(weights.p), n, routes, on,
                          biased ? delivery->route_bias(std::size_t(l.bank), options.expert_route_bias)
                                 : ExpertRouteBias{});
        if (place.p) {
            kernels::map_ids(ids, static_cast<const int*>(place.p) + std::size_t(l.bank) * experts,
                             n * routes, on);
        }
        const int* held = ids;
        if (!ranges.empty()) {
            send_experts(l, down, ids, n, on, defer_peers);
            held = static_cast<int*>(local.p);
            ops::gguf::moe_local_experts(ids, n * routes, 0, int(ranges[0].second),
                                         static_cast<int*>(local.p), on);
        }
        if (delivery) {
            const ExpertDelivery::Input input{down, CpuExperts::input_bytes(latent, n)};
            call = delivery->begin(l.bank, held, n * routes, on,
                                   cpu_experts && narrow(n)
                                       ? std::span(&input, 1)
                                       : std::span<const ExpertDelivery::Input>());
        }
    }

    void route(const Layer& l, const B* in, B* down, int n) {
        route_with(l, in, down, n, stream, dense_resources(0));
    }

    // The product rows of a call's pairs whose experts `from` holds (`count` of them, which `ids`
    // number): a narrow call's in two stages around the transfer of the missing experts. Cached
    // pairs can run before await(); missing pairs only after it.
    void held_products_start(const Layer& l, ExpertDelivery& from, const ExpertDelivery::Call& c,
                             int count, const B* x, B* intermediate, B* products, int n,
                             cudaStream_t on) {
        if (!narrow(n)) { return; }
        kernels::narrow_experts<G>(l, from.tables(l.bank), count, c.cached_ids, x, intermediate,
                                   products, n, routes, on);
    }

    void held_products_finish(const Layer& l, ExpertDelivery& from, const ExpertDelivery::Call& c,
                              int count, const int* ids, const B* x, B* intermediate, B* products,
                              void* workspace, int n, cudaStream_t on, bool await_delivery = true) {
        if (narrow(n)) {
            if (await_delivery) { from.await(on); }
            kernels::narrow_experts<G>(l, from.tables(l.bank), count, c.missing_ids, x,
                                       intermediate, products, n, routes, on);
        } else {
            if (await_delivery) { from.await(on); }
            kernels::expert_products<G>(l, from.tables(l.bank), count, ids, x, intermediate,
                                        products, workspace, n, routes, on, fast_experts);
        }
    }

    void held_products(const Layer& l, ExpertDelivery& from, const ExpertDelivery::Call& c,
                       int count, const int* ids, const B* x, B* intermediate, B* products,
                       void* workspace, int n, cudaStream_t on) {
        held_products_start(l, from, c, count, x, intermediate, products, n, on);
        held_products_finish(l, from, c, count, ids, x, intermediate, products, workspace, n, on);
    }

    // Rank 0's half of a call's exchange (routed_experts() collects it): the call's latent rows
    // and routes go to every other device, which computes the rows of its experts' pairs on its
    // own stream and replies with them.
    void send_experts(const Layer& l, const B* down, const int* ids, int n, cudaStream_t on,
                      bool defer = false) {
        const std::size_t pairs = std::size_t(n) * routes, rows = n * latent * sizeof(B);
        auto* in                = static_cast<std::byte*>(pack.p);
        CUDA_CHECK(cudaMemcpyAsync(in, down, rows, cudaMemcpyDeviceToDevice, on));
        CUDA_CHECK(cudaMemcpyAsync(in + rows, ids, pairs * sizeof(int), cudaMemcpyDeviceToDevice,
                                   on));
        const std::size_t bytes = input_bytes(n);
        slot                    = exchange->send(pack.p, bytes, on);
        for (std::size_t r = 1; r < peers.size(); ++r) {
            RankBinding bind(device, r);
            Peer& peer  = peers[r];
            auto* input = static_cast<std::byte*>(exchange->receive(r, bytes, slot, peer.stream));
            auto* mine  = peer.ids();
            const auto [first, last] = ranges[r];
            ops::gguf::moe_local_experts(reinterpret_cast<const int*>(input + rows), int(pairs),
                                         int(first), int(last), mine, peer.stream);
            if (!peer.delivery) {
                // Its piece of the banks on its own device.
                Layer piece = l;
                piece.w1    = model.pieces[r][std::size_t(l.bank)].w1;
                piece.w2    = model.pieces[r][std::size_t(l.bank)].w2;
                kernels::expert_products<G>(piece, nullptr, int(last - first), mine,
                                         reinterpret_cast<const B*>(input),
                                         peer.products(),
                                         static_cast<B*>(exchange->part(r)), peer.grouping(), n,
                                         routes, peer.stream, fast_experts);
                exchange->reply(r, pairs * latent * sizeof(B), slot, peer.stream);
                continue;
            }
            // A narrow call's input reaches the CPU's share of its misses, whose rows join the
            // part before the reply (the other devices' pairs' rows there are not read).
            const ExpertDelivery::Input in_{input, CpuExperts::input_bytes(latent, n)};
            const auto c = peer.delivery->begin(
                l.bank, mine, std::uint32_t(pairs), peer.stream,
                peer.cpu && narrow(n) ? std::span(&in_, 1) : std::span<const ExpertDelivery::Input>());
            if (defer) {
                // Deferred (dense TP and whole-run prompts): queue begin() and cached pairs
                // before the rank's other work; await() and the missing pairs follow in
                // finish_peer_expert() on the caller's completion stream (the delivery stream
                // under dense TP).
                peer.expert_pending = true;
                peer.expert_call    = c;
                peer.expert_ids     = mine;
                peer.expert_x       = reinterpret_cast<const B*>(input);
                held_products_start(l, *peer.delivery, c, int(last - first), peer.expert_x,
                                    peer.products(), static_cast<B*>(exchange->part(r)), n,
                                    peer.stream);
                continue;
            }
            held_products(l, *peer.delivery, c, int(last - first), mine,
                          reinterpret_cast<const B*>(input), peer.products(),
                          static_cast<B*>(exchange->part(r)), peer.grouping(), n, peer.stream);
            if (c.cpu) {
                kernels::take_rows<G>(c.products, static_cast<B*>(exchange->part(r)), c.cached_ids,
                                      c.missing_ids, c.cpu, n, routes, peer.stream);
            }
            exchange->reply(r, pairs * latent * sizeof(B), slot, peer.stream);
        }
    }

    // Peer `r`'s deferred delivery completion on `on` (the caller passes the stream after any
    // device-expert join): await() the service, run the missing pairs, and reply.
    void finish_peer_expert(const Layer& l, int n, std::size_t r, cudaStream_t on) {
        Peer& peer = peers[r];
        if (!peer.expert_pending) { return; }
        const auto [first, last] = ranges[r];
        const std::size_t pairs  = std::size_t(n) * routes;
        peer.delivery->await(on);
        if (narrow(n)) {
            kernels::narrow_experts<G>(l, peer.delivery->tables(l.bank), int(last - first),
                                       peer.expert_call.missing_ids, peer.expert_x,
                                       peer.products(), static_cast<B*>(exchange->part(r)), n,
                                       routes, on);
        } else {
            kernels::expert_products<G>(l, peer.delivery->tables(l.bank), int(last - first),
                                        peer.expert_ids, peer.expert_x, peer.products(),
                                        static_cast<B*>(exchange->part(r)), peer.grouping(), n,
                                        routes, on, fast_experts);
        }
        if (peer.expert_call.cpu) {
            kernels::take_rows<G>(peer.expert_call.products, static_cast<B*>(exchange->part(r)),
                                  peer.expert_call.cached_ids, peer.expert_call.missing_ids,
                                  peer.expert_call.cpu, n, routes, on);
        }
        exchange->reply(r, pairs * latent * sizeof(B), slot, on);
        peer.expert_pending = false;
    }

    void feed_forward(const Layer& l, const B* x, B* y, B* tmp, int n) {
        int dim = l.kind == '-' ? G::mlp : width;
        linear(l.up, x, tmp, dim, hidden, n);
        kernels::activate(tmp, n * dim, stream);
        linear(l.down, tmp, y, hidden, dim, n);
    }

    // The routed experts after route(): `sum` takes their latent sum, before the layer's expand
    // projection (which the dense path runs on every rank after broadcasting `sum`). `cached_done`
    // skips the narrow call's cached pairs (another stream ran them); `await_delivery=false` skips
    // the delivery's await (the caller awaited already). `prestarted`, when non-null, is the
    // per-peer received pointers from exchange->start_collect for the round opened by
    // begin_receive; this call pairs it with wait_collect(on) before gathering. Null runs the
    // synchronous collect.
    void routed_latent_on(const Layer& l, const B* down, B* sum, B* tmp, int n,
                          cudaStream_t on, bool cached_done = false,
                          bool await_delivery = true,
                          const std::vector<void*>* prestarted = nullptr) {
        const auto* share = static_cast<const float*>(weights.p);
        const auto* ids   = static_cast<const int*>(indices.p);
        B* products       = tmp + n * routes * width;
        if (!delivery && ranges.empty()) {
            kernels::moe<G>(l, nullptr, ids, share, down, tmp, products, sum, routing.p, n, routes,
                            on, fast_experts);
        } else {
            if (!delivery) {
                // Rank 0's piece of the banks (the layer's own w1 and w2).
                kernels::expert_products<G>(l, nullptr, int(ranges[0].second),
                                            static_cast<const int*>(local.p), down, tmp, products,
                                            routing.p, n, routes, on, fast_experts);
            } else {
                // A narrow call's experts at hand run while the others arrive or the CPU computes
                // them.
                const int count = ranges.empty() ? experts : int(ranges[0].second);
                const int* held = ranges.empty() ? ids : static_cast<const int*>(local.p);
                if (!cached_done) {
                    held_products_start(l, *delivery, call, count, down, tmp, products, n, on);
                }
                held_products_finish(l, *delivery, call, count, held, down, tmp, products,
                                     routing.p, n, on, await_delivery);
            }
            if (call.cpu && delivery) {
                kernels::take_rows<G>(call.products, products, call.cached_ids, call.missing_ids,
                                      call.cpu, n, routes, on);
            }
            if (!ranges.empty()) {
                std::vector<void*> collected;
                const std::vector<void*>* parts = nullptr;
                if (prestarted != nullptr) {
                    exchange->wait_collect(on);
                    parts = prestarted;
                } else {
                    collected = exchange->collect(
                        std::size_t(n) * routes * latent * sizeof(B), slot, on);
                    parts = &collected;
                }
                for (std::size_t r = 1; r < peers.size(); ++r) {
                    kernels::gather_rows<G>(static_cast<const B*>((*parts)[r - 1]), products, ids,
                                            int(ranges[r].first), int(ranges[r].second), n, routes,
                                            on);
                }
            }
            kernels::combine<G>(l, products, share, sum, n, routes, on);
        }
    }

    // The routed experts include the expand projection on rank 0's own stream. `prestarted` passes
    // routed_latent_on's asynchronous start_collect result (waited on `stream` before gathering).
    void routed_experts(const Layer& l, const B* down, B* sum, B* routed, B* tmp, int n,
                        const std::vector<void*>* prestarted = nullptr) {
        routed_latent_on(l, down, sum, tmp, n, stream, false, true, prestarted);
        linear(l.expand, sum, routed, hidden, latent, n);
    }

    // The routed branch of a narrow call, from its input `routed`: on the side stream, beside the
    // layer's mixer and shared MLP, until join(). Both read the layer's input and neither reads the
    // other. Its buffers lie at the end of `scratch`, past what the others take of a narrow call.
    void fork_experts(const Layer& l, B* routed, int n) {
        B* end  = static_cast<B*>(scratch.p) + scratch.bytes / sizeof(B) / 16 * 16;
        B* tmp  = end - n * routes * (width + latent);
        B* sum  = tmp - n * latent;
        B* down = sum - n * latent;
        CUDA_CHECK(cudaEventRecord(forked.event, stream));
        CUDA_CHECK(cudaStreamWaitEvent(side.stream, forked.event, 0));
        std::swap(stream, side.stream);
        route(l, routed, down, n);
        routed_experts(l, down, sum, routed, tmp, n);
        std::swap(stream, side.stream);
    }

    void join_experts() {
        CUDA_CHECK(cudaEventRecord(joined.event, side.stream));
        CUDA_CHECK(cudaStreamWaitEvent(stream, joined.event, 0));
    }

    // Their projections must not take cuBLAS, whose handle runs on one stream. Dense TP overlaps
    // its device-expert branch in dense_run() instead.
    bool forks(int n) const {
        return side.stream && !replicated() && n <= kernels::projection_tokens;
    }

    // Only the MTP block's keys, values and index keys survive a target pass.
    // The target token at p pairs with the previous hidden state in cell p-1.
    void advance_draft(Sequence& seq, const int* ids, const int* at, B* current, B* tmp, int n,
                       bool image) {
        auto& d     = *model.mtp;
        auto& l     = d.layer;
        auto* prior = last_hidden(seq);
        kernels::draft_input<G>(image ? nullptr : ids, image ? image_input.p : model.embedding, prior,
                             current, d.norm_e, d.norm_h, tmp, n, stream);
        CUDA_CHECK(cudaMemcpyAsync(prior, current + (n - 1) * hidden, hidden * sizeof(B),
                                   cudaMemcpyDeviceToDevice, stream));
        B* projected = tmp + 2 * n * hidden;
        linear(d.linear, tmp, projected, hidden, 2 * hidden, n);
        kernels::residual_norm<G>(projected, nullptr, nullptr, l.mixer.norm, nullptr, tmp, n, stream);
        kernels::Attention a{};
        a.form     = KvForm::Bf16;
        a.round_kv = false;
        a.k        = projected;
        a.v      = a.k + n * 256;
        linear(l.k, tmp, a.k, 256, hidden, n);
        linear(l.v, tmp, a.v, 256, hidden, n);
        if (options.max_context > index_top) {
            a.idx_k = a.v + n * 256;
            linear(l.idx_k, tmp, a.idx_k, 128, hidden, n);
            kernels::norm(a.idx_k, l.idx_k_norm, l.idx_k_bias, a.idx_k, 128, n, stream);
        }
        kernels::draft_cache<G>(a, layer_cache(seq, l.state), at, n, stream);
    }

    // Draft step j of `seq`, whose position is in cell j; `limit` is the context after it.
    void draft_step(Sequence& seq, int j, int limit) {
        const auto& d   = *model.mtp;
        const auto& l   = d.layer;
        B* x            = static_cast<B*>(scratch.p);
        B* y            = x + hidden;
        B* routed       = y + hidden;
        B* sum          = routed + hidden;
        B* down         = sum + hidden;
        B* tmp          = down + latent;
        const int* at   = static_cast<int*>(position.p) + j;
        auto* ids       = static_cast<int*>(draft_ids.p);
        auto* state     = static_cast<B*>(draft_state.p);
        const Part part = {&seq, 0, 1, {}};
        kernels::draft_input<G>(ids + j, model.embedding, j ? state : last_hidden(seq), nullptr,
                             d.norm_e, d.norm_h, tmp, 1, stream);
        linear(d.linear, tmp, sum, hidden, 2 * hidden, 1);
        const bool forked = forks(1);
        const auto routes = [&] {
            if (forked) {
                fork_experts(l, routed, 1);
            } else {
                route(l, routed, down, 1);
            }
        };
        // Nano's routed experts take the block's normed input (its shortcut), Flash's the FFN's.
        if constexpr (G::mtp_shortcut) {
            kernels::residual_norm<G>(sum, nullptr, nullptr, l.pre_norm, nullptr, routed, 1, stream);
            routes();
        }
        kernels::residual_norm<G>(sum, nullptr, nullptr, l.mixer.norm, nullptr, x, 1, stream);
        mixer(l, Parts(&part, 1), x, y, tmp, 1, at, limit);
        kernels::residual_norm<G>(sum, y, nullptr, l.ffn.norm, sum, x, 1, stream);
        if constexpr (!G::mtp_shortcut) {
            CUDA_CHECK(cudaMemcpyAsync(routed, x, hidden * sizeof(B), cudaMemcpyDeviceToDevice,
                                       stream));
            routes();
        }
        feed_forward(l, x, y, tmp, 1);
        if (forked) {
            join_experts();
        } else {
            routed_experts(l, down, x, routed, tmp, 1);
        }
        kernels::residual_norm<G>(sum, y, routed, d.norm, nullptr, state, 1, stream);
        Tensor head(logits.p, DType::BF16, {vocab, 1});
        if (d.head) {
            auto scope = head_space->scope();
            ops::linear(Tensor(state, DType::BF16, {hidden, 1}), *d.head, head,
                        ops::LinearPolicy::AllowA8, *head_space, stream);
        } else {
            linear(model.head, state, logits.p, vocab, hidden, 1);
        }
        Tensor token(ids + j + 1, DType::I32, {1}),
            logprob(static_cast<float*>(draft_probs.p) + j, DType::FP32, {1});
        auto scope = head_space->scope();
        ops::argmax_logprobs(head, nullptr, vocab, token, logprob, *head_space, stream);
    }

    void propose(std::uint32_t slot, int anchor, int steps, int* result, float* confidence) {
        auto& seq = sequences.at(slot);
        back(seq, seq.position + std::uint32_t(steps));
        std::array<int, kSpanChunks> at{};
        for (int j = 0; j < steps; ++j) { at[j] = int(seq.position) - 1 + j; }
        auto* ids = static_cast<int*>(draft_ids.p);
        CUDA_CHECK(cudaMemcpyAsync(ids, &anchor, sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(
            cudaMemcpyAsync(position.p, at.data(), sizeof(at), cudaMemcpyHostToDevice, stream));
        for (int j = 0; j < steps; ++j) {
            if (slot < graphs.size() && std::size_t(j) < graphs[slot].draft.size()) {
                graphs[slot].draft[j].launch(stream);
            } else {
                draft_step(seq, j, at[j] + 1);
            }
        }
        // A copy to pageable memory waits for the stream inside the driver, with the driver's lock:
        // the expert service, whose copies the graphs wait for, could then create no event.
        auto* token = static_cast<int*>(drafted->data());
        auto* log   = static_cast<float*>(drafted->data()) + options.mtp_tokens;
        CUDA_CHECK(
            cudaMemcpyAsync(token, ids + 1, sizeof(int) * steps, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(log, draft_probs.p, sizeof(float) * steps,
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(ninfer::wait_for_stream(stream));
        std::copy_n(token, steps, result);
        std::transform(log, log + steps, confidence, [](float p) { return std::exp(p); });
    }

    // The LoRA scales of a call whose rows come in chunks of up to `chunk` (Parts), each site's
    // directions to be set by run(): none when no sequence of the call runs a nonzero scale, so
    // that the call is the one without --lora. A call of several sequences (together()) holds
    // projection_tokens rows at most.
    std::optional<kernels::Directions> directions_for_rank(std::size_t r, Parts parts, int chunk) {
        if (!options.lora || std::none_of(parts.begin(), parts.end(), [](const Part& p) {
                return p.sequence->steered;
            })) {
            return std::nullopt;
        }
        kernels::Directions d;
        d.unit     = static_cast<const float*>(lora_units_r.at(r).p);
        d.factor   = static_cast<const float*>(lora_factors_r.at(r).p);
        d.owner    = static_cast<const std::int32_t*>(lora_owners_r.at(r).p);
        d.scales   = static_cast<const float*>(lora_scales_r.at(r).p);
        d.adapters = int(options.lora->adapters);
        if (parts.size() == 1) { // every row of a chunk is the sequence's
            d.rows = static_cast<const std::int32_t*>(lora_sequences_r.at(r).p) +
                     (parts.front().sequence - sequences.data());
            d.row_width = chunk;
            return d;
        }
        std::array<std::int32_t, kernels::projection_tokens> rows{};
        int n = 0;
        for (const Part& p : parts) {
            for (int i = 0; i < p.n; ++i) {
                rows.at(std::size_t(p.first + i)) = std::int32_t(p.sequence - sequences.data());
            }
            n = std::max(n, p.first + p.n);
        }
        {
            RankBinding bind(device, r);
            CUDA_CHECK(cudaMemcpyAsync(lora_rows_r.at(r).p, rows.data(), n * sizeof(std::int32_t),
                                       cudaMemcpyHostToDevice, rank_stream(r)));
        }
        d.rows = static_cast<const std::int32_t*>(lora_rows_r.at(r).p);
        return d;
    }

    std::optional<kernels::Directions> directions(Parts parts, int chunk) {
        return directions_for_rank(0, parts, chunk);
    }

    // One dense layer's mixer for rank r: projections on the rank's local rows write its FP32
    // partial into the dense exchange's current slot; the caller reduces every rank's partial.
    void dense_mixer(std::size_t r, const Layer& l, Parts parts, const B* x, B* y, B* tmp, int n,
                     int limit) {
        const auto on     = rank_stream(r);
        const auto heads_local = int(local_heads(r));
        std::array<kernels::Projection, kernels::projection_parts> matrices{};
        int count = 0;
        auto project = [&](const Matrix& w, int dim) {
            B* out = tmp;
            tmp += (dim * n + 15) / 16 * 16;
            matrices[std::size_t(count++)] = {w, out, dim, false};
            return out;
        };
        const auto run_projections = [&] {
            dense_linears(r, std::span<const kernels::Projection>(matrices.data(), count), x,
                          hidden, n);
        };
        if (l.kind == 'M') {
            const int qdim = heads_local * key, kdim = 3 * qdim, vdim = 3 * heads_local * value,
                      betadim = 3 * heads_local, decaydim = heads_local,
                      outdim = heads_local * value;
            kernels::Delta d{project(l.q, qdim),
                             project(l.k, kdim),
                             project(l.v, vdim),
                             project(l.beta, betadim),
                             project(l.decay, decaydim),
                             project(l.gate, outdim),
                             tmp};
            run_projections();
            for (const Part& part : parts) {
                auto* base = static_cast<std::byte*>(part.sequence->ranks.at(r).recurrence.p) +
                             l.state * local_layer_bytes(r);
                auto* state = reinterpret_cast<float*>(base);
                auto* conv  = reinterpret_cast<B*>(base + gdn_state_bytes(heads_local));
                kernels::Trail kept;
                if (part.trail.p) {
                    const std::size_t row =
                        std::size_t(static_cast<const std::byte*>(part.trail.p) -
                                    static_cast<const std::byte*>(verification_trails[0].p)) /
                        recurrence_bytes(0);
                    kept = {static_cast<std::byte*>(verification_trails.at(r).p) +
                                row * recurrence_bytes(r) +
                                l.state * local_layer_bytes(r),
                            recurrence_bytes(r)};
                }
                const int row = part.first;
                const kernels::Delta rows{d.q + row * qdim,
                                          d.k + row * kdim,
                                          d.v + row * vdim,
                                          d.beta + row * betadim,
                                          d.decay + row * decaydim,
                                          d.gate + row * outdim,
                                          d.out + row * outdim};
                kernels::delta_range<G>(l, rows, conv, state, d.out + n * outdim, part.n, kept,
                                        heads_local, on);
            }
            dense_linear_on(r, l.out, d.out, dense_partial(r), hidden, outdim, n, true);
            return;
        }
        const int lq = int(model.shares.at(r).query_end - model.shares.at(r).query_begin);
        const int aw = lq * 256;
        kernels::Attention a{};
        a.form         = form(l.state);
        a.round_kv     = true;
        a.query_heads  = lq;
        const bool indexed = options.max_context > index_top,
                   selects = indexed && limit > index_top;
        a.q = project(l.q, aw);
        a.k = project(l.k, 256);
        a.v = project(l.v, 256);
        if (indexed) { a.idx_k = project(l.idx_k, 128); }
        if (selects) { a.idx_weight = project(l.idx_w, G::index_heads); }
        run_projections();
        if (indexed) {
            kernels::norm(a.idx_k, l.idx_k_norm, l.idx_k_bias, a.idx_k, 128, n, on);
        }
        if (selects) {
            kernels::norm(x, l.idx_norm, l.idx_bias, y, hidden, n, on);
            a.idx_q = tmp;
            tmp += index_q * n;
            dense_linear_on(r, l.idx_q, y, a.idx_q, index_q, hidden, n);
        }
        a.out = tmp;
        a.scores = indexed ? static_cast<unsigned*>(dense_ranks.at(r).scores.p) : nullptr;
        a.top    = indexed ? static_cast<int*>(dense_ranks.at(r).top.p) : nullptr;
        tmp += aw * n;
        auto* results =
            reinterpret_cast<float*>((reinterpret_cast<std::uintptr_t>(tmp) + 15) / 16 * 16);
        const int* positions = static_cast<const int*>(dense_ranks.at(r).positions.p);
        const int dense_rows = std::min(index_rows, kDenseTokens);
        for (std::size_t pi = 0; pi < parts.size(); ++pi) {
            const Part& part = parts[pi];
            kernels::Attention rows = a;
            rows.q += part.first * aw;
            rows.k += part.first * 256;
            rows.v += part.first * 256;
            rows.out += part.first * aw;
            if (indexed) { rows.idx_k += part.first * 128; }
            if (selects) {
                rows.idx_weight += part.first * G::index_heads;
                rows.idx_q += part.first * index_q;
            }
            kernels::attend<G>(rows, layer_cache(*part.sequence, r, l.state), positions + pi,
                               limit, dense_rows, results, part.n, on);
        }
        dense_linear_on(r, l.out, a.out, dense_partial(r), hidden, aw, n, true);
    }

    void dense_feed_forward(std::size_t r, const Layer& l, const B* x, B* tmp, int n,
                            bool dense_layer) {
        const auto& share = model.shares.at(r);
        const int dim = dense_layer ? share.dense_end - share.dense_begin
                                    : share.shared_end - share.shared_begin;
        const auto on = rank_stream(r);
        dense_linear_on(r, l.up, x, tmp, dim, hidden, n);
        kernels::activate(tmp, n * dim, on);
        dense_linear_on(r, l.down, tmp, dense_partial(r), hidden, dim, n, true);
    }

    // A dense call over all ranks: every rank computes its shares of the target layers and
    // exchanges dense projection sums in FP32 and BF16-rounds once. The head is gathered in
    // token-major rows for narrow calls.
    void dense_run(Parts parts, int n, int limit, int rows, int first) {
        dense_prologue();
        const std::size_t ranks = device.size();
        auto* residual0 = static_cast<float*>(dense_ranks[0].residual.p);
        auto* ids0      = static_cast<int*>(tokens.p);
        bool image = false;
        {
            RankBinding bind(device, 0);
            kernels::embed<G>(ids0, model.embedding, residual0, n, stream);
            image = model.vision && parts.size() == 1 &&
                    inject(*parts.front().sequence, n, residual0);
            if (image && model.mtp) {
                kernels::save_embeddings<G>(residual0, static_cast<B*>(image_input.p), n, stream);
            }
            CUDA_CHECK(cudaMemcpyAsync(dense_ranks[0].positions.p, position.p,
                                       kSpanChunks * sizeof(int), cudaMemcpyDeviceToDevice, stream));
        }
        for (std::size_t r = 1; r < ranks; ++r) {
            rank0_to_peer(r, dense_ranks[0].residual.p, dense_ranks[r].residual.p,
                          std::size_t(n) * 3 * hidden * sizeof(float));
        }
        for (std::size_t r = 1; r < ranks; ++r) {
            rank0_to_peer(r, dense_ranks[0].positions.p, dense_ranks[r].positions.p,
                          kSpanChunks * sizeof(int));
        }
        auto x_of = [&](std::size_t r) {
            return static_cast<B*>(dense_ranks.at(r).scratch.p);
        };
        auto y_of = [&](std::size_t r) { return x_of(r) + std::size_t(n) * hidden; };
        auto routed_of = [&](std::size_t r) { return y_of(r) + std::size_t(n) * hidden; };
        auto tmp_of = [&](std::size_t r) {
            return routed_of(r) + std::size_t(n) * hidden + std::size_t(n) * latent;
        };
        auto residual_of = [&](std::size_t r) {
            return static_cast<float*>(dense_ranks.at(r).residual.p);
        };
        std::vector<std::optional<kernels::Directions>> steering(ranks);
        for (std::size_t r = 0; r < ranks; ++r) {
            steering[r] = directions_for_rank(r, parts, n);
        }
        std::vector<kernels::Directions> pending_edit(ranks);
        auto edited = [&](std::size_t r, std::size_t layer_index,
                          int write) -> const kernels::Directions* {
            if (!steering[r]) { return nullptr; }
            const LoraSite& site =
                options.lora->sites.at(layer_index).at(std::size_t(write));
            if (site.count == 0) { return static_cast<const kernels::Directions*>(nullptr); }
            kernels::Directions d = *steering[r];
            d.unit   = steering[r]->unit + std::size_t(site.first) * hidden;
            d.factor = steering[r]->factor + site.first;
            d.owner  = steering[r]->owner + site.first;
            d.count  = int(site.count);
            d.routed = site.routed;
            pending_edit[r] = d;
            return &pending_edit[r];
        };
        std::vector<kernels::Write> pending(ranks);
        std::vector<void*> sum_outs(ranks);
        const auto dense_layer_count = model.layers.size();
        for (std::size_t i = 0; i < dense_layer_count; ++i) {
            const Layer& lw = model.layers[i];
            const bool dense_ffn = lw.kind == '-';
            // Connect the previous layer's pending write and read this layer's inputs.
            for (std::size_t r = 0; r < ranks; ++r) {
                RankBinding bind(device, r);
                const Layer& lr = model.dense_layer(r, i);
                const kernels::Read mixer_input{lr.mixer.read, lr.mixer.norm, x_of(r)};
                const kernels::Read ffn_input{lr.ffn.read, lr.ffn.norm, x_of(r)};
                if (lw.bank >= 0) {
                    const kernels::Read shortcut{lr.shortcut, lr.pre_norm, routed_of(r)};
                    if (dense_ffn) {
                        kernels::connect<G>(residual_of(r), pending[r], {shortcut, ffn_input}, n,
                                            rank_stream(r));
                    } else {
                        kernels::connect<G>(residual_of(r), pending[r], {shortcut, mixer_input}, n,
                                            rank_stream(r));
                    }
                } else if (dense_ffn) {
                    kernels::connect<G>(residual_of(r), pending[r], {ffn_input}, n,
                                        rank_stream(r));
                } else {
                    kernels::connect<G>(residual_of(r), pending[r], {mixer_input}, n,
                                        rank_stream(r));
                }
                pending[r] = {};
            }
            B* expert_tmp  = nullptr;
            B* expert_down = nullptr;
            if (lw.bank >= 0) {
                B* end = static_cast<B*>(scratch.p) + scratch.bytes / sizeof(B) / 16 * 16;
                expert_tmp = end - std::size_t(n) * routes * (width + latent);
                expert_down = expert_tmp - std::size_t(n) * latent;
                if (delivery) {
                    // Host/disk delivery keeps one stream per rank (mapped_host_copy.h: a replayed
                    // graph with a branch beside a delivery device-side wait can leave the host
                    // service's copies unfinished). begin() publishes this layer's request before
                    // dense work on the same stream, whose duration overlaps the service's copies;
                    // cached pairs, await(), missing pairs and combine follow after both dense sums.
                    RankBinding bind(device, 0);
                    route_with(lw, routed_of(0), expert_down, n, stream, dense_resources(0), true);
                } else {
                    // Device experts: rank 0's whole expert branch runs on side.stream beside dense
                    // work (no host-service device wait).
                    RankBinding bind(device, 0);
                    CUDA_CHECK(cudaEventRecord(forked.event, stream));
                    CUDA_CHECK(cudaStreamWaitEvent(side.stream, forked.event, 0));
                    route_with(lw, routed_of(0), expert_down, n, side.stream, expert_resources(),
                               true);
                    routed_latent_on(lw, expert_down,
                                     static_cast<B*>(dense_ranks[0].latent.p), expert_tmp, n,
                                     side.stream);
                    CUDA_CHECK(cudaEventRecord(joined.event, side.stream));
                }
                // Device-expert peers ran their expert branch on a distinct stream beside dense
                // work; join it before the dense stream continues. Delivery peers already share
                // their dense stream.
                for (std::size_t r = 1; r < ranks; ++r) {
                    RankBinding bind(device, r);
                    if (peers[r].stream != peers[r].dense) {
                        CUDA_CHECK(cudaEventRecord(peer_expert_join[r]->event, peers[r].stream));
                    }
                }
            }
            if (!dense_ffn) {
                for (std::size_t r = 0; r < ranks; ++r) {
                    RankBinding bind(device, r);
                    dense_mixer(r, model.dense_layer(r, i), parts, x_of(r), y_of(r), tmp_of(r), n,
                                limit);
                }
                for (std::size_t r = 0; r < ranks; ++r) {
                    sum_outs[r] = dense_ranks[r].update.p;
                }
                dense_sum(sum_outs, std::int64_t(n) * hidden);
                for (std::size_t r = 0; r < ranks; ++r) {
                    pending[r] = {&model.dense_layer(r, i).mixer,
                                  static_cast<const B*>(dense_ranks[r].update.p), nullptr,
                                  edited(r, i, 0)};
                }
                if (lw.bank >= 0) {
                    for (std::size_t r = 0; r < ranks; ++r) {
                        RankBinding bind(device, r);
                        const Layer& lr = model.dense_layer(r, i);
                        const kernels::Read ffn_input{lr.ffn.read, lr.ffn.norm, x_of(r)};
                        kernels::connect<G>(residual_of(r), pending[r], {ffn_input}, n,
                                            rank_stream(r));
                        pending[r] = {};
                    }
                }
            }
            if (dense_ffn || lw.bank >= 0) {
                for (std::size_t r = 0; r < ranks; ++r) {
                    RankBinding bind(device, r);
                    dense_feed_forward(r, model.dense_layer(r, i), x_of(r), tmp_of(r), n,
                                       dense_ffn);
                }
                for (std::size_t r = 0; r < ranks; ++r) {
                    sum_outs[r] = dense_ranks[r].update.p;
                }
                dense_sum(sum_outs, std::int64_t(n) * hidden);
                if (lw.bank >= 0) {
                    // Complete each peer's deferred expert call after its dense sums. A delivery
                    // peer shares its dense stream; a device-expert peer's distinct expert stream
                    // is joined first. Finish on the dense stream after that join.
                    for (std::size_t r = 1; r < ranks; ++r) {
                        RankBinding bind(device, r);
                        if (peers[r].stream != peers[r].dense) {
                            CUDA_CHECK(cudaStreamWaitEvent(peers[r].dense,
                                                           peer_expert_join[r]->event, 0));
                        }
                        finish_peer_expert(lw, n, r, peers[r].dense);
                    }
                    RankBinding bind(device, 0);
                    if (delivery) {
                        // Cached narrow pairs, await and missing pairs on rank 0's stream, as in
                        // the single-device path; the same-stream dense work overlapped the
                        // service's copies since begin().
                        const int count = ranges.empty() ? experts : int(ranges[0].second);
                        B* products     = expert_tmp + std::size_t(n) * routes * width;
                        held_products_start(lw, *delivery, call, count, expert_down, expert_tmp,
                                            products, n, stream);
                        delivery->await(stream);
                        routed_latent_on(lw, expert_down,
                                         static_cast<B*>(dense_ranks[0].latent.p), expert_tmp, n,
                                         stream, true, false);
                    } else {
                        CUDA_CHECK(cudaStreamWaitEvent(stream, joined.event, 0));
                    }
                    for (std::size_t r = 1; r < ranks; ++r) {
                        rank0_to_peer(r, dense_ranks[0].latent.p, dense_ranks[r].latent.p,
                                      std::size_t(n) * latent * sizeof(B));
                    }
                    for (std::size_t r = 0; r < ranks; ++r) {
                        RankBinding bind(device, r);
                        const Layer& lr = model.dense_layer(r, i);
                        dense_linear_on(r, lr.expand,
                                        static_cast<const B*>(dense_ranks[r].latent.p),
                                        dense_ranks[r].extra.p, hidden, latent, n);
                        pending[r] = {&lr.ffn,
                                      static_cast<const B*>(dense_ranks[r].update.p),
                                      static_cast<const B*>(dense_ranks[r].extra.p),
                                      edited(r, i, 1)};
                    }
                } else {
                    for (std::size_t r = 0; r < ranks; ++r) {
                        const Layer& lr = model.dense_layer(r, i);
                        pending[r] = {&lr.ffn,
                                      static_cast<const B*>(dense_ranks[r].update.p), nullptr,
                                      edited(r, i, 1)};
                    }
                }
            }
        }
        const int outputs = model.mtp ? n : rows;
        if (outputs) {
            if (outputs < n) {
                for (std::size_t r = 0; r < ranks; ++r) {
                    RankBinding bind(device, r);
                    if (pending[r].connection) {
                        kernels::connect<G>(residual_of(r), pending[r], {}, n, rank_stream(r));
                        pending[r] = {};
                    }
                }
            }
            for (std::size_t r = 0; r < ranks; ++r) {
                RankBinding bind(device, r);
                const kernels::Read readout{model.readout_shares.at(r), model.norm_shares.at(r),
                                            x_of(r)};
                kernels::connect<G>(
                    residual_of(r) + std::int64_t(n - outputs) * 3 * hidden, pending[r],
                    {readout}, outputs, rank_stream(r));
                pending[r] = {};
            }
        } else {
            for (std::size_t r = 0; r < ranks; ++r) {
                RankBinding bind(device, r);
                if (pending[r].connection) {
                    kernels::connect<G>(residual_of(r), pending[r], {}, n, rank_stream(r));
                    pending[r] = {};
                }
            }
        }
        if (model.mtp) {
            RankBinding bind(device, 0);
            const std::size_t stride0 = recurrence_bytes(0);
            for (std::size_t pi = 0; pi < parts.size(); ++pi) {
                const Part& part = parts[pi];
                const int from = part.first, count = parts.size() == 1 ? n : part.n;
                if (part.trail.p && count > 1) {
                    const std::size_t row =
                        std::size_t(static_cast<const std::byte*>(part.trail.p) -
                                    static_cast<const std::byte*>(verification_trails[0].p)) /
                        stride0;
                    auto* dst = static_cast<std::byte*>(verification_trails[0].p) +
                                row * stride0 + model.recurrent * local_layer_bytes(0);
                    CUDA_CHECK(cudaMemcpy2DAsync(
                        dst, stride0, x_of(0) + from * hidden, hidden * sizeof(B),
                        hidden * sizeof(B), count - 1, cudaMemcpyDeviceToDevice, stream));
                }
                auto* positions0 = static_cast<const int*>(dense_ranks[0].positions.p);
                advance_draft(*part.sequence, ids0 + from, positions0 + pi,
                              x_of(0) + from * hidden, tmp_of(0), count, image);
            }
        }
        if (rows > 0) {
            const int kept = rows;
            auto* logits_out = static_cast<B*>(logits.p) + std::int64_t(first) * vocab;
            if (kept <= kHeadGatherRows) {
                for (std::size_t r = 0; r < ranks; ++r) {
                    RankBinding bind(device, r);
                    const int lrows = int(local_head_rows(r));
                    dense_linear_on(r, model.head_share(r),
                                    x_of(r) + std::int64_t(outputs - kept) * hidden,
                                    dense_ranks[r].head_part.p, lrows, hidden, kept);
                }
                for (std::size_t r = 1; r < ranks; ++r) {
                    const int lrows = int(local_head_rows(r));
                    peer_to_rank0(r, dense_ranks[r].head_part.p, peers[r].head_stage.p,
                                  std::size_t(kept) * lrows * sizeof(B));
                }
                {
                    RankBinding bind(device, 0);
                    for (std::size_t r = 0; r < ranks; ++r) {
                        const int lrows = int(local_head_rows(r));
                        const auto& share = model.shares[r];
                        const void* src = r == 0
                                              ? dense_ranks[0].head_part.p
                                              : peers[r].head_stage.p;
                        void* dst = logits_out + share.head_begin;
                        CUDA_CHECK(cudaMemcpy2DAsync(dst, vocab * sizeof(B), src,
                                                     std::size_t(lrows) * sizeof(B),
                                                     std::size_t(lrows) * sizeof(B), kept,
                                                     cudaMemcpyDeviceToDevice, stream));
                    }
                }
            } else {
                RankBinding bind(device, 0);
                dense_linear_on(0, model.head,
                                x_of(0) + std::int64_t(outputs - kept) * hidden, logits_out,
                                vocab, hidden, kept);
            }
        }
        dense_epilogue();
    }

    void sync_before_whole(Sequence& s) {
        if (!replicated()) { return; }
        RankBinding bind(device, 0);
        for (const Layer& l : model.layers) {
            if (l.kind != 'M') { continue; }
            auto* full = static_cast<std::byte*>(full_recurrence.p) +
                         l.state * state_stride;
            for (std::size_t r = 0; r < rank_count(); ++r) {
                const int first = model.shares[r].gdn_begin;
                const int count = int(local_heads(r));
                const auto copies = gdn_slice_copies(heads, first, count);
                auto* compact = static_cast<std::byte*>(s.ranks[r].recurrence.p) +
                                l.state * local_layer_bytes(r);
                for (const auto& c : copies) {
                    if (!c.bytes) { continue; }
                    if (r == 0) {
                        copy_on(stream, full + c.full, compact + c.compact, c.bytes);
                    } else {
                        peer_to_rank0(r, compact + c.compact, full + c.full, c.bytes);
                    }
                }
            }
        }
    }

    void sync_after_whole(Sequence& s, std::uint32_t old_position, std::uint32_t new_position) {
        if (!replicated()) { return; }
        RankBinding bind(device, 0);
        for (const Layer& l : model.layers) {
            if (l.kind != 'M') { continue; }
            const auto* full = static_cast<const std::byte*>(full_recurrence.p) +
                               l.state * state_stride;
            for (std::size_t r = 0; r < rank_count(); ++r) {
                const int first = model.shares[r].gdn_begin;
                const int count = int(local_heads(r));
                const auto copies = gdn_slice_copies(heads, first, count);
                auto* compact = static_cast<std::byte*>(s.ranks[r].recurrence.p) +
                                l.state * local_layer_bytes(r);
                for (const auto& c : copies) {
                    if (!c.bytes) { continue; }
                    if (r == 0) {
                        copy_on(stream, compact + c.compact, full + c.full, c.bytes);
                    } else {
                        rank0_to_peer(r, full + c.full, compact + c.compact, c.bytes);
                    }
                }
            }
        }
        for (int state = 0; state < model.target_attention; ++state) {
            const std::size_t bytes = std::size_t(new_position - old_position) * row_bytes(state);
            if (!bytes) { continue; }
            const auto* src = static_cast<const std::byte*>(layer_cache(s, 0, state)) +
                              std::size_t(old_position) * row_bytes(state);
            for (std::size_t r = 1; r < rank_count(); ++r) {
                auto* dst = static_cast<std::byte*>(layer_cache(s, r, state)) +
                            std::size_t(old_position) * row_bytes(state);
                rank0_to_peer(r, src, dst, bytes);
            }
        }
    }

    // `n` tokens that end at position `limit`; the last `rows` of them leave logits from `first`.
    // Images arrive one chunk at a time (inject()). Whole path on rank 0.
    void whole_run(Parts parts, int n, int limit, int rows, int first) {
        const int chunk = std::min(n, int(options.prefill_chunk));
        auto* residual  = span_rows ? span_rows : static_cast<float*>(streams.p);
        auto* ids       = static_cast<int*>(tokens.p);
        auto* at        = static_cast<int*>(position.p);
        auto* x         = prompt_scratch ? prompt_scratch : static_cast<B*>(scratch.p);
        B* y            = x + chunk * hidden;
        B* routed       = y + chunk * hidden;
        B* down         = routed + chunk * hidden;
        B* tmp          = down + chunk * latent;
        kernels::embed<G>(ids, model.embedding, residual, n, stream);
        const bool image = model.vision && parts.size() == 1 && n == chunk &&
                           inject(*parts.front().sequence, n, residual);
        if (image && model.mtp) {
            kernels::save_embeddings<G>(residual, static_cast<B*>(image_input.p), n, stream);
        }
        const bool forked   = forks(n);
        const auto steering = directions(parts, chunk);
        // The pending write's directions: its site's, where the call runs a nonzero scale.
        kernels::Directions edit;
        const auto edited = [&](const Layer& l, int write) -> const kernels::Directions* {
            if (!steering) { return nullptr; }
            const LoraSite& site =
                options.lora->sites[std::size_t(&l - model.layers.data())][std::size_t(write)];
            if (site.count == 0) { return nullptr; }
            edit        = *steering;
            edit.unit   = steering->unit + std::size_t(site.first) * hidden;
            edit.factor = steering->factor + site.first;
            edit.owner  = steering->owner + site.first;
            edit.count  = int(site.count);
            edit.routed = site.routed;
            return &edit;
        };
        // Beside the forked experts a verification's kernels leave the memory nothing to read ahead
        // with: two drafts on an RTX PRO 6000 ran 202 tok/s with it and 206 without.
        reads_ahead      = ahead && n <= (forked ? 1 : ahead->columns());
        // A layer's last write waits for the next layer's reads and runs in their kernel, when the
        // call takes the layers in one chunk; a chunked call writes at each layer's end.
        const bool carries     = n == chunk;
        kernels::Write pending = {};
        const auto connect     = [&](float* residual, std::initializer_list<kernels::Read> reads,
                                 int n) {
            kernels::connect<G>(residual, pending, reads, n, stream);
            pending = {};
        };
        const auto layer = [&](const Layer& l, float* residual, const int* at, int n, int limit) {
            if (l.kind == 'M') {
                read_ahead({{l.q, gdp_q}, {l.k, gdp_k}, {l.v, gdp_v}, {l.gate, gdp_out}});
            } else if (l.kind != '-') {
                read_ahead({{l.q, attention_width}, {l.k, 256}, {l.v, 256}});
            }
            const kernels::Read mixer_input{l.mixer.read, l.mixer.norm, x},
                ffn_input{l.ffn.read, l.ffn.norm, x};
            // Eager async expert round: begin_receive fences `stream` before the overlap work,
            // start_collect follows every peer reply for the slot below, and routed_experts pairs
            // wait_collect on `stream` before gathering. Forked experts keep synchronous collect.
            bool async_receive = false;
            std::vector<void*> prestarted;
            if (l.bank >= 0) {
                // The experts' and the next block's readers see the same residual; neither the
                // routing nor the forked experts touch x. Overlap the expert transfer with the
                // mixer and the shared MLP.
                if (!forked && !ranges.empty() && exchange) {
                    async_receive = exchange->begin_receive(stream);
                }
                connect(residual, {{l.shortcut, l.pre_norm, routed}, l.kind != '-' ? mixer_input : ffn_input},
                        n);
                if (forked) {
                    fork_experts(l, routed, n);
                } else {
                    route_with(l, routed, down, n, stream, dense_resources(0), true);
                }
            } else {
                connect(residual, {l.kind != '-' ? mixer_input : ffn_input}, n);
            }
            if (l.kind != '-') {
                mixer(l, parts, x, y, tmp, n, at, limit);
                pending = {&l.mixer, y, nullptr, edited(l, 0)};
                if (l.bank >= 0) { connect(residual, {ffn_input}, n); }
            }
            if (l.kind == '-' || l.bank >= 0) {
                feed_forward(l, x, y, tmp, n);
                if (l.bank >= 0) {
                    if (forked) {
                        join_experts();
                    } else {
                        for (std::size_t r = 1; r < peers.size(); ++r) {
                            RankBinding bind(device, r);
                            finish_peer_expert(l, n, r, peers[r].stream);
                        }
                        RankBinding bind(device, 0);
                        if (async_receive) {
                            // Only after the complete peer loop above queued every reply for `slot`.
                            prestarted = exchange->start_collect(
                                std::size_t(n) * routes * latent * sizeof(B), slot);
                        }
                        routed_experts(l, down, x, routed, tmp, n,
                                       async_receive ? &prestarted : nullptr);
                    }
                }
                pending = {&l.ffn, y, l.bank >= 0 ? routed : nullptr, edited(l, 1)};
            }
            if (!carries) { connect(residual, {}, n); }
        };
        keeps_decoded  = model.coded && n > chunk;
        integer_layers = options.fast_prefill && prompting && q8_weights.p;
        fast_experts   = options.fast_prefill && prompting;
        for (const Layer& l : model.layers) {
            decoded.clear();
            decoded_end = 0;
            rounded.clear();
            rounded_end = 0;
            for (int row = 0; row < n; row += chunk) {
                const int m = std::min(chunk, n - row);
                layer(l, residual + std::int64_t(row) * 3 * hidden, at + row / chunk, m,
                      limit - n + row + m);
            }
        }
        keeps_decoded  = false;
        integer_layers = false;
        fast_experts   = false;
        for (int row = 0; row < n; row += chunk) {
            const int m = std::min(chunk, n - row), kept = row + m == n ? rows : 0;
            const int outputs = model.mtp ? m : kept;
            if (!outputs) { continue; }
            const kernels::Read readout{model.readout, model.norm, x};
            if (pending.connection && outputs < n) { connect(residual, {}, n); }
            connect(residual + std::int64_t(row + m - outputs) * 3 * hidden, {readout}, outputs);
            if (model.mtp) {
                for (std::size_t i = 0; i < parts.size(); ++i) {
                    const Part& part = parts[i];
                    const int from = part.first, count = parts.size() == 1 ? m : part.n;
                    if (part.trail.p && count > 1) {
                        CUDA_CHECK(cudaMemcpy2DAsync(part.trail.p + model.recurrent * local_layer_bytes(0),
                                                     part.trail.stride, x + from * hidden,
                                                     hidden * sizeof(B), hidden * sizeof(B),
                                                     count - 1, cudaMemcpyDeviceToDevice, stream));
                    }
                    advance_draft(*part.sequence, ids + row + from, at + row / chunk + i,
                                  x + from * hidden, tmp, count, image);
                }
            }
            if (kept) {
                linear(model.head, x + (outputs - kept) * hidden,
                       static_cast<B*>(logits.p) + first * vocab, vocab, hidden, kept);
            }
        }
        if (pending.connection) { connect(residual, {}, n); }
        if (reads_ahead) { ahead->join(stream); }
        reads_ahead = false;
    }

    // Dispatches a call: dense tensor parallelism for a call of at most kDenseTokens tokens, else
    // the whole rank-0 path with replicated state gathered beforehand and scattered afterwards.
    void run(Parts parts, int n, int limit, int rows, int first) {
        if (dense_call(n)) {
            dense_run(parts, n, limit, rows, first);
            return;
        }
        if (!replicated()) {
            whole_run(parts, n, limit, rows, first);
            return;
        }
        if (parts.size() != 1) {
            throw std::logic_error(
                "Mistral 5: a multi-sequence call wider than one dense call is not supported with "
                "dense tensor parallelism");
        }
        auto& seq      = *parts.front().sequence;
        const auto old = seq.position;
        const auto to  = old + std::uint32_t(n);
        dense_prologue();
        sync_before_whole(seq);
        whole_run(parts, n, limit, rows, first);
        sync_after_whole(seq, old, to);
        dense_epilogue();
    }

    // A first prompt would load the prompt's kernels, cuBLAS's among them, as it reaches them:
    // about 0.15 s. With host or disk experts only the products run here, not the experts'
    // transfer.
    void load_prompt_kernels() {
        const int n = int(std::min(options.prefill_chunk, options.max_context - 1));
        if (!delivery) {
            const int from = std::min(int(options.max_context) - n, 2 * index_top);
            // Warmup starts past position zero, before any request has been granted KV pages.
            if (pages) { back(sequences.front(), std::uint32_t(from + n)); }
            CUDA_CHECK(cudaMemsetAsync(tokens.p, 0, n * sizeof(int), stream));
            CUDA_CHECK(
                cudaMemcpyAsync(position.p, &from, sizeof(int), cudaMemcpyHostToDevice, stream));
            if (replicated()) {
                const auto saved = sequences.front().position;
                sequences.front().position = std::uint32_t(from);
                run(std::array{Part{&sequences.front(), 0, n, {}}}, n, from + n, 1, 0);
                sequences.front().position = saved;
            } else {
                run(std::array{Part{&sequences.front(), 0, n, {}}}, n, from + n, 1, 0);
            }
        } else {
            CUDA_CHECK(cudaMemsetAsync(scratch.p, 0, n * hidden * sizeof(B), stream));
            auto* x = static_cast<B*>(scratch.p);
            linear(model.layers.front().up ? model.layers.front().up : model.head, x,
                   x + n * hidden, latent, hidden, n);
        }
    }

    // A captured call binds the same intermediate rows that verify() assigns at replay.
    kernels::Trail trail_at(std::size_t row) {
        return {static_cast<std::byte*>(verification_trails.at(0).p) + row * recurrence_bytes(0),
                recurrence_bytes(0)};
    }

    // The trail a verification of `slot` writes.
    kernels::Trail trail(std::uint32_t slot) {
        auto& s = sequences.at(slot);
        if (verification_trails.empty() || !verification_trails[0].p || s.proposed == 1) {
            return {};
        }
        return trail_at(s.trail_row);
    }

    void step(std::uint32_t slot, Tokens input, std::uint32_t rows, std::uint32_t first = 0,
              bool verifies = false) {
        auto& seq = sequences.at(slot);
        if (input.size() > options.prefill_chunk && input.size() <= span_tokens &&
            seq.next_image < seq.items.size()) {
            for (; input.size() > options.prefill_chunk;
                 input = input.subspan(options.prefill_chunk)) {
                step(slot, input.first(options.prefill_chunk), 0);
            }
        }
        if (input.empty() || input.size() > span_tokens ||
            rows > (input.size() - 1) % options.prefill_chunk + 1 || first + rows > Executor::kMaxLogitRows ||
            input.size() > options.max_context - seq.position ||
            std::any_of(input.begin(), input.end(), [](int id) { return id < 0 || id >= vocab; })) {
            throw std::invalid_argument("Invalid Mistral 5 token, context or logit range");
        }
        back(seq, seq.position + std::uint32_t(input.size()));
        DeviceBuffer borrowed;
        Loan loan{*this, borrowed};
        if (borrows && input.size() > kept_tokens) {
            borrowed = borrow(std::uint32_t(input.size()));
            if (borrowed.p && !lend_peers(std::uint32_t(input.size()))) {
                give_back(borrowed);
                throw DeviceMemoryExhausted("Mistral 5: no device memory left on another device "
                                            "for the experts of a prompt chunk; lower "
                                            "--prefill-chunk");
            }
            if (!borrowed.p && kept_tokens < options.prefill_chunk) {
                throw DeviceMemoryExhausted("Mistral 5: no device memory left for the workspace "
                                            "of a prompt chunk; lower --prefill-chunk");
            }
            // The cache cannot lend a span's rows now: its chunks one after another, which
            // compute the same bits.
            for (; !borrowed.p && input.size() > options.prefill_chunk;
                 input = input.subspan(options.prefill_chunk)) {
                step(slot, input.first(options.prefill_chunk), 0);
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(tokens.p, input.data(), input.size_bytes(),
                                   cudaMemcpyHostToDevice, stream));
        std::array<int, kSpanChunks> at{};
        for (std::uint32_t i = 0; i < kSpanChunks; ++i) {
            at[i] = int(seq.position + i * options.prefill_chunk);
        }
        CUDA_CHECK(
            cudaMemcpyAsync(position.p, at.data(), sizeof(at), cudaMemcpyHostToDevice, stream));
        const int n = int(input.size());
        if (slot < graphs.size() && !first && rows == input.size() &&
            input.size() <= graphs[slot].plain.size() &&
            (n == 1 || (verifies && !seq.trail_row)) &&
            seq.next_image == seq.items.size()) {
            (seq.steered ? graphs[slot].steered : graphs[slot].plain)[n - 1].launch(stream);
        } else {
            span_rows = static_cast<float*>(borrowed.p);
            if (borrowed.p && std::min(n, int(options.prefill_chunk)) > int(kept_tokens)) {
                prompt_scratch = reinterpret_cast<B*>(static_cast<std::byte*>(borrowed.p) +
                                                      std::size_t(n) * span_row);
            }
            run(std::array{Part{&seq, 0, n, verifies ? trail(slot) : kernels::Trail{}}}, n,
                int(seq.position) + n, int(rows), int(first));
            span_rows      = nullptr;
            prompt_scratch = nullptr;
        }
        give_back(borrowed);
        sealed_by(seq, seq.position, std::uint32_t(n));
        seq.position += std::uint32_t(input.size());
    }

    // A few tokens of each of several sequences, all with their logits, in calls of up to
    // projection_tokens: the calls read the fixed weights once for their sequences.
    void together(Indices slots, Tokens input, Indices widths, bool verifies) {
        std::array<Part, kernels::projection_tokens> parts;
        std::array<int, kernels::projection_tokens> at{};
        static_assert(kernels::projection_tokens <= int(kSpanChunks));
        for (std::size_t i = 0, row = 0; i < slots.size();) {
            int n = 0, count = 0, limit = 0;
            const std::size_t first = i;
            for (; i < slots.size() && n + int(widths[i]) <= kernels::projection_tokens; ++i) {
                auto& s = sequences.at(slots[i]);
                if (s.next_image != s.items.size() ||
                    widths[i] > options.max_context - s.position) {
                    break;
                }
                at[count]      = int(s.position);
                parts[count++] = {&s, n, int(widths[i]),
                                  verifies ? trail(slots[i]) : kernels::Trail{}};
                n += int(widths[i]);
                limit = std::max(limit, int(s.position + widths[i]));
            }
            if (count < 2) { // the sequence alone, with its checks and graphs
                i = first + 1;
                step(slots[first], input.subspan(row, widths[first]), widths[first],
                     std::uint32_t(row), verifies);
                row += widths[first];
                continue;
            }
            for (int j = 0; j < count; ++j) {
                back(*parts[j].sequence, parts[j].sequence->position + std::uint32_t(parts[j].n));
            }
            const Tokens ids = input.subspan(row, n);
            if (row + n > Executor::kMaxLogitRows ||
                std::any_of(ids.begin(), ids.end(), [](int id) { return id < 0 || id >= vocab; })) {
                throw std::invalid_argument("Invalid Mistral 5 token or logit range");
            }
            CUDA_CHECK(cudaMemcpyAsync(tokens.p, ids.data(), ids.size_bytes(),
                                       cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(position.p, at.data(), count * sizeof(int),
                                       cudaMemcpyHostToDevice, stream));
            // Only the first group starts at both logit row zero and trail row zero.
            // A mixed width, another slot or a call with adapter scales runs as usual.
            DecodeGraphExecutable* pair = nullptr;
            if (count == 2 && !row && slots[0] < graphs.size() && slots[1] == (slots[0] ^ 1U) &&
                !parts[0].sequence->steered && !parts[1].sequence->steered) {
                auto& g = graphs[slots[0]];
                if (!verifies) {
                    pair = &g.pair_decode;
                } else if (widths[0] == 2 && widths[1] == 2) {
                    pair = &g.pair_verify;
                }
            }
            if (pair && pair->ready()) {
                pair->launch(stream);
            } else {
                run(Parts(parts).first(count), n, limit, n, int(row));
            }
            for (int j = 0; j < count; ++j) {
                parts[j].sequence->position += std::uint32_t(parts[j].n);
            }
            row += std::size_t(n);
        }
    }

    void copy(const DeviceBuffer& src, DeviceBuffer& dst) { copy(src, dst, src.bytes); }

    // Banned words: the sequence's state now is where its hold began, with a sealed cache's edge
    // store, which holds the rows of the hold's page before it.
    void keep(Sequence& s) {
        for_ranks([&](std::size_t r, cudaStream_t on) {
            copy_on(on, s.ranks.at(r).held.p, s.ranks.at(r).recurrence.p,
                    s.ranks.at(r).recurrence.bytes);
        });
        if (sealed_kv) { copy(s.edges, s.held_edges); }
        s.held_at = s.position;
    }

    void copy(const DeviceBuffer& src, DeviceBuffer& dst, std::size_t bytes, std::size_t from = 0) {
        CUDA_CHECK(cudaMemcpyAsync(dst.p, static_cast<const std::byte*>(src.p) + from, bytes,
                                   cudaMemcpyDeviceToDevice, stream));
    }

    // Copies a sequence's image between the device and the host pages from page `first_page` on.
    void image(Sequence& seq, std::uint32_t at, bool saved, std::span<std::byte* const> pages,
               std::size_t page_bytes, bool load, std::size_t first_page = 0) {
        std::size_t off = 0;
        auto transfer   = [&](void* p, std::size_t bytes, cudaStream_t on) {
            auto* data = static_cast<std::byte*>(p);
            while (bytes) {
                if (!page_bytes || off / page_bytes >= pages.size()) {
                    throw std::invalid_argument("Truncated Mistral 5 context image");
                }
                std::byte* host = pages[off / page_bytes] + off % page_bytes;
                const auto n    = std::min(bytes, page_bytes - off % page_bytes);
                if (off / page_bytes < first_page) {
                    // held already
                } else if (load) {
                    CUDA_CHECK(cudaMemcpyAsync(data, host, n, cudaMemcpyHostToDevice, on));
                } else {
                    CUDA_CHECK(cudaMemcpyAsync(host, data, n, cudaMemcpyDeviceToHost, on));
                }
                off += n;
                data += n;
                bytes -= n;
            }
        };
        // The caches' whole blocks, block after block, then their rows past them, a sealed
        // cache's edge stores and the recurrent state: an image's leading bytes are those of every
        // later image of the same state. A sealed layer's rows are those of each of its planes.
        const std::size_t whole = std::size_t(image_blocks(at)) * kImageBlockTokens;
        const auto rows         = [&](std::size_t begin, std::size_t count) {
            for (int i = 0; i < model.attention; ++i) {
                auto* base = static_cast<std::byte*>(layer_cache(seq, i));
                each_plane(i, [&](std::size_t plane, std::size_t row) {
                    transfer(base + plane + begin * row, count * row, stream);
                });
            }
        };
        for (std::size_t begin = 0; begin < whole; begin += kImageBlockTokens) {
            rows(begin, kImageBlockTokens);
        }
        rows(whole, at - whole);
        if (replicated() && load) {
            // Rank 0's full target rows were loaded above; replicate them to every peer.
            for (std::size_t r = 1; r < rank_count(); ++r) {
                for (int state = 0; state < model.target_attention; ++state) {
                    const std::size_t bytes = std::size_t(at) * row_bytes(state);
                    if (!bytes) { continue; }
                    rank0_to_peer(r, layer_cache(seq, 0, state), layer_cache(seq, r, state), bytes);
                }
            }
        }
        if (sealed_kv) {
            auto* edges = static_cast<std::byte*>((saved ? seq.checkpoint_edges : seq.edges).p);
            for (int i = 0; i < model.attention; ++i) {
                if (form(i) == KvForm::Index) { transfer(edges + edge_slot * i, edge_slot, stream); }
            }
        }
        for (std::size_t r = 0; r < rank_count(); ++r) {
            RankBinding bind(device, r);
            auto& buffer = saved ? seq.ranks.at(r).checkpoint : seq.ranks.at(r).recurrence;
            transfer(buffer.p, buffer.bytes, rank_stream(r));
        }
        sync_peer_streams();
    }
};

} // namespace

// The executor of the artifact's geometry.
struct Executor::Impl {
    std::variant<std::unique_ptr<Core<Nano>>, std::unique_ptr<Core<Flash>>> core;

    // Calls `f` with the geometry's executor.
    template <class F>
    decltype(auto) operator()(F&& f) const {
        return std::visit([&](const auto& p) -> decltype(auto) { return f(*p); }, core);
    }
};

Executor::Executor(const Model& m, DeviceContext& device, Options options)
    : impl_(std::make_unique<Impl>()) {
    if (m.flash) {
        impl_->core = std::make_unique<Core<Flash>>(m, device, std::move(options));
    } else {
        impl_->core = std::make_unique<Core<Nano>>(m, device, std::move(options));
    }
}

Executor::~Executor() = default;

const Options& Executor::options() const {
    return (*impl_)([](auto& p) -> const Options& { return p.options; });
}

std::uint32_t Executor::prompt_step() const {
    return (*impl_)([](auto& p) { return p.span_tokens; });
}

std::uint64_t Executor::shared_bytes() const {
    return (*impl_)([](auto& p) { return p.shared; });
}

std::uint32_t Executor::shared_positions() const {
    return (*impl_)([](auto& p) {
        const std::uint64_t whole = std::uint64_t(p.options.max_context) * p.options.sequences;
        const std::uint64_t held  = p.shared / p.position_bytes() / 256 * 256;
        return static_cast<std::uint32_t>(std::min(whole, held));
    });
}

std::uint64_t Executor::context_bytes(std::uint32_t positions) const {
    return (*impl_)([&](auto& p) { return p.context_bytes(positions); });
}

std::uint32_t Executor::backed_positions(std::uint32_t sequence) const {
    return (*impl_)([&](auto& p) { return p.sequences.at(sequence).ranks.at(0).kv.backed; });
}

Memory Executor::rank_memory(std::size_t rank) const {
    return (*impl_)([rank](auto& p) {
        Memory out;
        if (rank == 0) {
            out = p.memory;
            out.kv_backed_bytes = p.kv_backed.load(std::memory_order_relaxed);
            if (p.delivery) { out.experts = p.delivery->memory(); }
        } else {
            out = p.peer_mems.at(rank);
            const auto& peer = p.peers.at(rank);
            if (peer.delivery) { out.experts = peer.delivery->memory(); }
        }
        if (p.exchange) { out.workspace_bytes += p.exchange->device_bytes(rank); }
        if (p.dense_exchange) { out.workspace_bytes += p.dense_exchange->device_bytes(); }
        return out;
    });
}

std::string Executor::tensor_parallel_routes() const {
    return (*impl_)([](auto& p) {
        if (!p.dense_exchange) { return std::string{}; }
        std::string out = p.dense_exchange->describe();
        const auto link_name = [](LinkTransport transport) {
            return transport == LinkTransport::Local ? "local" : "staged-host";
        };
        for (std::size_t r = 1; r < p.device.size(); ++r) {
            if (!out.empty()) { out += "; "; }
            out += "peer " + std::to_string(r) + ": down " +
                   link_name(p.down_links.at(r)->transport()) + ", up " +
                   link_name(p.up_links.at(r)->transport());
        }
        return out;
    });
}

Memory Executor::memory() const {
    return (*impl_)([this](auto& p) {
        auto out = rank_memory(0);
        for (std::size_t r = 1; r < p.peers.size(); ++r) {
            const auto peer = rank_memory(r);
            out.workspace_bytes += peer.workspace_bytes;
            const auto& m = peer.experts;
            out.experts.cache_bytes += m.cache_bytes;
            out.experts.bank_bytes += m.bank_bytes;
            out.experts.metadata_bytes += m.metadata_bytes;
            out.experts.pinned_bytes += m.pinned_bytes;
            out.experts.cache_slots += m.cache_slots;
            out.experts.banks += m.banks;
            out.experts.lent_slots += m.lent_slots;
        }
        return out;
    });
}

cudaStream_t Executor::head_stream() const {
    return (*impl_)([](auto& p) { return p.stream; });
}

void Executor::check_experts() const {
    (*impl_)([](auto& p) {
        if (p.delivery) { p.delivery->check(); }
        for (std::size_t r = 1; r < p.peers.size(); ++r) {
            if (p.peers[r].delivery) { p.peers[r].delivery->check(); }
        }
    });
}

ExpertDeliveryStats Executor::expert_stats() const {
    return (*impl_)([](auto& p) {
        auto out = p.delivery ? p.delivery->stats() : ExpertDeliveryStats{};
        for (std::size_t r = 1; r < p.peers.size(); ++r) {
            if (p.peers[r].delivery) { out = out + p.peers[r].delivery->stats(); }
        }
        return out;
    });
}

ExpertRouteCounts Executor::expert_totals() const {
    return (*impl_)([](auto& p) {
        if (!p.delivery) { return ExpertRouteCounts{}; }
        auto out = p.delivery->totals();
        // Under expert parallelism every device's counts at its experts' places.
        for (std::size_t r = 1; r < p.peers.size(); ++r) {
            const auto first  = p.ranges[r].first;
            const auto counts = p.peers[r].delivery->totals();
            for (std::size_t layer = 0; layer < counts.size(); ++layer) {
                out[layer].resize(
                    std::max<std::size_t>(out[layer].size(), first + counts[layer].size()));
                for (std::size_t e = 0; e < counts[layer].size(); ++e) {
                    out[layer][first + e] += counts[layer][e];
                }
            }
        }
        return out;
    });
}

std::vector<std::pair<std::uint32_t, std::uint32_t>> Executor::expert_ranges() const {
    return (*impl_)([](auto& p) { return p.ranges; });
}

std::string Executor::expert_cpu_description() const {
    return (*impl_)(
        [](auto& p) { return p.delivery ? p.delivery->cpu_description() : std::string{}; });
}

void Executor::warm_up() {
    (*impl_)([&](auto& p) {
        using Run = std::remove_reference_t<decltype(p)>;
        p.load_prompt_kernels();
        for (std::uint32_t i = 0; i < options().sequences; ++i) { reset(i); }
        if (options().cuda_graphs) {
            CUDA_CHECK(ninfer::wait_for_stream(p.stream));
            const auto record = [&](auto&& body) {
                DecodeGraphDefinition definition;
                definition.capture(p.stream, body);
                DecodeGraphExecutable out;
                out.instantiate(definition);
                out.upload(p.stream);
                return out;
            };
            const int limit          = int(options().max_context);
            const auto drafts        = std::max(options().lookup_tokens, options().mtp_tokens);
            const std::uint32_t most = std::min(drafts + 1, Run::kGraphTokens);
            const auto slots = std::min(p.sequences.size(), p.graphs.size());
            for (std::size_t i = 0; i < slots; ++i) {
                auto& seq = p.sequences[i];
                auto& g   = p.graphs[i];
                // A steered graph reads the scales that set_lora() writes for this slot.
                for (const bool steered : {false, true}) {
                    if (steered && !options().lora) { break; }
                    seq.steered = steered;
                    for (std::uint32_t n = 1; n <= most; ++n) {
                        const typename Run::Part part{&seq, 0, int(n),
                                                      n == 1 ? kernels::Trail{} : p.trail_at(0)};
                        (steered ? g.steered : g.plain).push_back(record([&] {
                            p.run(typename Run::Parts(&part, 1), int(n), limit, int(n), 0);
                        }));
                    }
                }
                seq.steered = false;
                for (std::uint32_t j = 0; j < options().mtp_tokens; ++j) {
                    g.draft.push_back(record([&] { p.draft_step(seq, int(j), limit); }));
                }
                if (slots < 2) { continue; }
                auto& peer = p.sequences[i ^ 1U];
                for (const int width : {1, 2}) {
                    const bool verify = width == 2;
                    if (verify && options().trail_rows < 2) { continue; }
                    // One rejected draft per sequence needs two distinct rollback rows.
                    const std::array<typename Run::Part, 2> parts{{
                        {&seq, 0, width, verify ? p.trail_at(0) : kernels::Trail{}},
                        {&peer, width, width, verify ? p.trail_at(1) : kernels::Trail{}},
                    }};
                    (verify ? g.pair_verify : g.pair_decode) = record([&] {
                        p.run(parts, 2 * width, limit, 2 * width, 0);
                    });
                }
            }
            CUDA_CHECK(ninfer::wait_for_stream(p.stream));
        }
        if (!p.delivery) { return; }
        const auto& profile = options().profile;
        if (p.ranges.empty()) {
            p.delivery->prime(profile ? &*profile : nullptr);
            return;
        }
        // Each device's slice of the routing profile.
        for (std::size_t r = 0; r < p.ranges.size(); ++r) {
            std::optional<ExpertRouteCounts> slice;
            if (profile) {
                slice.emplace();
                for (const auto& layer : *profile) {
                    slice->emplace_back(layer.begin() + p.ranges[r].first,
                                        layer.begin() + p.ranges[r].second);
                }
            }
            RankBinding bind(p.device, r);
            (r ? *p.peers[r].delivery : *p.delivery).prime(slice ? &*slice : nullptr);
        }
    });
}

bool Executor::paged_kv() const noexcept {
    return (*impl_)([](auto& p) { return p.pages != nullptr; });
}

std::uint32_t Executor::kv_pool_pages() const noexcept {
    return (*impl_)([](auto& p) { return p.pages ? p.pages->pages() : 0U; });
}

std::uint32_t Executor::pages_for(std::uint32_t slot, std::uint32_t tokens) const {
    return (*impl_)([&](auto& p) { return p.pages->pages_for(slot, tokens); });
}

std::uint32_t Executor::held_pages(std::uint32_t slot) const {
    return (*impl_)([&](auto& p) { return p.pages ? p.pages->held(slot) : 0U; });
}

bool Executor::reserve_pages(std::uint32_t slot, std::uint32_t tokens) {
    return (*impl_)([&](auto& p) { return p.pages->reserve(slot, tokens, p.stream); });
}

void Executor::trim_pages(std::uint32_t slot, std::uint32_t tokens) {
    (*impl_)([&](auto& p) { p.trim_pages(slot, tokens); });
}

void Executor::set_media(std::uint32_t slot, const qwen3_5::PreparedPromptData& prompt) {
    (*impl_)([&](auto& p) {
        auto& seq           = p.sequences.at(slot);
        seq.items           = prompt.vision_items;
        seq.payloads        = prompt.media_payloads;
        seq.next_image      = 0;
        seq.encoded         = false;
        seq.timed           = false;
        seq.prior_vision_ms = 0;
    });
}

double Executor::vision_seconds(std::uint32_t slot) const {
    return (*impl_)([&](auto& p) {
        const auto& seq = p.sequences.at(slot);
        return seq.timed ? (seq.prior_vision_ms + seq.vision_timer->elapsed_ms()) / 1000.0 : 0.0;
    });
}

void Executor::reset(std::uint32_t slot, bool keep_pages) {
    (*impl_)([&](auto& p) {
        auto& s = p.sequences.at(slot);
        if (!keep_pages) { p.release(s); }
        s.position = 0;
        s.sealed   = 0;
        s.items.clear();
        s.payloads.clear();
        s.next_image = 0;
        p.image_floors.lower(slot, 0);
        s.held_at.reset();
        s.hold_wanted.reset();
        p.for_ranks([&](std::size_t r, cudaStream_t on) {
            CUDA_CHECK(cudaMemsetAsync(s.ranks.at(r).recurrence.p, 0,
                                       s.ranks.at(r).recurrence.bytes, on));
        });
    });
}

std::uint32_t Executor::position(std::uint32_t slot) const {
    return (*impl_)([&](auto& p) { return p.sequences.at(slot).position; });
}

void Executor::set_lora(std::uint32_t slot, std::span<const float> scales,
                        const std::array<std::uint64_t, 2>& key) {
    (*impl_)([&](auto& p) {
        auto& s                    = p.sequences.at(slot);
        const auto& lora           = p.options.lora;
        const std::size_t adapters = lora ? lora->adapters : 0;
        const auto nonzero         = [](float scale) { return scale != 0.f; };
        const bool steers          = std::any_of(scales.begin(), scales.end(), nonzero);
        if (scales.size() > adapters &&
            std::any_of(scales.begin() + std::ptrdiff_t(adapters), scales.end(), nonzero)) {
            throw std::invalid_argument("Mistral 5 was started without these LoRA adapters");
        }
        s.lora = key;
        if (!lora) { return; }
        std::array<float, kMaximumLoraAdapters> row{};
        std::copy_n(scales.begin(), std::min<std::size_t>(scales.size(), lora->adapters),
                    row.begin());
        s.steered = steers;
        // A copy from pageable memory is staged before the call returns.
        p.for_ranks([&](std::size_t r, cudaStream_t on) {
            CUDA_CHECK(cudaMemcpyAsync(
                static_cast<float*>(p.lora_scales_r.at(r).p) + slot * lora->adapters,
                row.data(), lora->adapters * sizeof(float), cudaMemcpyHostToDevice, on));
        });
    });
}

std::array<std::uint64_t, 2> Executor::lora_key(std::uint32_t slot) const {
    return (*impl_)([&](auto& p) { return p.sequences.at(slot).lora; });
}

void Executor::forward(std::uint32_t slot, Tokens input, std::uint32_t rows, std::uint32_t) {
    (*impl_)([&](auto& p) {
        p.prompting = true;
        p.step(slot, input, rows);
        p.prompting = false;
    });
}

void Executor::score(std::uint32_t slot, Tokens input, std::size_t first, const LogitRows& take) {
    score_chunks(input, std::min(kMaxLogitRows, options().prefill_chunk), {&take, first},
                 [&](Tokens part, std::uint32_t rows) {
                     forward(slot, part, rows);
                     return rows ? logits(rows) : Tensor{};
                 });
}

void Executor::forward_branches(std::uint32_t slot, Tokens input, Indices lengths) {
    (*impl_)([&](auto& p) {
        auto& s       = p.sequences.at(slot);
        const auto at = s.position;
        p.for_ranks([&](std::size_t r, cudaStream_t on) {
            p.copy_on(on, p.branch_buffers.at(r).p, s.ranks.at(r).recurrence.p,
                      s.ranks.at(r).recurrence.bytes);
        });
        // A sealed cache's kept pages, and its edge store, which each branch finds as it was.
        if (p.sealed_kv) {
            p.seal(s);
            p.copy(s.edges, p.branch_edges, s.edges.bytes);
        }
        const auto sealed = s.sealed;
        std::uint32_t row = 0;
        for (auto n : lengths) {
            p.step(slot, input.first(n), 1, row++);
            p.for_ranks([&](std::size_t r, cudaStream_t on) {
                p.copy_on(on, s.ranks.at(r).recurrence.p, p.branch_buffers.at(r).p,
                          s.ranks.at(r).recurrence.bytes);
            });
            if (p.sealed_kv) { p.copy(p.branch_edges, s.edges, s.edges.bytes); }
            s.position = at;
            s.sealed   = sealed;
            input      = input.subspan(n);
        }
    });
}

void Executor::forward_prompt_branches(std::uint32_t slot, Tokens prompt, Tokens input,
                                       Indices lengths) {
    forward(slot, prompt, 0);
    forward_branches(slot, input, lengths);
}

void Executor::forward_pieces(std::span<const Piece> pieces) {
    (*impl_)([&](auto& p) {
        std::uint32_t row = 0;
        p.prompting       = true;
        for (const auto& piece : pieces) {
            p.step(piece.sequence, piece.tokens, piece.logits ? 1 : 0, row);
            row += piece.logits;
        }
        p.prompting = false;
    });
}

void Executor::decode(Indices slots, Tokens input) {
    (*impl_)([&](auto& p) {
        p.together(slots, input, std::vector<std::uint32_t>(slots.size(), 1), false);
    });
}

Tensor Executor::logits(std::uint32_t rows) const {
    if (!rows || rows > kMaxLogitRows) {
        throw std::invalid_argument("Invalid Mistral 5 logit rows");
    }
    return (*impl_)(
        [&](auto& p) { return Tensor(p.logits.p, DType::BF16, {vocab, int(rows)}); });
}

void Executor::draft(Indices slots, Tokens anchors, std::uint32_t steps, std::span<int> drafts,
                     std::span<float> confidence) {
    (*impl_)([&](auto& p) {
        for (std::size_t i = 0; i < slots.size(); ++i) {
            p.propose(slots[i], anchors[i], int(steps), drafts.data() + i * steps,
                      confidence.data() + i * steps);
        }
    });
}

void Executor::verify(Indices slots, Tokens input, Indices widths) {
    (*impl_)([&](auto& p) {
        std::size_t rows = 0;
        for (std::size_t i = 0; i < slots.size(); ++i) {
            auto& s = p.sequences.at(slots[i]);
            if (!widths[i] || widths[i] - 1 > p.options.trail_rows - rows) {
                throw std::logic_error("Mistral 5 verification exceeds the round capacity");
            }
            s.proposed  = widths[i];
            s.trail_row = rows;
            rows += widths[i] - 1;
        }
        p.together(slots, input, widths, true);
    });
}

void Executor::commit(Indices slots, Indices kept) {
    (*impl_)([&](auto& p) {
        for (std::size_t i = 0; i < slots.size(); ++i) {
            auto& s                  = p.sequences.at(slots[i]);
            const auto width         = s.proposed;
            const std::uint32_t base = s.position - width, end = base + kept[i];
            // A banned word's hold that begins inside the kept tokens: the state after its first
            // `*at - base` of them.
            const auto at       = std::exchange(s.hold_wanted, std::nullopt);
            const bool inside   = at && *at > base && *at <= end;
            const bool midround = inside && *at < end;
            if (midround) {
                const std::size_t row = s.trail_row + (*at - base - 1);
                p.for_ranks([&](std::size_t r, cudaStream_t on) {
                    p.copy_on(on, s.ranks.at(r).held.p, p.verification_trails.at(r).p,
                              s.ranks.at(r).held.bytes, row * p.recurrence_bytes(r));
                });
                // The edge store's rows before the hold are those it has now.
                if (p.sealed_kv) { p.copy(s.edges, s.held_edges); }
                s.held_at = *at;
            }
            if (kept[i] < width) {
                if (!kept[i]) { throw std::logic_error("A Mistral 5 round keeps its first token"); }
                s.position = end;
                const std::size_t row = s.trail_row + (kept[i] - 1);
                p.for_ranks([&](std::size_t r, cudaStream_t on) {
                    p.copy_on(on, s.ranks.at(r).recurrence.p, p.verification_trails.at(r).p,
                              s.ranks.at(r).recurrence.bytes, row * p.recurrence_bytes(r));
                });
            }
            if (inside && !midround) { p.keep(s); }
            s.proposed = 0;
        }
    });
}

void Executor::hold(std::uint32_t slot, std::uint32_t at) {
    (*impl_)([&](auto& p) {
        auto& s = p.sequences.at(slot);
        s.held_at.reset();
        s.hold_wanted.reset();
        if (!s.ranks.at(0).held.p) { return; }
        if (!s.proposed) {
            if (at == s.position) { p.keep(s); }
        } else if (at > s.position - s.proposed && at <= s.position) {
            s.hold_wanted = at;
        }
    });
}

bool Executor::rewind(std::uint32_t slot, std::uint32_t n) {
    if (n == 0) { return true; }
    return (*impl_)([&](auto& p) {
        auto& s = p.sequences.at(slot);
        if (!s.held_at || n > s.position || s.position - n != *s.held_at) { return false; }
        p.for_ranks([&](std::size_t r, cudaStream_t on) {
            p.copy_on(on, s.ranks.at(r).recurrence.p, s.ranks.at(r).held.p,
                      s.ranks.at(r).recurrence.bytes);
        });
        if (p.sealed_kv) {
            // Pages below the hold's hold only rows before it; the hold's page is in the edge
            // store it began with.
            p.copy(s.held_edges, s.edges);
            s.sealed = std::min(s.sealed, *s.held_at / std::uint32_t(kPagedKVPageSize));
        }
        s.position = *s.held_at;
        s.proposed = 0;
        return true;
    });
}

std::uint32_t Executor::rewind_reach(std::uint32_t slot, std::uint32_t position) const {
    return (*impl_)([&](auto& p) -> std::uint32_t {
        const auto& s = p.sequences.at(slot);
        // hold() keeps the state wherever the sequence stands when a hold begins, so a hold may
        // begin at its position or later; an earlier one only where hold() kept it.
        const bool keeps = s.ranks.at(0).held.p != nullptr && (position >= s.position ||
                                                   s.held_at == position ||
                                                   s.hold_wanted == position);
        return keeps ? p.options.max_context : 0;
    });
}


void Executor::snapshot(std::uint32_t slot, Snapshot& at) {
    (*impl_)([&](auto& p) {
        auto& s     = p.sequences.at(slot);
        at.position = s.position;
        at.lora     = s.lora;
        p.for_ranks([&](std::size_t r, cudaStream_t on) {
            p.copy_on(on, s.ranks.at(r).checkpoint.p, s.ranks.at(r).recurrence.p,
                      s.ranks.at(r).recurrence.bytes);
        });
        if (p.sealed_kv) {
            p.copy(s.edges, s.checkpoint_edges);
            s.checkpoint_sealed = s.sealed;
        }
    });
}

void Executor::restore(std::uint32_t slot, const Snapshot& at) {
    (*impl_)([&](auto& p) {
        auto& s = p.sequences.at(slot);
        p.for_ranks([&](std::size_t r, cudaStream_t on) {
            p.copy_on(on, s.ranks.at(r).recurrence.p, s.ranks.at(r).checkpoint.p,
                      s.ranks.at(r).recurrence.bytes);
        });
        if (p.sealed_kv) {
            // Pages below the checkpoint's position hold its rows: those it had sealed, and those
            // the sequence sealed since.
            p.copy(s.checkpoint_edges, s.edges);
            s.sealed = std::max(s.checkpoint_sealed,
                                std::min(s.sealed, at.position / std::uint32_t(kPagedKVPageSize)));
        }
        s.position = at.position;
        s.lora     = at.lora;
        p.image_floors.lower(slot, at.position);
    });
}

std::uint64_t Executor::image_bytes(std::uint32_t at) const {
    return (*impl_)([&](auto& p) -> std::uint64_t {
        return p.total_recurrence_bytes() + p.position_bytes() * at + p.edge_bytes();
    });
}

std::uint64_t Executor::image_stable_bytes(std::uint32_t position) const {
    return (*impl_)([&](auto& p) -> std::uint64_t {
        return p.position_bytes() * p.image_blocks(position) * kImageBlockTokens;
    });
}

std::uint32_t Executor::take_image_floor(std::uint32_t slot) {
    return (*impl_)([&](auto& p) { return p.image_floors.take(slot); });
}

Snapshot Executor::save_image(std::uint32_t slot, const Snapshot* at,
                              std::span<std::byte* const> pages, std::size_t page_bytes,
                              std::size_t first) {
    return (*impl_)([&](auto& p) {
        auto& s = p.sequences.at(slot);
        auto n  = at ? at->position : s.position;
        // An image holds a sealed cache's pages below its position sealed.
        if (!at) {
            p.seal(s);
        } else if (p.sealed_kv) {
            p.seal(s, std::max(s.sealed, s.checkpoint_sealed), n, s.checkpoint_edges);
            s.checkpoint_sealed = std::max(s.checkpoint_sealed, n / std::uint32_t(kPagedKVPageSize));
        }
        p.image(s, n, at != nullptr, pages, page_bytes, false, first);
        return Snapshot{n, at ? at->lora : s.lora};
    });
}

void Executor::load_image(std::uint32_t slot, const Snapshot& at, std::span<std::byte* const> pages,
                          std::size_t page_bytes) {
    (*impl_)([&](auto& p) {
        auto& s = p.sequences.at(slot);
        p.back(s, at.position);
        p.image(s, at.position, false, pages, page_bytes, true);
        s.position = at.position;
        s.sealed   = at.position / std::uint32_t(kPagedKVPageSize);
        s.lora     = at.lora;
        p.image_floors.loaded(slot);
        s.held_at.reset();
        s.hold_wanted.reset();
    });
}

} // namespace ninfer::models::mistral5
