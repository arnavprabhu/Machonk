#pragma once

#include "machonk/format.h"
#include "machonk/kernel_abi.h"

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef __OBJC__
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#endif

namespace machonk {

// ---------------------------------------------------------------------------
// Memory accounting
// ---------------------------------------------------------------------------
// Returns [device currentAllocatedSize] + task_vm_info.phys_footprint.
uint64_t getPeakWiredGpuMemoryBytes(id<MTLDevice> device);

// ---------------------------------------------------------------------------
// .mchk zero-copy model loader
// ---------------------------------------------------------------------------
struct MchkSlabMap {
    void* cpu_base = nullptr;      // mmap pointer for this slab
    uint64_t file_offset = 0;
    uint64_t byte_size = 0;
    uint32_t slab_id = 0;
#ifdef __OBJC__
    id<MTLBuffer> buffer = nil;    // newBufferWithBytesNoCopy over mmap
#endif
};

class MchkModel {
public:
    MchkModel() = default;
    ~MchkModel();
    MchkModel(const MchkModel&) = delete;
    MchkModel& operator=(const MchkModel&) = delete;

#ifdef __OBJC__
    // Maps the whole file read-only with mmap, validates the header / slab
    // descriptors / tensor table, wraps each slab in a zero-copy shared
    // MTLBuffer and adds every slab allocation to `residency_set` (caller
    // commits the residency set once all engine buffers have been added).
    // Returns false with *err set on any validation failure.
    bool load(const std::string& path, id<MTLDevice> device,
              id<MTLResidencySet> residency_set, std::string* err);
    // Loads ONLY non-routed-expert tensors into a compact MTLBuffer (~5 GB) via
    // pread (never mmaps the full .mchk file) for SSD-offloaded MoE execution.
    bool load_dense_only(const std::string& path, id<MTLDevice> device,
                         id<MTLResidencySet> residency_set, std::string* err);
    id<MTLBuffer> slab_buffer(uint32_t slab_id) const;
#endif

    void unload();

    const MchkTensorDesc* find(const std::string& name) const;
    const MchkTensorDesc& get(const std::string& name) const;
    bool has(const std::string& name) const { return find(name) != nullptr; }

    // CPU pointers into the mmap'd slabs (for host-side reads of small
    // metadata such as expert tables / router biases).
    const uint8_t* tensor_data(const MchkTensorDesc& d) const;
    const uint8_t* tensor_scales(const MchkTensorDesc& d) const;

    const MchkFileHeader& header() const { return header_; }
    const MchkConfig& config() const { return header_.config; }
    const std::vector<MchkSlabMap>& slabs() const { return slabs_; }
    const std::vector<MchkTensorDesc>& tensor_list() const { return tensor_order_; }
    uint64_t total_file_bytes() const { return header_.total_file_bytes; }
    uint64_t mapped_bytes() const { return mapped_bytes_; }
    const std::string& path() const { return path_; }

#ifdef __OBJC__
    id<MTLDevice> device() const { return device_; }
#endif

private:
    MchkFileHeader header_{};
    std::vector<MchkSlabMap> slabs_;
    std::unordered_map<std::string, MchkTensorDesc> tensors_;
    std::vector<MchkTensorDesc> tensor_order_;
    uint64_t mapped_bytes_ = 0;
    std::string path_;
    int fd_ = -1;
    void* map_base_ = nullptr;
    size_t map_size_ = 0;
#ifdef __OBJC__
    id<MTLDevice> device_ = nil;
#endif
};

// ---------------------------------------------------------------------------
// Runtime configuration / sampling
// ---------------------------------------------------------------------------
struct EngineConfig {
    int max_prefill_chunk = 2048;
    int max_seq_len = 131072 + 4096;
    int max_slots = 1;           // Concurrent agent slots (1..4) sharing the paged KV pool
    int max_prefix_checkpoints = 16; // LRU GDP state checkpoints shared across all slots
    int max_mtp = 6;
    int kv_page_size = 64;
    int prefill_logit_rows = 1; // rows of tail logits computed after prefill (1..8)
    bool enable_prefix_cache = false;
    std::string metallib_path;
    std::string verify_layers_dir;
    // Shortcut MoE Async SSD Offload settings (enabled when offload_experts_path is non-empty)
    std::string offload_experts_path;
    std::string offload_warm_path; // Optional MWRM frequency-ordered warm-start table
    double offload_cache_gb = 16.0;
    std::string offload_mode = "shortcut"; // "shortcut", "split", or "naive"
    int offload_io_threads = 8;
};

struct OffloadStats {
    uint64_t total_lookups = 0;
    uint64_t cache_hits = 0;
    uint64_t cache_misses = 0;
    uint64_t ssd_bytes_read = 0;
    uint64_t cache_slots = 0;
    uint64_t cache_bytes = 0;
    double io_ms_total = 0.0;
};

struct PrefixCacheStats {
    uint64_t prefix_hit_tokens = 0;
    uint64_t total_prefill_tokens = 0;
    uint64_t total_phys_pages = 0;
    uint64_t used_phys_pages = 0;
    uint64_t shared_phys_pages = 0;
    uint64_t cached_phys_pages = 0;
    uint64_t gdp_checkpoints = 0;
};

struct SampleConfig {
    float temperature = 0.0f; // 0.0 == greedy argmax
    uint64_t seed = 0xC0FFEE123456789ULL;
};

// ---------------------------------------------------------------------------
// Metal 4 inference engine for NemoChonk-Nano-95B-A7B-Preview
// ---------------------------------------------------------------------------
class Engine {
public:
    Engine();
    ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

#ifdef __OBJC__
    bool init(MchkModel* model, id<MTLDevice> device,
              id<MTLResidencySet> residency_set, const EngineConfig& cfg,
              std::string* err);

    // Resets all recurrent / KV / MTP caches to an empty sequence.
    void reset();

    // Enables/disables page-hashed 64-token prefix KV + GDP state reuse across reset()+prefill().
    void setPrefixCacheEnabled(bool enabled);
    int last_prefix_hit_tokens() const;

    // Enables/disables MTP drafter prefill (populates the MTP layer's KV /
    // indexer caches over the prompt). Must be set before prefill().
    void setMtpEnabled(bool enabled);

    // Chunked prefill of prompt tokens (chunks of cfg.max_prefill_chunk).
    // Leaves last_logits() (fp32 [vocab]) valid for the last prompt token and
    // saved_logits() [saved_logit_rows(), vocab] valid for the last
    // min(cfg.prefill_logit_rows, T) prompt tokens.
    bool prefill(const std::vector<int32_t>& token_ids, std::string* err = nullptr);

    // Single-token target decode (C = 1, M = 1). Encodes the whole 40-block
    // forward pass into ONE command buffer with zero per-layer CPU sync.
    bool decode_step(int32_t token_id, std::string* err = nullptr);

    // MTP speculative round:
    //   * `first_next_token` has already been sampled from the target logits
    //     at the current sequence position (it will occupy position seq_len).
    //   * Runs K sequential MTP drafter steps -> K draft tokens.
    //   * Runs one target verification pass with M = K + 1 tokens
    //     [first_next_token, d_1 .. d_K] in a single command buffer.
    //   * Performs exact acceptance (greedy argmax match or rejection
    //     sampling when temperature > 0), rolls back target/MTP KV cache
    //     lengths and GDP conv/ssm state snapshots to the exact accepted count.
    //   * On return `accepted_tokens` holds the committed tokens (size 1..K+1;
    //     accepted_tokens[0] == first_next_token), `accepted_drafts` is the
    //     number of accepted draft tokens (0..K), and last_logits() /
    //     last_hidden() are positioned at the last committed token so the
    //     caller can sample the next token from last_logits().
    bool decode_mtp_step(int32_t first_next_token, int K, const SampleConfig& sc,
                         std::vector<int32_t>& accepted_tokens,
                         int& accepted_drafts, std::string* err = nullptr);

    // Layer-by-layer verification dumps (.npy FP32 matching reference_runner.py)
    bool verify_layers(const std::vector<int32_t>& tokens, const std::string& dir,
                       std::string* err = nullptr);

    // Per-component GPU timing breakdown for T=1, T=4 (MTP verify), T=512 (prefill), and MTP draft.
    bool profile_breakdown(std::string* err = nullptr);

    // Vision encoder entry point: RGB float CHW input in [0,1] (or normalized
    // as provided) -> merged image embeddings [num_image_tokens, 3072] fp32.
    bool encode_image(const float* image_chw, int height, int width,
                      std::vector<float>& out_embeddings, std::string* err = nullptr);

    // Host-visible pointers (shared storage MTLBuffers) valid after the
    // corresponding prefill/decode/verify call.
    const float* last_logits() const;            // [vocab_size]
    const float* saved_logits() const;           // [saved_logit_rows(), vocab]
    int saved_logit_rows() const;
    int last_seq_len() const;
    uint64_t kv_cache_bytes() const;
    uint64_t state_bytes() const;
    // Multi-slot continuous batching API (up to cfg.max_slots concurrent agents
    // sharing the paged 1M-token KV pool and zero-copy prefix cache).
    int alloc_slot();
    void free_slot(int slot);
    int slot_seq_len(int slot) const;
    bool prefill_slot(int slot, const std::vector<int32_t>& token_ids,
                      int32_t* out_next_token = nullptr, std::string* err = nullptr);
    bool decode_batch(const std::vector<int>& active_slots,
                      const std::vector<int32_t>& token_ids,
                      std::vector<int32_t>& out_next_tokens,
                      std::string* err = nullptr);
    // Test/benchmark helper: allocates physical KV pages up to target_tokens and
    // fills them by replicating already-prefilled real KV/indexer pages of `slot`.
    bool populate_slot_kv_to(int slot, int target_tokens, std::string* err = nullptr);
    PrefixCacheStats prefix_cache_stats() const;
    void reset_prefix_cache_stats();

    OffloadStats offload_stats() const;
    void reset_offload_stats();
#endif

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace machonk
