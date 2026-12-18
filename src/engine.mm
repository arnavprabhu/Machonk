// Metal 4 inference engine for NemoChonk-Nano-95B-A7B-Preview.
//
// Binding conventions match shaders/*.metal: every kernel takes its parameter
// struct from kernel_abi.h at [[buffer(0)]] (setBytes), followed by data
// buffers in ascending index order as documented at the top of each shader
// file. Dispatch grids follow the per-kernel comments in those files.
//
// One command buffer encodes the complete 40-block forward pass per token /
// decode step (zero per-layer CPU synchronization). Chunked prefill uses one
// command buffer per <= max_prefill_chunk chunk.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "machonk/engine.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <string>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace machonk {

namespace {

constexpr uint32_t kGemmFlagFp32Out = (1u << 8); // MCHK_GEMM_FLAG_FP32_OUT

inline uint32_t ceil_div(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

inline float half_to_float(uint16_t h) {
    _Float16 f;
    std::memcpy(&f, &h, 2);
    return (float)f;
}

inline uint16_t float_to_half(float x) {
    _Float16 f = (_Float16)x;
    uint16_t h;
    std::memcpy(&h, &f, 2);
    return h;
}

uint64_t row_data_offset(const MchkTensorDesc& d, uint32_t row, uint32_t K) {
    switch (d.dtype) {
        case MCHK_F32: return (uint64_t)row * K * 4ull;
        case MCHK_F16:
        case MCHK_BF16: return (uint64_t)row * K * 2ull;
        case MCHK_INT8_BLK32: return (uint64_t)(row / 32) * (K / 32) * 1024ull;
        case MCHK_MXFP4: return (uint64_t)(row / 32) * (K / 32) * 512ull;
        case MCHK_MXFP3: return (uint64_t)(row / 32) * (K / 32) * 384ull;
        case MCHK_INT8_ROW: return (uint64_t)row * K;
        default: return 0;
    }
}

uint64_t row_scale_offset(const MchkTensorDesc& d, uint32_t row, uint32_t K) {
    switch (d.dtype) {
        case MCHK_INT8_BLK32: return (uint64_t)(row / 32) * (K / 32) * 64ull;
        case MCHK_MXFP4:
        case MCHK_MXFP3: return (uint64_t)(row / 32) * (K / 32) * 32ull;
        case MCHK_INT8_ROW:
            if (d.flags & MCHK_FLAG_PER_ROW_SCALE) return (uint64_t)row * 2ull;
            return (uint64_t)row * (K / 32) * 2ull;
        default: return 0;
    }
}

// NumPy .npy v1.0 writer for float32 arrays (row-major, C order).
bool write_npy_f32(const std::string& path, const std::vector<int64_t>& shape, const float* data,
                   size_t numel) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    std::string dict = "{'descr': '<f4', 'fortran_order': False, 'shape': (";
    for (size_t i = 0; i < shape.size(); i++) {
        dict += std::to_string(shape[i]);
        if (i + 1 < shape.size()) dict += ", ";
    }
    if (shape.size() == 1) dict += ",";
    dict += "), }";
    size_t total = 10 + dict.size() + 1;
    size_t pad = (64 - (total % 64)) % 64;
    dict.append(pad, ' ');
    dict.push_back('\n');
    const char magic[8] = {'\x93', 'N', 'U', 'M', 'P', 'Y', 1, 0};
    f.write(magic, 8);
    uint16_t hlen = (uint16_t)dict.size();
    f.write(reinterpret_cast<const char*>(&hlen), 2);
    f.write(dict.data(), (std::streamsize)dict.size());
    f.write(reinterpret_cast<const char*>(data), (std::streamsize)(numel * sizeof(float)));
    return (bool)f;
}

std::string fmt_str(const char* f, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, f);
    vsnprintf(buf, sizeof(buf), f, ap);
    va_end(ap);
    return std::string(buf);
}

struct WRef {
    const MchkTensorDesc* d = nullptr;
    uint64_t data_off = 0;
    uint64_t scale_off = 0;
    uint32_t N = 0;
    uint32_t K = 0;
    uint32_t dtype = 0;
    uint32_t flags = 0;
    int8_t lut[8] = {0};
    float lut_scale = 1.0f;
};

WRef make_wref(const MchkTensorDesc* d) {
    WRef w;
    w.d = d;
    w.data_off = d->data_offset;
    w.scale_off = d->scale_offset;
    w.N = d->shape[0];
    w.K = d->shape[1];
    w.dtype = d->dtype;
    w.flags = d->flags;
    std::memcpy(w.lut, d->lut, 8);
    w.lut_scale = d->lut_scale;
    return w;
}

WRef make_wref_slice(const MchkTensorDesc* d, uint32_t row0, uint32_t nrows) {
    WRef w = make_wref(d);
    uint32_t K = d->shape[1];
    bool tiled = (d->dtype == MCHK_INT8_BLK32 || d->dtype == MCHK_MXFP4 || d->dtype == MCHK_MXFP3);
    if (tiled && (row0 % 32 != 0 || nrows % 32 != 0)) {
        fprintf(stderr, "[engine] FATAL: tiled weight slice not 32-row aligned (%s row0=%u n=%u)\n",
                d->name, row0, nrows);
        abort();
    }
    w.data_off = d->data_offset + row_data_offset(*d, row0, K);
    w.scale_off = d->scale_offset + row_scale_offset(*d, row0, K);
    w.N = nrows;
    return w;
}

inline uint32_t sample_token_cpu(const float* logits, int32_t V, float temperature, uint64_t& rng) {
    if (temperature <= 1e-6f) {
        int32_t best = 0;
        float bv = logits[0];
        for (int32_t i = 1; i < V; i++) {
            if (logits[i] > bv) {
                bv = logits[i];
                best = i;
            }
        }
        return (uint32_t)best;
    }
    const float inv_t = 1.0f / temperature;
    float maxv = logits[0];
    for (int32_t i = 1; i < V; i++) maxv = std::max(maxv, logits[i]);
    std::vector<double> probs((size_t)V);
    double sum = 0.0;
    for (int32_t i = 0; i < V; i++) {
        double p = std::exp((double)((logits[i] - maxv) * inv_t));
        probs[(size_t)i] = p;
        sum += p;
    }
    rng ^= rng >> 12;
    rng ^= rng << 25;
    rng ^= rng >> 27;
    uint64_t rv = rng * 2685821657736338717ULL;
    double u = (double)(rv >> 11) * (1.0 / 9007199254740992.0) * sum;
    double acc = 0.0;
    for (int32_t i = 0; i < V; i++) {
        acc += probs[(size_t)i];
        if (u <= acc) return (uint32_t)i;
    }
    return (uint32_t)(V - 1);
}

// ---------------------------------------------------------------------------
// Contiguous .mexp Expert Offload Store + Global SLRU Cache + F_NOCACHE Pool
// ---------------------------------------------------------------------------
static constexpr uint32_t MEXP_MAGIC = 0x5058454Du; // 'MEXP'
static constexpr uint32_t MEXP_VERSION = 1u;
static constexpr uint32_t MEXP_MAX_LAYERS = 32u;

struct MexpHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t num_layers;
    uint32_t num_experts;
    uint32_t max_slot_bytes;
    uint32_t reserved0;
    uint64_t table_offset;
    uint64_t data_offset;
    uint64_t total_file_bytes;
    int8_t   w1_lut[MEXP_MAX_LAYERS][8];
    int8_t   w2_lut[MEXP_MAX_LAYERS][8];
    float    w1_lut_scale[MEXP_MAX_LAYERS];
    float    w2_lut_scale[MEXP_MAX_LAYERS];
    uint32_t w1_flags[MEXP_MAX_LAYERS];
    uint32_t w2_flags[MEXP_MAX_LAYERS];
};

struct MexpEntry {
    uint64_t file_offset;
    uint32_t read_bytes;
    uint32_t w1_dtype;
    uint32_t w2_dtype;
    uint32_t w1_data_rel;
    uint32_t w1_scale_rel;
    uint32_t w2_data_rel;
    uint32_t w2_scale_rel;
    uint32_t reserved;
};

struct OffloadExpertManager {
    enum Mode { kShortcut = 0, kSplit = 1, kNaive = 2 };

    bool enabled = false;
    Mode mode = kShortcut;
    int fd = -1;
    MexpHeader hdr{};
    std::vector<MexpEntry> entries; // [num_layers * num_experts]

    uint32_t num_layers = 0;
    uint32_t num_experts = 0;
    uint32_t slot_stride = 0;
    static constexpr uint32_t kMaxPools = 16u;
    uint32_t num_pools = 1; // Split cache into <= 4-8 GiB MTLBuffers to avoid M5 Metal residency cliffs!

    // Intrusive O(1) Frequency-Guarded Global SLRU per pool (75% protected, 25% probationary)
    struct SlotMeta {
        int32_t key = -1;
        int32_t prev = -1;
        int32_t next = -1;
        uint8_t seg = 0;
        uint16_t hits = 0;
        uint64_t pin_gen = 0;
    };
    struct DList {
        int32_t head = -1;
        int32_t tail = -1;
        uint32_t count = 0;
    };
    struct CachePool {
        uint32_t backing_slots = 0;
        uint32_t logical_slots = 0;
        uint32_t prot_cap = 0;
        uint32_t prob_cap = 0;
        id<MTLBuffer> b_cache = nil;
        uint8_t* cache_cpu = nullptr;
        size_t mmap_bytes = 0;
        std::vector<SlotMeta> slots;
        DList free_list{}, prob_list{}, prot_list{};
        uint64_t cur_pin_gen = 1;
        uint32_t touch_count = 0;
        uint32_t stream_cursor = 0;
    };
    CachePool pools[kMaxPools];
    std::vector<int32_t> key_to_slot; // [num_layers * num_experts] -> slot idx within pool (l % num_pools), or -1

    std::vector<id<MTLBuffer>> b_dyn_tables;
    std::vector<MchkExpertEntry*> dyn_tables_cpu;

    id<MTLSharedEvent> ev_router_done = nil;
    id<MTLSharedEvent> ev_hits_ready = nil;
    id<MTLSharedEvent> ev_experts_ready = nil;
    uint64_t next_event_val = 0; // strictly monotonic across all command buffers!
    id<MTLBuffer> b_topk_hits = nil;
    id<MTLBuffer> b_topk_misses = nil;
    id<MTLBuffer> b_split_ind_w1 = nil; // MTLDispatchThreadgroupsIndirectArguments (12B)
    id<MTLBuffer> b_split_ind_w2 = nil;
    uint32_t split_w1_gx = 32;
    uint32_t split_w2_gx = 24;

    // Persistent F_NOCACHE pread worker pool
    struct IoTask {
        uint8_t* dst = nullptr;
        uint64_t file_off = 0;
        uint32_t bytes = 0;
    };
    std::vector<IoTask> io_tasks;
    std::atomic<uint64_t> io_epoch{0};
    std::atomic<uint32_t> io_next{0};
    std::atomic<uint32_t> io_done{0};
    std::atomic<bool> io_stop{false};
    std::vector<std::thread> io_workers;

    OffloadStats stats{};

    ~OffloadExpertManager() { shutdown(); }

    void shutdown() {
        if (!io_workers.empty()) {
            io_stop.store(true, std::memory_order_release);
            io_epoch.fetch_add(1, std::memory_order_release);
            io_epoch.notify_all();
            for (auto& t : io_workers) {
                if (t.joinable()) t.join();
            }
            io_workers.clear();
        }
        if (fd >= 0) {
            close(fd);
            fd = -1;
        }
        for (uint32_t p = 0; p < kMaxPools; ++p) {
            pools[p].b_cache = nil;
            if (pools[p].cache_cpu != nullptr && pools[p].mmap_bytes > 0) {
                munmap(pools[p].cache_cpu, pools[p].mmap_bytes);
            }
            pools[p].cache_cpu = nullptr;
            pools[p].mmap_bytes = 0;
        }
        b_dyn_tables.clear();
        dyn_tables_cpu.clear();
        ev_router_done = nil;
        ev_hits_ready = nil;
        ev_experts_ready = nil;
        b_topk_hits = nil;
        b_topk_misses = nil;
        b_split_ind_w1 = nil;
        b_split_ind_w2 = nil;
        enabled = false;
    }

    id<MTLBuffer> cache_buffer_for_layer(uint32_t l) const {
        return pools[l % num_pools].b_cache;
    }

    static bool pread_exact_fd(int f, void* dst, size_t n, uint64_t off) {
        uint8_t* p = static_cast<uint8_t*>(dst);
        size_t got = 0;
        while (got < n) {
            ssize_t r = pread(f, p + got, n - got, (off_t)(off + got));
            if (r <= 0) return false;
            got += (size_t)r;
        }
        return true;
    }

    static void list_remove(CachePool& P, DList& dl, int32_t s) {
        SlotMeta& m = P.slots[(size_t)s];
        if (m.prev >= 0) P.slots[(size_t)m.prev].next = m.next;
        else dl.head = m.next;
        if (m.next >= 0) P.slots[(size_t)m.next].prev = m.prev;
        else dl.tail = m.prev;
        m.prev = m.next = -1;
        dl.count--;
    }

    static void list_push_front(CachePool& P, DList& dl, int32_t s) {
        SlotMeta& m = P.slots[(size_t)s];
        m.prev = -1;
        m.next = dl.head;
        if (dl.head >= 0) P.slots[(size_t)dl.head].prev = s;
        else dl.tail = s;
        dl.head = s;
        dl.count++;
    }

    static int32_t pop_unpinned_tail(CachePool& P, DList& dl, uint32_t freq_scan = 6u) {
        int32_t s = dl.tail;
        int32_t best = -1;
        uint16_t best_hits = 65535u;
        uint32_t seen = 0;
        while (s >= 0 && seen < freq_scan) {
            const SlotMeta& m = P.slots[(size_t)s];
            if (m.pin_gen != P.cur_pin_gen) {
                if (best < 0 || m.hits < best_hits) {
                    best = s;
                    best_hits = m.hits;
                    if (best_hits <= 1u) break;
                }
                seen++;
            }
            s = m.prev;
        }
        if (best >= 0) list_remove(P, dl, best);
        return best;
    }

    void evict_slot_mapping(CachePool& P, int32_t s) {
        int32_t old_k = P.slots[(size_t)s].key;
        if (old_k >= 0) {
            key_to_slot[(size_t)old_k] = -1;
            P.slots[(size_t)s].key = -1;
        }
    }

    int32_t alloc_slot_for_miss(CachePool& P, int32_t key) {
        int32_t s = -1;
        if (P.free_list.count > 0) {
            s = P.free_list.head;
            list_remove(P, P.free_list, s);
        } else {
            if (P.prob_list.count >= P.prob_cap && P.prob_list.count > 0) {
                s = pop_unpinned_tail(P, P.prob_list);
            }
            if (s < 0 && P.prob_list.count > 0) {
                s = pop_unpinned_tail(P, P.prob_list);
            }
            if (s < 0) {
                s = pop_unpinned_tail(P, P.prot_list);
            }
            if (s < 0) {
                fprintf(stderr, "[offload] FATAL: no unpinned cache slot available (slots=%u)\n",
                        P.backing_slots);
                abort();
            }
            evict_slot_mapping(P, s);
        }
        SlotMeta& m = P.slots[(size_t)s];
        m.key = key;
        m.hits = 1u;
        m.pin_gen = P.cur_pin_gen;
        if (P.prob_cap > 0) {
            m.seg = 1;
            list_push_front(P, P.prob_list, s);
        } else {
            m.seg = 2;
            list_push_front(P, P.prot_list, s);
        }
        key_to_slot[(size_t)key] = s;
        return s;
    }

    void touch_hit(CachePool& P, int32_t s) {
        SlotMeta& m = P.slots[(size_t)s];
        m.pin_gen = P.cur_pin_gen;
        if (m.hits < 65535u) m.hits++;
        if ((++P.touch_count & 8191u) == 0u) {
            for (auto& sm : P.slots) sm.hits >>= 1u;
        }
        if (m.seg == 2) {
            list_remove(P, P.prot_list, s);
            list_push_front(P, P.prot_list, s);
        } else if (m.seg == 1) {
            list_remove(P, P.prob_list, s);
            if (P.prot_cap > 0) {
                if (P.prot_list.count >= P.prot_cap) {
                    int32_t dem = pop_unpinned_tail(P, P.prot_list);
                    if (dem >= 0) {
                        P.slots[(size_t)dem].seg = 1;
                        list_push_front(P, P.prob_list, dem);
                    }
                }
                m.seg = 2;
                list_push_front(P, P.prot_list, s);
            } else {
                list_push_front(P, P.prob_list, s);
            }
        }
    }

    bool init(const EngineConfig& cfg, id<MTLDevice> dev, id<MTLResidencySet> rs,
              uint32_t max_t, uint32_t moe_k, uint32_t moe_inter, uint32_t moe_latent,
              std::string* err) {
        if (cfg.offload_experts_path.empty()) return true;
        fd = open(cfg.offload_experts_path.c_str(), O_RDONLY);
        if (fd < 0) {
            if (err) *err = "failed to open offload experts file: " + cfg.offload_experts_path;
            return false;
        }
        if (fcntl(fd, F_NOCACHE, 1) != 0) {
            if (err) *err = "fcntl(F_NOCACHE) failed on offload experts file";
            shutdown();
            return false;
        }
        if (!pread_exact_fd(fd, &hdr, sizeof(hdr), 0) ||
            hdr.magic != MEXP_MAGIC || hdr.version != MEXP_VERSION) {
            if (err) *err = "invalid .mexp header in " + cfg.offload_experts_path;
            shutdown();
            return false;
        }
        num_layers = hdr.num_layers;
        num_experts = hdr.num_experts;
        slot_stride = hdr.max_slot_bytes;
        split_w1_gx = ceil_div(moe_inter, 128);
        split_w2_gx = ceil_div(moe_latent, 32);
        entries.resize((size_t)num_layers * num_experts);
        if (!pread_exact_fd(fd, entries.data(), entries.size() * sizeof(MexpEntry), hdr.table_offset)) {
            if (err) *err = "failed to read .mexp entry table";
            shutdown();
            return false;
        }

        if (cfg.offload_mode == "naive") mode = kNaive;
        else if (cfg.offload_mode == "split") mode = kSplit;
        else mode = kShortcut;

        // Split cache into <= 4 GB MTLBuffers (configurable via MACHONK_POOL_MAX_GB)
        // to stay strictly below Apple M5 Metal's single-MTLBuffer residency cliff!
        double max_pool_gb = 4.0;
        if (const char* env_p = getenv("MACHONK_POOL_MAX_GB")) {
            double v = std::atof(env_p);
            if (v >= 1.0 && v <= 20.0) max_pool_gb = v;
        }
        num_pools = (cfg.offload_cache_gb > max_pool_gb)
                        ? std::min<uint32_t>(kMaxPools, (uint32_t)std::ceil(cfg.offload_cache_gb / max_pool_gb))
                        : 1u;
        uint64_t total_experts = (uint64_t)num_layers * num_experts;
        uint64_t total_want_slots = 0;
        if (cfg.offload_cache_gb > 0.0) {
            total_want_slots = (uint64_t)(cfg.offload_cache_gb * 1e9) / slot_stride;
            total_want_slots = std::min<uint64_t>(total_experts, std::max<uint64_t>(num_experts * num_pools, total_want_slots));
        }

        // Layer-proportional pool sizing: every MoE layer receives identical cache share,
        // eliminating starved 4-layer pools and wasted over-provisioned 2-layer pools!
        uint32_t layers_in_pool[kMaxPools] = {};
        for (uint32_t l = 0; l < num_layers; ++l) layers_in_pool[l % num_pools]++;
        uint32_t pool_logical[kMaxPools] = {};
        if (cfg.offload_cache_gb > 0.0) {
            uint64_t assigned = 0;
            uint32_t max_safe = (uint32_t)((21ULL * 1024 * 1024 * 1024) / slot_stride);
            for (uint32_t p = 0; p < num_pools; ++p) {
                uint64_t cap = std::min<uint64_t>((uint64_t)layers_in_pool[p] * num_experts, max_safe);
                uint64_t want = (total_want_slots * layers_in_pool[p] + num_layers / 2) / num_layers;
                pool_logical[p] = (uint32_t)std::min<uint64_t>(cap, std::max<uint64_t>(num_experts, want));
                assigned += pool_logical[p];
            }
            // Redistribute any slack (or trim rounding excess) proportionally
            while (assigned < total_want_slots) {
                bool added = false;
                for (uint32_t p = 0; p < num_pools && assigned < total_want_slots; ++p) {
                    uint32_t cap = (uint32_t)std::min<uint64_t>((uint64_t)layers_in_pool[p] * num_experts, max_safe);
                    if (pool_logical[p] < cap) {
                        pool_logical[p]++;
                        assigned++;
                        added = true;
                    }
                }
                if (!added) break;
            }
        }

        uint64_t total_logical = 0;
        uint64_t total_cache_bytes = 0;
        for (uint32_t p = 0; p < num_pools; ++p) {
            CachePool& P = pools[p];
            if (cfg.offload_cache_gb <= 0.0) {
                P.logical_slots = 0;
                P.backing_slots = std::min<uint32_t>(num_experts, std::max<uint32_t>(64u, (max_t > 8) ? num_experts : 64u));
            } else {
                P.logical_slots = pool_logical[p];
                P.backing_slots = std::max(P.logical_slots, num_experts);
            }
            uint64_t cbytes = ((uint64_t)P.backing_slots * slot_stride + 16383ULL) & ~16383ULL;
            if (getenv("MACHONK_OFFLOAD_MMAP") != nullptr) {
                void* raw = mmap(nullptr, (size_t)cbytes, PROT_READ | PROT_WRITE,
                                 MAP_PRIVATE | MAP_ANON, -1, 0);
                if (raw == MAP_FAILED) {
                    if (err) *err = fmt_str("mmap failed for expert cache pool %u (%.2f GB)", p, cbytes / 1e9);
                    shutdown();
                    return false;
                }
                P.cache_cpu = static_cast<uint8_t*>(raw);
                P.mmap_bytes = (size_t)cbytes;
                for (uint64_t off = 0; off < cbytes; off += 16384) P.cache_cpu[off] = 0;
                P.b_cache = [dev newBufferWithBytesNoCopy:raw
                                                   length:(NSUInteger)cbytes
                                                  options:(MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked)
                                              deallocator:nil];
            } else {
                P.b_cache = [dev newBufferWithLength:(NSUInteger)cbytes
                                             options:(MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked)];
                if (P.b_cache != nil) {
                    P.cache_cpu = static_cast<uint8_t*>(P.b_cache.contents);
                    P.mmap_bytes = 0;
                }
            }
            if (P.b_cache == nil) {
                if (err) *err = fmt_str("MTLBuffer alloc failed for pool %u (%.2f GB)", p, cbytes / 1e9);
                shutdown();
                return false;
            }
            [P.b_cache setLabel:[NSString stringWithFormat:@"machonk.expert_cache.%u", p]];
            if (rs != nil && getenv("MACHONK_FORCE_RESIDENCY_OFFLOAD") != nullptr) {
                [rs addAllocation:P.b_cache];
            }

            P.slots.assign(P.backing_slots, SlotMeta{});
            P.free_list = DList{};
            P.prob_list = DList{};
            P.prot_list = DList{};
            P.prot_cap = (uint32_t)(P.logical_slots * 3 / 4);
            P.prob_cap = P.logical_slots - P.prot_cap;
            for (int32_t s = (int32_t)P.backing_slots - 1; s >= 0; --s) {
                P.slots[(size_t)s].seg = 0;
                list_push_front(P, P.free_list, s);
            }
            total_logical += P.logical_slots;
            total_cache_bytes += cbytes;
        }
        key_to_slot.assign((size_t)num_layers * num_experts, -1);

        b_dyn_tables.resize(num_layers);
        dyn_tables_cpu.resize(num_layers);
        for (uint32_t l = 0; l < num_layers; ++l) {
            id<MTLBuffer> tb = [dev newBufferWithLength:(NSUInteger)num_experts * sizeof(MchkExpertEntry)
                                                options:MTLResourceStorageModeShared];
            [tb setLabel:[NSString stringWithFormat:@"machonk.dyn_table.%u", l]];
            if (rs != nil) [rs addAllocation:tb];
            std::memset(tb.contents, 0, tb.length);
            b_dyn_tables[l] = tb;
            dyn_tables_cpu[l] = static_cast<MchkExpertEntry*>(tb.contents);
        }

        ev_router_done = [dev newSharedEvent];
        ev_hits_ready = [dev newSharedEvent];
        ev_experts_ready = [dev newSharedEvent];
        b_topk_hits = [dev newBufferWithLength:(NSUInteger)max_t * moe_k * 4 options:MTLResourceStorageModeShared];
        b_topk_misses = [dev newBufferWithLength:(NSUInteger)max_t * moe_k * 4 options:MTLResourceStorageModeShared];
        b_split_ind_w1 = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
        b_split_ind_w2 = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
        if (rs != nil) {
            [rs addAllocation:b_topk_hits];
            [rs addAllocation:b_topk_misses];
            [rs addAllocation:b_split_ind_w1];
            [rs addAllocation:b_split_ind_w2];
        }

        int nthreads = std::max(1, std::min(16, cfg.offload_io_threads));
        io_stop.store(false, std::memory_order_relaxed);
        io_epoch.store(0, std::memory_order_relaxed);
        io_workers.reserve((size_t)nthreads);
        for (int t = 0; t < nthreads; ++t) {
            io_workers.emplace_back([this]() {
                uint64_t seen = 0;
                while (true) {
                    io_epoch.wait(seen, std::memory_order_acquire);
                    seen = io_epoch.load(std::memory_order_acquire);
                    if (io_stop.load(std::memory_order_relaxed)) return;
                    const uint32_t total = (uint32_t)io_tasks.size();
                    while (true) {
                        uint32_t idx = io_next.fetch_add(1, std::memory_order_relaxed);
                        if (idx >= total) break;
                        const IoTask& task = io_tasks[idx];
                        pread_exact_fd(fd, task.dst, task.bytes, task.file_off);
                        if (io_done.fetch_add(1, std::memory_order_release) + 1 == total) {
                            io_done.notify_one();
                        }
                    }
                }
            });
        }

        stats = OffloadStats{};
        stats.cache_slots = total_logical;
        stats.cache_bytes = total_cache_bytes;
        enabled = true;

        // Optional MWRM calibration frequency warm-start: pre-populate top-K hottest experts per layer!
        if (!cfg.offload_warm_path.empty() && total_logical > 0) {
            warm_load_from_table(cfg.offload_warm_path);
        }
        return true;
    }

    void warm_load_from_table(const std::string& path) {
        int wfd = open(path.c_str(), O_RDONLY);
        if (wfd < 0) {
            fprintf(stderr, "[offload] warning: could not open warm table %s\n", path.c_str());
            return;
        }
        struct WarmHdr {
            char magic[4];
            uint32_t nl;
            uint32_t ne;
        } wh{};
        if (!pread_exact_fd(wfd, &wh, sizeof(wh), 0) ||
            std::memcmp(wh.magic, "MWRM", 4) != 0 ||
            wh.nl != num_layers || wh.ne != num_experts) {
            fprintf(stderr, "[offload] warning: invalid MWRM warm table %s\n", path.c_str());
            close(wfd);
            return;
        }
        std::vector<uint16_t> order((size_t)num_layers * num_experts);
        bool ok = pread_exact_fd(wfd, order.data(), order.size() * sizeof(uint16_t), sizeof(wh));
        close(wfd);
        if (!ok) return;

        using namespace std::chrono;
        auto t0 = steady_clock::now();
        io_tasks.clear();
        uint64_t total_bytes = 0;

        // Round-robin by rank r=0..num_experts-1 so every layer fills top-ranked experts equally!
        for (uint32_t r = 0; r < num_experts; ++r) {
            for (uint32_t l = 0; l < num_layers; ++l) {
                CachePool& P = pools[l % num_pools];
                if (P.free_list.count <= 8u) continue; // Keep small free headroom
                uint16_t eid = order[(size_t)l * num_experts + r];
                if (eid >= num_experts) continue;
                int32_t key = (int32_t)(l * num_experts + eid);
                if (key_to_slot[(size_t)key] >= 0) continue;

                int32_t s = P.free_list.head;
                list_remove(P, P.free_list, s);
                SlotMeta& m = P.slots[(size_t)s];
                m.key = key;
                m.pin_gen = 0;
                // Place top-ranked experts into protected segment with prior hit weight
                if (P.prot_list.count < P.prot_cap) {
                    m.seg = 2;
                    m.hits = (r < 128u) ? 8u : 4u;
                    list_push_front(P, P.prot_list, s);
                } else {
                    m.seg = 1;
                    m.hits = 2u;
                    list_push_front(P, P.prob_list, s);
                }
                key_to_slot[(size_t)key] = s;

                const MexpEntry& me = entries[(size_t)key];
                uint64_t slot_off = (uint64_t)s * slot_stride;
                io_tasks.push_back({P.cache_cpu + slot_off, me.file_offset, me.read_bytes});
                total_bytes += me.read_bytes;

                MchkExpertEntry& de = dyn_tables_cpu[l][(size_t)eid];
                de.w1_dtype = me.w1_dtype;
                de.w2_dtype = me.w2_dtype;
                de.w1_data_offset = slot_off + me.w1_data_rel;
                de.w1_scale_offset = slot_off + me.w1_scale_rel;
                de.w2_data_offset = slot_off + me.w2_data_rel;
                de.w2_scale_offset = slot_off + me.w2_scale_rel;
            }
        }
        if (!io_tasks.empty()) {
            const uint32_t total = (uint32_t)io_tasks.size();
            io_next.store(0, std::memory_order_relaxed);
            io_done.store(0, std::memory_order_relaxed);
            io_epoch.fetch_add(1, std::memory_order_release);
            io_epoch.notify_all();
            while (true) {
                uint32_t idx = io_next.fetch_add(1, std::memory_order_relaxed);
                if (idx >= total) break;
                const IoTask& task = io_tasks[idx];
                pread_exact_fd(fd, task.dst, task.bytes, task.file_off);
                if (io_done.fetch_add(1, std::memory_order_release) + 1 == total) {
                    io_done.notify_one();
                }
            }
            while (true) {
                uint32_t d = io_done.load(std::memory_order_acquire);
                if (d >= total) break;
                io_done.wait(d, std::memory_order_acquire);
            }
            double ms = duration<double, std::milli>(steady_clock::now() - t0).count();
            fprintf(stderr, "[offload] warm-loaded %u experts (%.2f GB) in %.1f ms (%.2f GB/s)\n",
                    total, total_bytes / 1e9, ms, (total_bytes / 1e9) / (ms / 1e3));
        }
    }

    template <typename OnHitsReady = void (*)()>
    void handle_block(uint32_t moe_layer, uint32_t T, uint32_t moe_k, bool split_pass,
                      uint64_t sig_val, const int32_t* topk_ids_cpu,
                      OnHitsReady on_hits_ready = nullptr) {
        CachePool& P = pools[moe_layer % num_pools];
        P.cur_pin_gen++;
        const uint32_t total_refs = T * moe_k;
        int32_t* hits_out = split_pass ? static_cast<int32_t*>(b_topk_hits.contents) : nullptr;
        int32_t* misses_out = split_pass ? static_cast<int32_t*>(b_topk_misses.contents) : nullptr;

        uint8_t seen_e[512];
        std::memset(seen_e, 0, sizeof(seen_e));
        int32_t uniq_e[512];
        uint32_t n_uniq = 0;
        for (uint32_t i = 0; i < total_refs; ++i) {
            int32_t eid = topk_ids_cpu[i];
            if (eid >= 0 && eid < (int32_t)num_experts && !seen_e[eid]) {
                seen_e[eid] = 1;
                uniq_e[n_uniq++] = eid;
            }
        }

        uint8_t is_hit[512];
        std::memset(is_hit, 0, sizeof(is_hit));
        io_tasks.clear();
        struct PendingMiss {
            int32_t eid;
            int32_t slot;
        };
        PendingMiss misses[512];
        uint32_t n_miss = 0;

        if (P.logical_slots == 0) {
            for (uint32_t u = 0; u < n_uniq; ++u) {
                int32_t eid = uniq_e[u];
                int32_t slot = (int32_t)(P.stream_cursor % P.backing_slots);
                P.stream_cursor++;
                misses[n_miss++] = {eid, slot};
            }
            stats.total_lookups += n_uniq;
            stats.cache_misses += n_uniq;
        } else {
            for (uint32_t u = 0; u < n_uniq; ++u) {
                int32_t eid = uniq_e[u];
                int32_t key = (int32_t)(moe_layer * num_experts + (uint32_t)eid);
                int32_t s = key_to_slot[(size_t)key];
                if (s >= 0) {
                    touch_hit(P, s);
                    is_hit[eid] = 1;
                    stats.cache_hits++;
                }
            }
            if (split_pass) {
                for (uint32_t i = 0; i < total_refs; ++i) {
                    int32_t eid = topk_ids_cpu[i];
                    if (eid >= 0 && is_hit[eid]) {
                        hits_out[i] = eid;
                        misses_out[i] = -2;
                    } else {
                        hits_out[i] = -1;
                        misses_out[i] = eid;
                    }
                }
                if constexpr (std::is_same_v<OnHitsReady, void (*)()>) {
                    if (on_hits_ready) on_hits_ready();
                    else ev_hits_ready.signaledValue = sig_val;
                } else {
                    on_hits_ready();
                }
            }
            for (uint32_t u = 0; u < n_uniq; ++u) {
                int32_t eid = uniq_e[u];
                if (is_hit[eid]) continue;
                int32_t key = (int32_t)(moe_layer * num_experts + (uint32_t)eid);
                int32_t s = alloc_slot_for_miss(P, key);
                misses[n_miss++] = {eid, s};
                stats.cache_misses++;
            }
            stats.total_lookups += n_uniq;
        }

        if (P.logical_slots == 0 && split_pass) {
            for (uint32_t i = 0; i < total_refs; ++i) {
                hits_out[i] = -1;
                misses_out[i] = topk_ids_cpu[i];
            }
            if constexpr (std::is_same_v<OnHitsReady, void (*)()>) {
                if (on_hits_ready) on_hits_ready();
                else ev_hits_ready.signaledValue = sig_val;
            } else {
                on_hits_ready();
            }
        }

        // Write indirect dispatch counts for split mode: 0 threadgroups when n_miss == 0!
        if (split_pass) {
            uint32_t* ind1 = static_cast<uint32_t*>(b_split_ind_w1.contents);
            uint32_t* ind2 = static_cast<uint32_t*>(b_split_ind_w2.contents);
            if (n_miss == 0) {
                ind1[0] = ind1[1] = ind1[2] = 0;
                ind2[0] = ind2[1] = ind2[2] = 0;
            } else {
                ind1[0] = split_w1_gx; ind1[1] = T * moe_k; ind1[2] = 1;
                ind2[0] = split_w2_gx; ind2[1] = T * moe_k; ind2[2] = 1;
            }
        }

        if (n_miss > 0) {
            using namespace std::chrono;
            auto t0 = steady_clock::now();
            uint64_t bytes_this_blk = 0;
            MchkExpertEntry* tbl = dyn_tables_cpu[moe_layer];
            for (uint32_t i = 0; i < n_miss; ++i) {
                int32_t eid = misses[i].eid;
                int32_t slot = misses[i].slot;
                const MexpEntry& me = entries[(size_t)moe_layer * num_experts + (uint32_t)eid];
                uint64_t slot_off = (uint64_t)slot * slot_stride;
                io_tasks.push_back({P.cache_cpu + slot_off, me.file_offset, me.read_bytes});
                bytes_this_blk += me.read_bytes;

                MchkExpertEntry& de = tbl[(size_t)eid];
                de.w1_dtype = me.w1_dtype;
                de.w2_dtype = me.w2_dtype;
                de.w1_data_offset = slot_off + me.w1_data_rel;
                de.w1_scale_offset = slot_off + me.w1_scale_rel;
                de.w2_data_offset = slot_off + me.w2_data_rel;
                de.w2_scale_offset = slot_off + me.w2_scale_rel;
            }
            if (n_miss == 1u) {
                // Direct single-miss pread: zero thread-pool wakeup/futex latency!
                const IoTask& task = io_tasks[0];
                pread_exact_fd(fd, task.dst, task.bytes, task.file_off);
            } else {
                io_next.store(0, std::memory_order_relaxed);
                io_done.store(0, std::memory_order_relaxed);
                io_epoch.fetch_add(1, std::memory_order_release);
                io_epoch.notify_all();
                while (true) {
                    uint32_t idx = io_next.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= n_miss) break;
                    const IoTask& task = io_tasks[idx];
                    pread_exact_fd(fd, task.dst, task.bytes, task.file_off);
                    if (io_done.fetch_add(1, std::memory_order_release) + 1 == n_miss) {
                        io_done.notify_one();
                    }
                }
                while (true) {
                    uint32_t d = io_done.load(std::memory_order_acquire);
                    if (d >= n_miss) break;
                    io_done.wait(d, std::memory_order_acquire);
                }
            }
            double io_ms = duration<double, std::milli>(steady_clock::now() - t0).count();
            stats.ssd_bytes_read += bytes_this_blk;
            stats.io_ms_total += io_ms;
        }
        ev_experts_ready.signaledValue = sig_val;
    }
};

} // namespace

// ---------------------------------------------------------------------------
// Engine::Impl
// ---------------------------------------------------------------------------
struct Engine::Impl {
    MchkModel* model = nullptr;
    EngineConfig cfg;
    MchkConfig mc{};

    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLResidencySet> residency = nil;
    id<MTLLibrary> library = nil;
    std::unordered_map<std::string, id<MTLComputePipelineState>> pipes;
    std::string active_pipe_key;
    id<MTLComputePipelineState> active_pipe = nil;

    uint32_t D = 0, V = 0, S = 0, C = 0, MVR = 0, MAX_SEQ = 0, PAGE = 64;
    uint32_t gdp_H = 0, gdp_dk = 0, gdp_dv = 0, gdp_R = 0, gdp_K = 4;
    uint32_t gdp_qdim = 0, gdp_kdim = 0, gdp_vdim = 0, gdp_gdim = 0, gdp_conv_dim = 0,
             gdp_qkv_dim = 0, gdp_db_dim = 0;
    uint32_t dsa_H = 0, dsa_d = 0, dsa_Hidx = 0, dsa_didx = 0, dsa_topk = 0, dsa_wqkv_dim = 0;
    uint32_t moe_E = 0, moe_K = 0, moe_inter = 0, moe_latent = 0;

    const MchkTensorDesc* tok_emb = nullptr;
    const MchkTensorDesc* wide_readout = nullptr;
    const MchkTensorDesc* norm_w = nullptr;
    const MchkTensorDesc* out_weight = nullptr;

    struct DsaWeights {
        const MchkTensorDesc* wqkv = nullptr;
        const MchkTensorDesc* wo = nullptr;
        const MchkTensorDesc* qnorm_w = nullptr;
        const MchkTensorDesc* qnorm_b = nullptr;
        const MchkTensorDesc* wq_b = nullptr;
        const MchkTensorDesc* wk = nullptr;
        const MchkTensorDesc* wproj = nullptr;
        const MchkTensorDesc* knorm_w = nullptr;
        const MchkTensorDesc* knorm_b = nullptr;
    };
    struct MoeWeights {
        const MchkTensorDesc* shortcut_norm = nullptr;
        const MchkTensorDesc* gate = nullptr;
        const MchkTensorDesc* biases = nullptr;
        const MchkTensorDesc* down = nullptr;
        const MchkTensorDesc* up = nullptr;
        const MchkTensorDesc* expert_norm = nullptr;
        const MchkTensorDesc* shared_w1 = nullptr;
        const MchkTensorDesc* shared_w2 = nullptr;
        const MchkTensorDesc* table = nullptr;
        const MchkTensorDesc* w1_blob = nullptr;
        const MchkTensorDesc* w2_blob = nullptr;
    };
    struct BlockWeights {
        uint8_t mixer_type = 0;
        uint8_t ffn_type = 0;
        const MchkTensorDesc* attn_norm = nullptr;
        const MchkTensorDesc* attn_read = nullptr;
        const MchkTensorDesc* attn_write = nullptr;
        const MchkTensorDesc* attn_ret = nullptr;
        const MchkTensorDesc* shortcut_read = nullptr;
        const MchkTensorDesc* shortcut_norm = nullptr;
        const MchkTensorDesc* ffn_norm = nullptr;
        const MchkTensorDesc* ffn_read = nullptr;
        const MchkTensorDesc* ffn_write = nullptr;
        const MchkTensorDesc* ffn_ret = nullptr;
        const MchkTensorDesc* gdp_wqkv_gate = nullptr;
        const MchkTensorDesc* gdp_w_decay_beta = nullptr;
        const MchkTensorDesc* gdp_conv = nullptr;
        const MchkTensorDesc* gdp_A_log = nullptr;
        const MchkTensorDesc* gdp_dt_bias = nullptr;
        const MchkTensorDesc* gdp_o_norm = nullptr;
        const MchkTensorDesc* gdp_wo = nullptr;
        DsaWeights dsa;
        const MchkTensorDesc* ffn_w1 = nullptr;
        const MchkTensorDesc* ffn_w2 = nullptr;
        MoeWeights moe;
    };
    struct MtpWeights {
        const MchkTensorDesc* norm_e = nullptr;
        const MchkTensorDesc* norm_h = nullptr;
        const MchkTensorDesc* norm = nullptr;
        const MchkTensorDesc* linear = nullptr;
        const MchkTensorDesc* attn_norm = nullptr;
        const MchkTensorDesc* ffn_norm = nullptr;
        DsaWeights dsa;
        MoeWeights moe;
    };

    std::vector<BlockWeights> blocks;
    MtpWeights mtp;

    struct GdpState {
        int block = -1;
        id<MTLBuffer> conv_state = nil; // fp16 [2][conv_dim][3]
        id<MTLBuffer> ssm_state = nil;  // fp32 [H][dv][dk]
        id<MTLBuffer> ssm_snap = nil;   // fp32 [MVR][H][dv][dk]
        id<MTLBuffer> raw_qkv = nil;    // fp16 [MVR][conv_dim]
    };
    struct DsaState {
        int block = -1;
        bool is_mtp = false;
        id<MTLBuffer> k_cache = nil;     // int8 [MAX_SEQ][256] (or fp16 if !use_int8_kv)
        id<MTLBuffer> v_cache = nil;     // int8 [MAX_SEQ][256] (or fp16 if !use_int8_kv)
        id<MTLBuffer> k_scales = nil;    // fp16 [MAX_SEQ][8] (when use_int8_kv)
        id<MTLBuffer> v_scales = nil;    // fp16 [MAX_SEQ][8] (when use_int8_kv)
        id<MTLBuffer> k_idx_cache = nil; // fp16 [MAX_SEQ][dsa_didx]
    };
    bool use_int8_kv = false;
    std::vector<GdpState> gdp_states;
    std::vector<DsaState> dsa_states;
    std::vector<int> block_to_gdp;
    std::vector<int> block_to_dsa;
    int mtp_dsa_index = -1;

    id<MTLBuffer> b_streams[2] = {nil, nil};
    id<MTLBuffer> b_embed = nil;
    id<MTLBuffer> b_x_mixer = nil;
    id<MTLBuffer> b_x_shortcut = nil;
    id<MTLBuffer> b_x_ffn = nil;
    id<MTLBuffer> b_mixer_out = nil;
    id<MTLBuffer> b_ffn_out = nil;
    id<MTLBuffer> b_shared_out = nil;
    id<MTLBuffer> b_routed_out = nil;
    id<MTLBuffer> b_zero = nil;

    id<MTLBuffer> b_gdp_qkv = nil;
    id<MTLBuffer> b_gdp_conv = nil;
    id<MTLBuffer> b_gdp_gate = nil;
    id<MTLBuffer> b_gdp_decay_beta = nil;
    id<MTLBuffer> b_gdp_y = nil;
    id<MTLBuffer> b_gdp_o_in = nil;
    id<MTLBuffer> b_gdp_prep = nil;

    id<MTLBuffer> b_dsa_qkv = nil;
    id<MTLBuffer> b_dsa_ln_x = nil;
    id<MTLBuffer> b_dsa_q_idx = nil;
    id<MTLBuffer> b_dsa_k_idx = nil;
    id<MTLBuffer> b_dsa_w_idx = nil;
    id<MTLBuffer> b_dsa_attn_out = nil;
    id<MTLBuffer> b_dsa_topk = nil;
    id<MTLBuffer> b_dsa_idx_scores = nil;
    id<MTLBuffer> b_dsa_radix_hist = nil;
    id<MTLBuffer> b_dsa_radix_meta = nil;
    size_t dsa_idx_scores_cap = 0;
    id<MTLBuffer> b_dsa_split_out = nil;
    id<MTLBuffer> b_dsa_split_m = nil;
    id<MTLBuffer> b_dsa_split_l = nil;
    id<MTLBuffer> b_k_tmp = nil;
    id<MTLBuffer> b_v_tmp = nil;
    id<MTLBuffer> b_lin_act_i8 = nil;
    id<MTLBuffer> b_lin_act_sc = nil;
    size_t lin_act_cap = 0;

    id<MTLBuffer> b_dense_inter = nil;
    id<MTLBuffer> b_shared_inter = nil;
    id<MTLBuffer> b_expert_inter = nil;
    id<MTLBuffer> b_expert_slot_out = nil;
    id<MTLBuffer> b_router_logits = nil;
    id<MTLBuffer> b_topk_ids = nil;
    id<MTLBuffer> b_topk_weights = nil;
    id<MTLBuffer> b_latent = nil;
    id<MTLBuffer> b_routed_latent = nil;
    id<MTLBuffer> b_routed_norm = nil;
    id<MTLBuffer> b_moe_offsets = nil;
    id<MTLBuffer> b_moe_tiles = nil;
    id<MTLBuffer> b_moe_indirect_w1 = nil;
    id<MTLBuffer> b_moe_indirect_w2 = nil;
    id<MTLBuffer> b_moe_sorted_tok = nil;
    id<MTLBuffer> b_moe_sorted_slot = nil;
    id<MTLBuffer> b_moe_sorted_wt = nil;
    id<MTLBuffer> b_moe_act_i8 = nil;
    id<MTLBuffer> b_moe_act_sc = nil;

    id<MTLBuffer> b_final_read = nil;
    id<MTLBuffer> b_target_hidden = nil;
    id<MTLBuffer> b_logits_tail = nil;
    id<MTLBuffer> b_logits_verify = nil;
    id<MTLBuffer> b_logits_last = nil;
    id<MTLBuffer> b_prev_hidden = nil;
    id<MTLBuffer> b_mtp_e_norm = nil;
    id<MTLBuffer> b_mtp_h_norm = nil;
    id<MTLBuffer> b_mtp_concat = nil;
    id<MTLBuffer> b_mtp_out_f16 = nil;
    id<MTLBuffer> b_tail_store = nil;    // fp16 [8][D] last hidden rows of previous prefill chunk
    id<MTLBuffer> b_logit_inputs = nil;  // fp16 [8][D] assembled tail rows for lm_head
    id<MTLBuffer> b_ids = nil;
    id<MTLBuffer> b_ids_shift = nil;
    id<MTLBuffer> b_argmax_val = nil;
    id<MTLBuffer> b_argmax_idx = nil;
    id<MTLBuffer> b_verify_top1 = nil;
    id<MTLBuffer> b_pending_mtp_hidden = nil;
    id<MTLBuffer> b_mtp_fill_id = nil;
    id<MTLBuffer> b_route_trace = nil;
    FILE* route_trace_fp = nullptr;
    uint32_t route_trace_layers = 0;
    OffloadExpertManager offload;
    uint32_t mtp_moe_layer_idx = 28;

    uint32_t MAX_SLOTS = 1;
    uint32_t num_phys_pages = 0;
    uint32_t pt_stride = 0;
    id<MTLBuffer> b_page_table = nil;  // [MAX_SLOTS, pt_stride] int32_t
    id<MTLBuffer> b_batch_slots = nil; // [8] uint32_t
    id<MTLBuffer> b_batch_pos = nil;   // [8] uint32_t

    // Shared Content-Addressed Paged 1M-Token KV Pool (LRU eviction + zero-copy sharing!)
    struct PagedKvPool {
        uint32_t num_pages = 0;
        std::vector<uint32_t> refcount;
        std::vector<uint64_t> page_hash;
        std::vector<int32_t> lru_prev;
        std::vector<int32_t> lru_next;
        std::vector<uint8_t> in_lru;
        int32_t lru_head = -1;
        int32_t lru_tail = -1;
        std::vector<uint32_t> free_pages;
        std::unordered_map<uint64_t, uint32_t> hash_to_page;

        void init(uint32_t n) {
            num_pages = n;
            refcount.assign(n, 0);
            page_hash.assign(n, 0);
            lru_prev.assign(n, -1);
            lru_next.assign(n, -1);
            in_lru.assign(n, 0);
            lru_head = lru_tail = -1;
            hash_to_page.clear();
            free_pages.clear();
            free_pages.reserve(n);
            for (int64_t i = (int64_t)n - 1; i >= 0; --i) free_pages.push_back((uint32_t)i);
        }

        void lru_remove(int32_t p) {
            if (!in_lru[(size_t)p]) return;
            int32_t pr = lru_prev[(size_t)p];
            int32_t nx = lru_next[(size_t)p];
            if (pr >= 0) lru_next[(size_t)pr] = nx; else lru_head = nx;
            if (nx >= 0) lru_prev[(size_t)nx] = pr; else lru_tail = pr;
            lru_prev[(size_t)p] = lru_next[(size_t)p] = -1;
            in_lru[(size_t)p] = 0;
        }

        void lru_push_front(int32_t p) {
            if (in_lru[(size_t)p]) lru_remove(p);
            lru_prev[(size_t)p] = -1;
            lru_next[(size_t)p] = lru_head;
            if (lru_head >= 0) lru_prev[(size_t)lru_head] = p; else lru_tail = p;
            lru_head = p;
            in_lru[(size_t)p] = 1;
        }

        int32_t alloc_page() {
            uint32_t p = 0;
            if (!free_pages.empty()) {
                p = free_pages.back();
                free_pages.pop_back();
            } else if (lru_tail >= 0) {
                p = (uint32_t)lru_tail;
                lru_remove((int32_t)p);
                uint64_t old_h = page_hash[(size_t)p];
                if (old_h != 0) {
                    auto it = hash_to_page.find(old_h);
                    if (it != hash_to_page.end() && it->second == p) hash_to_page.erase(it);
                    page_hash[(size_t)p] = 0;
                }
            } else {
                return -1; // All physical pages currently pinned by active slots!
            }
            refcount[(size_t)p] = 1;
            page_hash[(size_t)p] = 0;
            return (int32_t)p;
        }

        void retain_page(uint32_t p) {
            if (refcount[(size_t)p] == 0) lru_remove((int32_t)p);
            refcount[(size_t)p]++;
        }

        void release_page(uint32_t p) {
            if (refcount[(size_t)p] == 0) return;
            if (--refcount[(size_t)p] == 0) {
                if (page_hash[(size_t)p] != 0) lru_push_front((int32_t)p);
                else free_pages.push_back(p);
            }
        }

        void register_hash(uint32_t p, uint64_t h) {
            if (h == 0) return;
            if (page_hash[(size_t)p] == h) return;
            if (page_hash[(size_t)p] != 0) {
                auto it = hash_to_page.find(page_hash[(size_t)p]);
                if (it != hash_to_page.end() && it->second == p) hash_to_page.erase(it);
            }
            page_hash[(size_t)p] = h;
            hash_to_page[h] = p;
        }

        int32_t find_hash(uint64_t h) const {
            auto it = hash_to_page.find(h);
            return (it == hash_to_page.end()) ? -1 : (int32_t)it->second;
        }
    };
    PagedKvPool kv_pool;

    struct AgentSlot {
        bool in_use = false;
        int seq_len = 0;
        std::vector<uint32_t> phys_pages;
        int last_prefix_hit = 0;
    };
    std::vector<AgentSlot> agent_slots;

    struct SlotGdpCheckpoint {
        uint64_t hash = 0;
        int token_count = 0;
        uint64_t lru_tick = 0;
        std::vector<uint8_t> gdp_conv;
        std::vector<uint8_t> gdp_ssm;
    };
    std::unordered_map<uint64_t, SlotGdpCheckpoint> slot_gdp_cache;
    uint64_t gdp_cache_tick = 0;
    PrefixCacheStats prefix_stats{};

    void write_slot_pt_entry(int slot, uint32_t lpage, uint32_t ppage) {
        int32_t* pt = static_cast<int32_t*>(b_page_table.contents);
        pt[(size_t)slot * pt_stride + lpage] = (int32_t)ppage;
    }

    void zero_slot_gdp_state(int slot) {
        const size_t conv_slot_bytes = (size_t)gdp_conv_dim * 3 * 2;
        const size_t ssm_bytes = (size_t)gdp_H * gdp_dv * gdp_dk * 4;
        for (auto& st : gdp_states) {
            std::memset(static_cast<uint8_t*>(st.conv_state.contents) + (size_t)(slot * 2) * conv_slot_bytes,
                        0, conv_slot_bytes);
            std::memset(static_cast<uint8_t*>(st.ssm_state.contents) + (size_t)slot * ssm_bytes,
                        0, ssm_bytes);
        }
    }

    void save_slot_gdp_checkpoint(int slot, uint64_t hash, int token_count) {
        if (hash == 0 || cfg.max_prefix_checkpoints <= 0) return;
        auto it = slot_gdp_cache.find(hash);
        if (it != slot_gdp_cache.end()) {
            it->second.lru_tick = ++gdp_cache_tick;
            return;
        }
        while ((int)slot_gdp_cache.size() >= cfg.max_prefix_checkpoints && !slot_gdp_cache.empty()) {
            auto victim = slot_gdp_cache.begin();
            for (auto iter = slot_gdp_cache.begin(); iter != slot_gdp_cache.end(); ++iter) {
                if (iter->second.lru_tick < victim->second.lru_tick) victim = iter;
            }
            slot_gdp_cache.erase(victim);
        }
        SlotGdpCheckpoint cp;
        cp.hash = hash;
        cp.token_count = token_count;
        cp.lru_tick = ++gdp_cache_tick;
        const size_t conv_slot_bytes = (size_t)gdp_conv_dim * 3 * 2;
        const size_t ssm_bytes = (size_t)gdp_H * gdp_dv * gdp_dk * 4;
        cp.gdp_conv.resize(gdp_states.size() * conv_slot_bytes);
        cp.gdp_ssm.resize(gdp_states.size() * ssm_bytes);
        for (size_t i = 0; i < gdp_states.size(); i++) {
            std::memcpy(cp.gdp_conv.data() + i * conv_slot_bytes,
                        static_cast<const uint8_t*>(gdp_states[i].conv_state.contents) + (size_t)(slot * 2) * conv_slot_bytes,
                        conv_slot_bytes);
            std::memcpy(cp.gdp_ssm.data() + i * ssm_bytes,
                        static_cast<const uint8_t*>(gdp_states[i].ssm_state.contents) + (size_t)slot * ssm_bytes,
                        ssm_bytes);
        }
        slot_gdp_cache.emplace(hash, std::move(cp));
    }

    void restore_slot_gdp_checkpoint(int slot, const SlotGdpCheckpoint& cp) {
        const size_t conv_slot_bytes = (size_t)gdp_conv_dim * 3 * 2;
        const size_t ssm_bytes = (size_t)gdp_H * gdp_dv * gdp_dk * 4;
        for (size_t i = 0; i < gdp_states.size(); i++) {
            std::memcpy(static_cast<uint8_t*>(gdp_states[i].conv_state.contents) + (size_t)(slot * 2) * conv_slot_bytes,
                        cp.gdp_conv.data() + i * conv_slot_bytes, conv_slot_bytes);
            std::memcpy(static_cast<uint8_t*>(gdp_states[i].ssm_state.contents) + (size_t)slot * ssm_bytes,
                        cp.gdp_ssm.data() + i * ssm_bytes, ssm_bytes);
        }
    }

    void release_slot_pages(int slot) {
        if (slot < 0 || slot >= (int)agent_slots.size()) return;
        for (uint32_t pp : agent_slots[(size_t)slot].phys_pages) {
            kv_pool.release_page(pp);
        }
        agent_slots[(size_t)slot].phys_pages.clear();
        agent_slots[(size_t)slot].seq_len = 0;
    }

    bool ensure_slot_pages(int slot, int required_tokens, std::string* err) {
        uint32_t need_pages = (uint32_t)(((uint64_t)required_tokens + PAGE - 1) / PAGE);
        if (need_pages > pt_stride) {
            if (err) *err = fmt_str("slot %d exceeded max_seq_len (%d)", slot, (int)MAX_SEQ);
            return false;
        }
        auto& pages = agent_slots[(size_t)slot].phys_pages;
        while (pages.size() < need_pages) {
            int32_t pp = kv_pool.alloc_page();
            if (pp < 0) {
                if (err) *err = "1M paged KV pool exhausted (all physical pages pinned by active slots)";
                return false;
            }
            uint32_t lp = (uint32_t)pages.size();
            pages.push_back((uint32_t)pp);
            write_slot_pt_entry(slot, lp, (uint32_t)pp);
        }
        return true;
    }

    int alloc_slot() {
        for (int s = 0; s < (int)agent_slots.size(); ++s) {
            if (!agent_slots[(size_t)s].in_use) {
                agent_slots[(size_t)s].in_use = true;
                agent_slots[(size_t)s].seq_len = 0;
                agent_slots[(size_t)s].phys_pages.clear();
                agent_slots[(size_t)s].last_prefix_hit = 0;
                zero_slot_gdp_state(s);
                return s;
            }
        }
        return -1;
    }

    void free_slot(int slot) {
        if (slot < 0 || slot >= (int)agent_slots.size()) return;
        release_slot_pages(slot);
        agent_slots[(size_t)slot].in_use = false;
    }

    PrefixCacheStats compute_prefix_cache_stats() const {
        PrefixCacheStats st = prefix_stats;
        st.total_phys_pages = kv_pool.num_pages;
        st.used_phys_pages = 0;
        st.shared_phys_pages = 0;
        st.cached_phys_pages = kv_pool.hash_to_page.size();
        st.gdp_checkpoints = slot_gdp_cache.size();
        for (uint32_t p = 0; p < kv_pool.num_pages; ++p) {
            if (kv_pool.refcount[p] > 0) st.used_phys_pages++;
            if (kv_pool.refcount[p] >= 2) st.shared_phys_pages++;
        }
        return st;
    }

    int seq_len = 0;
    int mtp_seq_len = 0;
    bool mtp_enabled = false;
    int pending_rollback_c = 0;
    bool pending_mtp_fill = false;
    int32_t pending_mtp_fill_tok = 0;
    uint32_t draft_vocab_limit = 32768;
    int saved_rows = 1;
    const float* last_logits_ptr = nullptr;
    bool prefix_cache_enabled = false;
    int last_prefix_hit = 0;
    struct PrefixCheckpoint {
        uint64_t hash = 0;
        int token_count = 0;
        bool has_mtp = false;
        std::vector<uint8_t> gdp_conv;
        std::vector<uint8_t> gdp_ssm;
        std::vector<uint16_t> last_target_hidden; // [D] fp16 for MTP pos P-1
    };
    std::vector<PrefixCheckpoint> prefix_checkpoints;

    static std::vector<uint64_t> compute_page_hashes(const std::vector<int32_t>& tokens, int page_size) {
        int npages = (int)tokens.size() / page_size;
        std::vector<uint64_t> hashes((size_t)npages);
        uint64_t h = 14695981039346656037ULL;
        for (int p = 0; p < npages; p++) {
            for (int i = 0; i < page_size; i++) {
                uint32_t tok = (uint32_t)tokens[(size_t)p * page_size + i];
                h ^= (uint64_t)tok;
                h *= 1099511628211ULL;
            }
            hashes[(size_t)p] = h;
        }
        return hashes;
    }

    void save_prefix_checkpoint(uint64_t hash, int token_count, bool has_mtp,
                                const uint16_t* last_hidden_f16) {
        PrefixCheckpoint cp;
        cp.hash = hash;
        cp.token_count = token_count;
        cp.has_mtp = has_mtp;
        const size_t conv_slot_bytes = (size_t)gdp_conv_dim * 3 * 2;
        const size_t ssm_bytes = (size_t)gdp_H * gdp_dv * gdp_dk * 4;
        cp.gdp_conv.resize(gdp_states.size() * conv_slot_bytes);
        cp.gdp_ssm.resize(gdp_states.size() * ssm_bytes);
        for (size_t i = 0; i < gdp_states.size(); i++) {
            std::memcpy(cp.gdp_conv.data() + i * conv_slot_bytes, gdp_states[i].conv_state.contents,
                        conv_slot_bytes);
            std::memcpy(cp.gdp_ssm.data() + i * ssm_bytes, gdp_states[i].ssm_state.contents,
                        ssm_bytes);
        }
        if (last_hidden_f16 != nullptr) {
            cp.last_target_hidden.assign(last_hidden_f16, last_hidden_f16 + D);
        }
        while (!prefix_checkpoints.empty() && prefix_checkpoints.back().token_count >= token_count) {
            prefix_checkpoints.pop_back();
        }
        prefix_checkpoints.push_back(std::move(cp));
    }

    void restore_prefix_checkpoint(const PrefixCheckpoint& cp) {
        const size_t conv_slot_bytes = (size_t)gdp_conv_dim * 3 * 2;
        const size_t ssm_bytes = (size_t)gdp_H * gdp_dv * gdp_dk * 4;
        for (size_t i = 0; i < gdp_states.size(); i++) {
            std::memcpy(gdp_states[i].conv_state.contents, cp.gdp_conv.data() + i * conv_slot_bytes,
                        conv_slot_bytes);
            std::memcpy(gdp_states[i].ssm_state.contents, cp.gdp_ssm.data() + i * ssm_bytes,
                        ssm_bytes);
        }
    }

    uint64_t kv_cache_bytes = 0;
    uint64_t state_bytes = 0;

    // -----------------------------------------------------------------------
    struct Ctx {
        id<MTLCommandBuffer> cb = nil;
        id<MTLComputeCommandEncoder> enc = nil;
        id<MTLBlitCommandEncoder> blit = nil;
        bool enc_open = false;
        bool blit_open = false;
        id<MTLComputeCommandEncoder> compute() {
            if (!enc_open) {
                if (blit_open) {
                    [blit endEncoding];
                    blit_open = false;
                    blit = nil;
                }
                enc = [cb computeCommandEncoder];
                if (enc == nil) {
                    fprintf(stderr, "[engine] FATAL: failed to create compute encoder\n");
                    abort();
                }
                enc_open = true;
            }
            return enc;
        }
        id<MTLBlitCommandEncoder> blitEnc() {
            if (!blit_open) {
                if (enc_open) {
                    [enc endEncoding];
                    enc_open = false;
                    enc = nil;
                }
                blit = [cb blitCommandEncoder];
                if (blit == nil) {
                    fprintf(stderr, "[engine] FATAL: failed to create blit encoder\n");
                    abort();
                }
                blit_open = true;
            }
            return blit;
        }
        struct OffloadStep {
            uint32_t moe_layer = 0;
            uint32_t T = 0;
            uint64_t signal_val = 0;
            bool split_pass = false;
            id<MTLCommandBuffer> hits_cb = nil; // split mode: committed once hits table ready
            id<MTLCommandBuffer> next_cb = nil; // committed once all misses pread into cache
        };
        std::vector<id<MTLCommandBuffer>> cbs;
        std::vector<OffloadStep> offload_steps;
        uint64_t next_offload_sig = 0;

        void end() {
            if (enc_open) {
                [enc endEncoding];
                enc_open = false;
                enc = nil;
            }
            if (blit_open) {
                [blit endEncoding];
                blit_open = false;
                blit = nil;
            }
        }
    };

    Ctx make_ctx() {
        Ctx c;
        c.cb = [queue commandBuffer];
        c.cbs.push_back(c.cb);
        return c;
    }

    id<MTLCommandBuffer> split_ctx_cb(Ctx& c) {
        c.end();
        id<MTLCommandBuffer> nxt = [queue commandBuffer];
        c.cb = nxt;
        c.cbs.push_back(nxt);
        return nxt;
    }

    bool finish_ctx(Ctx& c, std::string* err) {
        c.end();
        if (!c.offload_steps.empty() && offload.enabled) {
            id<MTLCommandBuffer> first_cb = c.cbs.front();
            [first_cb commit];
            const int32_t* topk_cpu = static_cast<const int32_t*>(b_topk_ids.contents);
            static bool trace_blk = (getenv("MACHONK_TRACE") != nullptr);
            for (const auto& st : c.offload_steps) {
                double tw0 = 0, tw1 = 0, tw2 = 0;
                if (trace_blk) {
                    using namespace std::chrono;
                    tw0 = duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
                }
                uint32_t spins = 0;
                while (offload.ev_router_done.signaledValue < st.signal_val) {
                    if (first_cb.status == MTLCommandBufferStatusError) break;
                    if (++spins < 16384u) {
#if defined(__aarch64__)
                        asm volatile("yield" ::: "memory");
#endif
                    } else {
                        std::this_thread::yield();
                    }
                }
                if (first_cb.status == MTLCommandBufferStatusError) break;
                if (trace_blk) {
                    using namespace std::chrono;
                    tw1 = duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
                }
                if (st.hits_cb != nil) {
                    offload.handle_block(st.moe_layer, st.T, moe_K, true, st.signal_val, topk_cpu,
                                         [&]() { [st.hits_cb commit]; });
                } else {
                    offload.handle_block(st.moe_layer, st.T, moe_K, false, st.signal_val, topk_cpu);
                }
                if (st.next_cb != nil) {
                    [st.next_cb commit];
                }
                if (trace_blk) {
                    using namespace std::chrono;
                    tw2 = duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
                    if ((tw1 - tw0) > 10.0 || (tw2 - tw1) > 10.0) {
                        fprintf(stderr, "  [stutter] L=%u T=%u wait_gpu=%.1fms io=%.1fms\n",
                                st.moe_layer, st.T, tw1 - tw0, tw2 - tw1);
                    }
                }
            }
            id<MTLCommandBuffer> last_cb = c.cbs.back();
            [last_cb waitUntilCompleted];
            for (id<MTLCommandBuffer> cb : c.cbs) {
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    NSError* e = cb.error;
                    if (err) {
                        *err = fmt_str("Metal command buffer failed (status=%ld): %s", (long)cb.status,
                                       e ? [[e localizedDescription] UTF8String] : "unknown");
                    }
                    return false;
                }
            }
            return true;
        }
        id<MTLCommandBuffer> cb = c.cb;
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            NSError* e = cb.error;
            if (err) {
                *err = fmt_str("Metal command buffer failed (status=%ld): %s", (long)cb.status,
                               e ? [[e localizedDescription] UTF8String] : "unknown");
            }
            return false;
        }
        return true;
    }

    void blit_copy(Ctx& ctx, id<MTLBuffer> src, NSUInteger soff, id<MTLBuffer> dst, NSUInteger doff,
                   NSUInteger bytes) {
        if (bytes == 0) return;
        [ctx.blitEnc() copyFromBuffer:src sourceOffset:soff toBuffer:dst destinationOffset:doff size:bytes];
    }

    // -----------------------------------------------------------------------
    id<MTLComputePipelineState> pipe(const char* name) {
        std::string key(name);
        if (key == active_pipe_key && active_pipe != nil) return active_pipe;
        auto it = pipes.find(key);
        if (it != pipes.end()) {
            active_pipe_key = key;
            active_pipe = it->second;
            return active_pipe;
        }
        fprintf(stderr, "[engine] FATAL: kernel '%s' not preloaded\n", name);
        abort();
    }

    void set_pipe(Ctx& ctx, const char* name) {
        [ctx.compute() setComputePipelineState:pipe(name)];
    }

    id<MTLBuffer> new_buf(const char* label, size_t bytes, bool add_to_set = true) {
        bytes = std::max<size_t>(bytes, 256);
        id<MTLBuffer> b = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (b == nil) {
            fprintf(stderr, "[engine] FATAL: failed to allocate MTLBuffer '%s' (%zu bytes)\n", label,
                    bytes);
            abort();
        }
        [b setLabel:[NSString stringWithUTF8String:label]];
        if (residency != nil && add_to_set) [residency addAllocation:b];
        return b;
    }

    template <typename T>
    void set_params(id<MTLComputeCommandEncoder> e, const T& p) {
        [e setBytes:&p length:sizeof(T) atIndex:0];
    }
    template <typename T>
    void set_scalar(id<MTLComputeCommandEncoder> e, const T& v, NSUInteger idx) {
        [e setBytes:&v length:sizeof(T) atIndex:idx];
    }
    void bind(id<MTLComputeCommandEncoder> e, id<MTLBuffer> b, NSUInteger off, NSUInteger idx) {
        if (b == nil) {
            fprintf(stderr, "[engine] FATAL: binding nil buffer at index %lu\n", (unsigned long)idx);
            abort();
        }
        [e setBuffer:b offset:off atIndex:idx];
    }
    void bind_desc(id<MTLComputeCommandEncoder> e, const MchkTensorDesc* d, NSUInteger idx) {
        bind(e, model->slab_buffer(d->slab_id), (NSUInteger)d->data_offset, idx);
    }
    void dispatch(id<MTLComputeCommandEncoder> e, uint32_t gx, uint32_t gy, uint32_t gz,
                  uint32_t tx) {
        [e dispatchThreadgroups:MTLSizeMake(gx, gy, gz) threadsPerThreadgroup:MTLSizeMake(tx, 1, 1)];
    }

    // -----------------------------------------------------------------------
    // Weight resolution
    // -----------------------------------------------------------------------
    bool resolve_weights(std::string* err) {
        auto req = [&](const std::string& name) -> const MchkTensorDesc* {
            const MchkTensorDesc* d = model->find(name);
            if (!d) {
                if (err) *err = "missing required tensor: " + name;
                return nullptr;
            }
            return d;
        };
        auto resolve_dsa = [&](const std::string& p, DsaWeights& w) -> bool {
            return (w.wqkv = req(p + ".wqkv")) && (w.wo = req(p + ".wo")) &&
                   (w.qnorm_w = req(p + ".idx.q_input_norm.weight")) &&
                   (w.qnorm_b = req(p + ".idx.q_input_norm.bias")) &&
                   (w.wq_b = req(p + ".idx.wq_b")) && (w.wk = req(p + ".idx.wk")) &&
                   (w.wproj = req(p + ".idx.weights_proj")) &&
                   (w.knorm_w = req(p + ".idx.k_norm.weight")) &&
                   (w.knorm_b = req(p + ".idx.k_norm.bias"));
        };
        auto resolve_moe = [&](const std::string& p, MoeWeights& w) -> bool {
            if (!(w.shortcut_norm = req(p + ".shortcut_norm.weight"))) return false;
            if (!(w.gate = req(p + ".gate.weight"))) return false;
            if (!(w.biases = req(p + ".router_biases"))) return false;
            if (!(w.down = req(p + ".down_proj"))) return false;
            if (!(w.up = req(p + ".up_proj"))) return false;
            if (!(w.expert_norm = req(p + ".expert_norm.weight"))) return false;
            if (!(w.shared_w1 = req(p + ".shared.w1"))) return false;
            if (!(w.shared_w2 = req(p + ".shared.w2"))) return false;
            if (cfg.offload_experts_path.empty()) {
                if (!(w.table = req(p + ".expert_table"))) return false;
                if (!(w.w1_blob = req(p + ".experts_w1_blob"))) return false;
                if (!(w.w2_blob = req(p + ".experts_w2_blob"))) return false;
            } else {
                w.table = model->find(p + ".expert_table");
                w.w1_blob = model->find(p + ".experts_w1_blob");
                w.w2_blob = model->find(p + ".experts_w2_blob");
            }
            return true;
        };

        if (!(tok_emb = req("tok_embeddings.weight"))) return false;
        if (!(wide_readout = req("wide_residual_readout.read_logit"))) return false;
        if (!(norm_w = req("norm.weight"))) return false;
        if (!(out_weight = req("output.weight"))) return false;

        blocks.resize(mc.num_blocks);
        for (uint32_t b = 0; b < mc.num_blocks; b++) {
            BlockWeights& bw = blocks[b];
            bw.mixer_type = mc.block_mixer_type[b];
            bw.ffn_type = mc.block_ffn_type[b];
            std::string p = "blocks." + std::to_string(b);
            if (!(bw.attn_norm = req(p + ".attn_norm.weight"))) return false;
            if (!(bw.attn_read = req(p + ".attn_conn.read_logit"))) return false;
            if (!(bw.attn_write = req(p + ".attn_conn.write_logit"))) return false;
            if (!(bw.attn_ret = req(p + ".attn_conn.retention_logit"))) return false;
            if (bw.mixer_type == MCHK_MIXER_GDP) {
                if (!(bw.gdp_wqkv_gate = req(p + ".gdp.wqkv_gate"))) return false;
                if (!(bw.gdp_w_decay_beta = req(p + ".gdp.w_decay_beta"))) return false;
                if (!(bw.gdp_conv = req(p + ".gdp.conv1d"))) return false;
                if (!(bw.gdp_A_log = req(p + ".gdp.A_log"))) return false;
                if (!(bw.gdp_dt_bias = req(p + ".gdp.dt_bias"))) return false;
                if (!(bw.gdp_o_norm = req(p + ".gdp.o_norm.weight"))) return false;
                if (!(bw.gdp_wo = req(p + ".gdp.wo"))) return false;
            } else if (bw.mixer_type == MCHK_MIXER_DSA) {
                if (!resolve_dsa(p + ".dsa", bw.dsa)) return false;
            } else {
                if (err) *err = "bad mixer type for block " + std::to_string(b);
                return false;
            }
            if (bw.ffn_type == MCHK_FFN_DENSE) {
                if (!(bw.ffn_norm = req(p + ".ffn_norm.weight"))) return false;
                if (!(bw.ffn_read = req(p + ".ffn_conn.read_logit"))) return false;
                if (!(bw.ffn_write = req(p + ".ffn_conn.write_logit"))) return false;
                if (!(bw.ffn_ret = req(p + ".ffn_conn.retention_logit"))) return false;
                if (!(bw.ffn_w1 = req(p + ".ffn.w1"))) return false;
                if (!(bw.ffn_w2 = req(p + ".ffn.w2"))) return false;
            } else if (bw.ffn_type == MCHK_FFN_MOE) {
                if (!(bw.ffn_norm = req(p + ".ffn_norm.weight"))) return false;
                if (!(bw.ffn_read = req(p + ".ffn_conn.read_logit"))) return false;
                if (!(bw.ffn_write = req(p + ".ffn_conn.write_logit"))) return false;
                if (!(bw.ffn_ret = req(p + ".ffn_conn.retention_logit"))) return false;
                if (!(bw.shortcut_read = req(p + ".moe.shortcut_read_logit"))) return false;
                if (!resolve_moe(p + ".moe", bw.moe)) return false;
                bw.shortcut_norm = bw.moe.shortcut_norm;
            } else if (bw.ffn_type != MCHK_FFN_NONE) {
                if (err) *err = "bad ffn type for block " + std::to_string(b);
                return false;
            }
        }

        if (mc.mtp_n_layers > 0) {
            if (!(mtp.norm_e = req("mtp.norm_e.weight"))) return false;
            if (!(mtp.norm_h = req("mtp.norm_h.weight"))) return false;
            if (!(mtp.norm = req("mtp.norm.weight"))) return false;
            if (!(mtp.linear = req("mtp.linear"))) return false;
            if (!(mtp.attn_norm = req("mtp.attn_norm.weight"))) return false;
            if (!(mtp.ffn_norm = req("mtp.ffn_norm.weight"))) return false;
            if (!resolve_dsa("mtp.dsa", mtp.dsa)) return false;
            if (!resolve_moe("mtp.moe", mtp.moe)) return false;
        }
        return true;
    }

    // -----------------------------------------------------------------------
    // Kernel wrappers
    // -----------------------------------------------------------------------
    void enc_embed(Ctx& ctx, id<MTLBuffer> ids, NSUInteger ids_off_elems, uint32_t T,
                   id<MTLBuffer> out, NSUInteger out_off_elems) {
        if (tok_emb->dtype == MCHK_F16) {
            set_pipe(ctx, "embed_lookup_f16");
            id<MTLComputeCommandEncoder> e = ctx.compute();
            GemmParams p{};
            p.M = T;
            p.N = V;
            p.K = D;
            p.dtype = MCHK_F16;
            p.flags = tok_emb->flags;
            set_params(e, p);
            bind(e, ids, ids_off_elems * 4, 1);
            bind(e, model->slab_buffer(tok_emb->slab_id), (NSUInteger)tok_emb->data_offset, 2);
            bind(e, out, out_off_elems * 2, 3);
            dispatch(e, ceil_div(T * D, 256), 1, 1, 256);
            return;
        }
        set_pipe(ctx, "embed_lookup_int8_row");
        id<MTLComputeCommandEncoder> e = ctx.compute();
        GemmParams p{};
        p.M = T;
        p.N = V;
        p.K = D;
        p.dtype = MCHK_INT8_ROW;
        p.flags = tok_emb->flags;
        set_params(e, p);
        bind(e, ids, ids_off_elems * 4, 1);
        bind(e, model->slab_buffer(tok_emb->slab_id), (NSUInteger)tok_emb->data_offset, 2);
        bind(e, model->slab_buffer(tok_emb->slab_id), (NSUInteger)tok_emb->scale_offset, 3);
        bind(e, out, out_off_elems * 2, 4);
        dispatch(e, ceil_div(T * D, 256), 1, 1, 256);
    }

    void enc_wide_init(Ctx& ctx, uint32_t T, id<MTLBuffer> embed, id<MTLBuffer> streams) {
        set_pipe(ctx, "wide_residual_init");
        id<MTLComputeCommandEncoder> e = ctx.compute();
        WideResidualParams p{};
        p.T = T;
        p.D = D;
        p.num_streams = S;
        set_params(e, p);
        bind(e, embed, 0, 1);
        bind(e, streams, 0, 2);
        dispatch(e, ceil_div(T * S * D, 256), 1, 1, 256);
    }

    void enc_wide_step(Ctx& ctx, uint32_t T, id<MTLBuffer> sin, id<MTLBuffer> sout,
                       id<MTLBuffer> update, id<MTLBuffer> extra_update,
                       const MchkTensorDesc* write_logit, const MchkTensorDesc* retention_logit,
                       const MchkTensorDesc* r1_logit, const MchkTensorDesc* norm1,
                       id<MTLBuffer> out1, NSUInteger out1_off_elems,
                       const MchkTensorDesc* r2_logit, const MchkTensorDesc* norm2,
                       id<MTLBuffer> out2, NSUInteger out2_off_elems, bool do_write, bool do_read2) {
        set_pipe(ctx, "wide_residual_step");
        id<MTLComputeCommandEncoder> e = ctx.compute();
        WideResidualParams p{};
        p.T = T;
        p.D = D;
        p.num_streams = S;
        p.do_write = do_write ? 1u : 0u;
        p.do_read2 = do_read2 ? 1u : 0u;
        p.eps = mc.norm_eps;
        p.max_forget = mc.wide_residual_max_forget;
        set_params(e, p);
        bind(e, sin, 0, 1);
        bind(e, sout, 0, 2);
        bind(e, update, 0, 3);
        bind(e, extra_update, 0, 4);
        bind_desc(e, (do_write && write_logit) ? write_logit : r1_logit, 5);
        bind_desc(e, (do_write && retention_logit) ? retention_logit : r1_logit, 6);
        bind_desc(e, r1_logit, 7);
        bind_desc(e, norm1, 8);
        bind(e, out1, out1_off_elems * 2, 9);
        bind_desc(e, (do_read2 && r2_logit) ? r2_logit : r1_logit, 10);
        bind_desc(e, (do_read2 && norm2) ? norm2 : norm1, 11);
        bind(e, (do_read2 && out2) ? out2 : out1,
             ((do_read2 && out2) ? out2_off_elems : out1_off_elems) * 2, 12);
        dispatch(e, T, 1, 1, 256);
    }

    void enc_rms_f16(Ctx& ctx, uint32_t T, uint32_t dim, float eps, id<MTLBuffer> x,
                     NSUInteger x_off_elems, const MchkTensorDesc* w, id<MTLBuffer> out,
                     NSUInteger out_off_elems, uint32_t group = 0) {
        set_pipe(ctx, "rms_norm_f16");
        id<MTLComputeCommandEncoder> e = ctx.compute();
        RmsNormParams p{};
        p.T = T;
        p.D = dim;
        p.eps = eps;
        p.group_size = group;
        set_params(e, p);
        bind(e, x, x_off_elems * 2, 1);
        bind_desc(e, w, 2);
        bind(e, out, out_off_elems * 2, 3);
        dispatch(e, T, 1, 1, 256);
    }

    void enc_layer_norm_f16(Ctx& ctx, uint32_t T, uint32_t dim, float eps, id<MTLBuffer> x,
                            const MchkTensorDesc* w, const MchkTensorDesc* bias,
                            id<MTLBuffer> out) {
        set_pipe(ctx, "layer_norm_f16");
        id<MTLComputeCommandEncoder> e = ctx.compute();
        RmsNormParams p{};
        p.T = T;
        p.D = dim;
        p.eps = eps;
        p.group_size = 0;
        set_params(e, p);
        bind(e, x, 0, 1);
        bind_desc(e, w, 2);
        bind_desc(e, bias, 3);
        bind(e, out, 0, 4);
        dispatch(e, T, 1, 1, 256);
    }

    void enc_clamped(Ctx& ctx, uint64_t numel, id<MTLBuffer> x, NSUInteger x_off_elems,
                     id<MTLBuffer> out, NSUInteger out_off_elems, float clamp_scale) {
        set_pipe(ctx, "clamped_relu2_f16");
        id<MTLComputeCommandEncoder> e = ctx.compute();
        ClampedRelu2Params p{};
        p.numel = (uint32_t)numel;
        p.clamp_scale = clamp_scale;
        p.inv_clamp_scale = 1.0f / clamp_scale;
        set_params(e, p);
        bind(e, x, x_off_elems * 2, 1);
        bind(e, out, out_off_elems * 2, 2);
        dispatch(e, ceil_div((uint32_t)numel, 256), 1, 1, 256);
    }

    void enc_add(Ctx& ctx, uint64_t numel, id<MTLBuffer> a, NSUInteger a_off_elems,
                 id<MTLBuffer> b, NSUInteger b_off_elems, id<MTLBuffer> c, NSUInteger c_off_elems) {
        set_pipe(ctx, "add_f16");
        id<MTLComputeCommandEncoder> e = ctx.compute();
        ClampedRelu2Params p{};
        p.numel = (uint32_t)numel;
        set_params(e, p);
        bind(e, a, a_off_elems * 2, 1);
        bind(e, b, b_off_elems * 2, 2);
        bind(e, c, c_off_elems * 2, 3);
        dispatch(e, ceil_div((uint32_t)numel, 256), 1, 1, 256);
    }

    void enc_linear(Ctx& ctx, id<MTLBuffer> A, NSUInteger A_off_elems, uint32_t M, uint32_t K,
                    WRef w, id<MTLBuffer> out, NSUInteger out_off_elems, bool out_f32 = false) {
        GemmParams p{};
        p.M = M;
        p.N = w.N;
        p.K = K;
        p.dtype = w.dtype;
        p.flags = w.flags | (out_f32 ? kGemmFlagFp32Out : 0u);
        p.lut_scale = w.lut_scale;
        std::memcpy(p.lut, w.lut, 8);
        NSUInteger a_bytes = A_off_elems * 2;
        NSUInteger o_bytes = out_off_elems * (out_f32 ? 4 : 2);
        id<MTLBuffer> wbuf = model->slab_buffer(w.d->slab_id);
        id<MTLComputeCommandEncoder> e = nullptr;
        if (w.dtype == MCHK_F16) {
            if (M == 1) {
                set_pipe(ctx, "linear_f16_gemv");
                e = ctx.compute();
                set_params(e, p);
                bind(e, A, a_bytes, 1);
                bind(e, wbuf, (NSUInteger)w.data_off, 2);
                bind(e, out, o_bytes, 3);
                dispatch(e, ceil_div(w.N, 4), 1, 1, 128);
            } else if (M <= 8) {
                set_pipe(ctx, "linear_f16_gemv_smallm");
                e = ctx.compute();
                set_params(e, p);
                bind(e, A, a_bytes, 1);
                bind(e, wbuf, (NSUInteger)w.data_off, 2);
                bind(e, out, o_bytes, 3);
                dispatch(e, ceil_div(w.N, 4), 1, 1, 128);
            } else {
                set_pipe(ctx, "linear_f16_gemm");
                e = ctx.compute();
                set_params(e, p);
                bind(e, A, a_bytes, 1);
                bind(e, wbuf, (NSUInteger)w.data_off, 2);
                bind(e, out, o_bytes, 3);
                dispatch(e, ceil_div(w.N, 64), ceil_div(M, 64), 1, 128);
            }
            return;
        }
        const char* gemv_name = nullptr;
        const char* smallm_name = nullptr;
        const char* gemm_name = nullptr;
        const char* preq_name = nullptr;
        if (w.dtype == MCHK_INT8_BLK32) {
            gemv_name = "linear_int8_blk32_gemv";
            smallm_name = "linear_int8_blk32_gemv_smallm";
            gemm_name = "linear_int8_blk32_gemm_nax";
            preq_name = "linear_int8_blk32_gemm_nax_preq";
        } else if (w.dtype == MCHK_MXFP4) {
            gemv_name = "linear_mxfp4_gemv";
            smallm_name = "linear_mxfp4_gemv_smallm";
            gemm_name = "linear_mxfp4_gemm_nax";
            preq_name = "linear_mxfp4_gemm_nax_preq";
        } else if (w.dtype == MCHK_MXFP3) {
            gemv_name = "linear_mxfp3_gemv";
            smallm_name = "linear_mxfp3_gemv_smallm";
            gemm_name = "linear_mxfp3_gemm_nax";
            preq_name = "linear_mxfp3_gemm_nax_preq";
        } else {
            fprintf(stderr, "[engine] FATAL: unsupported linear weight dtype %u (%s)\n", w.dtype,
                    w.d->name);
            abort();
        }
        if (M == 1) {
            set_pipe(ctx, gemv_name);
            e = ctx.compute();
            set_params(e, p);
            bind(e, A, a_bytes, 1);
            bind(e, wbuf, (NSUInteger)w.data_off, 2);
            bind(e, wbuf, (NSUInteger)w.scale_off, 3);
            bind(e, out, o_bytes, 4);
            dispatch(e, ceil_div(w.N, 32), 1, 1, 256);
        } else if (M <= 8) {
            set_pipe(ctx, smallm_name);
            e = ctx.compute();
            set_params(e, p);
            bind(e, A, a_bytes, 1);
            bind(e, wbuf, (NSUInteger)w.data_off, 2);
            bind(e, wbuf, (NSUInteger)w.scale_off, 3);
            bind(e, out, o_bytes, 4);
            dispatch(e, ceil_div(w.N, 32), 1, 1, 256);
        } else if ((size_t)ceil_div(M, 32) * 32 * (size_t)ceil_div(K, 32) * 32 <= lin_act_cap) {
            set_pipe(ctx, "quantize_act_int8_blk32_tiled");
            e = ctx.compute();
            GemmParams qp{};
            qp.M = M;
            qp.K = K;
            set_params(e, qp);
            bind(e, A, a_bytes, 1);
            bind(e, b_lin_act_i8, 0, 2);
            bind(e, b_lin_act_sc, 0, 3);
            dispatch(e, ceil_div(K, 32), ceil_div(M, 32), 1, 128);

            set_pipe(ctx, preq_name);
            e = ctx.compute();
            set_params(e, p);
            bind(e, b_lin_act_i8, 0, 1);
            bind(e, b_lin_act_sc, 0, 2);
            bind(e, wbuf, (NSUInteger)w.data_off, 3);
            bind(e, wbuf, (NSUInteger)w.scale_off, 4);
            bind(e, out, o_bytes, 5);
            dispatch(e, ceil_div(w.N, 128), ceil_div(M, 32), 1, 128);
        } else {
            set_pipe(ctx, gemm_name);
            e = ctx.compute();
            set_params(e, p);
            bind(e, A, a_bytes, 1);
            bind(e, wbuf, (NSUInteger)w.data_off, 2);
            bind(e, wbuf, (NSUInteger)w.scale_off, 3);
            bind(e, out, o_bytes, 4);
            dispatch(e, ceil_div(w.N, 64), ceil_div(M, 64), 1, 128);
        }
    }

    void enc_lm_head_vocab(Ctx& ctx, uint32_t M, id<MTLBuffer> A, NSUInteger A_off_elems,
                           id<MTLBuffer> logits, NSUInteger logits_off_rows, uint32_t vocab_n) {
        uint32_t N_eff = std::min(V, vocab_n);
        if (out_weight->dtype == MCHK_F16) {
            WRef w = make_wref(out_weight);
            w.N = N_eff;
            enc_linear(ctx, A, A_off_elems, M, D, w, logits, logits_off_rows * N_eff, true);
            return;
        }
        set_pipe(ctx, "lm_head_int8_blk32_f32");
        id<MTLComputeCommandEncoder> e = ctx.compute();
        GemmParams p{};
        p.M = M;
        p.N = N_eff;
        p.K = D;
        p.dtype = out_weight->dtype;
        p.flags = out_weight->flags;
        set_params(e, p);
        id<MTLBuffer> wbuf = model->slab_buffer(out_weight->slab_id);
        bind(e, A, A_off_elems * 2, 1);
        bind(e, wbuf, (NSUInteger)out_weight->data_offset, 2);
        bind(e, wbuf, (NSUInteger)out_weight->scale_offset, 3);
        bind(e, logits, logits_off_rows * N_eff * 4, 4);
        uint32_t gy = ceil_div(M, 8);
        dispatch(e, ceil_div(N_eff, 128), gy, 1, 128);
    }

    void enc_lm_head(Ctx& ctx, uint32_t M, id<MTLBuffer> A, NSUInteger A_off_elems,
                     id<MTLBuffer> logits, NSUInteger logits_off_rows) {
        enc_lm_head_vocab(ctx, M, A, A_off_elems, logits, logits_off_rows, V);
    }

    void enc_argmax_f32(Ctx& ctx, uint32_t M, uint32_t N, uint32_t stride,
                        id<MTLBuffer> logits, NSUInteger logits_off_bytes,
                        id<MTLBuffer> out_ids, NSUInteger out_ids_off_elems) {
        GemmParams p{};
        p.M = M;
        p.N = N;
        p.K = stride;
        set_pipe(ctx, "argmax_f32_stage1");
        id<MTLComputeCommandEncoder> e = ctx.compute();
        set_params(e, p);
        bind(e, logits, logits_off_bytes, 1);
        bind(e, b_argmax_val, 0, 2);
        bind(e, b_argmax_idx, 0, 3);
        dispatch(e, 256, M, 1, 256);

        set_pipe(ctx, "argmax_f32_stage2");
        e = ctx.compute();
        set_params(e, p);
        bind(e, b_argmax_val, 0, 1);
        bind(e, b_argmax_idx, 0, 2);
        bind(e, out_ids, out_ids_off_elems * 4, 3);
        dispatch(e, M, 1, 1, 256);
    }

    // -----------------------------------------------------------------------
    // GDP
    // -----------------------------------------------------------------------
    void enc_gdp(Ctx& ctx, int gdp_idx, uint32_t T, bool verify_mode, bool use_per_layer_raw,
                 int slot_id = 0, bool is_batch = false) {
        GdpState& st = gdp_states[gdp_idx];
        const BlockWeights& bw = blocks[st.block];
        id<MTLBuffer> raw_buf = use_per_layer_raw ? st.raw_qkv : b_gdp_qkv;
        const NSUInteger ssm_slot_off = (NSUInteger)slot_id * (NSUInteger)gdp_H * gdp_dv * gdp_dk * 4;

        WRef wqg = make_wref(bw.gdp_wqkv_gate);
        enc_linear(ctx, b_x_mixer, 0, T, D, wqg, raw_buf, 0, false);
        WRef wdb = make_wref(bw.gdp_w_decay_beta);
        enc_linear(ctx, b_x_mixer, 0, T, D, wdb, b_gdp_decay_beta, 0, true);

        {
            GdpConvParams p{};
            p.T = T;
            p.conv_dim = gdp_conv_dim;
            p.kernel_size = gdp_K;
            p.is_prefill = 0; // state carried in conv_state; reset() zeroes it
            p.state_slot = (uint32_t)(slot_id * 2);
            p.pad0 = gdp_qkv_dim;
            if (is_batch) {
                set_pipe(ctx, "gdp_causal_conv1d_silu_batch");
                id<MTLComputeCommandEncoder> e = ctx.compute();
                set_params(e, p);
                bind(e, raw_buf, 0, 1);
                bind_desc(e, bw.gdp_conv, 2);
                bind(e, st.conv_state, 0, 3);
                bind(e, b_gdp_conv, 0, 4);
                bind(e, b_batch_slots, 0, 5);
                dispatch(e, ceil_div(gdp_conv_dim, 256), T, 1, 256);
            } else if (T >= 16) {
                set_pipe(ctx, "gdp_causal_conv1d_silu_prefill");
                id<MTLComputeCommandEncoder> e = ctx.compute();
                set_params(e, p);
                bind(e, raw_buf, 0, 1);
                bind_desc(e, bw.gdp_conv, 2);
                bind(e, st.conv_state, 0, 3);
                bind(e, b_gdp_conv, 0, 4);
                dispatch(e, ceil_div(gdp_conv_dim, 256), ceil_div(T, 16), 1, 256);

                set_pipe(ctx, "gdp_conv_state_save");
                e = ctx.compute();
                set_params(e, p);
                bind(e, raw_buf, 0, 1);
                bind(e, st.conv_state, 0, 2);
                dispatch(e, ceil_div(gdp_conv_dim, 256), 1, 1, 256);
            } else {
                set_pipe(ctx, "gdp_causal_conv1d_silu");
                id<MTLComputeCommandEncoder> e = ctx.compute();
                set_params(e, p);
                bind(e, raw_buf, 0, 1);
                bind_desc(e, bw.gdp_conv, 2);
                bind(e, st.conv_state, 0, 3);
                bind(e, b_gdp_conv, 0, 4);
                dispatch(e, ceil_div(gdp_conv_dim, 256), 1, 1, 256);
            }
        }
        {
            GdpRecurrentParams p{};
            p.T = T;
            p.num_heads = gdp_H;
            p.qk_dim = gdp_dk;
            p.v_dim = gdp_dv;
            p.num_householder = gdp_R;
            p.save_snapshots = verify_mode ? 1u : 0u;
            p.q_scale = 1.0f / std::sqrt((float)gdp_dk);
            p.l2_eps = 1e-6f;
            if (is_batch) {
                set_pipe(ctx, "gdp_prep_norms");
                id<MTLComputeCommandEncoder> e = ctx.compute();
                set_params(e, p);
                bind(e, b_gdp_conv, 0, 1);
                bind(e, b_gdp_decay_beta, 0, 2);
                bind_desc(e, bw.gdp_A_log, 3);
                bind_desc(e, bw.gdp_dt_bias, 4);
                bind(e, b_gdp_prep, 0, 5);
                dispatch(e, T * gdp_H, 1, 1, 128);

                set_pipe(ctx, "gdp_recurrent_update_batch");
                e = ctx.compute();
                set_params(e, p);
                bind(e, b_gdp_conv, 0, 1);
                bind(e, b_gdp_prep, 0, 2);
                bind(e, st.ssm_state, 0, 3);
                bind(e, b_gdp_y, 0, 4);
                bind(e, b_batch_slots, 0, 5);
                dispatch(e, gdp_H, ceil_div(gdp_dv, 16), T, 128);
            } else if (T > 4 && !verify_mode) {
                set_pipe(ctx, "gdp_prep_norms");
                id<MTLComputeCommandEncoder> e = ctx.compute();
                set_params(e, p);
                bind(e, b_gdp_conv, 0, 1);
                bind(e, b_gdp_decay_beta, 0, 2);
                bind_desc(e, bw.gdp_A_log, 3);
                bind_desc(e, bw.gdp_dt_bias, 4);
                bind(e, b_gdp_prep, 0, 5);
                dispatch(e, T * gdp_H, 1, 1, 128);

                set_pipe(ctx, "gdp_recurrent_update_fast");
                e = ctx.compute();
                set_params(e, p);
                bind(e, b_gdp_conv, 0, 1);
                bind(e, b_gdp_prep, 0, 2);
                bind(e, st.ssm_state, ssm_slot_off, 3);
                bind(e, b_gdp_y, 0, 4);
                dispatch(e, gdp_H, ceil_div(gdp_dv, 16), 1, 128);
            } else {
                set_pipe(ctx, "gdp_recurrent_update");
                id<MTLComputeCommandEncoder> e = ctx.compute();
                set_params(e, p);
                bind(e, b_gdp_conv, 0, 1);
                bind(e, b_gdp_decay_beta, 0, 2);
                bind_desc(e, bw.gdp_A_log, 3);
                bind_desc(e, bw.gdp_dt_bias, 4);
                bind(e, st.ssm_state, ssm_slot_off, 5);
                bind(e, b_gdp_y, 0, 6);
                bind(e, st.ssm_snap, 0, 7);
                dispatch(e, gdp_H, ceil_div(gdp_dv, 16), 1, 128);
            }
        }
        {
            set_pipe(ctx, "gdp_gated_rms_norm");
            id<MTLComputeCommandEncoder> e = ctx.compute();
            RmsNormParams p{};
            p.T = T;
            p.D = gdp_gdim;
            p.eps = mc.norm_eps;
            p.group_size = gdp_dv;
            set_params(e, p);
            bind(e, b_gdp_y, 0, 1);
            bind(e, raw_buf, (NSUInteger)gdp_conv_dim * 2, 2);
            bind_desc(e, bw.gdp_o_norm, 3);
            bind(e, b_gdp_o_in, 0, 4);
            uint32_t gate_stride = gdp_qkv_dim;
            set_scalar(e, gate_stride, 5);
            dispatch(e, T * (gdp_gdim / gdp_dv), 1, 1, 64);
        }
        WRef wo = make_wref(bw.gdp_wo);
        enc_linear(ctx, b_gdp_o_in, 0, T, gdp_gdim, wo, b_mixer_out, 0, false);
    }

    // -----------------------------------------------------------------------
    // DSA
    // -----------------------------------------------------------------------
    void enc_dsa(Ctx& ctx, int dsa_idx, uint32_t T, int seq_offset, id<MTLBuffer> x_in,
                 id<MTLBuffer> mixer_out) {
        DsaState& ds = dsa_states[dsa_idx];
        const DsaWeights& dw = ds.is_mtp ? mtp.dsa : blocks[ds.block].dsa;
        uint32_t total_len = (uint32_t)seq_offset + T;
        bool use_sparse = (total_len > dsa_topk);
        float scale = 1.0f / std::sqrt((float)dsa_d);

        WRef wqkv = make_wref(dw.wqkv);
        enc_linear(ctx, x_in, 0, T, D, wqkv, b_dsa_qkv, 0, false);
        {
            DsaAttnParams p{};
            p.T = T;
            p.seq_offset = (uint32_t)seq_offset;
            p.total_len = total_len;
            p.num_heads = dsa_H;
            p.head_dim = dsa_d;
            p.topk = dsa_topk;
            p.page_size = PAGE;
            p.use_sparse = 0;
            p.scale = scale;
            p.pad0 = dsa_wqkv_dim;
            if (use_int8_kv) {
                set_pipe(ctx, "dsa_kv_write_i8");
                id<MTLComputeCommandEncoder> e = ctx.compute();
                set_params(e, p);
                bind(e, b_dsa_qkv, (NSUInteger)(dsa_H * dsa_d) * 2, 1);
                bind(e, b_dsa_qkv, (NSUInteger)(dsa_H * dsa_d + dsa_d) * 2, 2);
                bind(e, ds.k_cache, 0, 3);
                bind(e, ds.v_cache, 0, 4);
                bind(e, ds.k_scales, 0, 5);
                bind(e, ds.v_scales, 0, 6);
                dispatch(e, T, 1, 1, 256);
            } else {
                set_pipe(ctx, "dsa_kv_write_f16");
                id<MTLComputeCommandEncoder> e = ctx.compute();
                set_params(e, p);
                bind(e, b_dsa_qkv, (NSUInteger)(dsa_H * dsa_d) * 2, 1);
                bind(e, b_dsa_qkv, (NSUInteger)(dsa_H * dsa_d + dsa_d) * 2, 2);
                bind(e, ds.k_cache, 0, 3);
                bind(e, ds.v_cache, 0, 4);
                dispatch(e, ceil_div(T * dsa_d, 256), 1, 1, 256);
            }
        }

        // Always populate indexer K cache; only run Q/weights/topk when total_len > topk!
        WRef wk = make_wref(dw.wk);
        enc_linear(ctx, x_in, 0, T, D, wk, b_dsa_k_idx, 0, false);

        DsaIndexerParams ip{};
        ip.T = T;
        ip.seq_offset = (uint32_t)seq_offset;
        ip.total_len = total_len;
        ip.n_heads = dsa_Hidx;
        ip.head_dim = dsa_didx;
        ip.topk = dsa_topk;
        ip.w_scale = (1.0f / std::sqrt((float)dsa_didx)) * (1.0f / std::sqrt((float)dsa_Hidx));
        ip.norm_eps = mc.dsa_index_norm_eps;
        {
            set_pipe(ctx, "dsa_indexer_k_norm_write");
            id<MTLComputeCommandEncoder> e = ctx.compute();
            set_params(e, ip);
            bind(e, b_dsa_k_idx, 0, 1);
            bind_desc(e, dw.knorm_w, 2);
            bind_desc(e, dw.knorm_b, 3);
            bind(e, ds.k_idx_cache, 0, 4);
            dispatch(e, T, 1, 1, 128);
        }
        if (use_sparse) {
            enc_layer_norm_f16(ctx, T, D, mc.dsa_index_norm_eps, x_in, dw.qnorm_w, dw.qnorm_b,
                               b_dsa_ln_x);
            WRef wq_b = make_wref(dw.wq_b);
            enc_linear(ctx, b_dsa_ln_x, 0, T, D, wq_b, b_dsa_q_idx, 0, false);
            WRef wproj = make_wref(dw.wproj);
            enc_linear(ctx, x_in, 0, T, D, wproj, b_dsa_w_idx, 0, true);
            static bool use_ref_idx = (getenv("MACHONK_REF_INDEXER") != nullptr);
            if (!use_ref_idx && dsa_didx == 128 && dsa_Hidx <= 4 && total_len > 0 && dsa_idx_scores_cap >= total_len) {
                uint32_t T_tile = std::min<uint32_t>(T, std::max<uint32_t>(1u, (uint32_t)(dsa_idx_scores_cap / total_len)));
                for (uint32_t t0 = 0; t0 < T; t0 += T_tile) {
                    uint32_t T_sub = std::min<uint32_t>(T_tile, T - t0);
                    DsaIndexerParams ip_sub = ip;
                    ip_sub.T = T_sub;
                    ip_sub.seq_offset = (uint32_t)seq_offset + t0;
                    ip_sub.total_len = total_len;
                    if (T_sub >= 8) {
                        set_pipe(ctx, "dsa_indexer_scores_nax");
                        id<MTLComputeCommandEncoder> e = ctx.compute();
                        set_params(e, ip_sub);
                        bind(e, b_dsa_q_idx, (NSUInteger)t0 * dsa_Hidx * dsa_didx * 2, 1);
                        bind(e, ds.k_idx_cache, 0, 2);
                        bind(e, b_dsa_w_idx, (NSUInteger)t0 * dsa_Hidx * 4, 3);
                        bind(e, b_dsa_idx_scores, 0, 4);
                        dispatch(e, ceil_div(total_len, 64), ceil_div(T_sub, 32), 1, 128);
                    } else {
                        set_pipe(ctx, "dsa_indexer_scores_smallm");
                        id<MTLComputeCommandEncoder> e = ctx.compute();
                        set_params(e, ip_sub);
                        bind(e, b_dsa_q_idx, (NSUInteger)t0 * dsa_Hidx * dsa_didx * 2, 1);
                        bind(e, ds.k_idx_cache, 0, 2);
                        bind(e, b_dsa_w_idx, (NSUInteger)t0 * dsa_Hidx * 4, 3);
                        bind(e, b_dsa_idx_scores, 0, 4);
                        dispatch(e, ceil_div(total_len, 8), T_sub, 1, 256);
                    }
                    if (T_sub <= 8 && total_len > 16384 && b_dsa_radix_hist != nil) {
                        const uint32_t RS = 64u;
                        DsaPagedParams rp = {};
                        rp.T = T_sub;
                        rp.seq_offset = (uint32_t)seq_offset + t0;
                        rp.total_len = total_len;
                        rp.topk = dsa_topk;
                        rp.num_splits = RS;
                        rp.is_batch = 0u;
                        set_pipe(ctx, "dsa_radix_hist1_paged");
                        id<MTLComputeCommandEncoder> e = ctx.compute();
                        set_params(e, rp);
                        bind(e, b_dsa_idx_scores, 0, 1);
                        bind(e, b_dsa_radix_hist, 0, 2);
                        bind(e, b_batch_pos, 0, 3);
                        dispatch(e, RS, T_sub, 1, 256);

                        set_pipe(ctx, "dsa_radix_reduce_bin1");
                        e = ctx.compute();
                        set_params(e, rp);
                        bind(e, b_dsa_radix_hist, 0, 1);
                        bind(e, b_dsa_radix_meta, 0, 2);
                        bind(e, b_dsa_topk, (NSUInteger)t0 * dsa_topk * 4, 3);
                        bind(e, b_batch_pos, 0, 4);
                        dispatch(e, T_sub, 1, 1, 256);

                        set_pipe(ctx, "dsa_radix_emit1_hist2_paged");
                        e = ctx.compute();
                        set_params(e, rp);
                        bind(e, b_dsa_idx_scores, 0, 1);
                        bind(e, b_dsa_radix_hist, 0, 2);
                        bind(e, b_dsa_radix_meta, 0, 3);
                        bind(e, b_dsa_topk, (NSUInteger)t0 * dsa_topk * 4, 4);
                        bind(e, b_batch_pos, 0, 5);
                        dispatch(e, RS, T_sub, 1, 256);

                        set_pipe(ctx, "dsa_radix_reduce_bin2");
                        e = ctx.compute();
                        set_params(e, rp);
                        bind(e, b_dsa_radix_hist, 0, 1);
                        bind(e, b_dsa_radix_meta, 0, 2);
                        dispatch(e, T_sub, 1, 1, 256);

                        rp.use_sparse = 0u;
                        set_pipe(ctx, "dsa_radix_emit2_paged");
                        e = ctx.compute();
                        set_params(e, rp);
                        bind(e, b_dsa_idx_scores, 0, 1);
                        bind(e, b_dsa_radix_meta, 0, 2);
                        bind(e, b_dsa_topk, (NSUInteger)t0 * dsa_topk * 4, 3);
                        bind(e, b_batch_pos, 0, 4);
                        dispatch(e, RS, T_sub, 1, 256);

                        rp.use_sparse = 1u;
                        set_pipe(ctx, "dsa_radix_emit2_paged");
                        e = ctx.compute();
                        set_params(e, rp);
                        bind(e, b_dsa_idx_scores, 0, 1);
                        bind(e, b_dsa_radix_meta, 0, 2);
                        bind(e, b_dsa_topk, (NSUInteger)t0 * dsa_topk * 4, 3);
                        bind(e, b_batch_pos, 0, 4);
                        dispatch(e, RS, T_sub, 1, 256);
                    } else {
                        set_pipe(ctx, "dsa_indexer_radix_topk");
                        id<MTLComputeCommandEncoder> e = ctx.compute();
                        set_params(e, ip_sub);
                        bind(e, b_dsa_idx_scores, 0, 1);
                        bind(e, b_dsa_topk, (NSUInteger)t0 * dsa_topk * 4, 2);
                        dispatch(e, T_sub, 1, 1, 256);
                    }
                }
            } else {
                set_pipe(ctx, "dsa_indexer_topk");
                id<MTLComputeCommandEncoder> e = ctx.compute();
                set_params(e, ip);
                bind(e, b_dsa_q_idx, 0, 1);
                bind(e, ds.k_idx_cache, 0, 2);
                bind(e, b_dsa_w_idx, 0, 3);
                bind(e, b_dsa_topk, 0, 4);
                dispatch(e, T, 1, 1, 256);
            }
        }
        {
            DsaAttnParams p{};
            p.T = T;
            p.seq_offset = (uint32_t)seq_offset;
            p.total_len = total_len;
            p.num_heads = dsa_H;
            p.head_dim = dsa_d;
            p.topk = dsa_topk;
            p.page_size = PAGE;
            p.use_sparse = use_sparse ? 1u : 0u;
            p.scale = scale;
            p.pad0 = dsa_wqkv_dim;
            if (T <= 8 && total_len >= 128 && dsa_d == 256) {
                const uint32_t NS = 16;
                p.pad1 = NS;
                if (use_int8_kv) {
                    set_pipe(ctx, "dsa_mqa_decode_splitk_i8");
                    id<MTLComputeCommandEncoder> e = ctx.compute();
                    set_params(e, p);
                    bind(e, b_dsa_qkv, 0, 1);
                    bind(e, ds.k_cache, 0, 2);
                    bind(e, ds.v_cache, 0, 3);
                    bind(e, ds.k_scales, 0, 4);
                    bind(e, ds.v_scales, 0, 5);
                    bind(e, b_dsa_topk, 0, 6);
                    bind(e, b_dsa_split_out, 0, 7);
                    bind(e, b_dsa_split_m, 0, 8);
                    bind(e, b_dsa_split_l, 0, 9);
                    dispatch(e, dsa_H, NS, T, 32);
                } else {
                    set_pipe(ctx, "dsa_mqa_decode_splitk");
                    id<MTLComputeCommandEncoder> e = ctx.compute();
                    set_params(e, p);
                    bind(e, b_dsa_qkv, 0, 1);
                    bind(e, ds.k_cache, 0, 2);
                    bind(e, ds.v_cache, 0, 3);
                    bind(e, b_dsa_topk, 0, 4);
                    bind(e, b_dsa_split_out, 0, 5);
                    bind(e, b_dsa_split_m, 0, 6);
                    bind(e, b_dsa_split_l, 0, 7);
                    dispatch(e, dsa_H, NS, T, 32);
                }

                set_pipe(ctx, "dsa_mqa_decode_combine");
                id<MTLComputeCommandEncoder> e = ctx.compute();
                set_params(e, p);
                bind(e, b_dsa_split_out, 0, 1);
                bind(e, b_dsa_split_m, 0, 2);
                bind(e, b_dsa_split_l, 0, 3);
                bind(e, b_dsa_attn_out, 0, 4);
                dispatch(e, dsa_H, T, 1, 32);
            } else if (use_int8_kv && T > 8 && dsa_H == 16 && dsa_d == 256) {
                set_pipe(ctx, "dsa_sparse_mqa_nax_i8");
                id<MTLComputeCommandEncoder> e = ctx.compute();
                set_params(e, p);
                bind(e, b_dsa_qkv, 0, 1);
                bind(e, ds.k_cache, 0, 2);
                bind(e, ds.v_cache, 0, 3);
                bind(e, ds.k_scales, 0, 4);
                bind(e, ds.v_scales, 0, 5);
                bind(e, b_dsa_topk, 0, 6);
                bind(e, b_dsa_attn_out, 0, 7);
                dispatch(e, T, 1, 1, 128);
            } else if (use_int8_kv) {
                set_pipe(ctx, "dsa_sparse_mqa_fwd_i8");
                id<MTLComputeCommandEncoder> e = ctx.compute();
                set_params(e, p);
                bind(e, b_dsa_qkv, 0, 1);
                bind(e, ds.k_cache, 0, 2);
                bind(e, ds.v_cache, 0, 3);
                bind(e, ds.k_scales, 0, 4);
                bind(e, ds.v_scales, 0, 5);
                bind(e, b_dsa_topk, 0, 6);
                bind(e, b_dsa_attn_out, 0, 7);
                dispatch(e, ceil_div(dsa_H, 4), T, 1, 128);
            } else if (!use_int8_kv && T > 8 && dsa_H == 16 && dsa_d == 256) {
                // M5 NAX Flash-MQA for FP16 KV (identity page_table[0])!
                DsaPagedParams pp{};
                pp.T = T;
                pp.slot_id = 0;
                pp.seq_offset = (uint32_t)seq_offset;
                pp.total_len = total_len;
                pp.num_heads = dsa_H;
                pp.head_dim = dsa_d;
                pp.topk = dsa_topk;
                pp.pt_stride = pt_stride;
                pp.use_sparse = use_sparse ? 1u : 0u;
                pp.scale = scale;
                pp.q_stride = dsa_wqkv_dim;
                set_pipe(ctx, "dsa_sparse_mqa_nax_paged_f16");
                id<MTLComputeCommandEncoder> e = ctx.compute();
                set_params(e, pp);
                bind(e, b_dsa_qkv, 0, 1);
                bind(e, ds.k_cache, 0, 2);
                bind(e, ds.v_cache, 0, 3);
                bind(e, b_dsa_topk, 0, 4);
                bind(e, b_dsa_attn_out, 0, 5);
                bind(e, b_page_table, 0, 6);
                dispatch(e, T, 1, 1, 128);
            } else {
                set_pipe(ctx, "dsa_sparse_mqa_fwd");
                id<MTLComputeCommandEncoder> e = ctx.compute();
                set_params(e, p);
                bind(e, b_dsa_qkv, 0, 1);
                bind(e, ds.k_cache, 0, 2);
                bind(e, ds.v_cache, 0, 3);
                bind(e, b_dsa_topk, 0, 4);
                bind(e, b_dsa_attn_out, 0, 5);
                dispatch(e, ceil_div(dsa_H, 4), T, 1, 128);
            }
        }
        WRef wo = make_wref(dw.wo);
        enc_linear(ctx, b_dsa_attn_out, 0, T, dsa_H * dsa_d, wo, mixer_out, 0, false);
    }

    void enc_dsa_cache_only(Ctx& ctx, int dsa_idx, uint32_t T, int seq_offset,
                            id<MTLBuffer> x_in) {
        DsaState& ds = dsa_states[dsa_idx];
        const DsaWeights& dw = ds.is_mtp ? mtp.dsa : blocks[ds.block].dsa;
        uint32_t total_len = (uint32_t)seq_offset + T;
        WRef wk_w = make_wref_slice(dw.wqkv, dsa_H * dsa_d, dsa_d);
        enc_linear(ctx, x_in, 0, T, D, wk_w, b_k_tmp, 0, false);
        WRef wv_w = make_wref_slice(dw.wqkv, dsa_H * dsa_d + dsa_d, dsa_d);
        enc_linear(ctx, x_in, 0, T, D, wv_w, b_v_tmp, 0, false);
        {
            DsaAttnParams p{};
            p.T = T;
            p.seq_offset = (uint32_t)seq_offset;
            p.total_len = total_len;
            p.num_heads = dsa_H;
            p.head_dim = dsa_d;
            p.topk = dsa_topk;
            p.page_size = PAGE;
            p.use_sparse = 0;
            p.scale = 1.0f / std::sqrt((float)dsa_d);
            p.pad0 = 0;
            if (use_int8_kv) {
                set_pipe(ctx, "dsa_kv_write_i8");
                id<MTLComputeCommandEncoder> e = ctx.compute();
                set_params(e, p);
                bind(e, b_k_tmp, 0, 1);
                bind(e, b_v_tmp, 0, 2);
                bind(e, ds.k_cache, 0, 3);
                bind(e, ds.v_cache, 0, 4);
                bind(e, ds.k_scales, 0, 5);
                bind(e, ds.v_scales, 0, 6);
                dispatch(e, T, 1, 1, 256);
            } else {
                set_pipe(ctx, "dsa_kv_write_f16");
                id<MTLComputeCommandEncoder> e = ctx.compute();
                set_params(e, p);
                bind(e, b_k_tmp, 0, 1);
                bind(e, b_v_tmp, 0, 2);
                bind(e, ds.k_cache, 0, 3);
                bind(e, ds.v_cache, 0, 4);
                dispatch(e, ceil_div(T * dsa_d, 256), 1, 1, 256);
            }
        }
        WRef wk = make_wref(dw.wk);
        enc_linear(ctx, x_in, 0, T, D, wk, b_dsa_k_idx, 0, false);
        {
            set_pipe(ctx, "dsa_indexer_k_norm_write");
            id<MTLComputeCommandEncoder> e = ctx.compute();
            DsaIndexerParams ip{};
            ip.T = T;
            ip.seq_offset = (uint32_t)seq_offset;
            ip.total_len = total_len;
            ip.n_heads = dsa_Hidx;
            ip.head_dim = dsa_didx;
            ip.topk = dsa_topk;
            ip.w_scale = (1.0f / std::sqrt((float)dsa_didx)) * (1.0f / std::sqrt((float)dsa_Hidx));
            ip.norm_eps = mc.dsa_index_norm_eps;
            set_params(e, ip);
            bind(e, b_dsa_k_idx, 0, 1);
            bind_desc(e, dw.knorm_w, 2);
            bind_desc(e, dw.knorm_b, 3);
            bind(e, ds.k_idx_cache, 0, 4);
            dispatch(e, T, 1, 1, 128);
        }
    }

    // Paged & Continuous-Batching DSA encoder (handles single-slot paged 1M KV
    // AND C=1..4 concurrent agents with per-slot page tables & independent lengths).
    void enc_dsa_paged(Ctx& ctx, int dsa_idx, uint32_t T, int slot_id, int seq_offset,
                       bool is_batch, uint32_t batch_max_len,
                       id<MTLBuffer> x_in, id<MTLBuffer> mixer_out) {
        DsaState& ds = dsa_states[dsa_idx];
        const DsaWeights& dw = ds.is_mtp ? mtp.dsa : blocks[ds.block].dsa;
        uint32_t total_len = is_batch ? batch_max_len : ((uint32_t)seq_offset + T);
        bool use_sparse = (total_len > dsa_topk);
        float scale = 1.0f / std::sqrt((float)dsa_d);

        WRef wqkv = make_wref(dw.wqkv);
        enc_linear(ctx, x_in, 0, T, D, wqkv, b_dsa_qkv, 0, false);

        DsaPagedParams pp{};
        pp.T = T;
        pp.slot_id = (uint32_t)slot_id;
        pp.seq_offset = (uint32_t)seq_offset;
        pp.total_len = total_len;
        pp.num_heads = dsa_H;
        pp.head_dim = dsa_d;
        pp.topk = dsa_topk;
        pp.pt_stride = pt_stride;
        pp.use_sparse = use_sparse ? 1u : 0u;
        pp.num_splits = 16u;
        pp.scale = scale;
        pp.norm_eps = mc.dsa_index_norm_eps;
        pp.q_stride = dsa_wqkv_dim;
        pp.is_batch = is_batch ? 1u : 0u;

        if (use_int8_kv) {
            set_pipe(ctx, "dsa_kv_write_paged_i8");
            id<MTLComputeCommandEncoder> e = ctx.compute();
            set_params(e, pp);
            bind(e, b_dsa_qkv, (NSUInteger)(dsa_H * dsa_d) * 2, 1);
            bind(e, b_dsa_qkv, (NSUInteger)(dsa_H * dsa_d + dsa_d) * 2, 2);
            bind(e, ds.k_cache, 0, 3);
            bind(e, ds.v_cache, 0, 4);
            bind(e, ds.k_scales, 0, 5);
            bind(e, ds.v_scales, 0, 6);
            bind(e, b_page_table, 0, 7);
            bind(e, b_batch_slots, 0, 8);
            bind(e, b_batch_pos, 0, 9);
            dispatch(e, T, 1, 1, 256);
        } else {
            set_pipe(ctx, "dsa_kv_write_paged_f16");
            id<MTLComputeCommandEncoder> e = ctx.compute();
            set_params(e, pp);
            bind(e, b_dsa_qkv, (NSUInteger)(dsa_H * dsa_d) * 2, 1);
            bind(e, b_dsa_qkv, (NSUInteger)(dsa_H * dsa_d + dsa_d) * 2, 2);
            bind(e, ds.k_cache, 0, 3);
            bind(e, ds.v_cache, 0, 4);
            bind(e, b_page_table, 0, 5);
            bind(e, b_batch_slots, 0, 6);
            bind(e, b_batch_pos, 0, 7);
            dispatch(e, ceil_div(T * dsa_d, 256), 1, 1, 256);
        }

        WRef wk = make_wref(dw.wk);
        enc_linear(ctx, x_in, 0, T, D, wk, b_dsa_k_idx, 0, false);

        DsaPagedParams ip = pp;
        ip.num_heads = dsa_Hidx;
        ip.head_dim = dsa_didx;
        ip.scale = (1.0f / std::sqrt((float)dsa_didx)) * (1.0f / std::sqrt((float)dsa_Hidx));
        {
            set_pipe(ctx, "dsa_indexer_k_norm_write_paged");
            id<MTLComputeCommandEncoder> e = ctx.compute();
            set_params(e, ip);
            bind(e, b_dsa_k_idx, 0, 1);
            bind_desc(e, dw.knorm_w, 2);
            bind_desc(e, dw.knorm_b, 3);
            bind(e, ds.k_idx_cache, 0, 4);
            bind(e, b_page_table, 0, 5);
            bind(e, b_batch_slots, 0, 6);
            bind(e, b_batch_pos, 0, 7);
            dispatch(e, T, 1, 1, 128);
        }

        if (use_sparse) {
            enc_layer_norm_f16(ctx, T, D, mc.dsa_index_norm_eps, x_in, dw.qnorm_w, dw.qnorm_b,
                               b_dsa_ln_x);
            WRef wq_b = make_wref(dw.wq_b);
            enc_linear(ctx, b_dsa_ln_x, 0, T, D, wq_b, b_dsa_q_idx, 0, false);
            WRef wproj = make_wref(dw.wproj);
            enc_linear(ctx, x_in, 0, T, D, wproj, b_dsa_w_idx, 0, true);

            uint32_t T_tile = std::min<uint32_t>(
                T, std::max<uint32_t>(1u, (uint32_t)(dsa_idx_scores_cap / std::max<uint32_t>(1u, total_len))));
            for (uint32_t t0 = 0; t0 < T; t0 += T_tile) {
                uint32_t T_sub = std::min<uint32_t>(T_tile, T - t0);
                DsaPagedParams ip_sub = ip;
                ip_sub.T = T_sub;
                ip_sub.seq_offset = (uint32_t)seq_offset + t0;
                ip_sub.total_len = total_len;
                if (!is_batch && T_sub >= 8) {
                    set_pipe(ctx, "dsa_indexer_scores_nax_paged");
                    id<MTLComputeCommandEncoder> e = ctx.compute();
                    set_params(e, ip_sub);
                    bind(e, b_dsa_q_idx, (NSUInteger)t0 * dsa_Hidx * dsa_didx * 2, 1);
                    bind(e, ds.k_idx_cache, 0, 2);
                    bind(e, b_dsa_w_idx, (NSUInteger)t0 * dsa_Hidx * 4, 3);
                    bind(e, b_dsa_idx_scores, 0, 4);
                    bind(e, b_page_table, 0, 5);
                    dispatch(e, ceil_div(total_len, 64), ceil_div(T_sub, 32), 1, 128);
                } else {
                    set_pipe(ctx, "dsa_indexer_scores_smallm_paged");
                    id<MTLComputeCommandEncoder> e = ctx.compute();
                    set_params(e, ip_sub);
                    bind(e, b_dsa_q_idx, (NSUInteger)t0 * dsa_Hidx * dsa_didx * 2, 1);
                    bind(e, ds.k_idx_cache, 0, 2);
                    bind(e, b_dsa_w_idx, (NSUInteger)t0 * dsa_Hidx * 4, 3);
                    bind(e, b_dsa_idx_scores, 0, 4);
                    bind(e, b_page_table, 0, 5);
                    bind(e, b_batch_slots, (NSUInteger)t0 * 4, 6);
                    bind(e, b_batch_pos, (NSUInteger)t0 * 4, 7);
                    dispatch(e, ceil_div(total_len, 64), T_sub, 1, 256);
                }
                if (T_sub <= 8 && total_len > 16384 && b_dsa_radix_hist != nil) {
                    const uint32_t RS = 64u;
                    DsaPagedParams rp = ip_sub;
                    rp.num_splits = RS;
                    set_pipe(ctx, "dsa_radix_hist1_paged");
                    id<MTLComputeCommandEncoder> e = ctx.compute();
                    set_params(e, rp);
                    bind(e, b_dsa_idx_scores, 0, 1);
                    bind(e, b_dsa_radix_hist, 0, 2);
                    bind(e, b_batch_pos, (NSUInteger)t0 * 4, 3);
                    dispatch(e, RS, T_sub, 1, 256);

                    set_pipe(ctx, "dsa_radix_reduce_bin1");
                    e = ctx.compute();
                    set_params(e, rp);
                    bind(e, b_dsa_radix_hist, 0, 1);
                    bind(e, b_dsa_radix_meta, 0, 2);
                    bind(e, b_dsa_topk, (NSUInteger)t0 * dsa_topk * 4, 3);
                    bind(e, b_batch_pos, (NSUInteger)t0 * 4, 4);
                    dispatch(e, T_sub, 1, 1, 256);

                    set_pipe(ctx, "dsa_radix_emit1_hist2_paged");
                    e = ctx.compute();
                    set_params(e, rp);
                    bind(e, b_dsa_idx_scores, 0, 1);
                    bind(e, b_dsa_radix_hist, 0, 2);
                    bind(e, b_dsa_radix_meta, 0, 3);
                    bind(e, b_dsa_topk, (NSUInteger)t0 * dsa_topk * 4, 4);
                    bind(e, b_batch_pos, (NSUInteger)t0 * 4, 5);
                    dispatch(e, RS, T_sub, 1, 256);

                    set_pipe(ctx, "dsa_radix_reduce_bin2");
                    e = ctx.compute();
                    set_params(e, rp);
                    bind(e, b_dsa_radix_hist, 0, 1);
                    bind(e, b_dsa_radix_meta, 0, 2);
                    dispatch(e, T_sub, 1, 1, 256);

                    rp.use_sparse = 0u;
                    set_pipe(ctx, "dsa_radix_emit2_paged");
                    e = ctx.compute();
                    set_params(e, rp);
                    bind(e, b_dsa_idx_scores, 0, 1);
                    bind(e, b_dsa_radix_meta, 0, 2);
                    bind(e, b_dsa_topk, (NSUInteger)t0 * dsa_topk * 4, 3);
                    bind(e, b_batch_pos, (NSUInteger)t0 * 4, 4);
                    dispatch(e, RS, T_sub, 1, 256);

                    rp.use_sparse = 1u;
                    set_pipe(ctx, "dsa_radix_emit2_paged");
                    e = ctx.compute();
                    set_params(e, rp);
                    bind(e, b_dsa_idx_scores, 0, 1);
                    bind(e, b_dsa_radix_meta, 0, 2);
                    bind(e, b_dsa_topk, (NSUInteger)t0 * dsa_topk * 4, 3);
                    bind(e, b_batch_pos, (NSUInteger)t0 * 4, 4);
                    dispatch(e, RS, T_sub, 1, 256);
                } else {
                    set_pipe(ctx, "dsa_indexer_radix_topk_paged");
                    id<MTLComputeCommandEncoder> e = ctx.compute();
                    set_params(e, ip_sub);
                    bind(e, b_dsa_idx_scores, 0, 1);
                    bind(e, b_dsa_topk, (NSUInteger)t0 * dsa_topk * 4, 2);
                    bind(e, b_batch_pos, (NSUInteger)t0 * 4, 3);
                    dispatch(e, T_sub, 1, 1, 256);
                }
            }
        }

        if (T <= 8 && total_len >= 128 && dsa_d == 256) {
            const uint32_t NS = 16;
            pp.num_splits = NS;
            if (use_int8_kv) {
                set_pipe(ctx, "dsa_mqa_decode_splitk_paged_i8");
                id<MTLComputeCommandEncoder> e = ctx.compute();
                set_params(e, pp);
                bind(e, b_dsa_qkv, 0, 1);
                bind(e, ds.k_cache, 0, 2);
                bind(e, ds.v_cache, 0, 3);
                bind(e, ds.k_scales, 0, 4);
                bind(e, ds.v_scales, 0, 5);
                bind(e, b_dsa_topk, 0, 6);
                bind(e, b_dsa_split_out, 0, 7);
                bind(e, b_dsa_split_m, 0, 8);
                bind(e, b_dsa_split_l, 0, 9);
                bind(e, b_page_table, 0, 10);
                bind(e, b_batch_slots, 0, 11);
                bind(e, b_batch_pos, 0, 12);
                dispatch(e, dsa_H, NS, T, 32);
            } else {
                set_pipe(ctx, "dsa_mqa_decode_splitk_paged_f16");
                id<MTLComputeCommandEncoder> e = ctx.compute();
                set_params(e, pp);
                bind(e, b_dsa_qkv, 0, 1);
                bind(e, ds.k_cache, 0, 2);
                bind(e, ds.v_cache, 0, 3);
                bind(e, b_dsa_topk, 0, 4);
                bind(e, b_dsa_split_out, 0, 5);
                bind(e, b_dsa_split_m, 0, 6);
                bind(e, b_dsa_split_l, 0, 7);
                bind(e, b_page_table, 0, 8);
                bind(e, b_batch_slots, 0, 9);
                bind(e, b_batch_pos, 0, 10);
                dispatch(e, dsa_H, NS, T, 32);
            }
            DsaAttnParams cp{};
            cp.T = T;
            cp.num_heads = dsa_H;
            cp.head_dim = dsa_d;
            cp.pad1 = NS;
            set_pipe(ctx, "dsa_mqa_decode_combine");
            id<MTLComputeCommandEncoder> e = ctx.compute();
            set_params(e, cp);
            bind(e, b_dsa_split_out, 0, 1);
            bind(e, b_dsa_split_m, 0, 2);
            bind(e, b_dsa_split_l, 0, 3);
            bind(e, b_dsa_attn_out, 0, 4);
            dispatch(e, dsa_H, T, 1, 32);
        } else if (!is_batch && T > 8 && dsa_H == 16 && dsa_d == 256) {
            if (use_int8_kv) {
                set_pipe(ctx, "dsa_sparse_mqa_nax_paged_i8");
                id<MTLComputeCommandEncoder> e = ctx.compute();
                set_params(e, pp);
                bind(e, b_dsa_qkv, 0, 1);
                bind(e, ds.k_cache, 0, 2);
                bind(e, ds.v_cache, 0, 3);
                bind(e, ds.k_scales, 0, 4);
                bind(e, ds.v_scales, 0, 5);
                bind(e, b_dsa_topk, 0, 6);
                bind(e, b_dsa_attn_out, 0, 7);
                bind(e, b_page_table, 0, 8);
                dispatch(e, T, 1, 1, 128);
            } else {
                set_pipe(ctx, "dsa_sparse_mqa_nax_paged_f16");
                id<MTLComputeCommandEncoder> e = ctx.compute();
                set_params(e, pp);
                bind(e, b_dsa_qkv, 0, 1);
                bind(e, ds.k_cache, 0, 2);
                bind(e, ds.v_cache, 0, 3);
                bind(e, b_dsa_topk, 0, 4);
                bind(e, b_dsa_attn_out, 0, 5);
                bind(e, b_page_table, 0, 6);
                dispatch(e, T, 1, 1, 128);
            }
        } else if (use_int8_kv) {
            set_pipe(ctx, "dsa_sparse_mqa_fwd_paged_i8");
            id<MTLComputeCommandEncoder> e = ctx.compute();
            set_params(e, pp);
            bind(e, b_dsa_qkv, 0, 1);
            bind(e, ds.k_cache, 0, 2);
            bind(e, ds.v_cache, 0, 3);
            bind(e, ds.k_scales, 0, 4);
            bind(e, ds.v_scales, 0, 5);
            bind(e, b_dsa_topk, 0, 6);
            bind(e, b_dsa_attn_out, 0, 7);
            bind(e, b_page_table, 0, 8);
            bind(e, b_batch_slots, 0, 9);
            bind(e, b_batch_pos, 0, 10);
            dispatch(e, ceil_div(dsa_H, 4), T, 1, 128);
        } else {
            set_pipe(ctx, "dsa_sparse_mqa_fwd_paged_f16");
            id<MTLComputeCommandEncoder> e = ctx.compute();
            set_params(e, pp);
            bind(e, b_dsa_qkv, 0, 1);
            bind(e, ds.k_cache, 0, 2);
            bind(e, ds.v_cache, 0, 3);
            bind(e, b_dsa_topk, 0, 4);
            bind(e, b_dsa_attn_out, 0, 5);
            bind(e, b_page_table, 0, 6);
            bind(e, b_batch_slots, 0, 7);
            bind(e, b_batch_pos, 0, 8);
            dispatch(e, ceil_div(dsa_H, 4), T, 1, 128);
        }

        WRef wo = make_wref(dw.wo);
        enc_linear(ctx, b_dsa_attn_out, 0, T, dsa_H * dsa_d, wo, mixer_out, 0, false);
    }

    // -----------------------------------------------------------------------
    // MoE
    // -----------------------------------------------------------------------
    uint64_t enc_moe_router_signal(Ctx& ctx, const MoeWeights& mw, uint32_t T,
                                   id<MTLBuffer> x_shortcut, uint32_t moe_layer_idx,
                                   bool split_pass) {
        WRef gate = make_wref(mw.gate);
        enc_linear(ctx, x_shortcut, 0, T, D, gate, b_router_logits, 0, true);
        {
            set_pipe(ctx, "moe_router_topk");
            id<MTLComputeCommandEncoder> e = ctx.compute();
            MoeRouterParams p{};
            p.T = T;
            p.num_experts = moe_E;
            p.top_k = moe_K;
            p.routed_scale = mc.moe_routed_scale;
            set_params(e, p);
            bind(e, b_router_logits, 0, 1);
            bind_desc(e, mw.biases, 2);
            bind(e, b_topk_ids, 0, 3);
            bind(e, b_topk_weights, 0, 4);
            dispatch(e, T, 1, 1, 256);
        }
        ctx.end();
        uint64_t sig = ++offload.next_event_val;
        [ctx.cb encodeSignalEvent:offload.ev_router_done value:sig];
        ctx.offload_steps.push_back({moe_layer_idx, T, sig, split_pass});
        return sig;
    }

    void enc_moe(Ctx& ctx, const MoeWeights& mw, uint32_t T, id<MTLBuffer> x_ffn,
                 id<MTLBuffer> x_shortcut, int moe_layer_idx = -1, uint64_t pre_sig = 0,
                 bool split_pass = false) {
        const bool use_offload = offload.enabled && moe_layer_idx >= 0 &&
                                 moe_layer_idx < (int)offload.num_layers;
        uint64_t sig = pre_sig;

        // In naive offload mode, router runs AFTER mixer (right here before shared expert!)
        if (use_offload && sig == 0) {
            sig = enc_moe_router_signal(ctx, mw, T, x_shortcut, (uint32_t)moe_layer_idx, split_pass);
        }

        WRef sw1 = make_wref(mw.shared_w1);
        enc_linear(ctx, x_ffn, 0, T, D, sw1, b_shared_inter, 0, false);
        enc_clamped(ctx, (uint64_t)T * moe_inter, b_shared_inter, 0, b_shared_inter, 0,
                    mc.relu2_clamp_scale);
        WRef sw2 = make_wref(mw.shared_w2);
        enc_linear(ctx, b_shared_inter, 0, T, moe_inter, sw2, b_shared_out, 0, false);

        if (!use_offload) {
            WRef gate = make_wref(mw.gate);
            enc_linear(ctx, x_shortcut, 0, T, D, gate, b_router_logits, 0, true);
            {
                set_pipe(ctx, "moe_router_topk");
                id<MTLComputeCommandEncoder> e = ctx.compute();
                MoeRouterParams p{};
                p.T = T;
                p.num_experts = moe_E;
                p.top_k = moe_K;
                p.routed_scale = mc.moe_routed_scale;
                set_params(e, p);
                bind(e, b_router_logits, 0, 1);
                bind_desc(e, mw.biases, 2);
                bind(e, b_topk_ids, 0, 3);
                bind(e, b_topk_weights, 0, 4);
                dispatch(e, T, 1, 1, 256);
            }
        }
        WRef down = make_wref(mw.down);
        enc_linear(ctx, x_shortcut, 0, T, D, down, b_latent, 0, false);

        MoeExpertParams ep{};
        ep.T = T;
        ep.latent_dim = moe_latent;
        ep.inter_dim = moe_inter;
        ep.top_k = moe_K;
        ep.clamp_scale = mc.relu2_clamp_scale;
        id<MTLBuffer> tbuf = nil;
        NSUInteger toff = 0;
        id<MTLBuffer> w1_buf = nil;
        id<MTLBuffer> w2_buf = nil;
        uint32_t w2_flags = 0;
        if (use_offload) {
            uint32_t li = (uint32_t)moe_layer_idx;
            ep.w1_lut_scale = offload.hdr.w1_lut_scale[li];
            ep.w2_lut_scale = offload.hdr.w2_lut_scale[li];
            ep.pad0 = offload.hdr.w1_flags[li];
            w2_flags = offload.hdr.w2_flags[li];
            std::memcpy(ep.w1_lut, offload.hdr.w1_lut[li], 8);
            std::memcpy(ep.w2_lut, offload.hdr.w2_lut[li], 8);
            tbuf = offload.b_dyn_tables[li];
            toff = 0;
            w1_buf = offload.cache_buffer_for_layer(li);
            w2_buf = offload.cache_buffer_for_layer(li);
        } else {
            ep.w1_lut_scale = mw.w1_blob->lut_scale;
            ep.w2_lut_scale = mw.w2_blob->lut_scale;
            ep.pad0 = mw.w1_blob->flags;
            w2_flags = mw.w2_blob->flags;
            std::memcpy(ep.w1_lut, mw.w1_blob->lut, 8);
            std::memcpy(ep.w2_lut, mw.w2_blob->lut, 8);
            tbuf = model->slab_buffer(mw.table->slab_id);
            toff = (NSUInteger)mw.table->data_offset;
            w1_buf = model->slab_buffer(mw.w1_blob->slab_id);
            w2_buf = model->slab_buffer(mw.w2_blob->slab_id);
        }

        if (use_offload && T == 1 && split_pass) {
            // Hit-First Split Execution via pre-encoded chained CBs (ZERO encodeWaitForEvent!)
            MoeExpertParams ep2 = ep;
            ep2.pad0 = w2_flags;

            ctx.offload_steps.back().hits_cb = split_ctx_cb(ctx);
            {
                set_pipe(ctx, "moe_experts_w1_act");
                id<MTLComputeCommandEncoder> e = ctx.compute();
                set_params(e, ep);
                bind(e, b_latent, 0, 1);
                bind(e, offload.b_topk_hits, 0, 2);
                bind(e, tbuf, toff, 3);
                bind(e, w1_buf, 0, 4);
                bind(e, b_expert_inter, 0, 5);
                dispatch(e, ceil_div(moe_inter, 128), T * moe_K, 1, 128);

                set_pipe(ctx, "moe_experts_w2_slot");
                e = ctx.compute();
                set_params(e, ep2);
                bind(e, b_expert_inter, 0, 1);
                bind(e, offload.b_topk_hits, 0, 2);
                bind(e, b_topk_weights, 0, 3);
                bind(e, tbuf, toff, 4);
                bind(e, w2_buf, 0, 5);
                bind(e, b_expert_slot_out, 0, 6);
                dispatch(e, ceil_div(moe_latent, 32), T * moe_K, 1, 256);
            }
            ctx.offload_steps.back().next_cb = split_ctx_cb(ctx);
            {
                set_pipe(ctx, "moe_experts_w1_act");
                id<MTLComputeCommandEncoder> e = ctx.compute();
                set_params(e, ep);
                bind(e, b_latent, 0, 1);
                bind(e, offload.b_topk_misses, 0, 2);
                bind(e, tbuf, toff, 3);
                bind(e, w1_buf, 0, 4);
                bind(e, b_expert_inter, 0, 5);
                [e dispatchThreadgroupsWithIndirectBuffer:offload.b_split_ind_w1
                                     indirectBufferOffset:0
                                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                set_pipe(ctx, "moe_experts_w2_slot");
                e = ctx.compute();
                set_params(e, ep2);
                bind(e, b_expert_inter, 0, 1);
                bind(e, offload.b_topk_misses, 0, 2);
                bind(e, b_topk_weights, 0, 3);
                bind(e, tbuf, toff, 4);
                bind(e, w2_buf, 0, 5);
                bind(e, b_expert_slot_out, 0, 6);
                [e dispatchThreadgroupsWithIndirectBuffer:offload.b_split_ind_w2
                                     indirectBufferOffset:0
                                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                set_pipe(ctx, "moe_experts_w2_sum");
                e = ctx.compute();
                set_params(e, ep2);
                bind(e, b_expert_slot_out, 0, 1);
                bind(e, b_routed_latent, 0, 2);
                dispatch(e, ceil_div(T * moe_latent, 256), 1, 1, 256);
            }
        } else {
            if (use_offload) {
                static bool single_cb = (getenv("MACHONK_OFFLOAD_SINGLE_CB") != nullptr);
                if (single_cb) {
                    ctx.end();
                    [ctx.cb encodeWaitForEvent:offload.ev_experts_ready value:sig];
                } else {
                    // Pre-encoded chained CB (ZERO encodeWaitForEvent -> eliminates Apple AGX 37-75ms wait stalls!)
                    ctx.offload_steps.back().next_cb = split_ctx_cb(ctx);
                }
            }
            if (T == 1) {
                {
                    set_pipe(ctx, "moe_experts_w1_act");
                    id<MTLComputeCommandEncoder> e = ctx.compute();
                    set_params(e, ep);
                    bind(e, b_latent, 0, 1);
                    bind(e, b_topk_ids, 0, 2);
                    bind(e, tbuf, toff, 3);
                    bind(e, w1_buf, 0, 4);
                    bind(e, b_expert_inter, 0, 5);
                    dispatch(e, ceil_div(moe_inter, 128), T * moe_K, 1, 128);
                }
                {
                    MoeExpertParams ep2 = ep;
                    ep2.pad0 = w2_flags;
                    set_pipe(ctx, "moe_experts_w2_slot");
                    id<MTLComputeCommandEncoder> e = ctx.compute();
                    set_params(e, ep2);
                    bind(e, b_expert_inter, 0, 1);
                    bind(e, b_topk_ids, 0, 2);
                    bind(e, b_topk_weights, 0, 3);
                    bind(e, tbuf, toff, 4);
                    bind(e, w2_buf, 0, 5);
                    bind(e, b_expert_slot_out, 0, 6);
                    dispatch(e, ceil_div(moe_latent, 32), T * moe_K, 1, 256);

                    set_pipe(ctx, "moe_experts_w2_sum");
                    e = ctx.compute();
                    set_params(e, ep2);
                    bind(e, b_expert_slot_out, 0, 1);
                    bind(e, b_routed_latent, 0, 2);
                    dispatch(e, ceil_div(T * moe_latent, 256), 1, 1, 256);
                }
            } else {
                // Token-grouped MoE with compact work-tile indirect dispatch:
                //   T <= 8: pure SIMT over ONLY active experts
                //   T > 8:  M5 NAX 32x64x32 FP16xFP16 (zero INT8 ReLU^2 quant error!) or 32x128x32 INT8xINT8
                const bool use_f16_moe_nax =
                    (use_offload && tok_emb->dtype == MCHK_F16 && getenv("MACHONK_MOE_NAX_I8") == nullptr) ||
                    (getenv("MACHONK_MOE_NAX_F16") != nullptr);
                {
                    set_pipe(ctx, "moe_group_sort");
                    id<MTLComputeCommandEncoder> e = ctx.compute();
                    MoeExpertParams sp = ep;
                    sp.pad0 = moe_E | (use_f16_moe_nax ? (1u << 16u) : 0u);
                    set_params(e, sp);
                    bind(e, b_topk_ids, 0, 1);
                    bind(e, b_topk_weights, 0, 2);
                    bind(e, b_moe_tiles, 0, 3);
                    bind(e, b_moe_sorted_tok, 0, 4);
                    bind(e, b_moe_sorted_slot, 0, 5);
                    bind(e, b_moe_sorted_wt, 0, 6);
                    bind(e, b_moe_indirect_w1, 0, 7);
                    bind(e, b_moe_indirect_w2, 0, 8);
                    dispatch(e, 1, 1, 1, 256);
                }
                if (T <= 8) {
                    set_pipe(ctx, "moe_grouped_w1_simt");
                    id<MTLComputeCommandEncoder> e = ctx.compute();
                    set_params(e, ep);
                    bind(e, b_latent, 0, 1);
                    bind(e, b_moe_tiles, 0, 2);
                    bind(e, b_moe_sorted_tok, 0, 3);
                    bind(e, tbuf, toff, 4);
                    bind(e, w1_buf, 0, 5);
                    bind(e, b_expert_inter, 0, 6);
                    [e dispatchThreadgroupsWithIndirectBuffer:b_moe_indirect_w1
                                         indirectBufferOffset:0
                                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    MoeExpertParams ep2 = ep;
                    ep2.pad0 = w2_flags;
                    set_pipe(ctx, "moe_grouped_w2_simt");
                    e = ctx.compute();
                    set_params(e, ep2);
                    bind(e, b_expert_inter, 0, 1);
                    bind(e, b_moe_tiles, 0, 2);
                    bind(e, b_moe_sorted_slot, 0, 3);
                    bind(e, b_moe_sorted_wt, 0, 4);
                    bind(e, tbuf, toff, 5);
                    bind(e, w2_buf, 0, 6);
                    bind(e, b_expert_slot_out, 0, 7);
                    [e dispatchThreadgroupsWithIndirectBuffer:b_moe_indirect_w2
                                         indirectBufferOffset:0
                                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    set_pipe(ctx, "moe_experts_w2_sum");
                    e = ctx.compute();
                    set_params(e, ep2);
                    bind(e, b_expert_slot_out, 0, 1);
                    bind(e, b_routed_latent, 0, 2);
                    dispatch(e, ceil_div(T * moe_latent, 256), 1, 1, 256);
                } else if (use_f16_moe_nax) {
                    set_pipe(ctx, "moe_grouped_w1_act_nax_f16");
                    id<MTLComputeCommandEncoder> e = ctx.compute();
                    set_params(e, ep);
                    bind(e, b_latent, 0, 1);
                    bind(e, b_moe_tiles, 0, 2);
                    bind(e, b_moe_sorted_tok, 0, 3);
                    bind(e, tbuf, toff, 4);
                    bind(e, w1_buf, 0, 5);
                    bind(e, b_moe_act_i8, 0, 6);
                    [e dispatchThreadgroupsWithIndirectBuffer:b_moe_indirect_w1
                                         indirectBufferOffset:0
                                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    MoeExpertParams ep2 = ep;
                    ep2.pad0 = w2_flags;
                    set_pipe(ctx, "moe_grouped_w2_nax_f16");
                    e = ctx.compute();
                    set_params(e, ep2);
                    bind(e, b_moe_act_i8, 0, 1);
                    bind(e, b_moe_tiles, 0, 2);
                    bind(e, b_moe_sorted_slot, 0, 3);
                    bind(e, b_moe_sorted_wt, 0, 4);
                    bind(e, tbuf, toff, 5);
                    bind(e, w2_buf, 0, 6);
                    bind(e, b_expert_slot_out, 0, 7);
                    [e dispatchThreadgroupsWithIndirectBuffer:b_moe_indirect_w2
                                         indirectBufferOffset:0
                                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    set_pipe(ctx, "moe_experts_w2_sum");
                    e = ctx.compute();
                    set_params(e, ep2);
                    bind(e, b_expert_slot_out, 0, 1);
                    bind(e, b_routed_latent, 0, 2);
                    dispatch(e, ceil_div(T * moe_latent, 256), 1, 1, 256);
                } else {
                    set_pipe(ctx, "quantize_act_int8_blk32_f32");
                    id<MTLComputeCommandEncoder> e = ctx.compute();
                    GemmParams qp{};
                    qp.M = T;
                    qp.K = moe_latent;
                    set_params(e, qp);
                    bind(e, b_latent, 0, 1);
                    bind(e, b_lin_act_i8, 0, 2);
                    bind(e, b_lin_act_sc, 0, 3);
                    dispatch(e, ceil_div(T * ceil_div(moe_latent, 32), 4), 1, 1, 128);

                    set_pipe(ctx, "moe_grouped_w1_act_nax");
                    e = ctx.compute();
                    set_params(e, ep);
                    bind(e, b_lin_act_i8, 0, 1);
                    bind(e, b_lin_act_sc, 0, 2);
                    bind(e, b_moe_tiles, 0, 3);
                    bind(e, b_moe_sorted_tok, 0, 4);
                    bind(e, tbuf, toff, 5);
                    bind(e, w1_buf, 0, 6);
                    bind(e, b_moe_act_i8, 0, 7);
                    bind(e, b_moe_act_sc, 0, 8);
                    [e dispatchThreadgroupsWithIndirectBuffer:b_moe_indirect_w1
                                         indirectBufferOffset:0
                                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    MoeExpertParams ep2 = ep;
                    ep2.pad0 = w2_flags;
                    set_pipe(ctx, "moe_grouped_w2_nax");
                    e = ctx.compute();
                    set_params(e, ep2);
                    bind(e, b_moe_act_i8, 0, 1);
                    bind(e, b_moe_act_sc, 0, 2);
                    bind(e, b_moe_tiles, 0, 3);
                    bind(e, b_moe_sorted_slot, 0, 4);
                    bind(e, b_moe_sorted_wt, 0, 5);
                    bind(e, tbuf, toff, 6);
                    bind(e, w2_buf, 0, 7);
                    bind(e, b_expert_slot_out, 0, 8);
                    [e dispatchThreadgroupsWithIndirectBuffer:b_moe_indirect_w2
                                         indirectBufferOffset:0
                                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    set_pipe(ctx, "moe_experts_w2_sum");
                    e = ctx.compute();
                    set_params(e, ep2);
                    bind(e, b_expert_slot_out, 0, 1);
                    bind(e, b_routed_latent, 0, 2);
                    dispatch(e, ceil_div(T * moe_latent, 256), 1, 1, 256);
                }
            }
        }
        enc_rms_f16(ctx, T, moe_latent, mc.norm_eps, b_routed_latent, 0, mw.expert_norm,
                    b_routed_norm, 0, 0);
        WRef up = make_wref(mw.up);
        enc_linear(ctx, b_routed_norm, 0, T, moe_latent, up, b_routed_out, 0, false);
    }

    // -----------------------------------------------------------------------
    // Target transformer blocks (with cross-block fused wide write+read!)
    // Leaves final normalized hidden state directly in b_target_hidden!
    // -----------------------------------------------------------------------
    int enc_target_blocks(Ctx& ctx, uint32_t T, int seq_offset, bool verify_mode,
                          const std::unordered_map<int, id<MTLBuffer>>* block_dumps,
                          int slot_id = 0, bool is_batch = false, uint32_t batch_max_len = 0,
                          bool use_paged = false) {
        int cur = 0;
        const uint32_t s3d = S * D;
        const int NB = (int)blocks.size();
        if (NB == 0) {
            enc_final_readout(ctx, T, cur);
            return cur;
        }
        // Initial read for block 0
        {
            const BlockWeights& b0 = blocks[0];
            bool is_moe0 = (b0.ffn_type == MCHK_FFN_MOE);
            enc_wide_step(ctx, T, b_streams[cur], b_streams[cur], b_zero, b_zero, nullptr, nullptr,
                          b0.attn_read, b0.attn_norm, b_x_mixer, 0, b0.shortcut_read,
                          b0.shortcut_norm, b_x_shortcut, 0, false, is_moe0);
        }

        int moe_idx = 0;
        for (int b = 0; b < NB; b++) {
            const BlockWeights& bw = blocks[b];
            const bool has_next = (b + 1 < NB);
            const BlockWeights* nbw = has_next ? &blocks[b + 1] : nullptr;
            const bool next_is_moe = has_next && (nbw->ffn_type == MCHK_FFN_MOE);

            // SHORTCUT MoE ASYNC SSD PREFETCH:
            // Because x_shortcut is ready BEFORE the mixer, run router + signal CPU
            // I/O thread BEFORE enc_gdp / enc_dsa so SSD fetches overlap with Mixer + Shared!
            uint64_t pre_moe_sig = 0;
            bool pre_split = false;
            if (bw.ffn_type == MCHK_FFN_MOE && offload.enabled &&
                offload.mode != OffloadExpertManager::kNaive) {
                pre_split = (offload.mode == OffloadExpertManager::kSplit && T == 1);
                pre_moe_sig = enc_moe_router_signal(ctx, bw.moe, T, b_x_shortcut,
                                                    (uint32_t)moe_idx, pre_split);
            }

            if (bw.mixer_type == MCHK_MIXER_GDP) {
                int gi = block_to_gdp[b];
                enc_gdp(ctx, gi, T, verify_mode, (!is_batch && slot_id == 0 && T <= MVR), slot_id, is_batch);
            } else {
                int di = block_to_dsa[b];
                if (use_paged || is_batch || slot_id != 0) {
                    enc_dsa_paged(ctx, di, T, slot_id, seq_offset, is_batch, batch_max_len, b_x_mixer, b_mixer_out);
                } else {
                    enc_dsa(ctx, di, T, seq_offset, b_x_mixer, b_mixer_out);
                }
            }

            int nxt = 1 - cur;
            if (bw.ffn_type == MCHK_FFN_NONE) {
                // Fuse mixer write directly with next block's read (or final readout!)
                if (has_next) {
                    enc_wide_step(ctx, T, b_streams[cur], b_streams[nxt], b_mixer_out, b_zero,
                                  bw.attn_write, bw.attn_ret, nbw->attn_read, nbw->attn_norm,
                                  b_x_mixer, 0, nbw->shortcut_read, nbw->shortcut_norm,
                                  b_x_shortcut, 0, true, next_is_moe);
                } else {
                    enc_wide_step(ctx, T, b_streams[cur], b_streams[nxt], b_mixer_out, b_zero,
                                  bw.attn_write, bw.attn_ret, wide_readout, norm_w,
                                  b_target_hidden, 0, nullptr, nullptr, b_target_hidden, 0, true,
                                  false);
                }
                cur = nxt;
            } else {
                enc_wide_step(ctx, T, b_streams[cur], b_streams[nxt], b_mixer_out, b_zero,
                              bw.attn_write, bw.attn_ret, bw.ffn_read, bw.ffn_norm, b_x_ffn, 0,
                              nullptr, nullptr, b_x_ffn, 0, true, false);
                cur = nxt;
                id<MTLBuffer> upd1 = nil;
                id<MTLBuffer> upd2 = nil;
                if (bw.ffn_type == MCHK_FFN_DENSE) {
                    WRef w1 = make_wref(bw.ffn_w1);
                    enc_linear(ctx, b_x_ffn, 0, T, D, w1, b_dense_inter, 0, false);
                    enc_clamped(ctx, (uint64_t)T * mc.dense_hidden_dim, b_dense_inter, 0,
                                b_dense_inter, 0, mc.relu2_clamp_scale);
                    WRef w2 = make_wref(bw.ffn_w2);
                    enc_linear(ctx, b_dense_inter, 0, T, mc.dense_hidden_dim, w2, b_ffn_out, 0,
                               false);
                    upd1 = b_ffn_out;
                    upd2 = b_zero;
                } else {
                    enc_moe(ctx, bw.moe, T, b_x_ffn, b_x_shortcut, moe_idx, pre_moe_sig, pre_split);
                    if (route_trace_fp && T == 1 && moe_idx < (int)route_trace_layers) {
                        blit_copy(ctx, b_topk_ids, 0, b_route_trace,
                                  (NSUInteger)moe_idx * moe_K * 4, (NSUInteger)moe_K * 4);
                    }
                    moe_idx++;
                    upd1 = b_shared_out;
                    upd2 = b_routed_out;
                }
                int nn = 1 - cur;
                if (has_next) {
                    enc_wide_step(ctx, T, b_streams[cur], b_streams[nn], upd1, upd2, bw.ffn_write,
                                  bw.ffn_ret, nbw->attn_read, nbw->attn_norm, b_x_mixer, 0,
                                  nbw->shortcut_read, nbw->shortcut_norm, b_x_shortcut, 0, true,
                                  next_is_moe);
                } else {
                    enc_wide_step(ctx, T, b_streams[cur], b_streams[nn], upd1, upd2, bw.ffn_write,
                                  bw.ffn_ret, wide_readout, norm_w, b_target_hidden, 0, nullptr,
                                  nullptr, b_target_hidden, 0, true, false);
                }
                cur = nn;
            }
            if (block_dumps) {
                auto it = block_dumps->find(b);
                if (it != block_dumps->end()) {
                    blit_copy(ctx, b_streams[cur], 0, it->second, 0,
                              (NSUInteger)T * s3d * 2);
                }
            }
        }
        return cur;
    }

    void run_target_core(Ctx& ctx, uint32_t T, int seq_offset, bool verify_mode, int& out_cur,
                         const std::unordered_map<int, id<MTLBuffer>>* block_dumps = nullptr,
                         int slot_id = 0, bool is_batch = false, uint32_t batch_max_len = 0,
                         bool use_paged = false) {
        enc_embed(ctx, b_ids, 0, T, b_embed, 0);
        enc_wide_init(ctx, T, b_embed, b_streams[0]);
        out_cur = enc_target_blocks(ctx, T, seq_offset, verify_mode, block_dumps,
                                    slot_id, is_batch, batch_max_len, use_paged);
    }

    void enc_final_readout(Ctx& ctx, uint32_t T, int cur) {
        // Cross-block fusion in enc_target_blocks already computed b_target_hidden!
        // Keep this helper only for NB==0 or explicit profile/fallback calls.
        if (blocks.empty()) {
            enc_wide_step(ctx, T, b_streams[cur], b_streams[cur], b_zero, b_zero, nullptr, nullptr,
                          wide_readout, norm_w, b_target_hidden, 0, nullptr, nullptr,
                          b_target_hidden, 0, false, false);
        }
    }

    // -----------------------------------------------------------------------
    // MTP
    // -----------------------------------------------------------------------
    void enc_mtp_build_concat(Ctx& ctx, uint32_t T, id<MTLBuffer> ids, NSUInteger ids_off_elems,
                              id<MTLBuffer> prev_hidden, NSUInteger prev_off_elems) {
        enc_embed(ctx, ids, ids_off_elems, T, b_embed, 0);
        set_pipe(ctx, "mtp_rms_concat_f16");
        id<MTLComputeCommandEncoder> e = ctx.compute();
        RmsNormParams rp{};
        rp.T = T;
        rp.D = D;
        rp.eps = mc.norm_eps;
        set_params(e, rp);
        bind(e, b_embed, 0, 1);
        bind(e, prev_hidden, prev_off_elems * 2, 2);
        bind_desc(e, mtp.norm_e, 3);
        bind_desc(e, mtp.norm_h, 4);
        bind(e, b_mtp_concat, 0, 5);
        dispatch(e, 2 * T, 1, 1, 256);
        WRef lin = make_wref(mtp.linear);
        enc_linear(ctx, b_mtp_concat, 0, T, 2 * D, lin, b_x_mixer, 0, false);
        enc_rms_f16(ctx, T, D, mc.norm_eps, b_x_mixer, 0, mtp.moe.shortcut_norm, b_x_shortcut, 0,
                    0);
        enc_rms_f16(ctx, T, D, mc.norm_eps, b_x_mixer, 0, mtp.attn_norm, b_x_ffn, 0, 0);
    }

    void enc_mtp_cache_only(Ctx& ctx, uint32_t T, int q_start, id<MTLBuffer> ids,
                            NSUInteger ids_off_elems, id<MTLBuffer> prev_hidden,
                            NSUInteger prev_off_elems) {
        enc_mtp_build_concat(ctx, T, ids, ids_off_elems, prev_hidden, prev_off_elems);
        enc_dsa_cache_only(ctx, mtp_dsa_index, T, q_start, b_x_ffn);
    }

    void enc_mtp_full(Ctx& ctx, uint32_t T, int q_start, id<MTLBuffer> ids,
                      NSUInteger ids_off_elems, id<MTLBuffer> prev_hidden,
                      NSUInteger prev_off_elems, id<MTLBuffer> out_x, NSUInteger out_x_off_elems,
                      id<MTLBuffer> logits_or_nil, uint32_t lm_vocab = 0) {
        enc_mtp_build_concat(ctx, T, ids, ids_off_elems, prev_hidden, prev_off_elems);
        uint64_t pre_sig = 0;
        bool pre_split = false;
        if (offload.enabled && offload.mode != OffloadExpertManager::kNaive &&
            mtp_moe_layer_idx < offload.num_layers) {
            pre_split = (offload.mode == OffloadExpertManager::kSplit && T == 1);
            pre_sig = enc_moe_router_signal(ctx, mtp.moe, T, b_x_shortcut, mtp_moe_layer_idx, pre_split);
        }
        enc_dsa(ctx, mtp_dsa_index, T, q_start, b_x_ffn, b_mixer_out);
        enc_add(ctx, (uint64_t)T * D, b_x_mixer, 0, b_mixer_out, 0, b_embed, 0);
        enc_rms_f16(ctx, T, D, mc.norm_eps, b_embed, 0, mtp.ffn_norm, b_x_ffn, 0, 0);
        enc_moe(ctx, mtp.moe, T, b_x_ffn, b_x_shortcut, (int)mtp_moe_layer_idx, pre_sig, pre_split);
        enc_add(ctx, (uint64_t)T * D, b_shared_out, 0, b_routed_out, 0, b_ffn_out, 0);
        enc_add(ctx, (uint64_t)T * D, b_embed, 0, b_ffn_out, 0, b_x_mixer, 0);
        enc_rms_f16(ctx, T, D, mc.norm_eps, b_x_mixer, 0, mtp.norm, out_x, out_x_off_elems, 0);
        if (logits_or_nil != nil) {
            enc_lm_head_vocab(ctx, T, out_x, out_x_off_elems, logits_or_nil, 0,
                              (lm_vocab > 0) ? lm_vocab : V);
        }
    }

    // -----------------------------------------------------------------------
    // GDP rollback helpers
    // -----------------------------------------------------------------------
    void enc_conv_backup(Ctx& ctx) {
        if (gdp_states.empty()) return;
        id<MTLBlitCommandEncoder> bl = ctx.blitEnc();
        NSUInteger slot_bytes = (NSUInteger)gdp_conv_dim * 3 * 2;
        for (auto& st : gdp_states) {
            [bl copyFromBuffer:st.conv_state
                    sourceOffset:0
                        toBuffer:st.conv_state
                 destinationOffset:slot_bytes
                            size:slot_bytes];
        }
    }

    void enc_rollbacks(Ctx& ctx) {
        if (pending_rollback_c <= 0) return;
        int c = pending_rollback_c;
        {
            id<MTLBlitCommandEncoder> bl = ctx.blitEnc();
            NSUInteger slot_bytes = (NSUInteger)gdp_conv_dim * 3 * 2;
            NSUInteger ssm_bytes = (NSUInteger)gdp_H * gdp_dv * gdp_dk * 4;
            for (auto& st : gdp_states) {
                [bl copyFromBuffer:st.conv_state
                        sourceOffset:slot_bytes
                            toBuffer:st.conv_state
                     destinationOffset:0
                                size:slot_bytes];
                [bl copyFromBuffer:st.ssm_snap
                        sourceOffset:(NSUInteger)(c - 1) * ssm_bytes
                            toBuffer:st.ssm_state
                     destinationOffset:0
                                size:ssm_bytes];
            }
        }
        for (int gi = 0; gi < (int)gdp_states.size(); gi++) {
            GdpState& st = gdp_states[gi];
            const BlockWeights& bw = blocks[st.block];
            set_pipe(ctx, "gdp_causal_conv1d_silu");
            id<MTLComputeCommandEncoder> e = ctx.compute();
            GdpConvParams p{};
            p.T = (uint32_t)c;
            p.conv_dim = gdp_conv_dim;
            p.kernel_size = gdp_K;
            p.is_prefill = 0;
            p.state_slot = 0;
            p.pad0 = gdp_qkv_dim;
            set_params(e, p);
            bind(e, st.raw_qkv, 0, 1);
            bind_desc(e, bw.gdp_conv, 2);
            bind(e, st.conv_state, 0, 3);
            bind(e, b_gdp_conv, 0, 4);
            dispatch(e, ceil_div(gdp_conv_dim, 256), 1, 1, 256);
        }
        pending_rollback_c = 0;
    }

    // -----------------------------------------------------------------------
    // Init
    // -----------------------------------------------------------------------
    bool init(MchkModel* m, id<MTLDevice> dev, id<MTLResidencySet> rs, const EngineConfig& c,
              std::string* err) {
        model = m;
        cfg = c;
        device = dev;
        residency = rs;
        mc = m->config();
        D = mc.dim;
        V = mc.vocab_size;
        S = mc.num_residual_streams;
        PAGE = (uint32_t)std::max(1, c.kv_page_size);
        if (PAGE != 64) PAGE = 64;
        MVR = (uint32_t)std::max(1, c.max_mtp) + 1;
        C = (uint32_t)std::max({8, c.max_prefill_chunk, (int)MVR});
        MAX_SEQ = (uint32_t)(((uint64_t)c.max_seq_len + PAGE - 1) / PAGE * PAGE);

        gdp_H = mc.gdp_num_qk_heads;
        if (gdp_H != mc.gdp_num_v_heads) {
            if (err) *err = "GDP requires gdp_num_qk_heads == gdp_num_v_heads";
            return false;
        }
        gdp_dk = mc.gdp_qk_head_dim;
        gdp_dv = mc.gdp_v_head_dim;
        gdp_R = mc.gdp_num_householder;
        gdp_K = mc.gdp_conv_kernel;
        gdp_qdim = gdp_H * gdp_dk;
        gdp_kdim = gdp_H * gdp_R * gdp_dk;
        gdp_vdim = gdp_H * gdp_R * gdp_dv;
        gdp_gdim = gdp_H * gdp_dv;
        gdp_conv_dim = gdp_qdim + gdp_kdim + gdp_vdim;
        gdp_qkv_dim = gdp_conv_dim + gdp_gdim;
        gdp_db_dim = gdp_H + gdp_H * gdp_R;

        dsa_H = mc.dsa_num_heads;
        dsa_d = mc.dsa_head_dim;
        dsa_Hidx = mc.dsa_index_heads;
        dsa_didx = mc.dsa_index_head_dim;
        dsa_topk = mc.dsa_topk;
        dsa_wqkv_dim = dsa_H * dsa_d + dsa_d + dsa_d;

        moe_E = mc.moe_num_experts;
        moe_K = mc.moe_top_k;
        moe_inter = mc.moe_expert_hidden_dim;
        moe_latent = mc.moe_expert_latent_dim;

        // Metal setup (128 CB slots for chained offload CBs with MTP/split)
        queue = [device newCommandQueueWithMaxCommandBufferCount:128];
        if (queue == nil) {
            if (err) *err = "failed to create MTLCommandQueue";
            return false;
        }
        if (cfg.metallib_path.empty()) {
            if (err) *err = "metallib_path not set";
            return false;
        }
        NSURL* lib_url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:cfg.metallib_path.c_str()]];
        NSError* lerr = nil;
        library = [device newLibraryWithURL:lib_url error:&lerr];
        if (library == nil) {
            if (err) {
                *err = "failed to load metallib " + cfg.metallib_path + ": " +
                       (lerr ? [[lerr localizedDescription] UTF8String] : "unknown");
            }
            return false;
        }
        // Preload all kernel pipelines.
        static const char* kKernels[] = {
            "wide_residual_init", "wide_residual_step", "rms_norm_f16", "rms_norm_f32",
            "layer_norm_f16", "clamped_relu2_f16", "add_f16", "embed_lookup_int8_row", "embed_lookup_f16",
            "quantize_act_int8_blk32", "quantize_act_int8_blk32_f32", "quantize_act_int8_blk32_tiled",
            "argmax_f32_stage1", "argmax_f32_stage2", "mtp_rms_concat_f16",
            "linear_f16_gemv", "linear_f16_gemv_smallm",
            "linear_f16_gemm", "linear_int8_blk32_gemv", "linear_int8_blk32_gemv_smallm",
            "linear_int8_blk32_gemm_nax", "linear_int8_blk32_gemm_nax_preq",
            "linear_mxfp4_gemv", "linear_mxfp4_gemv_smallm",
            "linear_mxfp4_gemm_nax", "linear_mxfp4_gemm_nax_preq",
            "linear_mxfp3_gemv", "linear_mxfp3_gemv_smallm",
            "linear_mxfp3_gemm_nax", "linear_mxfp3_gemm_nax_preq",
            "lm_head_int8_blk32_f32", "gdp_causal_conv1d_silu",
            "gdp_causal_conv1d_silu_prefill", "gdp_conv_state_save",
            "gdp_causal_conv1d_silu_batch", "gdp_recurrent_update_batch",
            "gdp_prep_norms", "gdp_recurrent_update", "gdp_recurrent_update_fast",
            "gdp_gated_rms_norm", "dsa_kv_write_f16", "dsa_kv_write_i8",
            "dsa_kv_write_paged_f16", "dsa_kv_write_paged_i8",
            "dsa_indexer_k_norm_write", "dsa_indexer_k_norm_write_paged", "dsa_indexer_topk",
            "dsa_indexer_scores_nax", "dsa_indexer_scores_smallm", "dsa_indexer_radix_topk",
            "dsa_indexer_scores_nax_paged", "dsa_indexer_scores_smallm_paged", "dsa_indexer_radix_topk_paged",
            "dsa_radix_hist1_paged", "dsa_radix_reduce_bin1", "dsa_radix_emit1_hist2_paged",
            "dsa_radix_reduce_bin2", "dsa_radix_emit2_paged",
            "dsa_sparse_mqa_fwd", "dsa_sparse_mqa_fwd_i8", "dsa_sparse_mqa_nax_i8",
            "dsa_sparse_mqa_nax_paged_f16", "dsa_sparse_mqa_nax_paged_i8",
            "dsa_sparse_mqa_fwd_paged_f16", "dsa_sparse_mqa_fwd_paged_i8",
            "dsa_mqa_decode_splitk", "dsa_mqa_decode_splitk_i8",
            "dsa_mqa_decode_splitk_paged_f16", "dsa_mqa_decode_splitk_paged_i8",
            "dsa_mqa_decode_combine",
            "moe_router_topk", "moe_group_sort", "moe_experts_w1_act", "moe_grouped_w1_simt",
            "moe_grouped_w1_act_nax", "moe_grouped_w1_act_nax_f16", "moe_grouped_w2_nax_f16", "moe_experts_w2_slot", "moe_experts_w2_sum",
            "moe_grouped_w2_simt", "moe_grouped_w2_nax", "moe_experts_w2_reduce"
        };
        for (const char* kn : kKernels) {
            id<MTLFunction> fn = [library newFunctionWithName:[NSString stringWithUTF8String:kn]];
            if (fn == nil) {
                if (err) *err = std::string("missing Metal kernel function: ") + kn;
                return false;
            }
            NSError* perr = nil;
            id<MTLComputePipelineState> ps = [device newComputePipelineStateWithFunction:fn error:&perr];
            if (ps == nil) {
                if (err) {
                    *err = std::string("failed to create pipeline for ") + kn + ": " +
                           (perr ? [[perr localizedDescription] UTF8String] : "unknown");
                }
                return false;
            }
            pipes.emplace(kn, ps);
        }

        if (!resolve_weights(err)) return false;

        // Allocate all activation / state buffers, pinned in the residency set.
        auto alloc = [&](id<MTLBuffer> __strong& b, const char* label, size_t bytes) {
            b = new_buf(label, bytes, true);
        };
        const size_t half = 2, f32 = 4;
        alloc(b_streams[0], "streams0", (size_t)C * S * D * half);
        alloc(b_streams[1], "streams1", (size_t)C * S * D * half);
        alloc(b_embed, "embed", (size_t)C * D * half);
        alloc(b_x_mixer, "x_mixer", (size_t)C * D * half);
        alloc(b_x_shortcut, "x_shortcut", (size_t)C * D * half);
        alloc(b_x_ffn, "x_ffn", (size_t)C * D * half);
        alloc(b_mixer_out, "mixer_out", (size_t)C * D * half);
        alloc(b_ffn_out, "ffn_out", (size_t)C * D * half);
        alloc(b_shared_out, "shared_out", (size_t)C * D * half);
        alloc(b_routed_out, "routed_out", (size_t)C * D * half);
        alloc(b_zero, "zero", (size_t)C * D * half);
        std::memset(b_zero.contents, 0, (size_t)C * D * half);

        alloc(b_gdp_qkv, "gdp_qkv", (size_t)C * gdp_qkv_dim * half);
        alloc(b_gdp_conv, "gdp_conv", (size_t)C * gdp_conv_dim * half);
        alloc(b_gdp_gate, "gdp_gate", (size_t)C * gdp_gdim * half);
        alloc(b_gdp_decay_beta, "gdp_decay_beta", (size_t)C * gdp_db_dim * f32);
        alloc(b_gdp_prep, "gdp_prep", (size_t)C * gdp_H * (2u + 2u * gdp_R) * f32);
        alloc(b_gdp_y, "gdp_y", (size_t)C * gdp_gdim * half);
        alloc(b_gdp_o_in, "gdp_o_in", (size_t)C * gdp_gdim * half);

        alloc(b_dsa_qkv, "dsa_qkv", (size_t)C * dsa_wqkv_dim * half);
        alloc(b_dsa_ln_x, "dsa_ln_x", (size_t)C * D * half);
        alloc(b_dsa_q_idx, "dsa_q_idx", (size_t)C * dsa_Hidx * dsa_didx * half);
        alloc(b_dsa_k_idx, "dsa_k_idx", (size_t)C * dsa_didx * half);
        alloc(b_dsa_w_idx, "dsa_w_idx", (size_t)C * dsa_Hidx * f32);
        alloc(b_dsa_attn_out, "dsa_attn_out", (size_t)C * dsa_H * dsa_d * half);
        alloc(b_dsa_topk, "dsa_topk", (size_t)C * dsa_topk * 4);
        dsa_idx_scores_cap = (cfg.max_seq_len >= 524288)
                                 ? std::max<size_t>((size_t)32 * 1024 * 1024, (size_t)cfg.max_seq_len)
                                 : std::max<size_t>((size_t)16 * 1024 * 1024, (size_t)cfg.max_seq_len);
        alloc(b_dsa_idx_scores, "dsa_idx_scores", dsa_idx_scores_cap * 2);
        alloc(b_dsa_radix_hist, "dsa_radix_hist", (size_t)8 * 64 * 256 * 4);
        alloc(b_dsa_radix_meta, "dsa_radix_meta", (size_t)8 * 16);
        alloc(b_dsa_split_out, "dsa_split_out", (size_t)8 * dsa_H * 16 * dsa_d * f32);
        alloc(b_dsa_split_m, "dsa_split_m", (size_t)8 * dsa_H * 16 * f32);
        alloc(b_dsa_split_l, "dsa_split_l", (size_t)8 * dsa_H * 16 * f32);
        alloc(b_k_tmp, "k_tmp", (size_t)C * dsa_d * half);
        alloc(b_v_tmp, "v_tmp", (size_t)C * dsa_d * half);
        uint32_t max_lin_k = std::max({D, mc.dense_hidden_dim, gdp_conv_dim, dsa_H * dsa_d, moe_inter});
        uint32_t c_pad32 = ceil_div(C, 32) * 32;
        uint32_t k_pad32 = ceil_div(max_lin_k, 32) * 32;
        lin_act_cap = (size_t)c_pad32 * (size_t)k_pad32;
        alloc(b_lin_act_i8, "lin_act_i8", lin_act_cap);
        alloc(b_lin_act_sc, "lin_act_sc", (size_t)c_pad32 * (k_pad32 / 32) * f32);

        alloc(b_dense_inter, "dense_inter", (size_t)C * mc.dense_hidden_dim * half);
        alloc(b_shared_inter, "shared_inter", (size_t)C * moe_inter * half);
        alloc(b_expert_inter, "expert_inter", (size_t)8 * moe_K * moe_inter * half);
        alloc(b_expert_slot_out, "expert_slot_out", (size_t)C * moe_K * moe_latent * f32);
        alloc(b_router_logits, "router_logits", (size_t)C * moe_E * f32);
        alloc(b_topk_ids, "topk_ids", (size_t)C * moe_K * 4);
        alloc(b_topk_weights, "topk_weights", (size_t)C * moe_K * f32);
        alloc(b_latent, "latent", (size_t)C * moe_latent * half);
        alloc(b_routed_latent, "routed_latent", (size_t)C * moe_latent * half);
        alloc(b_routed_norm, "routed_norm", (size_t)C * moe_latent * half);
        alloc(b_moe_offsets, "moe_offsets", (size_t)(moe_E + 1) * 4);
        alloc(b_moe_tiles, "moe_tiles", (size_t)(moe_E + (C * moe_K) / 8 + 16) * 16);
        alloc(b_moe_indirect_w1, "moe_indirect_w1", 16);
        alloc(b_moe_indirect_w2, "moe_indirect_w2", 16);
        alloc(b_moe_sorted_tok, "moe_sorted_tok", (size_t)C * moe_K * 4);
        alloc(b_moe_sorted_slot, "moe_sorted_slot", (size_t)C * moe_K * 4);
        alloc(b_moe_sorted_wt, "moe_sorted_wt", (size_t)C * moe_K * f32);
        alloc(b_moe_act_i8, "moe_act_i8", (size_t)C * moe_K * moe_inter * half);
        alloc(b_moe_act_sc, "moe_act_sc", (size_t)C * moe_K * ceil_div(moe_inter, 32) * f32);

        alloc(b_final_read, "final_read", (size_t)C * D * half);
        alloc(b_target_hidden, "target_hidden", (size_t)C * D * half);
        alloc(b_logits_tail, "logits_tail", (size_t)8 * V * f32);
        alloc(b_logits_verify, "logits_verify", (size_t)MVR * V * f32);
        alloc(b_logits_last, "logits_last", (size_t)V * f32);
        alloc(b_prev_hidden, "prev_hidden", (size_t)D * half);
        alloc(b_mtp_e_norm, "mtp_e_norm", (size_t)C * D * half);
        alloc(b_mtp_h_norm, "mtp_h_norm", (size_t)C * D * half);
        alloc(b_mtp_concat, "mtp_concat", (size_t)C * 2 * D * half);
        alloc(b_mtp_out_f16, "mtp_out_f16", (size_t)C * D * half);
        alloc(b_tail_store, "tail_store", (size_t)8 * D * half);
        alloc(b_logit_inputs, "logit_inputs", (size_t)8 * D * half);
        alloc(b_ids, "ids", (size_t)C * 4);
        alloc(b_ids_shift, "ids_shift", (size_t)C * 4);
        alloc(b_argmax_val, "argmax_val", (size_t)MVR * 256 * f32);
        alloc(b_argmax_idx, "argmax_idx", (size_t)MVR * 256 * 4);
        alloc(b_verify_top1, "verify_top1", (size_t)MVR * 4);
        alloc(b_pending_mtp_hidden, "pending_mtp_hidden", (size_t)D * half);
        alloc(b_mtp_fill_id, "mtp_fill_id", 16);
        route_trace_layers = 0;
        for (auto& bw : blocks) {
            if (bw.ffn_type == MCHK_FFN_MOE) route_trace_layers++;
        }
        mtp_moe_layer_idx = route_trace_layers;
        if (!offload.init(cfg, device, residency, C, moe_K, moe_inter, moe_latent, err)) return false;
        if (const char* rt = getenv("MACHONK_DUMP_ROUTES"); rt && *rt && route_trace_layers > 0) {
            route_trace_fp = std::fopen(rt, "ab");
            alloc(b_route_trace, "route_trace", (size_t)route_trace_layers * moe_K * 4);
        }
        draft_vocab_limit = std::min<uint32_t>(V, 32768u);
        if (const char* dv = getenv("MACHONK_DRAFT_VOCAB")) {
            uint32_t parsed = (uint32_t)std::strtoul(dv, nullptr, 10);
            if (parsed >= 128 && parsed <= V) draft_vocab_limit = (parsed / 128u) * 128u;
        }

        // Multi-slot paged KV pool (up to 4 concurrent agents sharing 1M-token KV pool!)
        MAX_SLOTS = (uint32_t)std::max(1, std::min(8, cfg.max_slots));
        num_phys_pages = MAX_SEQ / PAGE;
        pt_stride = num_phys_pages;
        alloc(b_page_table, "page_table", (size_t)MAX_SLOTS * pt_stride * 4);
        alloc(b_batch_slots, "batch_slots", 8 * 4);
        alloc(b_batch_pos, "batch_pos", 8 * 4);
        {
            int32_t* pt = static_cast<int32_t*>(b_page_table.contents);
            for (uint32_t s = 0; s < MAX_SLOTS; ++s) {
                for (uint32_t p = 0; p < pt_stride; ++p) pt[(size_t)s * pt_stride + p] = (int32_t)p;
            }
        }
        kv_pool.init(num_phys_pages);
        agent_slots.assign(MAX_SLOTS, AgentSlot{});
        slot_gdp_cache.clear();
        prefix_stats = PrefixCacheStats{};

        // Per-layer GDP states + DSA caches.
        block_to_gdp.assign(blocks.size(), -1);
        block_to_dsa.assign(blocks.size(), -1);
        use_int8_kv = (dsa_d == 256 && getenv("MACHONK_KV_FP16") == nullptr);
        state_bytes = 0;
        kv_cache_bytes = 0;
        for (size_t b = 0; b < blocks.size(); b++) {
            const BlockWeights& bw = blocks[b];
            if (bw.mixer_type == MCHK_MIXER_GDP) {
                GdpState st;
                st.block = (int)b;
                st.conv_state = new_buf("gdp.conv_state", (size_t)MAX_SLOTS * 2 * gdp_conv_dim * 3 * half);
                st.ssm_state = new_buf("gdp.ssm_state", (size_t)MAX_SLOTS * gdp_H * gdp_dv * gdp_dk * f32);
                st.ssm_snap = new_buf("gdp.ssm_snap", (size_t)MVR * gdp_H * gdp_dv * gdp_dk * f32);
                st.raw_qkv = new_buf("gdp.raw_qkv", (size_t)MVR * gdp_qkv_dim * half);
                std::memset(st.conv_state.contents, 0, st.conv_state.length);
                std::memset(st.ssm_state.contents, 0, st.ssm_state.length);
                block_to_gdp[b] = (int)gdp_states.size();
                state_bytes += st.conv_state.length + st.ssm_state.length + st.ssm_snap.length +
                               st.raw_qkv.length;
                gdp_states.push_back(st);
            } else {
                DsaState ds;
                ds.block = (int)b;
                ds.is_mtp = false;
                if (use_int8_kv) {
                    ds.k_cache = new_buf("dsa.k_cache_i8", (size_t)MAX_SEQ * dsa_d);
                    ds.v_cache = new_buf("dsa.v_cache_i8", (size_t)MAX_SEQ * dsa_d);
                    ds.k_scales = new_buf("dsa.k_scales", (size_t)MAX_SEQ * (dsa_d / 32) * f32);
                    ds.v_scales = new_buf("dsa.v_scales", (size_t)MAX_SEQ * (dsa_d / 32) * f32);
                    kv_cache_bytes += ds.k_scales.length + ds.v_scales.length;
                } else {
                    ds.k_cache = new_buf("dsa.k_cache", (size_t)MAX_SEQ * dsa_d * half);
                    ds.v_cache = new_buf("dsa.v_cache", (size_t)MAX_SEQ * dsa_d * half);
                }
                ds.k_idx_cache = new_buf("dsa.k_idx_cache", (size_t)MAX_SEQ * dsa_didx * half);
                block_to_dsa[b] = (int)dsa_states.size();
                kv_cache_bytes += ds.k_cache.length + ds.v_cache.length + ds.k_idx_cache.length;
                dsa_states.push_back(ds);
            }
        }
        if (mc.mtp_n_layers > 0) {
            DsaState ds;
            ds.block = -1;
            ds.is_mtp = true;
            if (use_int8_kv) {
                ds.k_cache = new_buf("mtp.k_cache_i8", (size_t)MAX_SEQ * dsa_d);
                ds.v_cache = new_buf("mtp.v_cache_i8", (size_t)MAX_SEQ * dsa_d);
                ds.k_scales = new_buf("mtp.k_scales", (size_t)MAX_SEQ * (dsa_d / 32) * f32);
                ds.v_scales = new_buf("mtp.v_scales", (size_t)MAX_SEQ * (dsa_d / 32) * f32);
                kv_cache_bytes += ds.k_scales.length + ds.v_scales.length;
            } else {
                ds.k_cache = new_buf("mtp.k_cache", (size_t)MAX_SEQ * dsa_d * half);
                ds.v_cache = new_buf("mtp.v_cache", (size_t)MAX_SEQ * dsa_d * half);
            }
            ds.k_idx_cache = new_buf("mtp.k_idx_cache", (size_t)MAX_SEQ * dsa_didx * half);
            mtp_dsa_index = (int)dsa_states.size();
            kv_cache_bytes += ds.k_cache.length + ds.v_cache.length + ds.k_idx_cache.length;
            dsa_states.push_back(ds);
        }

        // Avoid Apple M5 Metal's ~36ms/CB MTLResidencySet revalidation cliff when
        // combining large writable expert cache pools + 1M KV with multi-CB offload.
        bool attach_residency = (residency != nil) &&
                                (!offload.enabled || getenv("MACHONK_FORCE_RESIDENCY_OFFLOAD") != nullptr) &&
                                (getenv("MACHONK_NO_RESIDENCY_ALL") == nullptr);
        if (attach_residency) {
            [residency commit];
            [residency requestResidency];
            [queue addResidencySet:residency];
        }

        seq_len = 0;
        mtp_seq_len = 0;
        mtp_enabled = false;
        prefix_cache_enabled = cfg.enable_prefix_cache;
        last_prefix_hit = 0;
        pending_rollback_c = 0;
        saved_rows = 1;
        last_logits_ptr = nullptr;
        return true;
    }

    void reset_state() {
        for (auto& st : gdp_states) {
            std::memset(st.conv_state.contents, 0, st.conv_state.length);
            std::memset(st.ssm_state.contents, 0, st.ssm_state.length);
        }
        seq_len = 0;
        mtp_seq_len = 0;
        pending_rollback_c = 0;
        pending_mtp_fill = false;
        pending_mtp_fill_tok = 0;
        saved_rows = 1;
        last_logits_ptr = nullptr;
    }

    // -----------------------------------------------------------------------
    // High-level execution
    // -----------------------------------------------------------------------
    bool prefill(const std::vector<int32_t>& tokens, std::string* err) {
        const int L = (int)tokens.size();
        if (L <= 0) {
            if (err) *err = "prefill: empty token sequence";
            return false;
        }
        if (L > cfg.max_seq_len) {
            if (err) *err = fmt_str("prefill: prompt length %d exceeds max_seq_len %d", L,
                                    cfg.max_seq_len);
            return false;
        }
        if (seq_len != 0) {
            if (err) *err = "prefill: sequence already has state; call reset() first";
            return false;
        }
        if (mtp_enabled && mtp.norm_e == nullptr) {
            if (err) *err = "prefill: MTP weights are not present in this model";
            return false;
        }
        const int chunk = (int)C;
        const int page_sz = std::max(1, (int)PAGE);
        const int need_rows = std::min({cfg.prefill_logit_rows, 8, L});

        int start_pos = 0;
        last_prefix_hit = 0;
        bool need_mtp_bridge = false;
        std::vector<uint64_t> page_hashes;
        if (prefix_cache_enabled) {
            page_hashes = compute_page_hashes(tokens, page_sz);
            int best_idx = -1;
            for (int i = (int)prefix_checkpoints.size() - 1; i >= 0; i--) {
                const auto& cp = prefix_checkpoints[(size_t)i];
                if (cp.token_count > 0 && cp.token_count < L &&
                    (cp.token_count % page_sz) == 0 &&
                    (!mtp_enabled || cp.has_mtp)) {
                    int p_idx = cp.token_count / page_sz - 1;
                    if (p_idx >= 0 && p_idx < (int)page_hashes.size() &&
                        page_hashes[(size_t)p_idx] == cp.hash) {
                        best_idx = i;
                        break;
                    }
                }
            }
            if (best_idx >= 0) {
                const auto& cp = prefix_checkpoints[(size_t)best_idx];
                restore_prefix_checkpoint(cp);
                start_pos = cp.token_count;
                seq_len = start_pos;
                last_prefix_hit = start_pos;
                if (mtp_enabled) {
                    mtp_seq_len = start_pos - 1;
                    need_mtp_bridge = true;
                    if (cp.last_target_hidden.size() == (size_t)D) {
                        std::memcpy(b_pending_mtp_hidden.contents, cp.last_target_hidden.data(),
                                    (size_t)D * 2);
                    }
                }
                prefix_checkpoints.resize((size_t)best_idx + 1);
            } else {
                prefix_checkpoints.clear();
            }
        }

        int checkpoint_target = (prefix_cache_enabled && L > page_sz) ? (((L - 1) / page_sz) * page_sz) : 0;

        for (int s = start_pos; s < L;) {
            int T = std::min(chunk, L - s);
            if (prefix_cache_enabled) {
                // Align intermediate checkpoints at 512-tok boundaries (up to 2048) and chunk
                // boundaries thereafter so multi-agent shared prefixes hit at 512/1K/2K/4K+!
                int next_stride = (s < 2048) ? 512 : chunk;
                int next_cp = ((s / next_stride) + 1) * next_stride;
                if (next_cp < L && s + T > next_cp) T = next_cp - s;
                if (checkpoint_target > s && s + T > checkpoint_target) T = checkpoint_target - s;
            }
            bool is_last = (s + T == L);
            int Tm = mtp_enabled ? std::min(T, std::max(0, L - 1 - s)) : 0;

            int32_t* idp = (int32_t*)b_ids.contents;
            for (int j = 0; j < T; j++) idp[j] = tokens[s + j];
            if (Tm > 0) {
                int32_t* sp = (int32_t*)b_ids_shift.contents;
                for (int j = 0; j < Tm; j++) sp[j] = tokens[s + j + 1];
            }
            if (need_mtp_bridge) {
                ((int32_t*)b_mtp_fill_id.contents)[0] = tokens[s];
            }

            Ctx ctx = make_ctx();
            if (need_mtp_bridge) {
                enc_mtp_cache_only(ctx, 1, s - 1, b_mtp_fill_id, 0, b_pending_mtp_hidden, 0);
                need_mtp_bridge = false;
            }
            int cur = 0;
            run_target_core(ctx, (uint32_t)T, s, false, cur, nullptr);
            enc_final_readout(ctx, (uint32_t)T, cur);
            if (!is_last) {
                int m = std::min(8, T);
                blit_copy(ctx, b_target_hidden, (NSUInteger)(T - m) * D * 2, b_tail_store, 0,
                          (NSUInteger)m * D * 2);
            } else {
                int cur_rows = std::min(T, need_rows);
                int prev_rows = need_rows - cur_rows;
                if (prev_rows > 0) {
                    int prev_T = std::min(chunk, L - T);
                    int prev_m = std::min(8, prev_T);
                    blit_copy(ctx, b_tail_store, (NSUInteger)(prev_m - prev_rows) * D * 2,
                              b_logit_inputs, 0, (NSUInteger)prev_rows * D * 2);
                }
                blit_copy(ctx, b_target_hidden, (NSUInteger)(T - cur_rows) * D * 2,
                          b_logit_inputs, (NSUInteger)prev_rows * D * 2,
                          (NSUInteger)cur_rows * D * 2);
                enc_lm_head(ctx, (uint32_t)need_rows, b_logit_inputs, 0, b_logits_tail, 0);
            }
            if (mtp_enabled && Tm > 0) {
                int Tm_safe = (!is_last && prefix_cache_enabled && (s + T == checkpoint_target))
                                  ? std::max(0, T - 1)
                                  : Tm;
                if (Tm_safe > 0) {
                    enc_mtp_cache_only(ctx, (uint32_t)Tm_safe, s, b_ids_shift, 0, b_target_hidden, 0);
                }
                if (Tm_safe < Tm) {
                    blit_copy(ctx, b_target_hidden, (NSUInteger)(T - 1) * D * 2,
                              b_pending_mtp_hidden, 0, (NSUInteger)D * 2);
                    need_mtp_bridge = true;
                }
            }
            ctx.end();
            static bool trace = (getenv("MACHONK_TRACE") != nullptr);
            double t0 = 0.0;
            if (trace) {
                using namespace std::chrono;
                t0 = duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
            }
            if (!finish_ctx(ctx, err)) return false;
            if (trace) {
                using namespace std::chrono;
                double wall = duration<double, std::milli>(steady_clock::now().time_since_epoch()).count() - t0;
                double gpu = (ctx.cbs.back().GPUEndTime - ctx.cbs.front().GPUStartTime) * 1e3;
                fprintf(stderr, "[trace] seq=%d wall=%.2fms gpu=%.2fms overhead=%.2fms\n",
                        seq_len, wall, gpu, wall - gpu);
            }

            seq_len += T;
            if (mtp_enabled) mtp_seq_len = need_mtp_bridge ? (s + T - 1) : (s + Tm);
            if (prefix_cache_enabled && !is_last && (seq_len % page_sz) == 0) {
                int p_idx = seq_len / page_sz - 1;
                if (p_idx >= 0 && p_idx < (int)page_hashes.size()) {
                    const uint16_t* last_h = (const uint16_t*)b_target_hidden.contents + (size_t)(T - 1) * D;
                    save_prefix_checkpoint(page_hashes[(size_t)p_idx], seq_len, mtp_enabled, last_h);
                }
            }
            if (is_last) {
                saved_rows = need_rows;
                last_logits_ptr = (const float*)b_logits_tail.contents + (size_t)(need_rows - 1) * V;
                const uint16_t* src = (const uint16_t*)b_target_hidden.contents +
                                      (size_t)(T - 1) * D;
                std::memcpy(b_prev_hidden.contents, src, (size_t)D * 2);
            }
            s += T;
        }
        return true;
    }

    bool decode_step(int32_t token_id, std::string* err) {
        if (seq_len + 1 > cfg.max_seq_len) {
            if (err) *err = "decode_step: max_seq_len exceeded";
            return false;
        }
        ((int32_t*)b_ids.contents)[0] = token_id;
        Ctx ctx = make_ctx();
        if (pending_rollback_c > 0) enc_rollbacks(ctx);
        int cur = 0;
        run_target_core(ctx, 1, seq_len, false, cur, nullptr);
        enc_final_readout(ctx, 1, cur);
        enc_lm_head(ctx, 1, b_target_hidden, 0, b_logits_last, 0);
        ctx.end();
        static bool trace = (getenv("MACHONK_TRACE") != nullptr);
        double t0 = 0.0;
        if (trace) {
            using namespace std::chrono;
            t0 = duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
        }
        if (!finish_ctx(ctx, err)) return false;
        if (route_trace_fp && b_route_trace != nil) {
            std::fwrite(b_route_trace.contents, 4, (size_t)route_trace_layers * moe_K, route_trace_fp);
            std::fflush(route_trace_fp);
        }
        if (trace) {
            using namespace std::chrono;
            double wall = duration<double, std::milli>(steady_clock::now().time_since_epoch()).count() - t0;
            double gpu = (ctx.cb.GPUEndTime - ctx.cb.GPUStartTime) * 1e3;
            fprintf(stderr, "[trace] seq=%d wall=%.2fms gpu=%.2fms overhead=%.2fms\n",
                    seq_len, wall, gpu, wall - gpu);
        }
        seq_len += 1;
        saved_rows = 1;
        last_logits_ptr = (const float*)b_logits_last.contents;
        std::memcpy(b_prev_hidden.contents, b_target_hidden.contents, (size_t)D * 2);
        return true;
    }

    // -----------------------------------------------------------------------
    // Multi-slot Paged Prefill (Zero-Copy Shared Prefix Cache across 4 agents!)
    // -----------------------------------------------------------------------
    bool prefill_slot(int slot, const std::vector<int32_t>& tokens, int32_t* out_next_token,
                      std::string* err) {
        if (slot < 0 || slot >= (int)agent_slots.size() || !agent_slots[(size_t)slot].in_use) {
            if (err) *err = fmt_str("prefill_slot: invalid or unallocated slot %d", slot);
            return false;
        }
        const int L = (int)tokens.size();
        if (L <= 0 || L > (int)MAX_SEQ) {
            if (err) *err = fmt_str("prefill_slot: invalid prompt len %d (max %u)", L, MAX_SEQ);
            return false;
        }
        release_slot_pages(slot);
        prefix_stats.total_prefill_tokens += (uint64_t)L;

        const int page_sz = (int)PAGE;
        std::vector<uint64_t> page_hashes = compute_page_hashes(tokens, page_sz);
        int start_pos = 0;
        int hit_pages = 0;

        if (prefix_cache_enabled && !page_hashes.empty()) {
            // Find longest full-page prefix (< L) where ALL KV pages AND a GDP checkpoint exist!
            int max_full = (L - 1) / page_sz;
            int cont_kv_pages = 0;
            for (int p = 0; p < max_full; ++p) {
                if (kv_pool.find_hash(page_hashes[(size_t)p]) >= 0) cont_kv_pages = p + 1;
                else break;
            }
            for (int p = cont_kv_pages - 1; p >= 0; --p) {
                auto it = slot_gdp_cache.find(page_hashes[(size_t)p]);
                if (it != slot_gdp_cache.end() && it->second.token_count == (p + 1) * page_sz) {
                    hit_pages = p + 1;
                    it->second.lru_tick = ++gdp_cache_tick;
                    restore_slot_gdp_checkpoint(slot, it->second);
                    break;
                }
            }
            if (hit_pages > 0) {
                auto& spages = agent_slots[(size_t)slot].phys_pages;
                spages.reserve((size_t)((L + page_sz - 1) / page_sz));
                for (int p = 0; p < hit_pages; ++p) {
                    int32_t pp = kv_pool.find_hash(page_hashes[(size_t)p]);
                    kv_pool.retain_page((uint32_t)pp);
                    spages.push_back((uint32_t)pp);
                    write_slot_pt_entry(slot, (uint32_t)p, (uint32_t)pp);
                }
                start_pos = hit_pages * page_sz;
                prefix_stats.prefix_hit_tokens += (uint64_t)start_pos;
            }
        }
        if (start_pos == 0) {
            zero_slot_gdp_state(slot);
        }
        agent_slots[(size_t)slot].last_prefix_hit = start_pos;
        agent_slots[(size_t)slot].seq_len = start_pos;

        if (!ensure_slot_pages(slot, L, err)) return false;

        const int chunk = (int)C;
        const int checkpoint_target = (prefix_cache_enabled && L > page_sz) ? (((L - 1) / page_sz) * page_sz) : 0;

        for (int s = start_pos; s < L;) {
            int T = std::min(chunk, L - s);
            if (prefix_cache_enabled) {
                // Align intermediate checkpoints at 512-tok boundaries (up to 2048) and chunk
                // boundaries thereafter so multi-agent shared prefixes hit at 512/1K/2K/4K+!
                int next_stride = (s < 2048) ? 512 : chunk;
                int next_cp = ((s / next_stride) + 1) * next_stride;
                if (next_cp < L && s + T > next_cp) T = next_cp - s;
                if (checkpoint_target > s && s + T > checkpoint_target) T = checkpoint_target - s;
            }
            bool is_last = (s + T == L);
            int32_t* idp = (int32_t*)b_ids.contents;
            for (int j = 0; j < T; j++) idp[j] = tokens[(size_t)(s + j)];

            Ctx ctx = make_ctx();
            int cur = 0;
            run_target_core(ctx, (uint32_t)T, s, false, cur, nullptr, slot, false, 0, true);
            enc_final_readout(ctx, (uint32_t)T, cur);
            if (is_last) {
                enc_lm_head(ctx, 1, b_target_hidden, (NSUInteger)(T - 1) * D, b_logits_last, 0);
                enc_argmax_f32(ctx, 1, V, V, b_logits_last, 0, b_verify_top1, 0);
            }
            ctx.end();
            if (!finish_ctx(ctx, err)) return false;

            int new_len = s + T;
            agent_slots[(size_t)slot].seq_len = new_len;
            if (prefix_cache_enabled) {
                int p_start = s / page_sz;
                int p_end = new_len / page_sz;
                for (int p = p_start; p < p_end; ++p) {
                    if (p < (int)page_hashes.size()) {
                        uint32_t pp = agent_slots[(size_t)slot].phys_pages[(size_t)p];
                        kv_pool.register_hash(pp, page_hashes[(size_t)p]);
                    }
                }
                if (p_end > 0 && (new_len % page_sz) == 0 && new_len < L) {
                    save_slot_gdp_checkpoint(slot, page_hashes[(size_t)(p_end - 1)], new_len);
                }
            }
            s = new_len;
        }
        last_logits_ptr = (const float*)b_logits_last.contents;
        saved_rows = 1;
        if (out_next_token != nullptr) {
            *out_next_token = ((const int32_t*)b_verify_top1.contents)[0];
        }
        return true;
    }

    // -----------------------------------------------------------------------
    // True Continuous Batching Decode Step (C = 1..4 concurrent agents!)
    // Amortizes ALL dense trunk + LM head reads + shared experts across batch!
    // -----------------------------------------------------------------------
    bool populate_slot_kv_to(int slot, int target_tokens, std::string* err) {
        if (slot < 0 || slot >= (int)agent_slots.size() || !agent_slots[(size_t)slot].in_use) {
            if (err) *err = fmt_str("populate_slot_kv_to: inactive slot %d", slot);
            return false;
        }
        AgentSlot& as = agent_slots[(size_t)slot];
        int src_pages = (int)as.phys_pages.size();
        if (src_pages <= 0) {
            if (err) *err = "populate_slot_kv_to: prefill slot first so real KV pages exist";
            return false;
        }
        if (target_tokens <= as.seq_len) return true;
        if (!ensure_slot_pages(slot, target_tokens, err)) return false;

        int dst_pages = (int)as.phys_pages.size();
        const size_t kv_page_bytes = use_int8_kv ? ((size_t)PAGE * dsa_d) : ((size_t)PAGE * dsa_d * 2);
        const size_t sc_page_bytes = (size_t)PAGE * 8 * 4;
        const size_t idx_page_bytes = (size_t)PAGE * dsa_didx * 2;
        int valid_src = std::max(1, as.seq_len / (int)PAGE);
        for (int lp = src_pages; lp < dst_pages; ++lp) {
            uint32_t src_pp = as.phys_pages[(size_t)(lp % valid_src)];
            uint32_t dst_pp = as.phys_pages[(size_t)lp];
            for (const auto& ds : dsa_states) {
                if (ds.is_mtp) continue;
                std::memcpy((uint8_t*)ds.k_cache.contents + (size_t)dst_pp * kv_page_bytes,
                            (const uint8_t*)ds.k_cache.contents + (size_t)src_pp * kv_page_bytes,
                            kv_page_bytes);
                std::memcpy((uint8_t*)ds.v_cache.contents + (size_t)dst_pp * kv_page_bytes,
                            (const uint8_t*)ds.v_cache.contents + (size_t)src_pp * kv_page_bytes,
                            kv_page_bytes);
                if (use_int8_kv && ds.k_scales != nil && ds.v_scales != nil) {
                    std::memcpy((uint8_t*)ds.k_scales.contents + (size_t)dst_pp * sc_page_bytes,
                                (const uint8_t*)ds.k_scales.contents + (size_t)src_pp * sc_page_bytes,
                                sc_page_bytes);
                    std::memcpy((uint8_t*)ds.v_scales.contents + (size_t)dst_pp * sc_page_bytes,
                                (const uint8_t*)ds.v_scales.contents + (size_t)src_pp * sc_page_bytes,
                                sc_page_bytes);
                }
                std::memcpy((uint8_t*)ds.k_idx_cache.contents + (size_t)dst_pp * idx_page_bytes,
                            (const uint8_t*)ds.k_idx_cache.contents + (size_t)src_pp * idx_page_bytes,
                            idx_page_bytes);
            }
        }
        as.seq_len = target_tokens;
        return true;
    }

    bool decode_batch(const std::vector<int>& active_slots,
                      const std::vector<int32_t>& token_ids,
                      std::vector<int32_t>& out_next_tokens,
                      std::string* err) {
        const size_t B = active_slots.size();
        if (B == 0 || B != token_ids.size() || B > (size_t)MAX_SLOTS || B > 8) {
            if (err) *err = "decode_batch: invalid batch size";
            return false;
        }
        uint32_t batch_max_len = 0;
        int32_t* idp = (int32_t*)b_ids.contents;
        uint32_t* sp = (uint32_t*)b_batch_slots.contents;
        uint32_t* pp = (uint32_t*)b_batch_pos.contents;
        for (size_t i = 0; i < B; ++i) {
            int s = active_slots[i];
            if (s < 0 || s >= (int)agent_slots.size() || !agent_slots[(size_t)s].in_use) {
                if (err) *err = fmt_str("decode_batch: inactive slot %d", s);
                return false;
            }
            int pos = agent_slots[(size_t)s].seq_len;
            if (!ensure_slot_pages(s, pos + 1, err)) return false;
            idp[i] = token_ids[i];
            sp[i] = (uint32_t)s;
            pp[i] = (uint32_t)pos;
            batch_max_len = std::max<uint32_t>(batch_max_len, (uint32_t)(pos + 1));
        }

        Ctx ctx = make_ctx();
        int cur = 0;
        if (B == 1) {
            // Exact T=1 single-slot fast path (ZERO C=1 regression!)
            int s0 = active_slots[0];
            int pos0 = agent_slots[(size_t)s0].seq_len;
            run_target_core(ctx, 1, pos0, false, cur, nullptr, s0, false, 0, true);
            enc_final_readout(ctx, 1, cur);
            enc_lm_head(ctx, 1, b_target_hidden, 0, b_logits_last, 0);
            enc_argmax_f32(ctx, 1, V, V, b_logits_last, 0, b_verify_top1, 0);
        } else {
            run_target_core(ctx, (uint32_t)B, 0, false, cur, nullptr, 0, true, batch_max_len, true);
            enc_final_readout(ctx, (uint32_t)B, cur);
            enc_lm_head(ctx, (uint32_t)B, b_target_hidden, 0, b_logits_verify, 0);
            enc_argmax_f32(ctx, (uint32_t)B, V, V, b_logits_verify, 0, b_verify_top1, 0);
        }
        ctx.end();
        if (!finish_ctx(ctx, err)) return false;

        out_next_tokens.resize(B);
        const int32_t* top1 = (const int32_t*)b_verify_top1.contents;
        for (size_t i = 0; i < B; ++i) {
            agent_slots[(size_t)active_slots[i]].seq_len += 1;
            out_next_tokens[i] = top1[i];
        }
        last_logits_ptr = (B == 1) ? (const float*)b_logits_last.contents
                                   : (const float*)b_logits_verify.contents;
        saved_rows = (int)B;
        return true;
    }

    bool decode_mtp_step(int32_t first_next_token, int K, const SampleConfig& sc,
                         std::vector<int32_t>& accepted_tokens, int& accepted_drafts,
                         std::string* err) {
        if (!mtp_enabled) {
            if (err) *err = "decode_mtp_step: call setMtpEnabled(true) before prefill";
            return false;
        }
        if (K < 1 || K > cfg.max_mtp) {
            if (err) *err = fmt_str("decode_mtp_step: K=%d out of range 1..%d", K, cfg.max_mtp);
            return false;
        }
        int expected_mtp = pending_mtp_fill ? (seq_len - 2) : (seq_len - 1);
        if (seq_len < 1 || mtp_seq_len != expected_mtp) {
            if (err) {
                *err = fmt_str("decode_mtp_step: MTP prefill state mismatch (seq_len=%d, mtp_seq_len=%d, pending_fill=%d)",
                               seq_len, mtp_seq_len, (int)pending_mtp_fill);
            }
            return false;
        }
        if (seq_len + K + 1 > cfg.max_seq_len) {
            if (err) *err = "decode_mtp_step: max_seq_len exceeded";
            return false;
        }
        const bool temp_sampling = sc.temperature > 1e-6f;
        const int T = K + 1;
        const int old_seq = seq_len;

        // ===================================================================
        // FAST PATH: Greedy MTP in ONE SINGLE Metal Command Buffer!
        //   - Pruned draft LM head (first 49,152 Tekken rows: 5.3x faster, 100% lossless!)
        //   - On-GPU argmax feeds b_ids[j+1] directly -> ZERO per-draft CPU sync!
        //   - Full 262,144-vocab target verify + on-GPU argmax in the same CB!
        // ===================================================================
        if (!temp_sampling) {
            int32_t* idp = (int32_t*)b_ids.contents;
            idp[0] = first_next_token;
            if (pending_mtp_fill) {
                ((int32_t*)b_mtp_fill_id.contents)[0] = pending_mtp_fill_tok;
            }
            uint32_t d_vocab = std::min(V, draft_vocab_limit);

            Ctx ctx = make_ctx();
            if (pending_rollback_c > 0) enc_rollbacks(ctx);
            if (pending_mtp_fill) {
                enc_mtp_cache_only(ctx, 1, mtp_seq_len, b_mtp_fill_id, 0, b_pending_mtp_hidden, 0);
                mtp_seq_len += 1;
                pending_mtp_fill = false;
            }
            for (int j = 0; j < K; j++) {
                id<MTLBuffer> prev = (j == 0) ? b_prev_hidden : b_mtp_out_f16;
                enc_mtp_full(ctx, 1, mtp_seq_len + j, b_ids, (NSUInteger)j, prev, 0,
                             b_mtp_out_f16, 0, b_logits_last, d_vocab);
                enc_argmax_f32(ctx, 1, d_vocab, d_vocab, b_logits_last, 0, b_ids, (NSUInteger)(j + 1));
            }
            mtp_seq_len += K;

            enc_conv_backup(ctx);
            int cur = 0;
            run_target_core(ctx, (uint32_t)T, old_seq, true, cur, nullptr);
            enc_final_readout(ctx, (uint32_t)T, cur);
            enc_lm_head(ctx, (uint32_t)T, b_target_hidden, 0, b_logits_verify, 0);
            enc_argmax_f32(ctx, (uint32_t)T, V, V, b_logits_verify, 0, b_verify_top1, 0);
            ctx.end();

            static bool trace = (getenv("MACHONK_TRACE") != nullptr);
            double t0 = 0.0;
            if (trace) {
                using namespace std::chrono;
                t0 = duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
            }
            if (!finish_ctx(ctx, err)) return false;
            if (trace) {
                using namespace std::chrono;
                double wall = duration<double, std::milli>(steady_clock::now().time_since_epoch()).count() - t0;
                double gpu = (ctx.cbs.back().GPUEndTime - ctx.cbs.front().GPUStartTime) * 1e3;
                fprintf(stderr, "[trace-mtp] seq=%d K=%d wall=%.2fms gpu=%.2fms overhead=%.2fms\n",
                        old_seq, K, wall, gpu, wall - gpu);
            }

            const int32_t* drafted = (const int32_t*)b_ids.contents + 1;
            const int32_t* verified = (const int32_t*)b_verify_top1.contents;
            int a = 0;
            while (a < K && verified[a] == drafted[a]) a++;

            accepted_drafts = a;
            accepted_tokens.clear();
            accepted_tokens.push_back(first_next_token);
            for (int j = 0; j < a; j++) accepted_tokens.push_back(drafted[j]);

            const int new_seq = old_seq + 1 + a;
            const int c = 1 + a;
            pending_rollback_c = (c < T) ? c : 0;
            seq_len = new_seq;

            std::memcpy(b_prev_hidden.contents,
                        (const uint16_t*)b_target_hidden.contents + (size_t)a * D, (size_t)D * 2);
            if (a == K) {
                pending_mtp_fill = true;
                pending_mtp_fill_tok = drafted[K - 1];
                std::memcpy(b_pending_mtp_hidden.contents,
                            (const uint16_t*)b_target_hidden.contents + (size_t)(K - 1) * D,
                            (size_t)D * 2);
            } else {
                mtp_seq_len = new_seq - 1;
                pending_mtp_fill = false;
            }
            // Zero-copy pointer directly into verified row a!
            last_logits_ptr = (const float*)b_logits_verify.contents + (size_t)a * V;
            saved_rows = 1;
            return true;
        }

        // ---- Temperature-sampling MTP path (full draft vocab for exact rejection sampling) ----
        if (pending_mtp_fill) {
            ((int32_t*)b_mtp_fill_id.contents)[0] = pending_mtp_fill_tok;
            Ctx fctx = make_ctx();
            enc_mtp_cache_only(fctx, 1, mtp_seq_len, b_mtp_fill_id, 0, b_pending_mtp_hidden, 0);
            fctx.end();
            if (!finish_ctx(fctx, err)) return false;
            mtp_seq_len += 1;
            pending_mtp_fill = false;
        }
        std::vector<int32_t> draft_tokens;
        draft_tokens.reserve((size_t)K);
        std::vector<std::vector<float>> draft_logits;

        // ---- Sequential MTP drafter: K steps - beam-free chain ----
        for (int j = 0; j < K; j++) {
            int32_t tok_in = (j == 0) ? first_next_token : draft_tokens.back();
            ((int32_t*)b_ids.contents)[0] = tok_in;
            Ctx ctx = make_ctx();
            id<MTLBuffer> prev = (j == 0) ? b_prev_hidden : b_mtp_out_f16;
            enc_mtp_full(ctx, 1, mtp_seq_len, b_ids, 0, prev, 0, b_mtp_out_f16, 0, b_logits_last);
            ctx.end();
            static bool trace = (getenv("MACHONK_TRACE") != nullptr);
        double t0 = 0.0;
        if (trace) {
            using namespace std::chrono;
            t0 = duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
        }
        if (!finish_ctx(ctx, err)) return false;
        if (trace) {
            using namespace std::chrono;
            double wall = duration<double, std::milli>(steady_clock::now().time_since_epoch()).count() - t0;
            double gpu = (ctx.cb.GPUEndTime - ctx.cb.GPUStartTime) * 1e3;
            fprintf(stderr, "[trace] seq=%d wall=%.2fms gpu=%.2fms overhead=%.2fms\n",
                    seq_len, wall, gpu, wall - gpu);
        }
            mtp_seq_len += 1;
            const float* dl = (const float*)b_logits_last.contents;
            uint64_t rng = sc.seed ^ ((uint64_t)seq_len * 0x9E3779B97F4A7C15ULL) ^
                           ((uint64_t)(j + 1) * 0xBF58476D1CE4E5B9ULL);
            if (temp_sampling) draft_logits.emplace_back(dl, dl + V);
            uint32_t dt = sample_token_cpu(dl, (int32_t)V, sc.temperature, rng);
            draft_tokens.push_back((int32_t)dt);
        }

        // ---- Single batch target verification pass (M = K + 1) ----
        int32_t* idp = (int32_t*)b_ids.contents;
        idp[0] = first_next_token;
        for (int j = 0; j < K; j++) idp[1 + j] = draft_tokens[j];

        Ctx ctx = make_ctx();
        if (pending_rollback_c > 0) enc_rollbacks(ctx);
        enc_conv_backup(ctx);
        int cur = 0;
        run_target_core(ctx, (uint32_t)T, old_seq, true, cur, nullptr);
        enc_final_readout(ctx, (uint32_t)T, cur);
        enc_lm_head(ctx, (uint32_t)T, b_target_hidden, 0, b_logits_verify, 0);
        ctx.end();
        static bool trace = (getenv("MACHONK_TRACE") != nullptr);
        double t0 = 0.0;
        if (trace) {
            using namespace std::chrono;
            t0 = duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
        }
        if (!finish_ctx(ctx, err)) return false;
        if (trace) {
            using namespace std::chrono;
            double wall = duration<double, std::milli>(steady_clock::now().time_since_epoch()).count() - t0;
            double gpu = (ctx.cb.GPUEndTime - ctx.cb.GPUStartTime) * 1e3;
            fprintf(stderr, "[trace] seq=%d wall=%.2fms gpu=%.2fms overhead=%.2fms\n",
                    seq_len, wall, gpu, wall - gpu);
        }

        // ---- Exact acceptance check ----
        const float* tgt = (const float*)b_logits_verify.contents;
        int a = 0;
        if (!temp_sampling) {
            for (int j = 0; j < K; j++) {
                const float* row = tgt + (size_t)j * V;
                int32_t best = 0;
                float bv = row[0];
                for (uint32_t i = 1; i < V; i++) {
                    if (row[i] > bv) {
                        bv = row[i];
                        best = i;
                    }
                }
                if (best == draft_tokens[j]) a++;
                else break;
            }
            std::memcpy(b_logits_last.contents, tgt + (size_t)a * V, (size_t)V * 4);
        } else {
            const float Ttemp = sc.temperature;
            uint64_t rng = sc.seed ^ 0xD1B54A32D192ED03ULL ^ (uint64_t)old_seq;
            bool rejected = false;
            std::vector<double> p((size_t)V), q((size_t)V);
            for (int j = 0; j < K; j++) {
                const float* trow = tgt + (size_t)j * V;
                const float* drow = draft_logits[(size_t)j].data();
                const float inv_t = 1.0f / Ttemp;
                float mt = trow[0], md = drow[0];
                for (uint32_t i = 1; i < V; i++) {
                    mt = std::max(mt, trow[i]);
                    md = std::max(md, drow[i]);
                }
                double sp = 0.0, sq = 0.0;
                for (uint32_t i = 0; i < V; i++) {
                    p[(size_t)i] = std::exp((double)((trow[i] - mt) * inv_t));
                    q[(size_t)i] = std::exp((double)((drow[i] - md) * inv_t));
                    sp += p[(size_t)i];
                    sq += q[(size_t)i];
                }
                for (uint32_t i = 0; i < V; i++) {
                    p[(size_t)i] /= sp;
                    q[(size_t)i] /= sq;
                }
                int32_t d = draft_tokens[(size_t)j];
                double ratio = (q[(size_t)d] > 1e-30) ? (p[(size_t)d] / q[(size_t)d]) : 1.0;
                double accp = std::min(1.0, ratio);
                rng ^= rng >> 12;
                rng ^= rng << 25;
                rng ^= rng >> 27;
                uint64_t rv = rng * 2685821657736338717ULL;
                double u = (double)(rv >> 11) * (1.0 / 9007199254740992.0);
                if (u < accp) {
                    a++;
                    continue;
                }
                // Rejection: write residual log-distribution scaled by temperature so the
                // caller's sample_token(last_logits, temp) samples from normalized (p - q)+.
                float* outrow = (float*)b_logits_last.contents;
                double sr = 0.0;
                for (uint32_t i = 0; i < V; i++) {
                    double r = std::max(0.0, p[(size_t)i] - q[(size_t)i]);
                    p[(size_t)i] = r;
                    sr += r;
                }
                if (sr <= 0.0) {
                    std::memcpy(outrow, trow, (size_t)V * 4);
                } else {
                    for (uint32_t i = 0; i < V; i++) {
                        double r = p[(size_t)i] / sr;
                        outrow[i] = (float)((r > 1e-300 ? std::log(r) : -1e30) * (double)Ttemp);
                    }
                }
                rejected = true;
                break;
            }
            if (!rejected) std::memcpy(b_logits_last.contents, tgt + (size_t)K * V, (size_t)V * 4);
        }

        accepted_drafts = a;
        accepted_tokens.clear();
        accepted_tokens.push_back(first_next_token);
        for (int j = 0; j < a; j++) accepted_tokens.push_back(draft_tokens[(size_t)j]);

        const int new_seq = old_seq + 1 + a;
        const int c = 1 + a;
        pending_rollback_c = (c < T) ? c : 0;
        seq_len = new_seq;

        // Target hidden for next MTP draft = target_hidden row a (position old_seq + a)
        std::memcpy(b_prev_hidden.contents,
                    (const uint16_t*)b_target_hidden.contents + (size_t)a * D, (size_t)D * 2);

        // Update MTP KV length; when all K drafts were accepted, fill the one missing
        // MTP cache entry (position old_seq + K - 1) with (token d_K, hidden h_{old_seq+K-1}).
        if (a == K) {
            int q = mtp_seq_len; // old_seq - 1 + K
            ((int32_t*)b_ids.contents)[0] = draft_tokens[(size_t)(K - 1)];
            Ctx ectx = make_ctx();
            enc_mtp_cache_only(ectx, 1, q, b_ids, 0, b_target_hidden, (NSUInteger)(K - 1) * D);
            ectx.end();
            if (!finish_ctx(ectx, err)) return false;
            mtp_seq_len += 1;
        } else {
            mtp_seq_len = new_seq - 1;
        }
        last_logits_ptr = (const float*)b_logits_last.contents;
        saved_rows = 1;
        return true;
    }

    // -----------------------------------------------------------------------
    // Layer-by-layer verification dumps (.npy FP32 matching reference_runner.py)
    // -----------------------------------------------------------------------
    bool verify_layers(const std::vector<int32_t>& tokens, const std::string& dir,
                       std::string* err) {
        if (tokens.empty()) {
            if (err) *err = "verify_layers: empty token list";
            return false;
        }
        const int T = (int)tokens.size();
        if (T > (int)C) {
            if (err) *err = fmt_str("verify_layers: T=%d exceeds chunk buffer %u", T, C);
            return false;
        }
        reset_state();
        bool saved_mtp_enabled = mtp_enabled;
        mtp_enabled = false;

        std::vector<int> dump_blocks;
        if (mc.num_blocks <= 8) {
            for (uint32_t b = 0; b < mc.num_blocks; b++) dump_blocks.push_back((int)b);
        } else {
            for (int b : {0, 3, 4, 39}) {
                if (b >= 0 && b < (int)mc.num_blocks) dump_blocks.push_back(b);
            }
        }
        std::unordered_map<int, id<MTLBuffer>> block_dumps;
        const size_t stream_elems = (size_t)T * S * D;
        id<MTLBuffer> d_embed = new_buf("verify.embed", stream_elems * 2, false);
        for (int b : dump_blocks) {
            block_dumps[b] = new_buf("verify.block", stream_elems * 2, false);
        }

        int32_t* idp = (int32_t*)b_ids.contents;
        for (int j = 0; j < T; j++) idp[j] = tokens[(size_t)j];
        if (T > 1) {
            int32_t* sp = (int32_t*)b_ids_shift.contents;
            for (int j = 0; j < T - 1; j++) sp[j] = tokens[(size_t)j + 1];
        }

        Ctx ctx = make_ctx();
        // embed lookup + wide residual init, capture streams after init
        enc_embed(ctx, b_ids, 0, (uint32_t)T, b_embed, 0);
        enc_wide_init(ctx, (uint32_t)T, b_embed, b_streams[0]);
        blit_copy(ctx, b_streams[0], 0, d_embed, 0, (NSUInteger)stream_elems * 2);
        int cur = enc_target_blocks(ctx, (uint32_t)T, 0, false, &block_dumps);
        enc_final_readout(ctx, (uint32_t)T, cur);
        // Last-token logits
        enc_lm_head(ctx, 1, b_target_hidden, (NSUInteger)(T - 1) * D, b_logits_last, 0);
        // MTP over shifted inputs (tokens[1:], final_hidden[:-1])
        if (T > 1 && mc.mtp_n_layers > 0) {
            enc_mtp_full(ctx, (uint32_t)(T - 1), 0, b_ids_shift, 0, b_target_hidden, 0,
                         b_mtp_out_f16, 0, nil);
        }
        ctx.end();
        static bool trace = (getenv("MACHONK_TRACE") != nullptr);
        double t0 = 0.0;
        if (trace) {
            using namespace std::chrono;
            t0 = duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
        }
        if (!finish_ctx(ctx, err)) return false;
        if (trace) {
            using namespace std::chrono;
            double wall = duration<double, std::milli>(steady_clock::now().time_since_epoch()).count() - t0;
            double gpu = (ctx.cb.GPUEndTime - ctx.cb.GPUStartTime) * 1e3;
            fprintf(stderr, "[trace] seq=%d wall=%.2fms gpu=%.2fms overhead=%.2fms\n",
                    seq_len, wall, gpu, wall - gpu);
        }

        // Convert to FP32 and write .npy files + manifest.json
        auto read_f32 = [&](id<MTLBuffer> buf, NSUInteger offset_elems, size_t count) {
            std::vector<float> out(count);
            const uint16_t* h = (const uint16_t*)buf.contents;
            for (size_t i = 0; i < count; i++) out[i] = half_to_float(h[offset_elems + i]);
            return out;
        };
        std::string errstr;
        NSFileManager* fm = [NSFileManager defaultManager];
        if (![fm createDirectoryAtPath:[NSString stringWithUTF8String:dir.c_str()]
           withIntermediateDirectories:YES attributes:nil error:nil]) {
            if (err) *err = "cannot create verify output directory: " + dir;
            return false;
        }
        auto npy_path = [&](const std::string& name) { return dir + "/" + name + ".npy"; };

        std::vector<float> embed_f32 = read_f32(d_embed, 0, stream_elems);
        if (!write_npy_f32(npy_path("embed"), {(int64_t)T, (int64_t)S, (int64_t)D},
                           embed_f32.data(), embed_f32.size())) {
            if (err) *err = "failed to write embed.npy";
            return false;
        }
        {
            std::vector<float> et((size_t)T * D);
            for (int t = 0; t < T; t++)
                for (uint32_t d = 0; d < D; d++)
                    et[(size_t)t * D + d] = embed_f32[((size_t)t * S) * D + d];
            if (!write_npy_f32(npy_path("embed_tokens"), {T, D}, et.data(), et.size())) {
                if (err) *err = "failed to write embed_tokens.npy";
                return false;
            }
        }
        for (int b : dump_blocks) {
            std::vector<float> bf = read_f32(block_dumps[b], 0, stream_elems);
            std::string name = "block_" + std::to_string(b);
            if (!write_npy_f32(npy_path(name), {T, (int64_t)S, (int64_t)D}, bf.data(), bf.size())) {
                if (err) *err = "failed to write " + name;
                return false;
            }
        }
        {
            std::vector<float> fn = read_f32(b_target_hidden, 0, (size_t)T * D);
            if (!write_npy_f32(npy_path("final_norm"), {T, D}, fn.data(), fn.size())) {
                if (err) *err = "failed to write final_norm.npy";
                return false;
            }
            // logits [V] f32
            std::vector<float> lg((size_t)V);
            std::memcpy(lg.data(), b_logits_last.contents, (size_t)V * 4);
            if (!write_npy_f32(npy_path("logits"), {(int64_t)V}, lg.data(), lg.size())) {
                if (err) *err = "failed to write logits.npy";
                return false;
            }
        }
        if (T > 1 && mc.mtp_n_layers > 0) {
            std::vector<float> mo = read_f32(b_mtp_out_f16, 0, (size_t)(T - 1) * D);
            if (!write_npy_f32(npy_path("mtp_out"), {T - 1, D}, mo.data(), mo.size())) {
                if (err) *err = "failed to write mtp_out.npy";
                return false;
            }
        }
        // manifest.json
        {
            std::ofstream mf(dir + "/manifest.json");
            if (mf) {
                mf << "{\n  \"prompt_token_ids\": [";
                for (int j = 0; j < T; j++) {
                    if (j) mf << ", ";
                    mf << tokens[(size_t)j];
                }
                mf << "],\n  \"dumps\": {\n";
                mf << "    \"embed\": {\"shape\": [" << T << ", " << S << ", " << D
                   << "], \"dtype\": \"float32\"}";
                mf << ",\n    \"embed_tokens\": {\"shape\": [" << T << ", " << D
                   << "], \"dtype\": \"float32\"}";
                for (int b : dump_blocks) {
                    mf << ",\n    \"block_" << b << "\": {\"shape\": [" << T << ", " << S << ", "
                       << D << "], \"dtype\": \"float32\"}";
                }
                mf << ",\n    \"final_norm\": {\"shape\": [" << T << ", " << D
                   << "], \"dtype\": \"float32\"}";
                mf << ",\n    \"logits\": {\"shape\": [" << V << "], \"dtype\": \"float32\"}";
                if (T > 1 && mc.mtp_n_layers > 0) {
                    mf << ",\n    \"mtp_out\": {\"shape\": [" << (T - 1) << ", " << D
                       << "], \"dtype\": \"float32\"}";
                }
                mf << "\n  },\n  \"notes\": {\n"
                   << "    \"embed\": \"[T, S, D] wide-residual streams after embedding init\",\n"
                   << "    \"embed_tokens\": \"[T, D] token embeddings before stream replication\",\n"
                   << "    \"block_N\": \"[T, S, D] wide-residual streams after decoder block N\",\n"
                   << "    \"final_norm\": \"[T, D] hidden state after final wide-readout + RMSNorm\",\n"
                   << "    \"logits\": \"[vocab_size] last-token FP32 LM-head logits\",\n"
                   << "    \"mtp_out\": \"[T-1, D] MTP drafter hidden after mtp.norm for shifted inputs\"\n"
                   << "  }\n}\n";
            }
        }
        mtp_enabled = saved_mtp_enabled;
        reset_state();
        return true;
    }

    // -----------------------------------------------------------------------
    // Per-component GPU timing profiler
    // -----------------------------------------------------------------------
    bool profile_breakdown(std::string* err) {
        auto gpu_ms = [&](auto&& fn) -> double {
            Ctx ctx = make_ctx();
            fn(ctx);
            ctx.end();
            [ctx.cb commit];
            [ctx.cb waitUntilCompleted];
            if (ctx.cb.status == MTLCommandBufferStatusError) {
                if (err) *err = "profile GPU error";
                return -1.0;
            }
            return (ctx.cb.GPUEndTime - ctx.cb.GPUStartTime) * 1e3;
        };

        // Warmup 2 tokens to stabilize clocks & residency
        reset_state();
        if (!decode_step(1, err)) return false;
        if (!decode_step(2, err)) return false;

        for (uint32_t T : {1u, 4u, 512u}) {
            if (T > C) continue;
            reset_state();
            int32_t* idp = (int32_t*)b_ids.contents;
            for (uint32_t i = 0; i < T; ++i) idp[i] = (int32_t)((i % 1000) + 10);

            double t_embed = 0, t_wide = 0, t_gdp_lin = 0, t_gdp_core = 0;
            double t_dsa_attn = 0, t_dense_ffn = 0;
            double t_moe_shared = 0, t_moe_router = 0, t_moe_w1 = 0, t_moe_w2 = 0, t_moe_updown = 0;
            double t_lm = 0;

            t_embed += gpu_ms([&](Ctx& ctx) {
                enc_embed(ctx, b_ids, 0, T, b_embed, 0);
                enc_wide_init(ctx, T, b_embed, b_streams[0]);
            });

            int cur = 0;
            for (int b = 0; b < (int)blocks.size(); ++b) {
                const BlockWeights& bw = blocks[b];
                bool is_moe = (bw.ffn_type == MCHK_FFN_MOE);
                t_wide += gpu_ms([&](Ctx& ctx) {
                    enc_wide_step(ctx, T, b_streams[cur], b_streams[cur], b_zero, b_zero, nullptr,
                                  nullptr, bw.attn_read, bw.attn_norm, b_x_mixer, 0,
                                  bw.shortcut_read, bw.shortcut_norm, b_x_shortcut, 0, false, is_moe);
                });
                if (bw.mixer_type == MCHK_MIXER_GDP) {
                    int gi = block_to_gdp[b];
                    GdpState& st = gdp_states[gi];
                    id<MTLBuffer> raw_buf = (T <= MVR) ? st.raw_qkv : b_gdp_qkv;
                    t_gdp_lin += gpu_ms([&](Ctx& ctx) {
                        WRef wqg = make_wref(bw.gdp_wqkv_gate);
                        enc_linear(ctx, b_x_mixer, 0, T, D, wqg, raw_buf, 0, false);
                        WRef wdb = make_wref(bw.gdp_w_decay_beta);
                        enc_linear(ctx, b_x_mixer, 0, T, D, wdb, b_gdp_decay_beta, 0, true);
                    });
                    t_gdp_core += gpu_ms([&](Ctx& ctx) {
                        GdpConvParams cp{T, gdp_conv_dim, gdp_K, 0, 0, gdp_qkv_dim, 0, 0};
                        id<MTLComputeCommandEncoder> e = nil;
                        if (T >= 16) {
                            set_pipe(ctx, "gdp_causal_conv1d_silu_prefill");
                            e = ctx.compute();
                            set_params(e, cp);
                            bind(e, raw_buf, 0, 1); bind_desc(e, bw.gdp_conv, 2);
                            bind(e, st.conv_state, 0, 3); bind(e, b_gdp_conv, 0, 4);
                            dispatch(e, ceil_div(gdp_conv_dim, 256), ceil_div(T, 16), 1, 256);

                            set_pipe(ctx, "gdp_conv_state_save");
                            e = ctx.compute();
                            set_params(e, cp);
                            bind(e, raw_buf, 0, 1); bind(e, st.conv_state, 0, 2);
                            dispatch(e, ceil_div(gdp_conv_dim, 256), 1, 1, 256);
                        } else {
                            set_pipe(ctx, "gdp_causal_conv1d_silu");
                            e = ctx.compute();
                            set_params(e, cp);
                            bind(e, raw_buf, 0, 1); bind_desc(e, bw.gdp_conv, 2);
                            bind(e, st.conv_state, 0, 3); bind(e, b_gdp_conv, 0, 4);
                            dispatch(e, ceil_div(gdp_conv_dim, 256), 1, 1, 256);
                        }

                        GdpRecurrentParams rp{T, gdp_H, gdp_dk, gdp_dv, gdp_R, 0,
                                              1.0f / std::sqrt((float)gdp_dk), 1e-6f};
                        if (T > 4) {
                            set_pipe(ctx, "gdp_prep_norms");
                            e = ctx.compute();
                            set_params(e, rp);
                            bind(e, b_gdp_conv, 0, 1); bind(e, b_gdp_decay_beta, 0, 2);
                            bind_desc(e, bw.gdp_A_log, 3); bind_desc(e, bw.gdp_dt_bias, 4);
                            bind(e, b_gdp_prep, 0, 5);
                            dispatch(e, T * gdp_H, 1, 1, 128);

                            set_pipe(ctx, "gdp_recurrent_update_fast");
                            e = ctx.compute();
                            set_params(e, rp);
                            bind(e, b_gdp_conv, 0, 1); bind(e, b_gdp_prep, 0, 2);
                            bind(e, st.ssm_state, 0, 3); bind(e, b_gdp_y, 0, 4);
                            dispatch(e, gdp_H, ceil_div(gdp_dv, 16), 1, 128);
                        } else {
                            set_pipe(ctx, "gdp_recurrent_update");
                            e = ctx.compute();
                            set_params(e, rp);
                            bind(e, b_gdp_conv, 0, 1); bind(e, b_gdp_decay_beta, 0, 2);
                            bind_desc(e, bw.gdp_A_log, 3); bind_desc(e, bw.gdp_dt_bias, 4);
                            bind(e, st.ssm_state, 0, 5); bind(e, b_gdp_y, 0, 6);
                            bind(e, st.ssm_snap, 0, 7);
                            dispatch(e, gdp_H, ceil_div(gdp_dv, 16), 1, 128);
                        }

                        set_pipe(ctx, "gdp_gated_rms_norm");
                        e = ctx.compute();
                        RmsNormParams np{T, gdp_gdim, mc.norm_eps, gdp_dv};
                        set_params(e, np);
                        bind(e, b_gdp_y, 0, 1); bind(e, raw_buf, (NSUInteger)gdp_conv_dim * 2, 2);
                        bind_desc(e, bw.gdp_o_norm, 3); bind(e, b_gdp_o_in, 0, 4);
                        uint32_t gs = gdp_qkv_dim; set_scalar(e, gs, 5);
                        dispatch(e, T * (gdp_gdim / gdp_dv), 1, 1, 64);
                    });
                    t_gdp_lin += gpu_ms([&](Ctx& ctx) {
                        WRef wo = make_wref(bw.gdp_wo);
                        enc_linear(ctx, b_gdp_o_in, 0, T, gdp_gdim, wo, b_mixer_out, 0, false);
                    });
                } else {
                    int di = block_to_dsa[b];
                    t_dsa_attn += gpu_ms([&](Ctx& ctx) {
                        enc_dsa(ctx, di, T, 0, b_x_mixer, b_mixer_out);
                    });
                }

                int nxt = 1 - cur;
                if (bw.ffn_type == MCHK_FFN_NONE) {
                    t_wide += gpu_ms([&](Ctx& ctx) {
                        enc_wide_step(ctx, T, b_streams[cur], b_streams[nxt], b_mixer_out, b_zero,
                                      bw.attn_write, bw.attn_ret, wide_readout, norm_w, b_x_mixer, 0,
                                      nullptr, nullptr, b_x_mixer, 0, true, false);
                    });
                    cur = nxt;
                } else {
                    t_wide += gpu_ms([&](Ctx& ctx) {
                        enc_wide_step(ctx, T, b_streams[cur], b_streams[nxt], b_mixer_out, b_zero,
                                      bw.attn_write, bw.attn_ret, bw.ffn_read, bw.ffn_norm, b_x_ffn, 0,
                                      nullptr, nullptr, b_x_ffn, 0, true, false);
                    });
                    cur = nxt;
                    if (bw.ffn_type == MCHK_FFN_DENSE) {
                        t_dense_ffn += gpu_ms([&](Ctx& ctx) {
                            WRef w1 = make_wref(bw.ffn_w1);
                            enc_linear(ctx, b_x_ffn, 0, T, D, w1, b_dense_inter, 0, false);
                            enc_clamped(ctx, (uint64_t)T * mc.dense_hidden_dim, b_dense_inter, 0,
                                        b_dense_inter, 0, mc.relu2_clamp_scale);
                            WRef w2 = make_wref(bw.ffn_w2);
                            enc_linear(ctx, b_dense_inter, 0, T, mc.dense_hidden_dim, w2, b_ffn_out, 0, false);
                        });
                        int nn = 1 - cur;
                        t_wide += gpu_ms([&](Ctx& ctx) {
                            enc_wide_step(ctx, T, b_streams[cur], b_streams[nn], b_ffn_out, b_zero,
                                          bw.ffn_write, bw.ffn_ret, wide_readout, norm_w, b_x_mixer, 0,
                                          nullptr, nullptr, b_x_mixer, 0, true, false);
                        });
                        cur = nn;
                    } else {
                        const MoeWeights& mw = bw.moe;
                        t_moe_shared += gpu_ms([&](Ctx& ctx) {
                            WRef sw1 = make_wref(mw.shared_w1);
                            enc_linear(ctx, b_x_ffn, 0, T, D, sw1, b_shared_inter, 0, false);
                            enc_clamped(ctx, (uint64_t)T * moe_inter, b_shared_inter, 0,
                                        b_shared_inter, 0, mc.relu2_clamp_scale);
                            WRef sw2 = make_wref(mw.shared_w2);
                            enc_linear(ctx, b_shared_inter, 0, T, moe_inter, sw2, b_shared_out, 0, false);
                        });
                        t_moe_router += gpu_ms([&](Ctx& ctx) {
                            WRef gate = make_wref(mw.gate);
                            enc_linear(ctx, b_x_shortcut, 0, T, D, gate, b_router_logits, 0, true);
                            set_pipe(ctx, "moe_router_topk");
                            auto e = ctx.compute();
                            MoeRouterParams rp{T, moe_E, moe_K, mc.moe_routed_scale};
                            set_params(e, rp);
                            bind(e, b_router_logits, 0, 1); bind_desc(e, mw.biases, 2);
                            bind(e, b_topk_ids, 0, 3); bind(e, b_topk_weights, 0, 4);
                            dispatch(e, T, 1, 1, 256);
                        });
                        t_moe_updown += gpu_ms([&](Ctx& ctx) {
                            WRef down = make_wref(mw.down);
                            enc_linear(ctx, b_x_shortcut, 0, T, D, down, b_latent, 0, false);
                        });
                        MoeExpertParams ep{};
                        ep.T = T; ep.latent_dim = moe_latent; ep.inter_dim = moe_inter; ep.top_k = moe_K;
                        ep.clamp_scale = mc.relu2_clamp_scale;
                        ep.w1_lut_scale = mw.w1_blob->lut_scale; ep.w2_lut_scale = mw.w2_blob->lut_scale;
                        std::memcpy(ep.w1_lut, mw.w1_blob->lut, 8); std::memcpy(ep.w2_lut, mw.w2_blob->lut, 8);
                        id<MTLBuffer> tbuf = model->slab_buffer(mw.table->slab_id);
                        NSUInteger toff = (NSUInteger)mw.table->data_offset;
                        if (T == 1) {
                            t_moe_w1 += gpu_ms([&](Ctx& ctx) {
                                set_pipe(ctx, "moe_experts_w1_act");
                                auto e = ctx.compute();
                                set_params(e, ep);
                                bind(e, b_latent, 0, 1); bind(e, b_topk_ids, 0, 2);
                                bind(e, tbuf, toff, 3);
                                bind(e, model->slab_buffer(mw.w1_blob->slab_id), 0, 4);
                                bind(e, b_expert_inter, 0, 5);
                                dispatch(e, ceil_div(moe_inter, 128), T * moe_K, 1, 128);
                            });
                            t_moe_w2 += gpu_ms([&](Ctx& ctx) {
                                MoeExpertParams ep2 = ep;
                                ep2.pad0 = mw.w2_blob->flags;
                                set_pipe(ctx, "moe_experts_w2_slot");
                                auto e = ctx.compute();
                                set_params(e, ep2);
                                bind(e, b_expert_inter, 0, 1); bind(e, b_topk_ids, 0, 2);
                                bind(e, b_topk_weights, 0, 3); bind(e, tbuf, toff, 4);
                                bind(e, model->slab_buffer(mw.w2_blob->slab_id), 0, 5);
                                bind(e, b_expert_slot_out, 0, 6);
                                dispatch(e, ceil_div(moe_latent, 32), T * moe_K, 1, 256);

                                set_pipe(ctx, "moe_experts_w2_sum");
                                e = ctx.compute();
                                set_params(e, ep2);
                                bind(e, b_expert_slot_out, 0, 1);
                                bind(e, b_routed_latent, 0, 2);
                                dispatch(e, ceil_div(T * moe_latent, 256), 1, 1, 256);
                            });
                        } else {
                            t_moe_w1 += gpu_ms([&](Ctx& ctx) {
                                set_pipe(ctx, "moe_group_sort");
                                auto e = ctx.compute();
                                MoeExpertParams sp = ep; sp.pad0 = moe_E;
                                set_params(e, sp);
                                bind(e, b_topk_ids, 0, 1); bind(e, b_topk_weights, 0, 2);
                                bind(e, b_moe_tiles, 0, 3); bind(e, b_moe_sorted_tok, 0, 4);
                                bind(e, b_moe_sorted_slot, 0, 5); bind(e, b_moe_sorted_wt, 0, 6);
                                bind(e, b_moe_indirect_w1, 0, 7); bind(e, b_moe_indirect_w2, 0, 8);
                                dispatch(e, 1, 1, 1, 256);

                                if (T <= 8) {
                                    set_pipe(ctx, "moe_grouped_w1_simt");
                                    e = ctx.compute();
                                    set_params(e, ep);
                                    bind(e, b_latent, 0, 1); bind(e, b_moe_tiles, 0, 2);
                                    bind(e, b_moe_sorted_tok, 0, 3); bind(e, tbuf, toff, 4);
                                    bind(e, model->slab_buffer(mw.w1_blob->slab_id), 0, 5);
                                    bind(e, b_expert_inter, 0, 6);
                                    [e dispatchThreadgroupsWithIndirectBuffer:b_moe_indirect_w1
                                                         indirectBufferOffset:0
                                                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                                } else {
                                    set_pipe(ctx, "quantize_act_int8_blk32_f32");
                                    e = ctx.compute();
                                    GemmParams qp{}; qp.M = T; qp.K = moe_latent;
                                    set_params(e, qp);
                                    bind(e, b_latent, 0, 1); bind(e, b_lin_act_i8, 0, 2); bind(e, b_lin_act_sc, 0, 3);
                                    dispatch(e, ceil_div(T * ceil_div(moe_latent, 32), 4), 1, 1, 128);

                                    set_pipe(ctx, "moe_grouped_w1_act_nax");
                                    e = ctx.compute();
                                    set_params(e, ep);
                                    bind(e, b_lin_act_i8, 0, 1); bind(e, b_lin_act_sc, 0, 2);
                                    bind(e, b_moe_tiles, 0, 3); bind(e, b_moe_sorted_tok, 0, 4);
                                    bind(e, tbuf, toff, 5); bind(e, model->slab_buffer(mw.w1_blob->slab_id), 0, 6);
                                    bind(e, b_moe_act_i8, 0, 7); bind(e, b_moe_act_sc, 0, 8);
                                    [e dispatchThreadgroupsWithIndirectBuffer:b_moe_indirect_w1
                                                         indirectBufferOffset:0
                                                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                                }
                            });
                            t_moe_w2 += gpu_ms([&](Ctx& ctx) {
                                MoeExpertParams ep2 = ep;
                                ep2.pad0 = mw.w2_blob->flags;
                                if (T <= 8) {
                                    set_pipe(ctx, "moe_grouped_w2_simt");
                                    auto e = ctx.compute();
                                    set_params(e, ep2);
                                    bind(e, b_expert_inter, 0, 1); bind(e, b_moe_tiles, 0, 2);
                                    bind(e, b_moe_sorted_slot, 0, 3); bind(e, b_moe_sorted_wt, 0, 4);
                                    bind(e, tbuf, toff, 5); bind(e, model->slab_buffer(mw.w2_blob->slab_id), 0, 6);
                                    bind(e, b_expert_slot_out, 0, 7);
                                    [e dispatchThreadgroupsWithIndirectBuffer:b_moe_indirect_w2
                                                         indirectBufferOffset:0
                                                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                                } else {
                                    set_pipe(ctx, "moe_grouped_w2_nax");
                                    auto e = ctx.compute();
                                    set_params(e, ep2);
                                    bind(e, b_moe_act_i8, 0, 1); bind(e, b_moe_act_sc, 0, 2);
                                    bind(e, b_moe_tiles, 0, 3); bind(e, b_moe_sorted_slot, 0, 4); bind(e, b_moe_sorted_wt, 0, 5);
                                    bind(e, tbuf, toff, 6); bind(e, model->slab_buffer(mw.w2_blob->slab_id), 0, 7);
                                    bind(e, b_expert_slot_out, 0, 8);
                                    [e dispatchThreadgroupsWithIndirectBuffer:b_moe_indirect_w2
                                                         indirectBufferOffset:0
                                                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                                }

                                set_pipe(ctx, "moe_experts_w2_sum");
                                auto e = ctx.compute();
                                set_params(e, ep2);
                                bind(e, b_expert_slot_out, 0, 1);
                                bind(e, b_routed_latent, 0, 2);
                                dispatch(e, ceil_div(T * moe_latent, 256), 1, 1, 256);
                            });
                        }
                        t_moe_updown += gpu_ms([&](Ctx& ctx) {
                            enc_rms_f16(ctx, T, moe_latent, mc.norm_eps, b_routed_latent, 0,
                                        mw.expert_norm, b_routed_norm, 0, 0);
                            WRef up = make_wref(mw.up);
                            enc_linear(ctx, b_routed_norm, 0, T, moe_latent, up, b_routed_out, 0, false);
                        });
                        int nn = 1 - cur;
                        t_wide += gpu_ms([&](Ctx& ctx) {
                            enc_wide_step(ctx, T, b_streams[cur], b_streams[nn], b_shared_out,
                                          b_routed_out, bw.ffn_write, bw.ffn_ret, wide_readout, norm_w,
                                          b_x_mixer, 0, nullptr, nullptr, b_x_mixer, 0, true, false);
                        });
                        cur = nn;
                    }
                }
            }
            t_wide += gpu_ms([&](Ctx& ctx) { enc_final_readout(ctx, T, cur); });
            t_lm += gpu_ms([&](Ctx& ctx) {
                enc_lm_head(ctx, (T == 512) ? 1u : T, b_target_hidden,
                            (T == 512) ? (NSUInteger)(T - 1) * D : 0, b_logits_verify, 0);
            });
            double sum = t_embed + t_wide + t_gdp_lin + t_gdp_core + t_dsa_attn +
                         t_dense_ffn + t_moe_shared + t_moe_router + t_moe_w1 + t_moe_w2 +
                         t_moe_updown + t_lm;
            printf("\n=== GPU Profile T=%u (sum=%.2f ms, %.1f tok/s) ===\n", T, sum,
                   T / (sum / 1e3));
            printf("  embed         : %7.2f ms (%5.1f%%)\n", t_embed, 100*t_embed/sum);
            printf("  wide_residual : %7.2f ms (%5.1f%%)\n", t_wide, 100*t_wide/sum);
            printf("  gdp_linear    : %7.2f ms (%5.1f%%)\n", t_gdp_lin, 100*t_gdp_lin/sum);
            printf("  gdp_core      : %7.2f ms (%5.1f%%)\n", t_gdp_core, 100*t_gdp_core/sum);
            printf("  dsa_total     : %7.2f ms (%5.1f%%)\n", t_dsa_attn, 100*t_dsa_attn/sum);
            printf("  dense_ffn     : %7.2f ms (%5.1f%%)\n", t_dense_ffn, 100*t_dense_ffn/sum);
            printf("  moe_shared    : %7.2f ms (%5.1f%%)\n", t_moe_shared, 100*t_moe_shared/sum);
            printf("  moe_router    : %7.2f ms (%5.1f%%)\n", t_moe_router, 100*t_moe_router/sum);
            printf("  moe_up_down   : %7.2f ms (%5.1f%%)\n", t_moe_updown, 100*t_moe_updown/sum);
            printf("  moe_w1_act    : %7.2f ms (%5.1f%%)\n", t_moe_w1, 100*t_moe_w1/sum);
            printf("  moe_w2_reduce : %7.2f ms (%5.1f%%)\n", t_moe_w2, 100*t_moe_w2/sum);
            printf("  lm_head       : %7.2f ms (%5.1f%%)\n", t_lm, 100*t_lm/sum);
        }
        if (mc.mtp_n_layers > 0) {
            double t_mtp_layer = gpu_ms([&](Ctx& ctx) {
                enc_mtp_full(ctx, 1, 0, b_ids, 0, b_target_hidden, 0, b_mtp_out_f16, 0, nil);
            });
            double t_mtp_lm = gpu_ms([&](Ctx& ctx) {
                enc_lm_head(ctx, 1, b_mtp_out_f16, 0, b_logits_last, 0);
            });
            printf("\n=== GPU Profile MTP Draft (T=1) ===\n");
            printf("  mtp_layer     : %7.2f ms\n", t_mtp_layer);
            printf("  mtp_lm_head   : %7.2f ms\n", t_mtp_lm);
            printf("  mtp_total     : %7.2f ms\n", t_mtp_layer + t_mtp_lm);
        }
        fflush(stdout);
        return true;
    }

    // -----------------------------------------------------------------------
    // Vision encoder (Pixtral 30-layer ViT + patch merger + VL adapter)
    // -----------------------------------------------------------------------
    bool encode_image(const float* image_chw, int height, int width,
                      std::vector<float>& out_embeddings, std::string* err) {
        if (mc.vit_num_layers == 0 || mc.vit_hidden_size == 0) {
            if (err) *err = "encode_image: model has no vision encoder";
            return false;
        }
        const int P = mc.vit_patch_size;
        if (height <= 0 || width <= 0 || height % P != 0 || width % P != 0) {
            if (err) *err = "encode_image: height/width must be positive multiples of patch_size";
            return false;
        }
        const uint32_t Dv = mc.vit_hidden_size;
        const uint32_t I = mc.vit_intermediate_size;
        const uint32_t nheads = mc.vit_num_heads;
        const uint32_t hd = Dv / nheads;
        const uint32_t nlayers = mc.vit_num_layers;
        const uint32_t Hp = (uint32_t)height / (uint32_t)P, Wp = (uint32_t)width / (uint32_t)P;
        const uint32_t Np = Hp * Wp;
        if (Hp % 2 != 0 || Wp % 2 != 0) {
            if (err) *err = "encode_image: patch grid must be even for 2x2 merge";
            return false;
        }
        const uint32_t M = (Hp / 2) * (Wp / 2);
        const uint32_t Dout = mc.dim; // 3072
        auto req = [&](const std::string& name) -> const MchkTensorDesc* {
            const MchkTensorDesc* d = model->find(name);
            if (!d && err) *err = "encode_image: missing tensor " + name;
            return d;
        };
        const MchkTensorDesc* patch_conv = req("vit.patch_conv");
        const MchkTensorDesc* ln_pre = req("vit.ln_pre.weight");
        const MchkTensorDesc* pre_norm = req("vit.pre_proj_norm.weight");
        const MchkTensorDesc* patch_merger = req("vit.patch_merger");
        const MchkTensorDesc* w_in = req("vit.adapter.w_in");
        const MchkTensorDesc* w_out = req("vit.adapter.w_out");
        if (!patch_conv || !ln_pre || !pre_norm || !patch_merger || !w_in || !w_out) {
            return false;
        }
        // Preload vision kernels on demand if not already present
        auto ensure_pipe = [&](const char* name) -> bool {
            if (pipes.count(name)) return true;
            id<MTLFunction> fn = [library newFunctionWithName:[NSString stringWithUTF8String:name]];
            if (fn == nil) {
                if (err) *err = std::string("encode_image: missing vision kernel ") + name;
                return false;
            }
            NSError* perr = nil;
            id<MTLComputePipelineState> ps = [device newComputePipelineStateWithFunction:fn error:&perr];
            if (ps == nil) {
                if (err) *err = std::string("encode_image: pipeline failed for ") + name;
                return false;
            }
            pipes.emplace(name, ps);
            return true;
        };
        for (const char* kn : {"vit_patch_embed", "vit_2d_rope", "vit_attn_fwd", "vit_swiglu",
                               "vit_patch_merge_gelu"}) {
            if (!ensure_pipe(kn)) return false;
        }

        const uint32_t patch_dim = 3u * (uint32_t)P * (uint32_t)P;
        id<MTLBuffer> patches = new_buf("vit.patches", (size_t)Np * patch_dim * 2, false);
        id<MTLBuffer> pos_h = new_buf("vit.pos_h", (size_t)Np * 4, false);
        id<MTLBuffer> pos_w = new_buf("vit.pos_w", (size_t)Np * 4, false);
        id<MTLBuffer> merge_idx = new_buf("vit.merge_idx", (size_t)M * 4 * 4, false);
        id<MTLBuffer> x = new_buf("vit.x", (size_t)Np * Dv * 2, false);
        id<MTLBuffer> xn = new_buf("vit.xn", (size_t)Np * Dv * 2, false);
        id<MTLBuffer> q = new_buf("vit.q", (size_t)Np * Dv * 2, false);
        id<MTLBuffer> k = new_buf("vit.k", (size_t)Np * Dv * 2, false);
        id<MTLBuffer> v = new_buf("vit.v", (size_t)Np * Dv * 2, false);
        id<MTLBuffer> attn_out = new_buf("vit.attn_out", (size_t)Np * Dv * 2, false);
        id<MTLBuffer> o = new_buf("vit.o", (size_t)Np * Dv * 2, false);
        id<MTLBuffer> g = new_buf("vit.g", (size_t)Np * I * 2, false);
        id<MTLBuffer> u = new_buf("vit.u", (size_t)Np * I * 2, false);
        id<MTLBuffer> a = new_buf("vit.a", (size_t)Np * I * 2, false);
        id<MTLBuffer> f = new_buf("vit.f", (size_t)Np * Dv * 2, false);
        id<MTLBuffer> merged = new_buf("vit.merged", (size_t)M * Dout * 2, false);
        id<MTLBuffer> out = new_buf("vit.out", (size_t)M * Dout * 2, false);

        // Host fill patches / positions / merge indices
        {
            uint16_t* pp = (uint16_t*)patches.contents;
            for (uint32_t ph = 0; ph < Hp; ph++) {
                for (uint32_t pw = 0; pw < Wp; pw++) {
                    uint32_t n = ph * Wp + pw;
                    uint16_t* dst = pp + (size_t)n * patch_dim;
                    for (int c = 0; c < 3; c++) {
                        for (int dy = 0; dy < P; dy++) {
                            for (int dx = 0; dx < P; dx++) {
                                size_t py = (size_t)ph * P + dy;
                                size_t px = (size_t)pw * P + dx;
                                float val = image_chw[((size_t)c * height + py) * width + px];
                                *dst++ = float_to_half(val);
                            }
                        }
                    }
                }
            }
            int32_t* ph_p = (int32_t*)pos_h.contents;
            int32_t* pw_p = (int32_t*)pos_w.contents;
            for (uint32_t ph = 0; ph < Hp; ph++) {
                for (uint32_t pw = 0; pw < Wp; pw++) {
                    uint32_t n = ph * Wp + pw;
                    ph_p[n] = (int32_t)ph;
                    pw_p[n] = (int32_t)pw;
                }
            }
            int32_t* mi = (int32_t*)merge_idx.contents;
            for (uint32_t mh = 0; mh < Hp / 2; mh++) {
                for (uint32_t mw = 0; mw < Wp / 2; mw++) {
                    uint32_t m = mh * (Wp / 2) + mw;
                    mi[m * 4 + 0] = (int32_t)((2 * mh + 0) * Wp + (2 * mw + 0));
                    mi[m * 4 + 1] = (int32_t)((2 * mh + 0) * Wp + (2 * mw + 1));
                    mi[m * 4 + 2] = (int32_t)((2 * mh + 1) * Wp + (2 * mw + 0));
                    mi[m * 4 + 3] = (int32_t)((2 * mh + 1) * Wp + (2 * mw + 1));
                }
            }
        }

        Ctx ctx = make_ctx();
        // 1) patch embedding
        {
            set_pipe(ctx, "vit_patch_embed");
            id<MTLComputeCommandEncoder> e = ctx.compute();
            uint32_t vN = Np, vD = Dv, vP = patch_dim;
            float eps = mc.norm_eps;
            set_scalar(e, vN, 0);
            set_scalar(e, vD, 1);
            set_scalar(e, vP, 2);
            set_scalar(e, eps, 3);
            bind(e, patches, 0, 4);
            bind_desc(e, patch_conv, 5);
            bind_desc(e, ln_pre, 6);
            bind(e, x, 0, 7);
            dispatch(e, Np, 1, 1, 256);
        }
        float scale = 1.0f / std::sqrt((float)hd);
        for (uint32_t li = 0; li < nlayers; li++) {
            std::string lp = "vit.layers." + std::to_string(li);
            const MchkTensorDesc* an = req(lp + ".attention_norm.weight");
            const MchkTensorDesc* fn = req(lp + ".ffn_norm.weight");
            const MchkTensorDesc* wq = req(lp + ".attention.wq.weight");
            const MchkTensorDesc* wk = req(lp + ".attention.wk.weight");
            const MchkTensorDesc* wv = req(lp + ".attention.wv.weight");
            const MchkTensorDesc* wo = req(lp + ".attention.wo.weight");
            const MchkTensorDesc* w1 = req(lp + ".feed_forward.w1.weight");
            const MchkTensorDesc* w2 = req(lp + ".feed_forward.w2.weight");
            const MchkTensorDesc* w3 = req(lp + ".feed_forward.w3.weight");
            if (!an || !fn || !wq || !wk || !wv || !wo || !w1 || !w2 || !w3) return false;
            enc_rms_f16(ctx, Np, Dv, mc.norm_eps, x, 0, an, xn, 0, 0);
            enc_linear(ctx, xn, 0, Np, Dv, make_wref(wq), q, 0, false);
            enc_linear(ctx, xn, 0, Np, Dv, make_wref(wk), k, 0, false);
            enc_linear(ctx, xn, 0, Np, Dv, make_wref(wv), v, 0, false);
            {
                set_pipe(ctx, "vit_2d_rope");
                id<MTLComputeCommandEncoder> e = ctx.compute();
                uint32_t vT = Np, vH = nheads, vHd = hd, z = 0;
                float theta = mc.vit_rope_theta;
                set_scalar(e, vT, 0);
                set_scalar(e, vH, 1);
                set_scalar(e, vHd, 2);
                set_scalar(e, theta, 3);
                set_scalar(e, z, 4);
                set_scalar(e, z, 5);
                bind(e, q, 0, 6);
                bind(e, k, 0, 7);
                bind(e, pos_h, 0, 8);
                bind(e, pos_w, 0, 9);
                bind(e, q, 0, 10);
                bind(e, k, 0, 11);
                dispatch(e, ceil_div(Np * nheads * (hd / 2), 256), 1, 1, 256);
            }
            {
                set_pipe(ctx, "vit_attn_fwd");
                id<MTLComputeCommandEncoder> e = ctx.compute();
                uint32_t vT = Np, vH = nheads, vHd = hd, z = 0;
                set_scalar(e, vT, 0);
                set_scalar(e, vH, 1);
                set_scalar(e, vHd, 2);
                set_scalar(e, scale, 3);
                set_scalar(e, z, 4); // num_seqs = 0 => one causal-free sequence
                set_scalar(e, z, 5);
                set_scalar(e, z, 6);
                set_scalar(e, z, 7);
                bind(e, q, 0, 8);
                bind(e, k, 0, 9);
                bind(e, v, 0, 10);
                bind(e, pos_h, 0, 11); // dummy cu_seqlens (unused when num_seqs==0)
                bind(e, attn_out, 0, 12);
                [e dispatchThreadgroups:MTLSizeMake(nheads, Np, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            enc_linear(ctx, attn_out, 0, Np, Dv, make_wref(wo), o, 0, false);
            enc_add(ctx, (uint64_t)Np * Dv, x, 0, o, 0, x, 0);
            enc_rms_f16(ctx, Np, Dv, mc.norm_eps, x, 0, fn, xn, 0, 0);
            enc_linear(ctx, xn, 0, Np, Dv, make_wref(w1), g, 0, false);
            enc_linear(ctx, xn, 0, Np, Dv, make_wref(w3), u, 0, false);
            {
                set_pipe(ctx, "vit_swiglu");
                id<MTLComputeCommandEncoder> e = ctx.compute();
                uint32_t vT = Np, vJ = I, z = 0;
                set_scalar(e, vT, 0);
                set_scalar(e, vJ, 1);
                set_scalar(e, z, 2);
                set_scalar(e, z, 3);
                set_scalar(e, z, 4);
                bind(e, g, 0, 5);
                bind(e, u, 0, 6);
                bind(e, a, 0, 7);
                dispatch(e, ceil_div(Np * I, 256), 1, 1, 256);
            }
            enc_linear(ctx, a, 0, Np, I, make_wref(w2), f, 0, false);
            enc_add(ctx, (uint64_t)Np * Dv, x, 0, f, 0, x, 0);
        }
        enc_rms_f16(ctx, Np, Dv, mc.norm_eps, x, 0, pre_norm, xn, 0, 0);
        {
            set_pipe(ctx, "vit_patch_merge_gelu");
            id<MTLComputeCommandEncoder> e = ctx.compute();
            uint32_t vM = M, vD = Dv, vE = Dout;
            set_scalar(e, vM, 0);
            set_scalar(e, vD, 1);
            set_scalar(e, vE, 2);
            bind(e, xn, 0, 3);
            bind(e, merge_idx, 0, 4);
            bind_desc(e, patch_merger, 5);
            bind_desc(e, w_in, 6);
            bind(e, merged, 0, 7);
            dispatch(e, M, 1, 1, 256);
        }
        enc_linear(ctx, merged, 0, M, Dout, make_wref(w_out), out, 0, false);
        ctx.end();
        static bool trace = (getenv("MACHONK_TRACE") != nullptr);
        double t0 = 0.0;
        if (trace) {
            using namespace std::chrono;
            t0 = duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
        }
        if (!finish_ctx(ctx, err)) return false;
        if (trace) {
            using namespace std::chrono;
            double wall = duration<double, std::milli>(steady_clock::now().time_since_epoch()).count() - t0;
            double gpu = (ctx.cb.GPUEndTime - ctx.cb.GPUStartTime) * 1e3;
            fprintf(stderr, "[trace] seq=%d wall=%.2fms gpu=%.2fms overhead=%.2fms\n",
                    seq_len, wall, gpu, wall - gpu);
        }

        out_embeddings.resize((size_t)M * Dout);
        const uint16_t* hp = (const uint16_t*)out.contents;
        for (size_t i = 0; i < out_embeddings.size(); i++) out_embeddings[i] = half_to_float(hp[i]);
        return true;
    }
};

// ---------------------------------------------------------------------------
// Engine public forwarding
// ---------------------------------------------------------------------------
Engine::Engine() = default;
Engine::~Engine() = default;

bool Engine::init(MchkModel* model, id<MTLDevice> device, id<MTLResidencySet> residency_set,
                  const EngineConfig& cfg, std::string* err) {
    impl_.reset(new Impl());
    return impl_->init(model, device, residency_set, cfg, err);
}

void Engine::reset() {
    if (impl_) impl_->reset_state();
}

void Engine::setMtpEnabled(bool enabled) {
    if (impl_) impl_->mtp_enabled = enabled && impl_->mc.mtp_n_layers > 0;
}

void Engine::setPrefixCacheEnabled(bool enabled) {
    if (impl_) {
        impl_->prefix_cache_enabled = enabled;
        if (!enabled) impl_->prefix_checkpoints.clear();
    }
}

int Engine::last_prefix_hit_tokens() const {
    return impl_ ? impl_->last_prefix_hit : 0;
}

bool Engine::prefill(const std::vector<int32_t>& token_ids, std::string* err) {
    if (!impl_) return false;
    return impl_->prefill(token_ids, err);
}

bool Engine::decode_step(int32_t token_id, std::string* err) {
    if (!impl_) return false;
    return impl_->decode_step(token_id, err);
}

bool Engine::decode_mtp_step(int32_t first_next_token, int K, const SampleConfig& sc,
                             std::vector<int32_t>& accepted_tokens, int& accepted_drafts,
                             std::string* err) {
    if (!impl_) return false;
    return impl_->decode_mtp_step(first_next_token, K, sc, accepted_tokens, accepted_drafts, err);
}

bool Engine::verify_layers(const std::vector<int32_t>& tokens, const std::string& dir,
                           std::string* err) {
    if (!impl_) return false;
    return impl_->verify_layers(tokens, dir, err);
}

bool Engine::profile_breakdown(std::string* err) {
    if (!impl_) return false;
    return impl_->profile_breakdown(err);
}

bool Engine::encode_image(const float* image_chw, int height, int width,
                          std::vector<float>& out_embeddings, std::string* err) {
    if (!impl_) return false;
    return impl_->encode_image(image_chw, height, width, out_embeddings, err);
}

const float* Engine::last_logits() const {
    return impl_ ? impl_->last_logits_ptr : nullptr;
}

const float* Engine::saved_logits() const {
    if (!impl_) return nullptr;
    return (const float*)impl_->b_logits_tail.contents;
}

int Engine::saved_logit_rows() const {
    return impl_ ? impl_->saved_rows : 0;
}

int Engine::last_seq_len() const {
    return impl_ ? impl_->seq_len : 0;
}

uint64_t Engine::kv_cache_bytes() const {
    return impl_ ? impl_->kv_cache_bytes : 0;
}

uint64_t Engine::state_bytes() const {
    return impl_ ? impl_->state_bytes : 0;
}

int Engine::alloc_slot() {
    return impl_ ? impl_->alloc_slot() : -1;
}

void Engine::free_slot(int slot) {
    if (impl_) impl_->free_slot(slot);
}

int Engine::slot_seq_len(int slot) const {
    if (!impl_ || slot < 0 || slot >= (int)impl_->agent_slots.size()) return 0;
    return impl_->agent_slots[(size_t)slot].seq_len;
}

bool Engine::prefill_slot(int slot, const std::vector<int32_t>& token_ids,
                          int32_t* out_next_token, std::string* err) {
    if (!impl_) return false;
    return impl_->prefill_slot(slot, token_ids, out_next_token, err);
}

bool Engine::decode_batch(const std::vector<int>& active_slots,
                          const std::vector<int32_t>& token_ids,
                          std::vector<int32_t>& out_next_tokens,
                          std::string* err) {
    if (!impl_) return false;
    return impl_->decode_batch(active_slots, token_ids, out_next_tokens, err);
}

bool Engine::populate_slot_kv_to(int slot, int target_tokens, std::string* err) {
    if (!impl_) return false;
    return impl_->populate_slot_kv_to(slot, target_tokens, err);
}

PrefixCacheStats Engine::prefix_cache_stats() const {
    return impl_ ? impl_->compute_prefix_cache_stats() : PrefixCacheStats{};
}

void Engine::reset_prefix_cache_stats() {
    if (impl_) impl_->prefix_stats = PrefixCacheStats{};
}

OffloadStats Engine::offload_stats() const {
    return impl_ ? impl_->offload.stats : OffloadStats{};
}

void Engine::reset_offload_stats() {
    if (impl_) {
        uint64_t cs = impl_->offload.stats.cache_slots;
        uint64_t cb = impl_->offload.stats.cache_bytes;
        impl_->offload.stats = OffloadStats{};
        impl_->offload.stats.cache_slots = cs;
        impl_->offload.stats.cache_bytes = cb;
    }
}

} // namespace machonk
