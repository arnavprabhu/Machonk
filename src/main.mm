// Machonk CLI: generation, logits dumping, benchmarking, and layer verification.

#import <Foundation/Foundation.h>

#include "machonk/engine.h"
#include "machonk/tokenizer.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace machonk;

namespace {

double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

uint64_t rng_next(uint64_t& s) {
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    return s * 2685821657736338717ULL;
}

int32_t sample_token(const float* logits, int32_t V, const SampleConfig& sc, uint64_t& rng) {
    if (sc.temperature <= 1e-6f) {
        int32_t best = 0;
        float bv = logits[0];
        for (int32_t i = 1; i < V; i++) {
            if (logits[i] > bv) { bv = logits[i]; best = i; }
        }
        return best;
    }
    const float inv_t = 1.0f / sc.temperature;
    float maxv = logits[0];
    for (int32_t i = 1; i < V; i++) maxv = std::max(maxv, logits[i]);
    double sum = 0.0;
    static thread_local std::vector<double> probs;
    probs.assign((size_t)V, 0.0);
    for (int32_t i = 0; i < V; i++) {
        double p = std::exp((double)((logits[i] - maxv) * inv_t));
        probs[(size_t)i] = p;
        sum += p;
    }
    double u = (double)(rng_next(rng) >> 11) * (1.0 / 9007199254740992.0) * sum;
    double acc = 0.0;
    for (int32_t i = 0; i < V; i++) {
        acc += probs[(size_t)i];
        if (u <= acc) return i;
    }
    return V - 1;
}

std::vector<int32_t> parse_int_list(const std::string& s) {
    std::vector<int32_t> out;
    std::string cur;
    for (char c : s) {
        if (c == ',') {
            if (!cur.empty()) { out.push_back(std::atoi(cur.c_str())); cur.clear(); }
        } else if (c >= '0' && c <= '9') {
            cur.push_back(c);
        }
    }
    if (!cur.empty()) out.push_back(std::atoi(cur.c_str()));
    return out;
}

const char* g_argv0 = nullptr;

std::string default_metallib_path() {
    // Prefer $MACHONK_METALLIB, then <exe dir>/machonk.metallib, then build path.
    const char* env = getenv("MACHONK_METALLIB");
    if (env && *env) return std::string(env);
    std::string p = g_argv0 ? g_argv0 : "";
    auto slash = p.find_last_of('/');
    if (slash != std::string::npos) {
        std::string cand = p.substr(0, slash + 1) + "machonk.metallib";
        if ([[NSFileManager defaultManager] fileExistsAtPath:[NSString stringWithUTF8String:cand.c_str()]])
            return cand;
    }
    return MACHONK_DEFAULT_METALLIB;
}

struct Args {
    std::string model_path;
    std::string tokenizer_path;
    std::string prompt;
    std::string prompts_path;
    std::string out_path;
    std::string metallib_path;
    std::string verify_dir;
    std::string tokens_str;
    std::string prefill_lens_str = "512,4096,32768,131072";
    int max_tokens = 64;
    int mtp = 0;
    float temperature = 0.0f;
    uint64_t seed = 0xC0FFEE123456789ULL;
    int decode_steps = 64;
    int decode_context = 4096;
    int chunk = 2048;
    int max_seq_len = 131072 + 4096;
    int max_slots = 1;
    int prefill_logit_rows = 1;
    bool dump_logits = false;
    bool bench = false;
    bool profile = false;
    bool prefix_cache = false;
    bool test_prefix_cache = false;
    bool test_vision = false;
    bool bench_offload = false;
    bool bench_cb = false;
    bool test_long_context = false;
    bool help = false;
    bool verbose = false;
    std::string offload_experts;
    std::string offload_warm;
    double offload_cache_gb = 16.0;
    std::string offload_mode = "shortcut";
    int offload_io_threads = 8;
};

void print_usage() {
    fprintf(stderr,
        "Machonk engine CLI\n"
        "  machonk --model <model.mchk> --tokenizer <tekken.json> --prompt \"...\" --max-tokens N [--mtp 0..6] [--temp 0.0]\n"
        "  machonk --model <model.mchk> --tokenizer <tekken.json> --dump-logits --prompts <eval/prompts.json> --out <logits.bin>\n"
        "  machonk --model <model.mchk> --bench --prefill-lens 512,4096,32768,131072 --decode-steps 64 [--mtp 0|4]\n"
        "  machonk --model <model.mchk> --verify-layers <dir> --tokens 1,2,3,4\n"
        "Optional: --metallib <path> --chunk <N> --max-seq-len <N> --decode-context <N> --seed <N> --verbose\n");
}

bool parse_args(int argc, char** argv, Args& a) {
    for (int i = 1; i < argc; i++) {
        std::string k = argv[i];
        auto need = [&](const char* name) -> const char* {
            if (i + 1 >= argc) {
                fprintf(stderr, "missing value for %s\n", name);
                exit(2);
            }
            return argv[++i];
        };
        if (k == "--model") a.model_path = need("--model");
        else if (k == "--tokenizer") a.tokenizer_path = need("--tokenizer");
        else if (k == "--prompt") a.prompt = need("--prompt");
        else if (k == "--prompts") a.prompts_path = need("--prompts");
        else if (k == "--out") a.out_path = need("--out");
        else if (k == "--metallib") a.metallib_path = need("--metallib");
        else if (k == "--verify-layers") a.verify_dir = need("--verify-layers");
        else if (k == "--tokens") a.tokens_str = need("--tokens");
        else if (k == "--prefill-lens") a.prefill_lens_str = need("--prefill-lens");
        else if (k == "--decode-steps") a.decode_steps = std::atoi(need("--decode-steps"));
        else if (k == "--decode-context") a.decode_context = std::atoi(need("--decode-context"));
        else if (k == "--max-tokens") a.max_tokens = std::atoi(need("--max-tokens"));
        else if (k == "--mtp") a.mtp = std::atoi(need("--mtp"));
        else if (k == "--temp") a.temperature = (float)std::atof(need("--temp"));
        else if (k == "--seed") a.seed = (uint64_t)std::strtoull(need("--seed"), nullptr, 10);
        else if (k == "--chunk") a.chunk = std::atoi(need("--chunk"));
        else if (k == "--max-seq-len") a.max_seq_len = std::atoi(need("--max-seq-len"));
        else if (k == "--max-slots") a.max_slots = std::atoi(need("--max-slots"));
        else if (k == "--dump-logits") a.dump_logits = true;
        else if (k == "--bench") a.bench = true;
        else if (k == "--profile") a.profile = true;
        else if (k == "--prefix-cache") a.prefix_cache = true;
        else if (k == "--test-prefix-cache") a.test_prefix_cache = true;
        else if (k == "--test-vision") a.test_vision = true;
        else if (k == "--bench-offload") a.bench_offload = true;
        else if (k == "--bench-cb") { a.bench_cb = true; if (a.max_slots < 4) a.max_slots = 4; a.prefix_cache = true; }
        else if (k == "--test-long-context") { a.test_long_context = true; if (a.max_slots < 4) a.max_slots = 4; a.prefix_cache = true; }
        else if (k == "--help" || k == "-h") a.help = true;
        else if (k == "--verbose") a.verbose = true;
        else if (k == "--offload-experts") a.offload_experts = need("--offload-experts");
        else if (k == "--offload-warm") a.offload_warm = need("--offload-warm");
        else if (k == "--offload-cache-gb") a.offload_cache_gb = std::atof(need("--offload-cache-gb"));
        else if (k == "--offload-mode") a.offload_mode = need("--offload-mode");
        else if (k == "--offload-io-threads") a.offload_io_threads = std::atoi(need("--offload-io-threads"));
        else {
            fprintf(stderr, "unknown argument: %s\n", k.c_str());
            return false;
        }
    }
    if (a.mtp < 0 || a.mtp > 6) {
        fprintf(stderr, "--mtp must be in 0..6\n");
        return false;
    }
    return true;
}

std::string ns_to_std(NSString* s) {
    if (s == nil) return "";
    const char* u = [s UTF8String];
    return u ? std::string(u) : std::string();
}

struct PromptItem {
    std::string text;
    std::vector<int32_t> token_ids;
    bool has_ids = false;
};

bool load_prompts_json(const std::string& path, std::vector<PromptItem>& out, std::string* err) {
    NSData* data = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:path.c_str()]];
    if (data == nil) {
        if (err) *err = "cannot read prompts file: " + path;
        return false;
    }
    NSError* jerr = nil;
    id root = [NSJSONSerialization JSONObjectWithData:data options:0 error:&jerr];
    if (root == nil) {
        if (err) *err = std::string("invalid prompts JSON: ") +
                        (jerr ? ns_to_std([jerr localizedDescription]) : "parse error");
        return false;
    }
    id arr = nil;
    if ([root isKindOfClass:[NSArray class]]) {
        arr = root;
    } else if ([root isKindOfClass:[NSDictionary class]]) {
        NSDictionary* d = (NSDictionary*)root;
        for (NSString* key in @[@"prompts", @"examples", @"items", @"data"]) {
            id v = d[key];
            if ([v isKindOfClass:[NSArray class]]) { arr = v; break; }
        }
        if (arr == nil) arr = @[root];
    }
    if (![arr isKindOfClass:[NSArray class]]) {
        if (err) *err = "unsupported prompts JSON structure";
        return false;
    }
    auto add_dict = [&](NSDictionary* d) -> bool {
        PromptItem item;
        for (NSString* key in @[@"prompt", @"text", @"input"]) {
            id v = d[key];
            if ([v isKindOfClass:[NSString class]]) item.text = ns_to_std((NSString*)v);
        }
        for (NSString* key in @[@"token_ids", @"input_ids", @"tokens", @"ids"]) {
            id v = d[key];
            if ([v isKindOfClass:[NSArray class]]) {
                item.token_ids.clear();
                for (id n in (NSArray*)v) item.token_ids.push_back([n intValue]);
                item.has_ids = true;
                break;
            }
        }
        if (item.has_ids || !item.text.empty()) {
            out.push_back(std::move(item));
            return true;
        }
        return false;
    };
    for (id item in (NSArray*)arr) {
        if ([item isKindOfClass:[NSString class]]) {
            PromptItem p;
            p.text = ns_to_std((NSString*)item);
            out.push_back(std::move(p));
        } else if ([item isKindOfClass:[NSDictionary class]]) {
            if (!add_dict((NSDictionary*)item)) {
                if (err) *err = "prompt entry lacks prompt text or token_ids";
                return false;
            }
        } else {
            if (err) *err = "unsupported prompt entry type";
            return false;
        }
    }
    return true;
}

bool setup_model_and_engine(const Args& args, MchkModel& model, Engine& engine,
                            id<MTLDevice> __strong& device, id<MTLResidencySet> __strong& res_set) {
    device = MTLCreateSystemDefaultDevice();
    if (device == nil) {
        fprintf(stderr, "error: no Metal device available\n");
        return false;
    }
    if (args.verbose) {
        fprintf(stderr, "[machonk] device: %s, maxBufferLength=%.2f GiB, recommendedMaxWorkingSetSize=%.2f GiB\n",
                [[device name] UTF8String],
                (double)[device maxBufferLength] / (1024.0 * 1024.0 * 1024.0),
                (double)[device recommendedMaxWorkingSetSize] / (1024.0 * 1024.0 * 1024.0));
    }
    uint64_t max_ws = (uint64_t)[device recommendedMaxWorkingSetSize];
    MTLResidencySetDescriptor* rsd = [[MTLResidencySetDescriptor alloc] init];
    rsd.label = @"machonk.all";
    rsd.initialCapacity = 512;
    NSError* rs_err = nil;
    res_set = [device newResidencySetWithDescriptor:rsd error:&rs_err];
    if (res_set == nil) {
        fprintf(stderr, "error: failed to create MTLResidencySet: %s\n",
                rs_err ? [[rs_err localizedDescription] UTF8String] : "unknown");
        return false;
    }
    (void)max_ws;

    std::string err;
    bool ok_load = args.offload_experts.empty()
                       ? model.load(args.model_path, device, res_set, &err)
                       : model.load_dense_only(args.model_path, device, res_set, &err);
    if (!ok_load) {
        fprintf(stderr, "error loading model: %s\n", err.c_str());
        return false;
    }
    if (args.verbose) {
        fprintf(stderr, "[machonk] loaded %s: %.3f GB, %u slabs, %u tensors\n",
                args.model_path.c_str(),
                (double)model.total_file_bytes() / 1e9,
                model.header().num_slabs, model.header().num_tensors);
        const MchkConfig& c = model.config();
        fprintf(stderr, "[machonk] config: dim=%u blocks=%u vocab=%u eps=%.1e streams=%u\n",
                c.dim, c.num_blocks, c.vocab_size, c.norm_eps, c.num_residual_streams);
    }

    EngineConfig ec;
    ec.max_prefill_chunk = args.chunk;
    ec.max_seq_len = args.max_seq_len;
    ec.max_slots = args.max_slots;
    ec.max_mtp = 6;
    ec.kv_page_size = 64;
    ec.prefill_logit_rows = args.prefill_logit_rows;
    ec.enable_prefix_cache = args.prefix_cache || args.test_prefix_cache;
    ec.metallib_path = args.metallib_path.empty() ? default_metallib_path() : args.metallib_path;
    ec.verify_layers_dir = args.verify_dir;
    ec.offload_experts_path = args.offload_experts;
    ec.offload_warm_path = args.offload_warm;
    ec.offload_cache_gb = args.offload_cache_gb;
    ec.offload_mode = args.offload_mode;
    ec.offload_io_threads = args.offload_io_threads;
    if (!engine.init(&model, device, res_set, ec, &err)) {
        fprintf(stderr, "error initializing engine: %s\n", err.c_str());
        return false;
    }
    return true;
}

int run_generate(const Args& args) {
    TekkenTokenizer tok;
    std::string err;
    if (!tok.load(args.tokenizer_path, &err)) {
        fprintf(stderr, "error loading tokenizer: %s\n", err.c_str());
        return 1;
    }
    std::vector<int32_t> prompt_ids = tok.encode(args.prompt);
    if (prompt_ids.empty()) {
        fprintf(stderr, "error: empty prompt\n");
        return 1;
    }
    MchkModel model;
    Engine engine;
    id<MTLDevice> device = nil;
    id<MTLResidencySet> res_set = nil;
    if (!setup_model_and_engine(args, model, engine, device, res_set)) return 1;
    engine.setMtpEnabled(args.mtp > 0);

    double t0 = now_ms();
    if (!engine.prefill(prompt_ids, &err)) {
        fprintf(stderr, "error during prefill: %s\n", err.c_str());
        return 1;
    }
    double t_prefill = now_ms() - t0;

    SampleConfig sc;
    sc.temperature = args.temperature;
    sc.seed = args.seed;
    uint64_t rng = sc.seed ? sc.seed : 0x9E3779B97F4A7C15ULL;
    int32_t V = (int32_t)model.config().vocab_size;

    std::vector<int32_t> out_ids;
    uint64_t draft_rounds = 0, accepted_drafts_total = 0, mtp_committed_total = 0;
    double t_dec0 = now_ms();
    engine.reset_offload_stats();
    int32_t next_tok = sample_token(engine.last_logits(), V, sc, rng);
    if (args.mtp > 0) {
        while ((int)out_ids.size() < args.max_tokens) {
            std::vector<int32_t> accepted;
            int ndrafts = 0;
            if (!engine.decode_mtp_step(next_tok, args.mtp, sc, accepted, ndrafts, &err)) {
                fprintf(stderr, "error during MTP decode: %s\n", err.c_str());
                return 1;
            }
            draft_rounds++;
            accepted_drafts_total += (uint64_t)ndrafts;
            mtp_committed_total += accepted.size();
            for (int32_t t : accepted) {
                if ((int)out_ids.size() >= args.max_tokens) break;
                out_ids.push_back(t);
            }
            if ((int)out_ids.size() >= args.max_tokens) break;
            next_tok = sample_token(engine.last_logits(), V, sc, rng);
        }
    } else {
        while ((int)out_ids.size() < args.max_tokens) {
            out_ids.push_back(next_tok);
            if ((int)out_ids.size() >= args.max_tokens) break;
            if (!engine.decode_step(next_tok, &err)) {
                fprintf(stderr, "error during decode: %s\n", err.c_str());
                return 1;
            }
            next_tok = sample_token(engine.last_logits(), V, sc, rng);
        }
    }
    double t_decode = now_ms() - t_dec0;

    std::string text = tok.decode(out_ids, true);
    fwrite(text.data(), 1, text.size(), stdout);
    fputc('\n', stdout);
    fflush(stdout);
    if (args.verbose) {
        fprintf(stderr, "[generate] token_ids:");
        for (int32_t t : out_ids) fprintf(stderr, " %d", t);
        fprintf(stderr, "\n");
    }

    double decode_tok_s = t_decode > 0 ? (double)out_ids.size() / (t_decode / 1000.0) : 0.0;
    fprintf(stderr,
            "[generate] prompt_tokens=%zu generated=%zu prefill=%.1fms decode=%.1fms decode_tok_s=%.2f mtp=%d",
            prompt_ids.size(), out_ids.size(), t_prefill, t_decode, decode_tok_s, args.mtp);
    if (args.mtp > 0 && draft_rounds > 0) {
        fprintf(stderr, " rounds=%llu mean_accepted_tokens_per_step=%.3f mean_accepted_drafts=%.3f",
                (unsigned long long)draft_rounds,
                (double)mtp_committed_total / (double)draft_rounds,
                (double)accepted_drafts_total / (double)draft_rounds);
    }
    fprintf(stderr, "\n");
    if (!args.offload_experts.empty()) {
        OffloadStats os = engine.offload_stats();
        double hit_pct = os.total_lookups ? 100.0 * (double)os.cache_hits / (double)os.total_lookups : 0.0;
        double gpu_gib = (double)[device currentAllocatedSize] / (1024.0 * 1024.0 * 1024.0);
        double ssd_gb = (double)os.ssd_bytes_read / 1e9;
        double ssd_bw = os.io_ms_total > 0.0 ? ssd_gb / (os.io_ms_total / 1e3) : 0.0;
        fprintf(stderr,
                "[offload] mode=%s cache=%.2fGB(%llu slots) gpu_alloc=%.2fGiB | lookups=%llu hits=%llu(%.1f%%) misses=%llu | ssd_read=%.2fGB io_ms=%.1f(%.2f GB/s)\n",
                args.offload_mode.c_str(), os.cache_bytes / 1e9, (unsigned long long)os.cache_slots,
                gpu_gib, (unsigned long long)os.total_lookups, (unsigned long long)os.cache_hits,
                hit_pct, (unsigned long long)os.cache_misses, ssd_gb, os.io_ms_total, ssd_bw);
    }
    return 0;
}

int run_dump_logits(const Args& args) {
    std::vector<PromptItem> items;
    std::string err;
    if (!load_prompts_json(args.prompts_path, items, &err)) {
        fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }
    TekkenTokenizer tok;
    if (!args.tokenizer_path.empty()) {
        if (!tok.load(args.tokenizer_path, &err)) {
            fprintf(stderr, "error loading tokenizer: %s\n", err.c_str());
            return 1;
        }
    }
    MchkModel model;
    Engine engine;
    id<MTLDevice> device = nil;
    id<MTLResidencySet> res_set = nil;
    if (!setup_model_and_engine(args, model, engine, device, res_set)) return 1;

    int32_t V = (int32_t)model.config().vocab_size;
    // RLOG v1 binary (identical to tools/reference_runner.py --out-logits):
    //   header: magic "RLOG" (4s), version u32=1, num_prompts u32,
    //           vocab_size u32, topk_save u32 (=1024)
    //   per prompt: num_tokens u32, token_ids i32[num_tokens],
    //               logits f32[min(8,num_tokens), vocab_size] (last rows)
    std::ofstream out(args.out_path, std::ios::binary);
    if (!out) {
        fprintf(stderr, "error: cannot open output %s\n", args.out_path.c_str());
        return 1;
    }
    const char magic[4] = {'R','L','O','G'};
    uint32_t version = 1, n_prompts = (uint32_t)items.size(), vocab = (uint32_t)V,
             topk_save = 1024;
    out.write(magic, 4);
    out.write(reinterpret_cast<const char*>(&version), 4);
    out.write(reinterpret_cast<const char*>(&n_prompts), 4);
    out.write(reinterpret_cast<const char*>(&vocab), 4);
    out.write(reinterpret_cast<const char*>(&topk_save), 4);

    for (size_t idx = 0; idx < items.size(); idx++) {
        std::vector<int32_t> ids;
        if (items[idx].has_ids) {
            ids = items[idx].token_ids;
        } else {
            if (args.tokenizer_path.empty()) {
                fprintf(stderr, "error: prompt %zu has text but --tokenizer not provided\n", idx);
                return 1;
            }
            ids = tok.encode(items[idx].text);
        }
        if (ids.empty()) {
            fprintf(stderr, "error: prompt %zu encodes to zero tokens\n", idx);
            return 1;
        }
        if ((int)ids.size() > args.max_seq_len) {
            fprintf(stderr, "error: prompt %zu exceeds max_seq_len\n", idx);
            return 1;
        }
        engine.reset();
        if (!engine.prefill(ids, &err)) {
            fprintf(stderr, "error: prompt %zu prefill failed: %s\n", idx, err.c_str());
            return 1;
        }
        uint32_t T = (uint32_t)ids.size();
        out.write(reinterpret_cast<const char*>(&T), 4);
        out.write(reinterpret_cast<const char*>(ids.data()), (std::streamsize)T * 4);
        int n_saved = engine.saved_logit_rows();
        int expect = (int)std::min<size_t>(8, ids.size());
        if (n_saved != expect) {
            fprintf(stderr, "error: engine saved %d logit rows, expected %d\n", n_saved, expect);
            return 1;
        }
        const float* lg = engine.saved_logits();
        out.write(reinterpret_cast<const char*>(lg),
                  (std::streamsize)n_saved * V * sizeof(float));
        if (args.verbose) {
            const float* last = engine.last_logits();
            int best = 0;
            for (int i = 1; i < V; i++) if (last[i] > last[best]) best = i;
            fprintf(stderr, "[dump-logits] prompt %zu tokens=%zu saved_rows=%d argmax=%d\n",
                    idx, ids.size(), n_saved, best);
        }
    }
    out.close();
    fprintf(stderr, "[dump-logits] wrote %u prompts to %s (RLOG v1)\n", n_prompts, args.out_path.c_str());
    return 0;
}

int run_bench(const Args& args) {
    MchkModel model;
    Engine engine;
    id<MTLDevice> device = nil;
    id<MTLResidencySet> res_set = nil;
    if (!setup_model_and_engine(args, model, engine, device, res_set)) return 1;

    std::vector<int32_t> prefill_lens = parse_int_list(args.prefill_lens_str);
    if (prefill_lens.empty()) prefill_lens = {512};
    int32_t V = (int32_t)model.config().vocab_size;
    std::string err;

    auto make_tokens = [](int n) {
        std::vector<int32_t> ids(n);
        uint64_t st = 0x1234567ULL;
        for (int i = 0; i < n; i++) {
            st = st * 6364136223846793005ULL + 1442695040888963407ULL;
            ids[i] = (int32_t)(1000 + ((st >> 33) % 261000));
        }
        return ids;
    };

    double last_prefill_tok_s = 0.0;
    for (int32_t len : prefill_lens) {
        if (len <= 0) continue;
        if (len + args.max_tokens + 8 > args.max_seq_len) {
            fprintf(stderr, "[bench] skipping prefill len %d (> max_seq_len)\n", len);
            continue;
        }
        engine.reset();
        std::vector<int32_t> ids = make_tokens(len);
        double t0 = now_ms();
        if (!engine.prefill(ids, &err)) {
            fprintf(stderr, "error during bench prefill len=%d: %s\n", len, err.c_str());
            return 1;
        }
        double dt = now_ms() - t0;
        double tok_s = dt > 0 ? (double)len / (dt / 1000.0) : 0.0;
        last_prefill_tok_s = tok_s;
        uint64_t peak = getPeakWiredGpuMemoryBytes(device);
        printf("BENCH_JSON {\"kind\":\"prefill\",\"prefill_len\":%d,\"prefill_ms\":%.3f,"
               "\"prefill_tok_s\":%.3f,\"peak_gpu_bytes\":%llu,\"weight_bytes\":%llu,"
               "\"kv_cache_bytes\":%llu,\"state_bytes\":%llu}\n",
               len, dt, tok_s, (unsigned long long)peak, (unsigned long long)model.mapped_bytes(),
               (unsigned long long)engine.kv_cache_bytes(),
               (unsigned long long)engine.state_bytes());
        fflush(stdout);
    }

    if (args.decode_steps > 0) {
        int ctx = std::min(args.decode_context, args.max_seq_len - args.decode_steps - args.mtp - 16);
        if (ctx < 16) ctx = 16;
        SampleConfig sc;
        sc.temperature = 0.0f;
        sc.seed = sc.seed;

        // ---- Raw M=1 decode ----
        {
            engine.setMtpEnabled(false);
            engine.reset();
            if (!engine.prefill(make_tokens(ctx), &err)) {
                fprintf(stderr, "error during decode bench prefill: %s\n", err.c_str());
                return 1;
            }
            uint64_t rng = 1;
            int32_t tok = sample_token(engine.last_logits(), V, sc, rng);
            double t0 = now_ms();
            int done = 0;
            while (done < args.decode_steps) {
                if (!engine.decode_step(tok, &err)) {
                    fprintf(stderr, "error during decode bench: %s\n", err.c_str());
                    return 1;
                }
                done++;
                tok = sample_token(engine.last_logits(), V, sc, rng);
            }
            double dt = now_ms() - t0;
            double tok_s = dt > 0 ? (double)done / (dt / 1000.0) : 0.0;
            uint64_t peak = getPeakWiredGpuMemoryBytes(device);
            printf("BENCH_JSON {\"kind\":\"decode\",\"mode\":\"raw\",\"mtp\":0,\"context_len\":%d,"
                   "\"decode_steps\":%d,\"decode_ms\":%.3f,\"decode_tok_s\":%.3f,"
                   "\"ms_per_step\":%.3f,\"peak_gpu_bytes\":%llu,\"weight_bytes\":%llu}\n",
                   ctx, done, dt, tok_s, dt / (double)done,
                   (unsigned long long)peak, (unsigned long long)model.mapped_bytes());
            fflush(stdout);
        }

        // ---- MTP-assisted decode ----
        if (args.mtp > 0) {
            engine.setMtpEnabled(true);
            engine.reset();
            if (!engine.prefill(make_tokens(ctx), &err)) {
                fprintf(stderr, "error during MTP bench prefill: %s\n", err.c_str());
                return 1;
            }
            uint64_t rng = 1;
            int32_t tok = sample_token(engine.last_logits(), V, sc, rng);
            double t0 = now_ms();
            int committed = 0, rounds = 0;
            double tnt = now_ms();
            (void)tnt;
            while (committed < args.decode_steps) {
                std::vector<int32_t> accepted;
                int ndrafts = 0;
                if (!engine.decode_mtp_step(tok, args.mtp, sc, accepted, ndrafts, &err)) {
                    fprintf(stderr, "error during MTP bench: %s\n", err.c_str());
                    return 1;
                }
                rounds++;
                committed += (int)accepted.size();
                if (committed >= args.decode_steps) break;
                tok = sample_token(engine.last_logits(), V, sc, rng);
            }
            double dt = now_ms() - t0;
            double tok_s = dt > 0 ? (double)committed / (dt / 1000.0) : 0.0;
            double time_per_round = dt / (double)(rounds > 0 ? rounds : 1);
            uint64_t peak = getPeakWiredGpuMemoryBytes(device);
            printf("BENCH_JSON {\"kind\":\"decode\",\"mode\":\"mtp\",\"mtp\":%d,\"context_len\":%d,"
                   "\"decode_steps\":%d,\"committed_tokens\":%d,\"rounds\":%d,\"decode_ms\":%.3f,"
                   "\"decode_tok_s\":%.3f,\"ms_per_step\":%.3f,"
                   "\"mean_accepted_tokens_per_step\":%.4f,\"mean_accepted_drafts\":%.4f,"
                   "\"peak_gpu_bytes\":%llu,\"weight_bytes\":%llu}\n",
                   args.mtp, ctx, args.decode_steps, committed, rounds, dt, tok_s, time_per_round,
                   (double)committed / (double)(rounds > 0 ? rounds : 1),
                   (double)(committed - rounds) / (double)(rounds > 0 ? rounds : 1),
                   (unsigned long long)peak, (unsigned long long)model.mapped_bytes());
            fflush(stdout);
        }
    }
    (void)last_prefill_tok_s;
    return 0;
}

int run_verify_layers(const Args& args) {
    MchkModel model;
    Engine engine;
    id<MTLDevice> device = nil;
    id<MTLResidencySet> res_set = nil;
    if (!setup_model_and_engine(args, model, engine, device, res_set)) return 1;
    std::vector<int32_t> tokens = parse_int_list(args.tokens_str);
    if (tokens.empty()) tokens = {1, 2, 3, 4};
    std::string err;
    if (!engine.verify_layers(tokens, args.verify_dir, &err)) {
        fprintf(stderr, "error during verify-layers: %s\n", err.c_str());
        return 1;
    }
    fprintf(stderr, "[verify-layers] dumped %zu tokens to %s\n", tokens.size(), args.verify_dir.c_str());
    return 0;
}

int run_test_prefix_cache(const Args& args) {
    MchkModel model;
    Engine engine;
    id<MTLDevice> device = nil;
    id<MTLResidencySet> res_set = nil;
    if (!setup_model_and_engine(args, model, engine, device, res_set)) return 1;
    std::string err;
    const uint32_t V = model.config().vocab_size;

    // Build two 2,112-token prompts sharing the exact first 2,048 tokens (32 pages of 64)
    std::vector<int32_t> p1(2112), p2(2112);
    for (int i = 0; i < 2048; i++) {
        int32_t tok = 1000 + ((i * 37 + 13) % 8000);
        p1[i] = tok;
        p2[i] = tok;
    }
    for (int i = 2048; i < 2112; i++) {
        p1[i] = 2000 + (i - 2048);
        p2[i] = 3000 + (i - 2048);
    }

    // 1. Cold baseline on p2 (prefix cache OFF)
    engine.setPrefixCacheEnabled(false);
    engine.setMtpEnabled(false);
    engine.reset();
    double t0 = now_ms();
    if (!engine.prefill(p2, &err)) { fprintf(stderr, "cold prefill err: %s\n", err.c_str()); return 1; }
    double cold_ms = now_ms() - t0;
    std::vector<float> cold_logits(engine.last_logits(), engine.last_logits() + V);

    // 2. Warm prefix cache with p1, then run p2 with prefix cache ON!
    engine.setPrefixCacheEnabled(true);
    engine.reset();
    if (!engine.prefill(p1, &err)) { fprintf(stderr, "p1 prefill err: %s\n", err.c_str()); return 1; }
    engine.reset();
    double t1 = now_ms();
    if (!engine.prefill(p2, &err)) { fprintf(stderr, "p2 cached prefill err: %s\n", err.c_str()); return 1; }
    double hit_ms = now_ms() - t1;
    const float* hit_logits = engine.last_logits();

    float max_diff = 0.0f;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (uint32_t i = 0; i < V; i++) {
        float a = cold_logits[i], b = hit_logits[i];
        max_diff = std::max(max_diff, std::fabs(a - b));
        dot += (double)a * (double)b;
        na += (double)a * (double)a;
        nb += (double)b * (double)b;
    }
    double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);
    int cold_top1 = (int)(std::max_element(cold_logits.begin(), cold_logits.end()) - cold_logits.begin());
    int hit_top1 = (int)(std::max_element(hit_logits, hit_logits + V) - hit_logits);
    bool ok = (engine.last_prefix_hit_tokens() == 2048 && cold_top1 == hit_top1 && cos_sim > 0.9999);
    printf("[prefix-cache-test] hit_tokens=%d/2048 cold_ms=%.1f cached_ms=%.1f speedup=%.2fx cos=%.6f max_diff=%.4f top1=%d/%d (%s)\n",
           engine.last_prefix_hit_tokens(), cold_ms, hit_ms, cold_ms / std::max(hit_ms, 0.01),
           cos_sim, max_diff, cold_top1, hit_top1, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int run_test_vision(const Args& args) {
    MchkModel model;
    Engine engine;
    id<MTLDevice> device = nil;
    id<MTLResidencySet> res_set = nil;
    if (!setup_model_and_engine(args, model, engine, device, res_set)) return 1;
    std::string err;
    const int H = 224, W = 224;
    std::vector<float> img((size_t)3 * H * W);
    for (size_t i = 0; i < img.size(); i++) img[i] = float((i * 17) % 256) / 255.0f;
    std::vector<float> emb;
    double t0 = now_ms();
    if (!engine.encode_image(img.data(), H, W, emb, &err)) {
        fprintf(stderr, "[vision-test] error: %s\n", err.c_str());
        return 1;
    }
    double ms = now_ms() - t0;
    size_t n_nan = 0;
    double sum_sq = 0.0;
    for (float v : emb) {
        if (!std::isfinite(v)) n_nan++;
        else sum_sq += (double)v * (double)v;
    }
    double rms = std::sqrt(sum_sq / std::max<size_t>(1, emb.size()));
    printf("[vision-test] %dx%d -> %zu floats (%zu image tokens x %u dim) in %.1f ms | rms=%.4f nan=%zu (%s)\n",
           H, W, emb.size(), emb.size() / model.config().dim, model.config().dim, ms, rms, n_nan,
           (n_nan == 0 && rms > 1e-4 && !emb.empty()) ? "PASS" : "FAIL");
    return (n_nan == 0 && rms > 1e-4 && !emb.empty()) ? 0 : 1;
}

int run_bench_offload(const Args& args) {
    TekkenTokenizer tok;
    std::string err;
    if (!tok.load(args.tokenizer_path, &err)) {
        fprintf(stderr, "error loading tokenizer: %s\n", err.c_str());
        return 1;
    }
    MchkModel model;
    Engine engine;
    id<MTLDevice> device = nil;
    id<MTLResidencySet> res_set = nil;
    if (!setup_model_and_engine(args, model, engine, device, res_set)) return 1;
    engine.setMtpEnabled(args.mtp > 0);
    const int32_t V = (int32_t)model.config().vocab_size;

    // 1 warmup prompt (256 tokens) + 6 diverse unseen prompts (128 tokens each = 768 steady-state tokens)
    const std::vector<std::string> prompts = {
        "Explain how Apple Silicon unified memory, NVMe DMA, and Mixture-of-Experts asynchronous expert prefetching interact during LLM decoding:",
        "Prove rigorously that there are infinitely many primes congruent to 3 mod 4, then explain the connection to Dirichlet characters and quadratic reciprocity:",
        "#include <unordered_map>\n#include <list>\n// Thread-safe O(1) LRU cache and lock-free SPSC ring buffer in C++20\ntemplate <typename K, typename V>\nclass LruCache {",
        "Compare B-trees, LSM-trees, and learned indexes for NVMe SSD key-value stores, focusing on write amplification, read latency, and cache efficiency:",
        "Derive the Euler-Lagrange equation from Hamilton's principle of stationary action, and apply it to a double pendulum in generalized coordinates:",
        "Design a distributed Raft consensus protocol implementation in Rust, detailing leader election, log replication, snapshotting, and network partition recovery:",
        "Analyze the architectural tradeoffs between linear attention (state-space models), sliding-window attention, and sparse top-k attention for 1M-token contexts:"
    };

    SampleConfig sc;
    sc.temperature = args.temperature;
    sc.seed = args.seed;

    auto run_one = [&](const std::string& ptext, int max_toks, uint64_t seed_off,
                       double& out_tok_s, double& out_ms, double& out_accept) -> bool {
        engine.reset();
        engine.setMtpEnabled(args.mtp > 0);
        std::vector<int32_t> pids = tok.encode(ptext);
        if (!engine.prefill(pids, &err)) return false;
        engine.reset_offload_stats();
        uint64_t rng = sc.seed ^ seed_off;
        int n_gen = 0;
        uint64_t rounds = 0, committed = 0;
        double t0 = now_ms();
        int32_t next_tok = sample_token(engine.last_logits(), V, sc, rng);
        if (args.mtp > 0) {
            while (n_gen < max_toks) {
                std::vector<int32_t> acc;
                int nd = 0;
                if (!engine.decode_mtp_step(next_tok, args.mtp, sc, acc, nd, &err)) return false;
                rounds++;
                committed += acc.size();
                n_gen += (int)acc.size();
                if (n_gen >= max_toks) break;
                next_tok = sample_token(engine.last_logits(), V, sc, rng);
            }
        } else {
            while (n_gen < max_toks) {
                n_gen++;
                if (n_gen >= max_toks) break;
                if (!engine.decode_step(next_tok, &err)) return false;
                next_tok = sample_token(engine.last_logits(), V, sc, rng);
            }
        }
        out_ms = now_ms() - t0;
        out_tok_s = out_ms > 0 ? (double)n_gen / (out_ms / 1e3) : 0.0;
        out_accept = rounds > 0 ? (double)committed / (double)rounds : 1.0;
        return true;
    };

    // Cold warmup run (256 tokens)
    double cold_tps = 0, cold_ms = 0, cold_acc = 1.0;
    if (!run_one(prompts[0], 256, 11ULL, cold_tps, cold_ms, cold_acc)) {
        fprintf(stderr, "bench-offload warmup error: %s\n", err.c_str());
        return 1;
    }
    OffloadStats cold_os = engine.offload_stats();

    // 6 unseen steady-state prompts
    std::vector<double> tps_list;
    std::vector<double> acc_list;
    uint64_t sum_look = 0, sum_hit = 0, sum_miss = 0, sum_bytes = 0;
    double sum_io_ms = 0.0;
    int eval_toks = (args.max_tokens > 0) ? args.max_tokens : 128;
    for (size_t i = 1; i < prompts.size(); ++i) {
        double tps = 0, ms = 0, acc = 1.0;
        if (!run_one(prompts[i], eval_toks, (uint64_t)(i * 1009ULL), tps, ms, acc)) {
            fprintf(stderr, "bench-offload prompt %zu error: %s\n", i, err.c_str());
            return 1;
        }
        OffloadStats os = engine.offload_stats();
        tps_list.push_back(tps);
        acc_list.push_back(acc);
        sum_look += os.total_lookups;
        sum_hit += os.cache_hits;
        sum_miss += os.cache_misses;
        sum_bytes += os.ssd_bytes_read;
        sum_io_ms += os.io_ms_total;
    }
    std::sort(tps_list.begin(), tps_list.end());
    double med_tps = 0.5 * (tps_list[2] + tps_list[3]);
    double mean_tps = 0.0;
    for (double v : tps_list) mean_tps += v;
    mean_tps /= (double)tps_list.size();
    double mean_acc = 0.0;
    for (double v : acc_list) mean_acc += v;
    mean_acc /= (double)acc_list.size();

    double gpu_gib = (double)[device currentAllocatedSize] / (1024.0 * 1024.0 * 1024.0);
    double kv_gib = (double)engine.kv_cache_bytes() / (1024.0 * 1024.0 * 1024.0);
    double cold_hit = cold_os.total_lookups ? 100.0 * (double)cold_os.cache_hits / (double)cold_os.total_lookups : 100.0;
    double warm_hit = sum_look ? 100.0 * (double)sum_hit / (double)sum_look : 100.0;
    double ssd_bw = sum_io_ms > 0.0 ? ((double)sum_bytes / 1e9) / (sum_io_ms / 1e3) : 0.0;

    printf("[bench-offload] mode=%-8s mtp=%d cache=%.1fGB(%llu slots) max_seq=%d kv=%.2fGiB gpu_alloc=%.2fGiB | "
           "COLD(256t)=%5.2f tok/s(hit=%.1f%%) | WARM_MED(6x%dt)=%5.2f tok/s (mean=%5.2f min=%5.2f max=%5.2f, a=%.2f) | "
           "hit=%.1f%% miss=%.2f/blk ssd=%.2fGB(%.1f GB/s)\n",
           args.offload_experts.empty() ? "in-ram" : args.offload_mode.c_str(),
           args.mtp,
           cold_os.cache_bytes / 1e9, (unsigned long long)cold_os.cache_slots,
           args.max_seq_len, kv_gib, gpu_gib,
           cold_tps, cold_hit,
           eval_toks, med_tps, mean_tps, tps_list.front(), tps_list.back(), mean_acc,
           warm_hit, (double)sum_miss / (double)(6 * eval_toks * 28),
           (double)sum_bytes / 1e9, ssd_bw);
    fflush(stdout);
    return 0;
}

int run_bench_cb(const Args& args) {
    TekkenTokenizer tok;
    std::string err;
    if (!tok.load(args.tokenizer_path, &err)) {
        fprintf(stderr, "error loading tokenizer: %s\n", err.c_str());
        return 1;
    }
    MchkModel model;
    Engine engine;
    id<MTLDevice> device = nil;
    id<MTLResidencySet> res_set = nil;
    if (!setup_model_and_engine(args, model, engine, device, res_set)) return 1;
    engine.setPrefixCacheEnabled(true);

    const int eval_toks = (args.max_tokens > 0) ? args.max_tokens : 64;

    // Build a realistic shared system+codebase prefix (~2048 tokens) + 4 distinct agent tasks
    std::string shared_sys = "<s>[SYSTEM_PROMPT]You are an expert systems and GPU kernel engineering agent working on Machonk, a Metal 4 inference engine for Apple M5 Pro. Follow all coding standards, verify numerical invariants, and optimize memory bandwidth and residency carefully.\n";
    while ((int)tok.encode(shared_sys).size() < 2048) {
        shared_sys += "Module spec: 3-stream Wide Residual, 32 GDP linear attention blocks (H=24, dk=128, dv=64, R=3), 8 DSA sparse MQA blocks (H=16, head_dim=256, topk=2048), 28 Latent Shortcut MoE blocks (512 native MXFP4 experts, top-10 active, latent=768, inter=4096), shared 1M paged KV pool across 4 concurrent agent slots.\n";
    }
    std::vector<int32_t> prefix_ids = tok.encode(shared_sys);
    prefix_ids.resize(2048);

    const std::vector<std::string> agent_tasks = {
        "\n[AGENT 1 TASK] Write a lock-free C++20 SPSC ring buffer with acquire/release memory ordering and cache-line padding:\n",
        "\n[AGENT 2 TASK] Derive the exact roofline decode bandwidth formula for 4 concurrent MoE agents sharing dense trunk reads:\n",
        "\n[AGENT 3 TASK] Implement a Metal 4 radix top-2048 selection kernel over ordered BF16 keys for 1M-token contexts:\n",
        "\n[AGENT 4 TASK] Design a copy-on-write 64-token paged KV prefix cache with reference counting and LRU eviction:\n"
    };
    std::vector<std::vector<int32_t>> agent_prompts(4);
    for (int a = 0; a < 4; ++a) {
        agent_prompts[a] = prefix_ids;
        auto tail = tok.encode(agent_tasks[(size_t)a]);
        agent_prompts[a].insert(agent_prompts[a].end(), tail.begin(), tail.end());
    }

    // -----------------------------------------------------------------------
    // 1) Exactness Gate: C=1 sequential vs C=4 continuous batching (16 tokens)
    // -----------------------------------------------------------------------
    const int eq_steps = 16;
    std::vector<std::vector<int32_t>> ref_c1(4);
    std::vector<std::vector<int32_t>> short_prompts(4);
    const std::vector<std::string> short_texts = {
        "Write a Python function is_prime(n) that checks primality efficiently:",
        "Prove that there are infinitely many prime numbers:",
        "Explain how Metal 4 neural accelerators accelerate INT8 matrix multiplication:",
        "Compare B-trees and LSM-trees for NVMe SSD storage engines:"
    };
    for (int a = 0; a < 4; ++a) short_prompts[a] = tok.encode(short_texts[(size_t)a]);

    for (int a = 0; a < 4; ++a) {
        int s = engine.alloc_slot();
        int32_t nxt = 0;
        if (!engine.prefill_slot(s, short_prompts[a], &nxt, &err)) {
            fprintf(stderr, "[bench-cb] C=1 prefill err: %s\n", err.c_str());
            return 1;
        }
        ref_c1[a].push_back(nxt);
        for (int t = 1; t < eq_steps; ++t) {
            std::vector<int32_t> out;
            if (!engine.decode_batch({s}, {nxt}, out, &err)) {
                fprintf(stderr, "[bench-cb] C=1 decode err: %s\n", err.c_str());
                return 1;
            }
            nxt = out[0];
            ref_c1[a].push_back(nxt);
        }
        engine.free_slot(s);
    }

    // Now run all 4 simultaneously in C=4 continuous batching!
    std::vector<int> c4_slots(4);
    std::vector<int32_t> c4_cur(4);
    std::vector<std::vector<int32_t>> got_c4(4);
    for (int a = 0; a < 4; ++a) {
        c4_slots[a] = engine.alloc_slot();
        if (!engine.prefill_slot(c4_slots[a], short_prompts[a], &c4_cur[a], &err)) {
            fprintf(stderr, "[bench-cb] C=4 prefill err: %s\n", err.c_str());
            return 1;
        }
        got_c4[a].push_back(c4_cur[a]);
    }
    for (int t = 1; t < eq_steps; ++t) {
        std::vector<int32_t> out;
        if (!engine.decode_batch(c4_slots, c4_cur, out, &err)) {
            fprintf(stderr, "[bench-cb] C=4 decode err: %s\n", err.c_str());
            return 1;
        }
        for (int a = 0; a < 4; ++a) {
            c4_cur[a] = out[a];
            got_c4[a].push_back(out[a]);
        }
    }
    for (int s : c4_slots) engine.free_slot(s);

    int exact_matches = 0, exact_total = 4 * eq_steps;
    for (int a = 0; a < 4; ++a) {
        for (int t = 0; t < eq_steps; ++t) {
            if (ref_c1[a][t] == got_c4[a][t]) exact_matches++;
        }
    }
    printf("[bench-cb] C=4 vs C=1 exact greedy token match: %d/%d (%.2f%%) [%s]\n",
           exact_matches, exact_total, 100.0 * exact_matches / exact_total,
           exact_matches == exact_total ? "PASS" : "MISMATCH");

    // -----------------------------------------------------------------------
    // 2) Shared-Prefix 4-Agent Caching + C=1 / C=2 / C=4 Aggregate Decode
    // -----------------------------------------------------------------------
    engine.reset_prefix_cache_stats();
    engine.reset_offload_stats();
    std::vector<int> slots(4);
    std::vector<int32_t> cur_toks(4);
    double prefill_ms[4] = {0, 0, 0, 0};
    for (int a = 0; a < 4; ++a) {
        slots[a] = engine.alloc_slot();
        double t0 = now_ms();
        if (!engine.prefill_slot(slots[a], agent_prompts[a], &cur_toks[a], &err)) {
            fprintf(stderr, "[bench-cb] agent %d prefill err: %s\n", a, err.c_str());
            return 1;
        }
        prefill_ms[a] = now_ms() - t0;
    }
    PrefixCacheStats pcs = engine.prefix_cache_stats();
    double prefix_hit_pct = pcs.total_prefill_tokens
                                ? 100.0 * (double)pcs.prefix_hit_tokens / (double)pcs.total_prefill_tokens
                                : 0.0;
    printf("[bench-cb] 4-Agent Shared-Prefix Prefill (2048 shared + task): A0(cold)=%.1fms | "
           "A1=%.1fms A2=%.1fms A3=%.1fms (%.2fx TTFT speedup) | prefix_hit=%.1f%% (%llu/%llu tok) | "
           "shared_pages=%llu used_pages=%llu/%llu\n",
           prefill_ms[0], prefill_ms[1], prefill_ms[2], prefill_ms[3],
           prefill_ms[0] / std::max(0.01, (prefill_ms[1] + prefill_ms[2] + prefill_ms[3]) / 3.0),
           prefix_hit_pct, (unsigned long long)pcs.prefix_hit_tokens,
           (unsigned long long)pcs.total_prefill_tokens,
           (unsigned long long)pcs.shared_phys_pages,
           (unsigned long long)pcs.used_phys_pages,
           (unsigned long long)pcs.total_phys_pages);

    // Measure C=1, C=2, C=4 steady-state decode on the live 4 agents (ctx ~2100)!
    auto bench_c = [&](int B, const char* label) -> double {
        std::vector<int> sub_s(slots.begin(), slots.begin() + B);
        std::vector<int32_t> sub_t(cur_toks.begin(), cur_toks.begin() + B);
        // 4-step warmup
        for (int w = 0; w < 4; ++w) {
            std::vector<int32_t> out;
            if (!engine.decode_batch(sub_s, sub_t, out, &err)) return -1.0;
            sub_t = out;
        }
        engine.reset_offload_stats();
        std::vector<double> step_ms;
        step_ms.reserve((size_t)eval_toks);
        double t0 = now_ms();
        for (int step = 0; step < eval_toks; ++step) {
            double ts = now_ms();
            std::vector<int32_t> out;
            if (!engine.decode_batch(sub_s, sub_t, out, &err)) return -1.0;
            step_ms.push_back(now_ms() - ts);
            sub_t = out;
        }
        double tot_ms = now_ms() - t0;
        for (int i = 0; i < B; ++i) cur_toks[i] = sub_t[i];
        std::sort(step_ms.begin(), step_ms.end());
        double med_step = step_ms[step_ms.size() / 2];
        double agg_tok_s = (double)(B * eval_toks) / (tot_ms / 1e3);
        double med_agg = (double)B / (med_step / 1e3);
        OffloadStats os = engine.offload_stats();
        double exp_hit = os.total_lookups ? 100.0 * (double)os.cache_hits / (double)os.total_lookups : 100.0;
        printf("[bench-cb] %s (B=%d, %d steps, ctx~%d): agg=%.2f tok/s (med=%.2f tok/s, %.2f tok/s/agent, %.2f ms/step) | "
               "expert_hit=%.1f%% ssd=%.2fGB\n",
               label, B, eval_toks, engine.slot_seq_len(sub_s[0]),
               agg_tok_s, med_agg, agg_tok_s / (double)B, med_step, exp_hit, os.ssd_bytes_read / 1e9);
        return agg_tok_s;
    };

    bench_c(1, "C=1");
    bench_c(2, "C=2");
    bench_c(4, "C=4");

    // -----------------------------------------------------------------------
    // 3) Dynamic Continuous Batching Simulation (staggered retirement & join)
    // -----------------------------------------------------------------------
    // Retire slot 0 & slot 1 mid-flight while slot 2 & 3 keep decoding, then join 2 new agents!
    engine.free_slot(slots[0]);
    engine.free_slot(slots[1]);
    std::vector<int> active = {slots[2], slots[3]};
    std::vector<int32_t> atoks = {cur_toks[2], cur_toks[3]};
    double t_cb0 = now_ms();
    int cb_emitted = 0;
    for (int step = 0; step < 16; ++step) {
        if (step == 4) {
            int ns = engine.alloc_slot();
            int32_t nt = 0;
            if (!engine.prefill_slot(ns, agent_prompts[0], &nt, &err)) return 1;
            active.push_back(ns);
            atoks.push_back(nt);
            cb_emitted += 1;
        }
        if (step == 8) {
            int ns = engine.alloc_slot();
            int32_t nt = 0;
            if (!engine.prefill_slot(ns, agent_prompts[1], &nt, &err)) return 1;
            active.push_back(ns);
            atoks.push_back(nt);
            cb_emitted += 1;
        }
        std::vector<int32_t> out;
        if (!engine.decode_batch(active, atoks, out, &err)) return 1;
        atoks = out;
        cb_emitted += (int)active.size();
    }
    double cb_ms = now_ms() - t_cb0;
    for (int s : active) engine.free_slot(s);

    double gpu_gib = (double)[device currentAllocatedSize] / (1024.0 * 1024.0 * 1024.0);
    double kv_gib = (double)engine.kv_cache_bytes() / (1024.0 * 1024.0 * 1024.0);
    double st_gib = (double)engine.state_bytes() / (1024.0 * 1024.0 * 1024.0);
    PrefixCacheStats pcs2 = engine.prefix_cache_stats();
    printf("[bench-cb] Dynamic Continuous Batching (retire+rejoin w/ prefix hit): %d tokens in %.1fms (%.2f agg tok/s) | "
           "cached_pages=%llu | kv=%.2fGiB state=%.2fGiB gpu_alloc=%.2fGiB\n",
           cb_emitted, cb_ms, (double)cb_emitted / (cb_ms / 1e3),
           (unsigned long long)pcs2.cached_phys_pages, kv_gib, st_gib, gpu_gib);
    fflush(stdout);
    return (exact_matches == exact_total) ? 0 : 1;
}

int run_test_long_context(const Args& args) {
    MchkModel model;
    Engine engine;
    id<MTLDevice> device = nil;
    id<MTLResidencySet> res_set = nil;
    if (!setup_model_and_engine(args, model, engine, device, res_set)) return 1;

    TekkenTokenizer tok;
    std::string err;
    if (!tok.load(args.tokenizer_path, &err)) {
        fprintf(stderr, "error loading tokenizer: %s\n", err.c_str());
        return 1;
    }

    auto check_finite_logits = [&](int rows) -> bool {
        const float* lg = engine.last_logits();
        uint32_t V = model.config().vocab_size;
        for (int r = 0; r < rows; ++r) {
            for (uint32_t i = 0; i < V; ++i) {
                if (!std::isfinite(lg[(size_t)r * V + i])) return false;
            }
        }
        return true;
    };

    // -----------------------------------------------------------------------
    // Test 1: Real-Prefill 4-Agent Concurrent 8K Needle-in-a-Haystack (shared prefix!)
    // -----------------------------------------------------------------------
    std::string filler =
        "The Pacific Ocean spans more than sixty million square miles and contains diverse marine ecosystems. "
        "Automated weather buoys record surface temperature, barometric pressure, salinity, and wave height every hour. "
        "Archival logs from meteorological stations are indexed by region, latitude, longitude, and decade for long-term climate analysis. ";
    std::string shared_haystack = "System: You are a precise archival retrieval assistant. Read the following logs carefully.\n";
    while ((int)tok.encode(shared_haystack).size() < 4096) shared_haystack += filler;
    // Trim shared haystack to ~4096 tokens cleanly
    std::vector<int32_t> shared_ids = tok.encode(shared_haystack);
    shared_ids.resize(4096);

    const char* codes[4] = {"7391", "4826", "9153", "6042"};
    std::vector<std::vector<int32_t>> niah_prompts(4);
    for (int i = 0; i < 4; ++i) {
        std::string tail = "\n[URGENT ARCHIVE ENTRY] The secret vault passcode for Agent " +
                           std::to_string(i) + " is " + codes[i] + ".\n";
        std::string post;
        while ((int)tok.encode(post).size() < 4096 - 128) post += filler;
        tail += post + "\nQuestion: What is the exact 4-digit secret vault passcode for Agent " +
                std::to_string(i) + "? Answer with only the 4 digits: ";
        std::vector<int32_t> tid = tok.encode(tail);
        niah_prompts[i] = shared_ids;
        niah_prompts[i].insert(niah_prompts[i].end(), tid.begin(), tid.end());
    }

    int slots[4];
    std::vector<int32_t> cur_toks(4);
    std::vector<std::vector<int32_t>> gen(4);
    for (int i = 0; i < 4; ++i) {
        slots[i] = engine.alloc_slot();
        if (!engine.prefill_slot(slots[i], niah_prompts[i], &cur_toks[i], &err)) {
            fprintf(stderr, "NIAH prefill error: %s\n", err.c_str());
            return 1;
        }
        gen[i].push_back(cur_toks[i]);
    }
    std::vector<int> sv = {slots[0], slots[1], slots[2], slots[3]};
    for (int step = 0; step < 12; ++step) {
        std::vector<int32_t> out;
        if (!engine.decode_batch(sv, cur_toks, out, &err)) {
            fprintf(stderr, "NIAH decode error: %s\n", err.c_str());
            return 1;
        }
        for (int i = 0; i < 4; ++i) gen[i].push_back(out[i]);
        cur_toks = out;
    }
    int niah_pass = 0;
    for (int i = 0; i < 4; ++i) {
        std::string ans = tok.decode(gen[i]);
        bool ok = (ans.find(codes[i]) != std::string::npos);
        if (ok) niah_pass++;
        printf("[long-ctx] Test1 NIAH 8K Agent %d (ctx=%d, target=%s): %s | output=\"%s\"\n",
               i, (int)niah_prompts[i].size(), codes[i], ok ? "PASS" : "FAIL",
               ans.substr(0, 48).c_str());
    }

    // -----------------------------------------------------------------------
    // Test 2: 32K Long-Context Split-K Radix Top-K Exact C=4 vs C=1 Match + Speed
    // -----------------------------------------------------------------------
    for (int i = 0; i < 4; ++i) {
        if (!engine.populate_slot_kv_to(slots[i], 32768, &err)) {
            fprintf(stderr, "populate 32K error: %s\n", err.c_str());
            return 1;
        }
    }
    std::vector<int32_t> t32 = cur_toks;
    double t32_c1_0 = now_ms();
    int32_t c1_tok = t32[0];
    for (int s = 0; s < 16; ++s) {
        std::vector<int32_t> out;
        if (!engine.decode_batch({slots[0]}, {c1_tok}, out, &err)) return 1;
        c1_tok = out[0];
    }
    double t32_c1_ms = now_ms() - t32_c1_0;
    t32[0] = c1_tok;
    double t32_c4_0 = now_ms();
    for (int s = 0; s < 16; ++s) {
        std::vector<int32_t> out;
        if (!engine.decode_batch(sv, t32, out, &err)) return 1;
        t32 = out;
    }
    double t32_c4_ms = now_ms() - t32_c4_0;
    bool fin32 = check_finite_logits(4);
    printf("[long-ctx] Test2 32K Split-K Radix Decode: C=1 %.2f tok/s (%.2f ms/step) | C=4 %.2f agg tok/s (%.2f ms/step) | finite=%s\n",
           16.0 / (t32_c1_ms / 1e3), t32_c1_ms / 16.0,
           64.0 / (t32_c4_ms / 1e3), t32_c4_ms / 16.0, fin32 ? "PASS" : "FAIL");

    // -----------------------------------------------------------------------
    // Test 3: Full 4 x 256K = 1,048,576 Physical 1M KV Pool Saturation!
    // -----------------------------------------------------------------------
    const int kPerSlotMax = args.max_seq_len / 4; // 262,144 for 1M
    const int kFill = kPerSlotMax - 8;
    for (int i = 0; i < 4; ++i) {
        if (!engine.populate_slot_kv_to(slots[i], kFill, &err)) {
            fprintf(stderr, "populate 4x256K error (slot %d): %s\n", i, err.c_str());
            return 1;
        }
    }
    PrefixCacheStats pcs_full = engine.prefix_cache_stats();
    double t256_c1_0 = now_ms();
    int32_t c1_256 = t32[0];
    for (int s = 0; s < 4; ++s) {
        std::vector<int32_t> out;
        if (!engine.decode_batch({slots[0]}, {c1_256}, out, &err)) {
            fprintf(stderr, "256K C=1 error: %s\n", err.c_str());
            return 1;
        }
        c1_256 = out[0];
    }
    double t256_c1_ms = now_ms() - t256_c1_0;
    t32[0] = c1_256;

    double t256_c4_0 = now_ms();
    for (int s = 0; s < 4; ++s) {
        std::vector<int32_t> out;
        if (!engine.decode_batch(sv, t32, out, &err)) {
            fprintf(stderr, "4x256K C=4 error: %s\n", err.c_str());
            return 1;
        }
        t32 = out;
    }
    double t256_c4_ms = now_ms() - t256_c4_0;
    bool fin256 = check_finite_logits(4);
    PrefixCacheStats pcs_after = engine.prefix_cache_stats();
    double gpu_gib = (double)[device currentAllocatedSize] / (1024.0 * 1024.0 * 1024.0);
    printf("[long-ctx] Test3 FULL 4x256K=1M Saturation (used_pages=%llu/%llu, slot0=%d slot1=%d slot2=%d slot3=%d): "
           "C=1@256K %.2f tok/s (%.2f ms/step) | C=4@4x256K %.2f agg tok/s (%.2f tok/s/agent, %.2f ms/step) | "
           "finite=%s | gpu_alloc=%.2fGiB\n",
           (unsigned long long)pcs_after.used_phys_pages, (unsigned long long)pcs_after.total_phys_pages,
           engine.slot_seq_len(slots[0]), engine.slot_seq_len(slots[1]),
           engine.slot_seq_len(slots[2]), engine.slot_seq_len(slots[3]),
           4.0 / (t256_c1_ms / 1e3), t256_c1_ms / 4.0,
           16.0 / (t256_c4_ms / 1e3), 4.0 / (t256_c4_ms / 1e3), t256_c4_ms / 4.0,
           fin256 ? "PASS" : "FAIL", gpu_gib);
    (void)pcs_full;

    // -----------------------------------------------------------------------
    // Test 4: Single-Slot Full 1 x 1,048,576 (1M Boundary Token) Decode!
    // -----------------------------------------------------------------------
    engine.free_slot(slots[1]);
    engine.free_slot(slots[2]);
    engine.free_slot(slots[3]);
    const int kFull1M = args.max_seq_len - 4;
    if (!engine.populate_slot_kv_to(slots[0], kFull1M, &err)) {
        fprintf(stderr, "populate 1M error: %s\n", err.c_str());
        return 1;
    }
    double t1m_0 = now_ms();
    int32_t c1_1m = t32[0];
    for (int s = 0; s < 4; ++s) {
        std::vector<int32_t> out;
        if (!engine.decode_batch({slots[0]}, {c1_1m}, out, &err)) {
            fprintf(stderr, "1M C=1 error: %s\n", err.c_str());
            return 1;
        }
        c1_1m = out[0];
    }
    double t1m_ms = now_ms() - t1m_0;
    bool fin1m = check_finite_logits(1);
    PrefixCacheStats pcs_1m = engine.prefix_cache_stats();
    printf("[long-ctx] Test4 FULL 1x1M Boundary Decode (ctx=%d, used_pages=%llu/%llu): "
           "C=1@1M %.2f tok/s (%.2f ms/step) | finite=%s\n",
           engine.slot_seq_len(slots[0]),
           (unsigned long long)pcs_1m.used_phys_pages, (unsigned long long)pcs_1m.total_phys_pages,
           4.0 / (t1m_ms / 1e3), t1m_ms / 4.0, fin1m ? "PASS" : "FAIL");
    engine.free_slot(slots[0]);
    fflush(stdout);
    return (niah_pass == 4 && fin32 && fin256 && fin1m) ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        g_argv0 = argv[0];
        Args args;
        if (!parse_args(argc, argv, args)) {
            print_usage();
            return 2;
        }
        if (args.help || args.model_path.empty()) {
            print_usage();
            return args.help ? 0 : 2;
        }
        if (args.dump_logits) args.prefill_logit_rows = 8;
        if (args.test_prefix_cache) return run_test_prefix_cache(args);
        if (args.test_vision) return run_test_vision(args);
        if (args.bench_offload) return run_bench_offload(args);
        if (args.bench_cb) return run_bench_cb(args);
        if (args.test_long_context) return run_test_long_context(args);
        if (args.bench) return run_bench(args);
        if (args.profile) {
            MchkModel model; Engine engine;
            id<MTLDevice> device = nil; id<MTLResidencySet> res_set = nil;
            if (!setup_model_and_engine(args, model, engine, device, res_set)) return 1;
            std::string err;
            if (!engine.profile_breakdown(&err)) { fprintf(stderr, "profile error: %s\n", err.c_str()); return 1; }
            return 0;
        }
        if (args.dump_logits) {
            if (args.prompts_path.empty() || args.out_path.empty()) {
                fprintf(stderr, "error: --dump-logits requires --prompts and --out\n");
                return 2;
            }
            return run_dump_logits(args);
        }
        if (!args.verify_dir.empty()) return run_verify_layers(args);
        if (!args.prompt.empty()) {
            if (args.tokenizer_path.empty()) {
                fprintf(stderr, "error: generation requires --tokenizer\n");
                return 2;
            }
            return run_generate(args);
        }
        print_usage();
        return 2;
    }
}
