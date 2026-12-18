// Native C++ Tekken v15 tokenizer for Machonk.
// Parses tekken.json directly (no Python / external tokenizer dependency).

#include "machonk/tokenizer.h"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <queue>
#include <tuple>

#include "unicode_tables.inc"

namespace machonk {

namespace {

// ---------------------------------------------------------------------------
// Unicode classification helpers (generated table in unicode_tables.inc)
// flags: 1 = L (Lu|Ll|Lt|Lm|Lo), 2 = N (Nd|Nl|No),
//        4 = U-class (Lu|Lt|Lm|Lo|M), 8 = Lower-class (Ll|Lm|Lo|M)
// ---------------------------------------------------------------------------
inline uint8_t unicode_flags(uint32_t cp) {
    if (cp > 0x10FFFF) return 0;
    uint32_t lo = 0, hi = kUnicodeRangesCount;
    while (lo < hi) {
        uint32_t mid = (lo + hi) >> 1;
        const UnicodeRange& r = kUnicodeRanges[mid];
        if (cp < r.lo) {
            hi = mid;
        } else if (cp > r.hi) {
            lo = mid + 1;
        } else {
            return r.flags;
        }
    }
    return 0;
}

inline bool is_unicode_ws(uint32_t cp) {
    if (cp == ' ' || (cp >= 0x09 && cp <= 0x0D)) return true;
    switch (cp) {
        case 0x85: case 0xA0: case 0x1680:
        case 0x2028: case 0x2029: case 0x202F: case 0x205F: case 0x3000:
            return true;
        default:
            return (cp >= 0x2000 && cp <= 0x200A);
    }
}

inline bool is_newline(uint32_t cp) { return cp == '\r' || cp == '\n'; }

// ---------------------------------------------------------------------------
// Hashing
// ---------------------------------------------------------------------------
inline uint64_t hash_bytes(const char* data, size_t len) {
    uint64_t h = 1469598103934665603ULL ^ (uint64_t)len;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint8_t)data[i];
        h *= 1099511628211ULL;
    }
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    return h;
}

// ---------------------------------------------------------------------------
// Minimal JSON scanner (extracts only what the tokenizer needs)
// ---------------------------------------------------------------------------
class JsonScanner {
public:
    JsonScanner(const char* data, size_t size) : s_(data), n_(size), pos_(0) {}

    void skip_ws() {
        while (pos_ < n_) {
            char c = s_[pos_];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') pos_++;
            else break;
        }
    }
    bool eof() { skip_ws(); return pos_ >= n_; }
    char peek() { skip_ws(); return pos_ < n_ ? s_[pos_] : '\0'; }
    bool consume(char c) {
        skip_ws();
        if (pos_ < n_ && s_[pos_] == c) { pos_++; return true; }
        return false;
    }

    bool parse_string(std::string& out) {
        skip_ws();
        if (pos_ >= n_ || s_[pos_] != '"') return false;
        pos_++;
        out.clear();
        while (pos_ < n_) {
            char c = s_[pos_++];
            if (c == '"') return true;
            if (c != '\\') { out.push_back(c); continue; }
            if (pos_ >= n_) return false;
            char e = s_[pos_++];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = 0;
                    if (!parse_hex4(cp)) return false;
                    if (cp >= 0xD800 && cp <= 0xDBFF) {
                        if (pos_ + 1 < n_ && s_[pos_] == '\\' && s_[pos_ + 1] == 'u') {
                            pos_ += 2;
                            uint32_t lo = 0;
                            if (!parse_hex4(lo)) return false;
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        }
                    }
                    append_utf8(out, cp);
                    break;
                }
                default: return false;
            }
        }
        return false;
    }

    bool parse_uint(uint32_t& out) {
        skip_ws();
        if (pos_ >= n_ || s_[pos_] < '0' || s_[pos_] > '9') return false;
        uint64_t v = 0;
        while (pos_ < n_ && s_[pos_] >= '0' && s_[pos_] <= '9') {
            v = v * 10 + (uint64_t)(s_[pos_] - '0');
            pos_++;
        }
        out = (uint32_t)v;
        return true;
    }

    bool skip_value() {
        skip_ws();
        if (pos_ >= n_) return false;
        char c = s_[pos_];
        if (c == '"') {
            std::string tmp;
            return parse_string(tmp);
        }
        if (c == '{') {
            pos_++;
            if (consume('}')) return true;
            for (;;) {
                std::string key;
                if (!parse_string(key)) return false;
                if (!consume(':')) return false;
                if (!skip_value()) return false;
                if (consume(',')) continue;
                return consume('}');
            }
        }
        if (c == '[') {
            pos_++;
            if (consume(']')) return true;
            for (;;) {
                if (!skip_value()) return false;
                if (consume(',')) continue;
                return consume(']');
            }
        }
        // number / true / false / null
        size_t start = pos_;
        while (pos_ < n_) {
            char ch = s_[pos_];
            if (ch == ',' || ch == '}' || ch == ']' || ch == ' ' || ch == '\t' ||
                ch == '\n' || ch == '\r')
                break;
            pos_++;
        }
        return pos_ > start;
    }

private:
    bool parse_hex4(uint32_t& out) {
        if (pos_ + 4 > n_) return false;
        out = 0;
        for (int i = 0; i < 4; i++) {
            char c = s_[pos_++];
            out <<= 4;
            if (c >= '0' && c <= '9') out |= (uint32_t)(c - '0');
            else if (c >= 'a' && c <= 'f') out |= (uint32_t)(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') out |= (uint32_t)(c - 'A' + 10);
            else return false;
        }
        return true;
    }
    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp < 0x80) {
            out.push_back((char)cp);
        } else if (cp < 0x800) {
            out.push_back((char)(0xC0 | (cp >> 6)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            out.push_back((char)(0xE0 | (cp >> 12)));
            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        } else {
            out.push_back((char)(0xF0 | (cp >> 18)));
            out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        }
    }

    const char* s_;
    size_t n_;
    size_t pos_;
};

inline int b64_val(char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

bool base64_decode(const std::string& in, std::string& out) {
    out.clear();
    out.reserve(in.size() * 3 / 4);
    uint32_t acc = 0;
    int bits = 0;
    for (char c : in) {
        if (c == '=') break;
        int v = b64_val(c);
        if (v < 0) continue;
        acc = (acc << 6) | (uint32_t)v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back((char)((acc >> bits) & 0xFF));
        }
    }
    return true;
}

} // namespace

// ---------------------------------------------------------------------------
// TekkenTokenizer
// ---------------------------------------------------------------------------
TekkenTokenizer::TekkenTokenizer() = default;
TekkenTokenizer::~TekkenTokenizer() = default;

void TekkenTokenizer::insert_vocab(const std::string& bytes, int32_t id) {
    uint32_t off = (uint32_t)pool_.size();
    pool_.insert(pool_.end(), bytes.begin(), bytes.end());
    uint32_t len = (uint32_t)bytes.size();
    size_t idx = (size_t)id - num_special_;
    tok_off_[idx] = off;
    tok_len_[idx] = len;
    if (table_.empty()) return;
    uint64_t h = hash_bytes(bytes.data(), len) & table_mask_;
    while (table_[h].id >= 0) h = (h + 1) & table_mask_;
    table_[h].off = off;
    table_[h].len = (uint16_t)len;
    table_[h].id = id;
}

int32_t TekkenTokenizer::lookup_vocab(const char* data, size_t len) const {
    if (table_.empty() || len > 65535) return -1;
    uint64_t h = hash_bytes(data, len) & table_mask_;
    for (;;) {
        const VocabSlot& s = table_[h];
        if (s.id < 0) return -1;
        if (s.len == len && std::memcmp(pool_.data() + s.off, data, len) == 0) return s.id;
        h = (h + 1) & table_mask_;
    }
}

bool TekkenTokenizer::load(const std::string& path, std::string* err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        if (err) *err = "cannot open tokenizer file: " + path;
        return false;
    }
    std::string data((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (data.empty()) {
        if (err) *err = "empty tokenizer file: " + path;
        return false;
    }

    JsonScanner js(data.data(), data.size());
    std::vector<std::pair<uint32_t, std::string>> vocab_entries;
    std::vector<std::pair<uint32_t, std::string>> special_entries;
    bool have_vocab = false, have_special = false;

    if (!js.consume('{')) {
        if (err) *err = "tokenizer JSON: expected object";
        return false;
    }
    while (!js.consume('}')) {
        std::string key;
        if (!js.parse_string(key)) {
            if (err) *err = "tokenizer JSON: expected key";
            return false;
        }
        if (!js.consume(':')) {
            if (err) *err = "tokenizer JSON: expected ':'";
            return false;
        }
        if (key == "vocab") {
            if (!js.consume('[')) {
                if (err) *err = "tokenizer JSON: vocab array expected";
                return false;
            }
            if (!js.consume(']')) {
                for (;;) {
                    if (!js.consume('{')) return false;
                    uint32_t rank = 0;
                    std::string b64;
                    bool got_rank = false, got_bytes = false;
                    while (!js.consume('}')) {
                        std::string k;
                        if (!js.parse_string(k)) return false;
                        if (!js.consume(':')) return false;
                        if (k == "rank") {
                            if (!js.parse_uint(rank)) return false;
                            got_rank = true;
                        } else if (k == "token_bytes") {
                            if (!js.parse_string(b64)) return false;
                            got_bytes = true;
                        } else {
                            if (!js.skip_value()) return false;
                        }
                        if (!js.consume(',')) {
                            if (!js.consume('}')) return false;
                            break;
                        }
                    }
                    if (got_rank && got_bytes) {
                        std::string raw;
                        base64_decode(b64, raw);
                        vocab_entries.emplace_back(rank, std::move(raw));
                    }
                    if (js.consume(',')) continue;
                    if (!js.consume(']')) return false;
                    break;
                }
            }
            have_vocab = true;
        } else if (key == "special_tokens") {
            if (!js.consume('[')) {
                if (err) *err = "tokenizer JSON: special_tokens array expected";
                return false;
            }
            if (!js.consume(']')) {
                for (;;) {
                    if (!js.consume('{')) return false;
                    uint32_t rank = 0;
                    std::string tok_str;
                    bool got_rank = false, got_str = false;
                    while (!js.consume('}')) {
                        std::string k;
                        if (!js.parse_string(k)) return false;
                        if (!js.consume(':')) return false;
                        if (k == "rank") {
                            if (!js.parse_uint(rank)) return false;
                            got_rank = true;
                        } else if (k == "token_str") {
                            if (js.peek() == 'n') {
                                if (!js.skip_value()) return false;
                            } else {
                                if (!js.parse_string(tok_str)) return false;
                                got_str = true;
                            }
                        } else {
                            if (!js.skip_value()) return false;
                        }
                        if (!js.consume(',')) {
                            if (!js.consume('}')) return false;
                            break;
                        }
                    }
                    if (got_rank && got_str) special_entries.emplace_back(rank, std::move(tok_str));
                    if (js.consume(',')) continue;
                    if (!js.consume(']')) return false;
                    break;
                }
            }
            have_special = true;
        } else {
            if (!js.skip_value()) {
                if (err) *err = "tokenizer JSON: failed skipping key " + key;
                return false;
            }
        }
        if (!js.consume(',')) {
            if (!js.consume('}')) return false;
            break;
        }
    }

    if (!have_vocab || !have_special || special_entries.empty() || vocab_entries.empty()) {
        if (err) *err = "tokenizer JSON missing vocab or special_tokens";
        return false;
    }

    std::sort(special_entries.begin(), special_entries.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    num_special_ = special_entries.size();
    special_str_.resize(num_special_);
    for (auto& e : special_entries) {
        if (e.first < num_special_) special_str_[e.first] = e.second;
    }

    std::sort(vocab_entries.begin(), vocab_entries.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    size_t n_vocab = vocab_entries.size();
    tok_off_.assign(n_vocab, 0);
    tok_len_.assign(n_vocab, 0);
    pool_.reserve(n_vocab * 12);
    // round capacity up to power of two
    size_t cap = 1024;
    while (cap < n_vocab * 2) cap <<= 1;
    table_.assign(cap, VocabSlot{});
    table_mask_ = cap - 1;
    for (auto& e : vocab_entries) {
        insert_vocab(e.second, (int32_t)(num_special_ + e.first));
    }

    special_by_first_.assign(256, {});
    has_special_first_.assign(256, 0);
    for (size_t id = 0; id < num_special_; id++) {
        const std::string& s = special_str_[id];
        if (s.empty()) continue;
        uint8_t first = (uint8_t)s[0];
        special_by_first_[first].push_back(SpecialMatch{s, (int32_t)id});
        has_special_first_[first] = 1;
    }
    for (auto& v : special_by_first_) {
        std::sort(v.begin(), v.end(), [](const SpecialMatch& a, const SpecialMatch& b) {
            return a.str.size() > b.str.size();
        });
    }
    return true;
}

bool TekkenTokenizer::token_bytes(int32_t id, std::string_view* out) const {
    if (is_special(id)) {
        if (out) *out = special_str_[(size_t)id];
        return true;
    }
    if (id < 0 || (size_t)(id - (int32_t)num_special_) >= tok_off_.size()) return false;
    size_t idx = (size_t)(id - (int32_t)num_special_);
    if (out) *out = std::string_view((const char*)pool_.data() + tok_off_[idx], tok_len_[idx]);
    return true;
}

const std::string& TekkenTokenizer::special_token(int32_t id) const {
    static const std::string empty;
    if (!is_special(id)) return empty;
    return special_str_[(size_t)id];
}

// ---------------------------------------------------------------------------
// Pre-tokenizer implementing the Tekken v15 regex:
//   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
//  |[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
//  |\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))
//  |\p{N}{1,2}
//  | ?[^\s\p{L}\p{N}]+[\r\n/]*
//  |\s*[\r\n]+
//  |\s+(?!\S)
//  |\s+
// ---------------------------------------------------------------------------
void TekkenTokenizer::pretokenize(const char* data, size_t len,
                                   std::vector<std::pair<size_t, size_t>>& pieces) const {
    pieces.clear();
    if (len == 0) return;

    // Decode UTF-8 into code points + byte offsets.
    std::vector<uint32_t> cps;
    std::vector<uint32_t> boff; // byte offset of each unit, plus sentinel
    cps.reserve(len);
    boff.reserve(len + 1);
    size_t p = 0;
    while (p < len) {
        uint8_t b = (uint8_t)data[p];
        uint32_t cp;
        size_t adv = 1;
        if (b < 0x80) {
            cp = b;
        } else if ((b & 0xE0) == 0xC0 && p + 1 < len && ((uint8_t)data[p + 1] & 0xC0) == 0x80) {
            cp = ((uint32_t)(b & 0x1F) << 6) | ((uint8_t)data[p + 1] & 0x3F);
            adv = 2;
        } else if ((b & 0xF0) == 0xE0 && p + 2 < len &&
                   ((uint8_t)data[p + 1] & 0xC0) == 0x80 && ((uint8_t)data[p + 2] & 0xC0) == 0x80) {
            cp = ((uint32_t)(b & 0x0F) << 12) | (((uint32_t)data[p + 1] & 0x3F) << 6) |
                 ((uint8_t)data[p + 2] & 0x3F);
            adv = 3;
        } else if ((b & 0xF8) == 0xF0 && p + 3 < len && ((uint8_t)data[p + 1] & 0xC0) == 0x80 &&
                   ((uint8_t)data[p + 2] & 0xC0) == 0x80 && ((uint8_t)data[p + 3] & 0xC0) == 0x80) {
            cp = ((uint32_t)(b & 0x07) << 18) | (((uint32_t)data[p + 1] & 0x3F) << 12) |
                 (((uint32_t)data[p + 2] & 0x3F) << 6) | ((uint8_t)data[p + 3] & 0x3F);
            adv = 4;
        } else {
            cp = 0x110000u + b; // invalid byte: classify as "other"
        }
        cps.push_back(cp);
        boff.push_back((uint32_t)p);
        p += adv;
    }
    const int n = (int)cps.size();
    boff.push_back((uint32_t)len);

    // Precompute per-unit classification flags (cache friendly).
    std::vector<uint8_t> fl(n), cmd(n); // cmd: 1=ws, 2=punct, 4=U, 8=Lower, 16=prefixOK, 32=NL
    for (int i = 0; i < n; i++) {
        uint32_t c = cps[i];
        uint8_t f = unicode_flags(c);
        bool ws = is_unicode_ws(c);
        bool nl = is_newline(c);
        bool isL = (f & 1) != 0;
        bool isN = (f & 2) != 0;
        uint8_t m = 0;
        if (ws) m |= 1;
        if (!ws && !isL && !isN) m |= 2; // [^\s\p{L}\p{N}]
        if (f & 4) m |= 4;
        if (f & 8) m |= 8;
        if (!nl && !isL && !isN) m |= 16;
        if (nl) m |= 32;
        if (f & 2) m |= 64; // digit/number
        fl[i] = f;
        cmd[i] = m;
    }

    auto run_u = [&](int from) {
        int r = from;
        while (r < n && (cmd[r] & 4)) r++;
        return r;
    };
    auto try_alt1 = [&](int from) -> int {
        // U* Lower+  (U = Lu|Lt|Lm|Lo|M, Lower = Ll|Lm|Lo|M)
        int u_end = run_u(from);
        if (u_end < n && (cmd[u_end] & 8)) {
            int e = u_end;
            while (e < n && (cmd[e] & 8)) e++;
            return e;
        }
        for (int j = u_end - 1; j >= from; --j) {
            if (cmd[j] & 8) return j + 1;
        }
        return -1;
    };
    auto try_alt2 = [&](int from) -> int {
        // U+ Lower*
        int r = run_u(from);
        if (r == from) return -1;
        int e = r;
        while (e < n && (cmd[e] & 8)) e++;
        return e;
    };

    int i = 0;
    while (i < n) {
        int end = -1;
        const uint8_t m0 = cmd[i];
        // Regex alternation order (leftmost-first):
        //   alt1(with prefix), alt1(without), alt2(with prefix), alt2(without)
        if (m0 & 16) end = try_alt1(i + 1);
        if (end < 0) end = try_alt1(i);
        if (end < 0 && (m0 & 16)) end = try_alt2(i + 1);
        if (end < 0) end = try_alt2(i);
        // Alt 3 / Alt 4: numbers
        if (end < 0 && (m0 & 64)) {
            int j = i;
            while (j < n && (cmd[j] & 64)) j++;
            int count = j - i;
            int d = (count % 3 == 0) ? 3 : (count % 3);
            if (d > count) d = count;
            end = i + d;
        }
        // Alt 5: optional space + [^\s\p{L}\p{N}]+ + [\r\n/]*
        auto match_alt5 = [&](int from) -> int {
            if (!(cmd[from] & 2)) return -1;
            int j = from;
            while (j < n && (cmd[j] & 2)) j++;
            while (j < n && (cps[j] == '\r' || cps[j] == '\n' || cps[j] == '/')) j++;
            return j;
        };
        if (end < 0) {
            if (cps[i] == ' ' && i + 1 < n && (cmd[i + 1] & 2)) {
                end = match_alt5(i + 1);
            }
            if (end < 0) end = match_alt5(i);
        }
        // Alt 6/7/8: whitespace
        if (end < 0 && (m0 & 1)) {
            int w = i;
            int last_nl = -1;
            while (w < n && (cmd[w] & 1)) {
                if (cps[w] == '\r' || cps[w] == '\n') last_nl = w;
                w++;
            }
            if (last_nl >= 0) {
                end = last_nl + 1; // alt 6: \s*[\r\n]+
            } else {
                // alt 7: \s+(?!\S)
                if (w == n || (w - i) >= 2) {
                    end = (w == n) ? w : w - 1;
                } else {
                    end = w; // alt 8: \s+
                }
            }
        }
        if (end <= i) end = i + 1; // safety net (should never happen)
        if (end > n) end = n;
        pieces.emplace_back((size_t)boff[i], (size_t)boff[end]);
        i = end;
    }
}

// ---------------------------------------------------------------------------
// Byte-pair merge with a min-heap over a doubly linked list (O(n log n)).
// ---------------------------------------------------------------------------
void TekkenTokenizer::bpe_piece(const char* data, size_t len, std::vector<int32_t>& out) const {
    if (len == 0) return;
    if (len == 1) {
        int32_t id = lookup_vocab(data, 1);
        out.push_back(id >= 0 ? id : (int32_t)(num_special_ + (uint8_t)data[0]));
        return;
    }
    const int m = (int)len;
    struct Node {
        int start;
        int end;
        int prev;
        int next;
        int32_t id;
        bool alive;
    };
    struct HeapItem {
        int32_t rank;
        int left;
        int left_end;
        int right;
        int right_end;
        bool operator>(const HeapItem& o) const {
            if (rank != o.rank) return rank > o.rank;
            return left > o.left;
        }
    };

    std::vector<Node> nodes(m);
    for (int i = 0; i < m; i++) {
        int32_t id = lookup_vocab(data + i, 1);
        if (id < 0) id = (int32_t)(num_special_ + (uint8_t)data[i]);
        nodes[i] = Node{i, i + 1, i - 1, (i + 1 < m) ? i + 1 : -1, id, true};
    }

    std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>> heap;
    auto push_pair = [&](int left, int right) {
        if (left < 0 || right < 0) return;
        int st = nodes[left].start;
        int en = nodes[right].end;
        int32_t rank = lookup_vocab(data + st, (size_t)(en - st));
        if (rank < 0) return;
        heap.push(HeapItem{rank, left, nodes[left].end, right, en});
    };
    for (int i = 0; i + 1 < m; i++) push_pair(i, i + 1);

    while (!heap.empty()) {
        HeapItem it = heap.top();
        heap.pop();
        // Validate the heap entry is still current.
        if (it.left < 0 || it.left >= m) continue;
        Node& L = nodes[it.left];
        if (!L.alive || L.end != it.left_end) continue;
        if (L.next != it.right || it.right < 0 || it.right >= m) continue;
        Node& R = nodes[it.right];
        if (!R.alive || R.end != it.right_end) continue;
        // Merge R into L.
        L.end = R.end;
        L.id = it.rank;
        L.next = R.next;
        R.alive = false;
        if (R.next >= 0) nodes[R.next].prev = it.left;
        push_pair(L.prev, it.left); // updated pair with the newly merged left token
        push_pair(it.left, L.next);
    }

    int cur = 0;
    while (cur >= 0 && cur < m) {
        if (nodes[cur].alive) {
            out.push_back(nodes[cur].id);
        }
        cur = nodes[cur].next;
    }
}

void TekkenTokenizer::encode_segment(const char* data, size_t len, std::vector<int32_t>& out) const {
    std::vector<std::pair<size_t, size_t>> pieces;
    pretokenize(data, len, pieces);
    for (auto& pc : pieces) {
        bpe_piece(data + pc.first, pc.second - pc.first, out);
    }
}

std::vector<int32_t> TekkenTokenizer::encode(std::string_view text, bool allow_special) const {
    std::vector<int32_t> out;
    if (text.empty()) return out;
    const char* base = text.data();
    const size_t n = text.size();
    size_t seg_start = 0;
    size_t pos = 0;
    while (pos < n) {
        bool matched = false;
        if (allow_special) {
            uint8_t b = (uint8_t)base[pos];
            if (!special_by_first_.empty() && has_special_first_[b]) {
                const auto& cands = special_by_first_[b];
                for (const auto& sm : cands) {
                    size_t L = sm.str.size();
                    if (pos + L <= n && std::memcmp(base + pos, sm.str.data(), L) == 0) {
                        if (pos > seg_start) encode_segment(base + seg_start, pos - seg_start, out);
                        out.push_back(sm.id);
                        pos += L;
                        seg_start = pos;
                        matched = true;
                        break;
                    }
                }
            }
        }
        if (!matched) pos++;
    }
    if (seg_start < n) encode_segment(base + seg_start, n - seg_start, out);
    return out;
}

std::string TekkenTokenizer::decode(const std::vector<int32_t>& ids, bool skip_special) const {
    std::string out;
    size_t est = 0;
    for (int32_t id : ids) {
        if (is_special(id)) {
            if (!skip_special) est += special_str_[(size_t)id].size();
        } else if (id >= (int32_t)num_special_ && (size_t)(id - (int32_t)num_special_) < tok_len_.size()) {
            est += tok_len_[(size_t)(id - (int32_t)num_special_)];
        }
    }
    out.reserve(est);
    for (int32_t id : ids) {
        if (is_special(id)) {
            if (!skip_special) out += special_str_[(size_t)id];
        } else if (id >= (int32_t)num_special_ && (size_t)(id - (int32_t)num_special_) < tok_len_.size()) {
            size_t idx = (size_t)(id - (int32_t)num_special_);
            out.append((const char*)pool_.data() + tok_off_[idx], tok_len_[idx]);
        }
    }
    return out;
}

} // namespace machonk
