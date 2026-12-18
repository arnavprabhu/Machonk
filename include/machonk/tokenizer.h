#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace machonk {

// Native C++ Tekken v15 tokenizer (Mistral NemoChonk).
// Reads tekken.json directly: 1000 special tokens (ids 0..999) + 261144
// byte-level BPE vocabulary tokens (ids 1000..262143, rank = id - 1000).
class TekkenTokenizer {
public:
    TekkenTokenizer();
    ~TekkenTokenizer();

    // Loads tekken.json. Returns false and sets *err on failure.
    bool load(const std::string& path, std::string* err = nullptr);

    // Encode UTF-8 text into token ids. If allow_special is true, literal
    // occurrences of special tokens in text are emitted as their ids.
    std::vector<int32_t> encode(std::string_view text, bool allow_special = true) const;

    // Decode token ids back into UTF-8 bytes. If skip_special is true,
    // control/special tokens (ids < 1000) are omitted.
    std::string decode(const std::vector<int32_t>& ids, bool skip_special = false) const;

    // Single token helpers.
    bool token_bytes(int32_t id, std::string_view* out) const;
    const std::string& special_token(int32_t id) const;

    size_t vocab_size() const { return num_special_ + tok_off_.size(); }
    size_t num_special() const { return num_special_; }
    bool is_special(int32_t id) const { return id >= 0 && (size_t)id < num_special_; }
    bool is_control(int32_t id) const { return is_special(id); }

private:
    struct VocabSlot {
        uint32_t off = 0;
        uint16_t len = 0;
        int32_t id = -1; // < 0 == empty slot
    };

    void insert_vocab(const std::string& bytes, int32_t id);
    int32_t lookup_vocab(const char* data, size_t len) const;
    void pretokenize(const char* data, size_t len, std::vector<std::pair<size_t, size_t>>& pieces) const;
    void bpe_piece(const char* data, size_t len, std::vector<int32_t>& out) const;
    void encode_segment(const char* data, size_t len, std::vector<int32_t>& out) const;

    size_t num_special_ = 0;
    std::vector<std::string> special_str_;
    // token bytes for vocab ids (index = id - num_special_)
    std::vector<uint8_t> pool_;
    std::vector<uint32_t> tok_off_;
    std::vector<uint32_t> tok_len_;
    std::vector<VocabSlot> table_;
    uint64_t table_mask_ = 0;

    // Special-token matching: first byte -> candidates sorted by length desc.
    struct SpecialMatch {
        std::string str;
        int32_t id;
    };
    std::vector<std::vector<SpecialMatch>> special_by_first_;
    std::vector<uint8_t> has_special_first_;
};

} // namespace machonk
