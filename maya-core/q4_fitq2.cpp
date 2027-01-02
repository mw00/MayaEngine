// Project Maya - Maya-Core
// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/fitq2.md
//
// FITQ 2.0: codes and their decoder, the manifest and shard checks, decoded values.

#include "q4_fitq2.h"

#include "q4_gguf.h"
#include "q4_quant.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <set>

namespace fs = std::filesystem;

namespace q4 {
namespace {

constexpr const char * k_manifest = "fitq_manifest.json";
constexpr const char * k_ragged   = "ragged_expert_intermediate";
constexpr const char * k_block_fp = "exact_block_float";

constexpr uint32_t k_hash0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
constexpr uint32_t k_hash1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

constexpr fitq2_code_info k_codes[FITQ2_N_CODES] = {
    {"fq0p5",  fitq2_family::lin16,  16, 32,  8, 0, 1, 0,  4,   1.5f},
    {"fq0p75", fitq2_family::tern16, 16, 32, 12, 0, 1, 0,  6,   1.0f},
    {"fq1",    fitq2_family::u4x8,    8, 32,  8, 0, 1, 0,  8,   7.5f},
    {"fq1p25", fitq2_family::q2,      8, 32, 10, 0, 1, 0, 10,  15.0f},
    {"fq1p5",  fitq2_family::q2,      8, 32, 12, 0, 1, 0, 12,  15.0f},
    {"fq1p75", fitq2_family::q2,      4, 32,  7, 0, 1, 0, 14,  15.0f},
    {"fq2",    fitq2_family::q3,      4, 32,  8, 0, 1, 0, 16,  22.5f},
    {"fq2p5",  fitq2_family::q3,      4, 32, 10, 0, 1, 0, 20,  22.5f},
    {"fq3",    fitq2_family::q2,      4, 32,  8, 1, 1, 8, 24,  19.0f},
    {"fq3p5",  fitq2_family::q2,      4, 24,  6, 2, 1, 4, 28,  21.0f},
    {"fq4",    fitq2_family::q3,      4, 32,  8, 2, 1, 4, 32,  28.5f},
    {"fq4p5",  fitq2_family::q3,      4, 32, 10, 2, 1, 4, 36,  28.5f},
    {"fq5",    fitq2_family::q3,      4, 32,  8, 3, 4, 7, 40, 114.5f},
    {"fq5p5",  fitq2_family::q3,      4, 24,  6, 4, 3, 4, 44,  97.5f},
    {"fq6",    fitq2_family::q4,      4, 32,  8, 4, 3, 4, 48, 120.0f},
};

bool is_pow2(int64_t v) { return v > 0 && (v & (v - 1)) == 0; }

const fitq2_code_info & need_code(int8_t code) {
    const fitq2_code_info * c = fitq2_code_spec(code);
    if (c == nullptr) {
        throw error("FITQ 2.0: unknown code id " + std::to_string(code));
    }
    return *c;
}

int32_t coarse_words(const fitq2_code_info & c, int32_t steps) { return (steps * c.kS_c + 31) / 32; }

// The L bits that end at end_bit on a ring of ring_bits, the first bit of a word being its highest.
uint32_t state_at(const uint32_t * w, int32_t ring_bits, int32_t end_bit, int32_t L) {
    uint64_t s = 0;
    int32_t  pos = (end_bit - L + ring_bits) % ring_bits;
    for (int32_t left = L; left > 0;) {
        const int32_t in_word = 32 - (pos & 31);
        const int32_t n       = std::min({left, in_word, ring_bits - pos});
        const uint64_t bits   = (uint64_t) w[pos >> 5] >> (in_word - n);
        s    = (s << n) | (bits & ((1ull << n) - 1ull));
        left -= n;
        pos   = (pos + n) % ring_bits;
    }
    return (uint32_t) s;
}

// Each byte's two nibbles added.
uint32_t nibble_sums(uint32_t x) { return (x & 0x0F0F0F0Fu) + ((x >> 4) & 0x0F0F0F0Fu); }

// Coarse values 4 * quad .. 4 * quad + 3 of a step, a byte each.
uint32_t coarse_bytes(fitq2_family f, uint32_t state, int32_t step, int32_t quad) {
    const uint32_t a = state * k_hash0[step & 3];
    const uint32_t b = state * k_hash1[step & 3];
    switch (f) {
        case fitq2_family::lin16:  return (a >> (2 * quad)) & 0x03030303u;
        case fitq2_family::tern16: return ((a - ((a >> 1) & 0x55555555u)) >> (2 * quad)) & 0x03030303u;
        case fitq2_family::u4x8:   return (a >> (4 * quad)) & 0x0F0F0F0Fu;
        case fitq2_family::q2:     return nibble_sums(quad == 0 ? a : b);
        case fitq2_family::q3:     return nibble_sums(a) + (b & 0x0F0F0F0Fu);
        case fitq2_family::q4:     return nibble_sums(a) + nibble_sums(b);
    }
    return 0;
}

// The fine value of byte lane `lane` at `step`. Every lane has a bit string of its own, its byte of the words one after
// the other. A word holds 8, 4 or 2 steps for 1, 2 or 4 bits; for 3 bits a group of three words holds eight steps, six of
// them in bits 0-5 and the last two spread over the words' bits 6 and 7.
uint32_t fine_value(const uint32_t * wf, int32_t step, int32_t lane, int32_t bits) {
    const auto byte_of = [&](int32_t word) { return (wf[word] >> (8 * lane)) & 0xFFu; };
    if (bits != 3) {
        const int32_t per_word = 8 / bits;
        return (byte_of(step / per_word) >> (bits * (step % per_word))) & ((1u << bits) - 1u);
    }
    const int32_t g = 3 * (step / 8), s = step % 8;
    if (s < 6) {
        return (byte_of(g + s / 2) >> (3 * (s % 2))) & 7u;
    }
    const uint32_t top = (byte_of(g) >> 6) | ((byte_of(g + 1) >> 6) << 2) | ((byte_of(g + 2) >> 6) << 4);
    return (top >> (3 * (s - 6))) & 7u;
}

// ---- files and JSON ---------------------------------------------------------------------------------------------------

fs::path join(const std::string & dir, const std::string & file) { return fs::u8path(dir) / fs::u8path(file); }

std::string read_text(const fs::path & p, uint64_t limit) {
    std::error_code ec;
    const uint64_t  n = fs::file_size(p, ec);
    std::ifstream   f(p, std::ios::binary);
    if (ec || !f || n > limit) {
        throw error(p.u8string() + ": cannot be read");
    }
    std::string s((size_t) n, '\0');
    if (!f.read(s.data(), (std::streamsize) n)) {
        throw error(p.u8string() + ": cannot be read");
    }
    return s;
}

void append_string(std::string & out, const std::string & s) {
    static const char * hex = "0123456789abcdef";
    const auto unit = [&](uint32_t u) {
        out += "\\u";
        for (int sh = 12; sh >= 0; sh -= 4) out += hex[(u >> sh) & 15u];
    };
    out += '"';
    for (size_t i = 0; i < s.size();) {
        const auto c = (unsigned char) s[i];
        if (c >= 0x80) {
            // the parser does not check raw UTF-8; malformed bytes give text that differs from the manifest's
            const int n  = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : 2;
            uint32_t  cp = c & (0xFFu >> (n + 1));
            for (int k = 1; k < n; ++k) cp = (cp << 6) | (i + k < s.size() ? (unsigned char) s[i + k] & 0x3Fu : 0u);
            if (cp >= 0x10000u) {
                unit(0xD800u + ((cp - 0x10000u) >> 10));
                unit(0xDC00u + ((cp - 0x10000u) & 0x3FFu));
            } else {
                unit(cp);
            }
            i += (size_t) n;
            continue;
        }
        ++i;
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) unit(c);
                else out += (char) c;
        }
    }
    out += '"';
}

// Writes an object's members; true when the hook has written (or dropped) the member itself.
using member_hook = std::function<bool(const std::string & key, const fitq_json & value, std::string & out, bool & first)>;

// Canonical JSON: sorted keys, no spaces, ASCII. Numbers keep the source's own spelling.
void append_canonical(std::string & out, const fitq_json & v, const std::string & text, const member_hook & hook = {}) {
    switch (v.type) {
        case fitq_json::kind::obj_v: {
            std::vector<const fitq_json_member *> m;
            for (const auto & e : v.obj) m.push_back(&e);
            std::sort(m.begin(), m.end(), [](const auto * x, const auto * y) { return x->first < y->first; });
            out += '{';
            bool first = true;
            for (const auto * e : m) {
                if (hook && hook(e->first, e->second, out, first)) continue;
                if (!first) out += ',';
                first = false;
                append_string(out, e->first);
                out += ':';
                append_canonical(out, e->second, text);
            }
            out += '}';
            return;
        }
        case fitq_json::kind::arr_v:
            out += '[';
            for (size_t i = 0; i < v.arr.size(); ++i) {
                if (i != 0) out += ',';
                append_canonical(out, v.arr[i], text);
            }
            out += ']';
            return;
        case fitq_json::kind::str_v: append_string(out, v.s); return;
        default: out.append(text, v.raw_begin, v.raw_end - v.raw_begin); return;
    }
}

uint32_t float_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return u;
}

uint64_t item_size(const std::string & dtype) {
    if (dtype == "F8_E8M0") return 1;
    fitq_dtype d = fitq_dtype::none;
    return fitq_parse_dtype(dtype, d) ? fitq_dtype_size(d) : 0;
}

template <typename T>
T pod_at(const std::vector<uint8_t> & b, size_t i) {
    T v{};
    std::memcpy(&v, b.data() + i * sizeof(T), sizeof(T));
    return v;
}

// Exponent and mantissa of a small float with `mbits` mantissa bits and the given bias; no special values.
float small_float(uint32_t magnitude, int mbits, int bias) {
    const int e = (int) (magnitude >> mbits), m = (int) (magnitude & ((1u << mbits) - 1u));
    return e == 0 ? std::ldexp((float) m, 1 - bias - mbits) : std::ldexp((float) ((1 << mbits) + m), e - bias - mbits);
}

float e5m2(uint8_t v) {
    const uint32_t mag = v & 0x7Fu;
    const float    f   = mag > 0x7Cu ? NAN : mag == 0x7Cu ? INFINITY : small_float(mag, 2, 15);
    return (v & 0x80u) != 0 ? -f : f;
}

float e2m1(uint32_t nibble) {
    const float f = small_float(nibble & 7u, 1, 1);
    return (nibble & 8u) != 0 ? -f : f;
}

float block_scale_at(const std::string & dtype, const std::vector<uint8_t> & b, size_t i) {
    if (dtype == "F32") return pod_at<float>(b, i);
    if (dtype == "F16") return fp16_to_fp32(pod_at<uint16_t>(b, i));
    if (dtype == "BF16") {
        const uint32_t u = (uint32_t) pod_at<uint16_t>(b, i) << 16;
        float          f = 0.0f;
        std::memcpy(&f, &u, 4);
        return f;
    }
    return b[i] == 255 ? NAN : std::ldexp(1.0f, (int) b[i] - 127);  // F8_E8M0, U8
}

// An expert's matrix: "<layers><l>.<experts>.<e>.<proj>" or an MTP layer's "mtp.layers.<i>...<e>.<proj>".
struct expert_name {
    std::string layer, proj;
    int64_t     expert = -1;
};

bool digits(const std::string & s) {
    return !s.empty() && s.size() < 10 && std::all_of(s.begin(), s.end(), [](char c) { return c >= '0' && c <= '9'; });
}

bool parse_expert(std::string name, const fitq_names & names, expert_name & out) {
    const std::string w = ".weight";
    if (name.size() > w.size() && name.compare(name.size() - w.size(), w.size(), w) == 0) name.resize(name.size() - w.size());
    const size_t p = name.rfind('.');
    if (p == std::string::npos || p == 0) return false;
    out.proj = name.substr(p + 1);
    if (out.proj != "gate_up" && out.proj != "gate" && out.proj != "up" && out.proj != "down") return false;
    const size_t q = name.rfind('.', p - 1);
    if (q == std::string::npos || !digits(name.substr(q + 1, p - q - 1))) return false;
    out.expert             = std::stoll(name.substr(q + 1, p - q - 1));
    const std::string head = name.substr(0, q);
    for (const auto & pre : {names.layers, std::string("mtp.layers."), std::string("mtp_layers.")}) {
        if (head.compare(0, pre.size(), pre) != 0) continue;
        const size_t      dot = head.find('.', pre.size());
        const std::string l   = head.substr(pre.size(), dot == std::string::npos ? dot : dot - pre.size());
        if (!digits(l) || dot == std::string::npos) continue;
        const bool mtp = pre != names.layers;
        if (!mtp && head.substr(dot + 1) != names.experts) continue;
        out.layer = (mtp ? "mtp." : "") + l;
        return true;
    }
    return false;
}

}  // namespace

// =================================================================================================================
// Codes

const fitq2_code_info * fitq2_code_spec(int8_t code) {
    return code >= 0 && code < FITQ2_N_CODES ? &k_codes[code] : nullptr;
}

bool fitq2_find_code(const std::string & name, int8_t & out_code) {
    for (int8_t i = 0; i < FITQ2_N_CODES; ++i) {
        if (name == k_codes[i].name) {
            out_code = i;
            return true;
        }
    }
    return false;
}

uint32_t fitq2_ring_words(int8_t code, int32_t n_vals) {
    const fitq2_code_info & c = need_code(code);
    if (n_vals <= 0 || n_vals > 256 || n_vals % 32 != 0) return 0;
    const int32_t steps = n_vals / c.V;
    if (steps % 4 != 0 || steps * c.kS_c < c.L) return 0;
    return (uint32_t) (coarse_words(c, steps) + steps * c.fine_bits / 8);  // fine: four byte lanes a word
}

uint64_t fitq2_row_words(int8_t code, int64_t d) {
    const fitq2_code_info & c = need_code(code);
    if (d <= 0 || d % 32 != 0) return 0;
    const uint64_t full = (uint64_t) (d / 256) * (uint64_t) c.W;
    if (d % 256 == 0) return full;
    const uint32_t tail = fitq2_ring_words(code, (int32_t) (d % 256));
    return tail == 0 ? 0 : full + tail;
}

bool fitq2_check_pad_bits(int8_t code, const uint32_t * words, int32_t n_vals) {
    const fitq2_code_info & c = need_code(code);
    if (fitq2_ring_words(code, n_vals) == 0) return false;
    // Only the last coarse word can have some: a ring holds a multiple of 32 values, so fine bits end with a word.
    const int32_t steps = n_vals / c.V;
    const int32_t used  = steps * c.kS_c % 32;
    return used == 0 || (words[coarse_words(c, steps) - 1] << used) == 0;
}

void fitq2_decode_ring_u8(int8_t code, const uint32_t * words, int32_t n_vals, uint8_t * out_q) {
    const fitq2_code_info & c = need_code(code);
    if (fitq2_ring_words(code, n_vals) == 0) {
        throw error(std::string("FITQ 2.0: no ring of ") + std::to_string(n_vals) + " values in " + c.name);
    }
    const int32_t    steps = n_vals / c.V;
    const int32_t    bits  = steps * c.kS_c;
    const uint32_t * wf    = words + coarse_words(c, steps);
    for (int32_t t = 0; t < steps; ++t) {
        const uint32_t state = state_at(words, bits, (t + 1) * c.kS_c, c.L);
        for (int32_t v = 0; v < c.V; ++v) {
            uint32_t q = (coarse_bytes(c.family, state, t, v / 4) >> (8 * (v % 4))) & 0xFFu;
            if (c.fine_bits != 0) q = c.sc * q + c.delta * fine_value(wf, t, v, c.fine_bits);
            out_q[t * c.V + v] = (uint8_t) q;
        }
    }
}

// =================================================================================================================
// Opening a folder

const fitq2_part * fitq2_record::part(const std::string & part_name) const {
    for (const auto & p : parts) {
        if (p.name == part_name) return &p;
    }
    return nullptr;
}

uint64_t fitq2_record::nbytes() const {
    uint64_t n = 0;
    for (const auto & p : parts) n += p.nbytes;
    return n;
}

bool fitq2_resolve_folder(const std::string & path, std::string & out_dir) {
    std::error_code ec;
    const fs::path  p = fs::u8path(path);
    if (fs::is_directory(p, ec) && fs::is_regular_file(p / k_manifest, ec)) {
        out_dir = path;
        return true;
    }
    if (p.filename() == k_manifest && fs::is_regular_file(p, ec)) {
        out_dir = p.has_parent_path() ? p.parent_path().u8string() : std::string(".");
        return true;
    }
    return false;
}

class fitq2_opener {
  public:
    fitq2_opener(fitq2_folder & f, bool allow_partial) : f_(f), allow_partial_(allow_partial) {}

    void run() {
        text_ = read_text(join(f_.dir_, k_manifest), 1ull << 30);
        root_ = fitq_parse_json(text_.data(), text_.size(), where());
        check_form();
        check_meta();
        check_digests();
        open_shards();
        const fitq_json & tensors = *root_.get("tensors");
        for (const auto & e : tensors.obj) add_record(e.first, e.second);
        for (const auto & r : f_.records_) check_links(r);
        need(scales_.empty() != feature(k_block_fp), "required feature exact_block_float and the records do not agree");
        check_experts();
    }

  private:
    struct st_entry {
        std::string          dtype;
        std::vector<int64_t> shape;
        uint64_t             offset = 0, nbytes = 0;
    };
    // the projections of one expert
    using expert = std::map<std::string, const fitq2_record *>;

    std::string where() const { return join(f_.dir_, k_manifest).u8string(); }
    void        need(bool ok, const std::string & why) const {
        if (!ok) throw error(where() + ": " + why);
    }
    bool feature(const char * name) const {
        return std::find(f_.features_.begin(), f_.features_.end(), name) != f_.features_.end();
    }

    const fitq_json & get(const fitq_json & o, const char * key, fitq_json::kind kind, const std::string & what) const {
        const fitq_json * v = o.get(key);
        need(v != nullptr && v->type == kind, what + ": \"" + key + "\" is missing or of the wrong type");
        return *v;
    }
    std::string str(const fitq_json & o, const char * key, const std::string & what) const {
        return get(o, key, fitq_json::kind::str_v, what).s;
    }
    int64_t integer(const fitq_json & o, const char * key, const std::string & what) const {
        return get(o, key, fitq_json::kind::int_v, what).i;
    }
    void keys(const fitq_json & o, const std::set<std::string> & want, const std::string & what) const {
        bool ok = o.is_obj() && o.obj.size() == want.size();
        for (const auto & e : o.obj) ok = ok && want.count(e.first) != 0;
        need(ok, what + ": its keys are not the ones the format gives");
    }

    void check_form() {
        need(root_.is_obj(), "not a JSON object");
        keys(root_, {"format", "meta", "tensors", "tile_order", "version"}, "manifest");
        need(str(root_, "format", "manifest") == "FITQ" && integer(root_, "version", "manifest") == 2,
             "not a FITQ container of version 2");
        need(str(root_, "tile_order", "manifest") == "input_major", "unknown tile order");
        need(!get(root_, "tensors", fitq_json::kind::obj_v, "manifest").obj.empty(), "no tensors");
        std::string canon;
        canon.reserve(text_.size());
        append_canonical(canon, root_, text_);
        need(canon == text_, "not canonical JSON");
    }

    void check_meta() {
        const fitq_json & m = get(root_, "meta", fitq_json::kind::obj_v, "manifest");
        f_.snapshot_        = str(m, "snapshot", "meta");
        need(f_.snapshot_ == "2.0" || f_.snapshot_ == "2.0-dev", "unknown snapshot " + f_.snapshot_);
        need(m.get("sizes") == nullptr && m.get("stats") == nullptr, "meta: sizes and stats are not allowed");

        const fitq_json & n = get(m, "names", fitq_json::kind::obj_v, "meta");
        keys(n, {"embedding", "experts", "head", "layers"}, "meta.names");
        names_ = {str(n, "embedding", "meta.names"), str(n, "experts", "meta.names"), str(n, "head", "meta.names"),
                  str(n, "layers", "meta.names")};
        need(!names_.embedding.empty() && !names_.experts.empty() && !names_.head.empty() && !names_.layers.empty(),
             "meta.names: empty name");

        const fitq_json * partial = m.get("partial");
        const fitq_json * trim    = m.get("trim");
        need(partial != nullptr, "meta.partial is missing");
        need(allow_partial_ || (partial->is_null() && (trim == nullptr || trim->is_null())), "only a part of a model");

        if (const fitq_json * a = m.get("a8_block_size")) {
            need(a->is_null() || (a->is_int() && a->i >= 16 && is_pow2(a->i)), "meta.a8_block_size");
            f_.a8_block_ = a->is_null() ? 0 : a->i;
        }
        if (const fitq_json * r = m.get("required_features")) {
            need(r->is_arr(), "meta.required_features");
            for (const auto & v : r->arr) {
                need(v.is_str() && (f_.features_.empty() || f_.features_.back() < v.s), "meta.required_features");
                need(v.s == k_ragged || v.s == k_block_fp, "required feature \"" + v.s + "\" is not known to this version");
                f_.features_.push_back(v.s);
            }
        }
        if (const fitq_json * model = m.get("model")) {
            const fitq_json * t = model->get("model_type");
            if (t != nullptr && t->is_str()) f_.model_type_ = t->s;
        }
    }

    void check_digests() {
        const fitq_json & m   = *root_.get("meta");
        const fitq_json & sig = get(m, "signature", fitq_json::kind::str_v, "meta");
        need(sig.s.size() == 64 && sig.raw_end - sig.raw_begin == 66, "meta.signature");
        sha256_state h;
        h.update(text_.data(), sig.raw_begin + 1);
        h.update(std::string(64, '0').data(), 64);
        h.update(text_.data() + sig.raw_end - 1, text_.size() - sig.raw_end + 1);
        need(h.finish_hex() == sig.s, "its signature does not match");

        const fitq_json & sums    = get(m, "tensor_sha256", fitq_json::kind::obj_v, "meta");
        const fitq_json & tensors = *root_.get("tensors");
        need(sums.obj.size() == tensors.obj.size(), "meta.tensor_sha256 names other tensors");
        for (const auto & e : sums.obj) {
            need(tensors.get(e.first) != nullptr && e.second.is_str(), "meta.tensor_sha256 names other tensors");
            f_.tensor_sha256_[e.first] = e.second.s;
        }
        // The digest does not depend on how tensors are spread over files: records without parts and shard, unit as bits.
        std::string pre = "{\"tensor_sha256\":";
        append_canonical(pre, sums, text_);
        pre += ",\"tensors\":";
        append_canonical(pre, tensors, text_, [&](const std::string & name, const fitq_json & rec, std::string & out, bool & first) {
            if (!first) out += ',';
            first = false;
            append_string(out, name);
            out += ':';
            append_canonical(out, rec, text_, [](const std::string & key, const fitq_json & v, std::string & o, bool & f1) {
                static const std::set<std::string> where_it_lies = {"parts", "shard"};
                if (where_it_lies.count(key) != 0) return true;
                if (key != "unit" || !v.is_number()) return false;
                char hex[9];
                std::snprintf(hex, sizeof hex, "%08x", float_bits((float) v.as_double()));
                o += f1 ? "\"unit\":\"" : ",\"unit\":\"";
                o += hex;
                o += '"';
                f1 = false;
                return true;
            });
            return true;
        });
        pre += '}';
        f_.weights_sha256_ = str(m, "weights_sha256", "meta");
        need(fitq_sha256_hex(pre.data(), pre.size()) == f_.weights_sha256_, "meta.weights_sha256 does not match the records");
    }

    std::vector<int64_t> dims(const fitq_json & v, const std::string & what) const {
        std::vector<int64_t> d;
        need(v.is_arr(), what + ": shape");
        for (const auto & e : v.arr) {
            need(e.is_int() && e.i >= 0 && e.i < (1ll << 48), what + ": shape");
            d.push_back(e.i);
        }
        return d;
    }

    void open_shards() {
        const fitq_json & list = get(*root_.get("meta"), "shards", fitq_json::kind::arr_v, "meta");
        for (const auto & s : list.arr) {
            need(s.is_obj(), "meta.shards");
            const std::string file = str(s, "file", "meta.shards");
            const std::string ext  = ".safetensors";
            bool plain = file.size() > ext.size() && file.compare(file.size() - ext.size(), ext.size(), ext) == 0;
            for (const char c : file) plain = plain && (std::isalnum((unsigned char) c) != 0 || c == '_' || c == '.' || c == '-');
            need(plain, "meta.shards: file name \"" + file + "\"");
            const int64_t bytes = integer(s, "bytes", file), data = integer(s, "data_offset", file);

            const fs::path  p = join(f_.dir_, file);
            std::error_code ec;
            const uint64_t  size = fs::file_size(p, ec);
            need(!ec, file + " is missing");
            need(bytes >= 0 && size == (uint64_t) bytes, file + " has " + std::to_string(size) + " bytes, the manifest says " +
                                                             std::to_string(bytes));
            std::ifstream f(p, std::ios::binary);
            uint64_t      n = 0;
            need((bool) f.read((char *) &n, 8) && n <= size && n <= (1ull << 30) && data > 8 && 8 + n == (uint64_t) data &&
                     data % 256 == 0 && (uint64_t) data <= size,
                 file + ": header length");
            std::string head((size_t) n, '\0');
            need((bool) f.read(head.data(), (std::streamsize) n), file + ": header");
            const fitq_json j    = fitq_parse_json(head.data(), head.size(), file);
            const fitq_json * md = j.get("__metadata__");
            need(md != nullptr && md->is_obj() && str(*md, "tile_order", file) == "input_major", file + ": __metadata__");

            std::map<std::string, st_entry> entries;
            for (const auto & e : j.obj) {
                if (e.first == "__metadata__") continue;
                const std::string what = file + ": " + e.first;
                st_entry          t;
                t.dtype                = str(e.second, "dtype", what);
                t.shape                = dims(get(e.second, "shape", fitq_json::kind::arr_v, what), what);
                const auto & o         = get(e.second, "data_offsets", fitq_json::kind::arr_v, what).arr;
                need(o.size() == 2 && o[0].is_int() && o[1].is_int() && o[0].i >= 0 && o[0].i <= o[1].i &&
                         (uint64_t) o[1].i <= size - (uint64_t) data,
                     what + ": data_offsets");
                t.offset   = (uint64_t) data + (uint64_t) o[0].i;
                t.nbytes   = (uint64_t) (o[1].i - o[0].i);
                uint64_t n_bytes = item_size(t.dtype);
                for (const int64_t d : t.shape) {
                    need(d == 0 || n_bytes <= UINT64_MAX / (uint64_t) d, what + ": shape");
                    n_bytes *= (uint64_t) d;
                }
                need(item_size(t.dtype) != 0 && n_bytes == t.nbytes, what + ": its bytes do not fit its shape");
                entries.emplace(e.first, std::move(t));
            }
            f_.shards_.push_back({file, size});
            entries_.push_back(std::move(entries));
        }
        need(!f_.shards_.empty(), "meta.shards is empty");
    }

    void add_part(fitq2_record & r, const fitq_json & parts, const char * part, const std::string & st_name,
                  const std::string & dtype, const std::vector<int64_t> & shape) const {
        need(str(parts, part, r.name) == st_name, r.name + ": part " + part);
        const auto it = entries_[r.shard].find(st_name);
        need(it != entries_[r.shard].end(), st_name + " is not in " + f_.shards_[r.shard].file);
        const st_entry & e = it->second;
        need(e.dtype == dtype && e.shape == shape, st_name + ": type or shape is not what its record says");
        const bool aligned = r.kind != fitq_kind::exact && r.kind != fitq_kind::signs && std::strcmp(part, "out_signs") != 0;
        need(e.offset % 256 == 0 || (!aligned && e.nbytes < 256), st_name + " is not aligned to 256 bytes");
        r.parts.push_back({part, e.offset, e.nbytes});
    }

    void add_record(const std::string & name, const fitq_json & j) {
        need(j.is_obj(), name + ": not an object");
        fitq2_record r;
        r.name                 = name;
        const std::string kind = str(j, "kind", name);
        std::set<std::string> want = {"kind", "layer", "parts", "role", "shape", "shard"};
        if (kind == "packed") {
            r.kind = fitq_kind::packed;
            want.insert({"code", "effort", "rot_in", "rot_out", "sign_in", "tile_order", "unit"});
        } else if (kind == "plain8") {
            r.kind = fitq_kind::plain8;
            want.insert({"rot_in", "rot_out", "sign_in"});
        } else if (kind == "int8row") {
            r.kind = fitq_kind::int8row;
        } else if (kind == "packedrow") {
            r.kind = fitq_kind::packedrow;
            want.insert({"code", "effort", "unit"});
        } else if (kind == "exact") {
            r.kind = fitq_kind::exact;
            want.insert("dtype");
            if (j.get("block_float") != nullptr) want.insert("block_float");
        } else if (kind == "signs") {
            r.kind = fitq_kind::signs;
            want.insert({"block", "n"});
        } else {
            need(false, name + ": unknown kind \"" + kind + "\"");
        }
        keys(j, want, name);
        r.role              = str(j, "role", name);
        r.layer             = integer(j, "layer", name);
        r.shape             = dims(get(j, "shape", fitq_json::kind::arr_v, name), name);
        const int64_t shard = integer(j, "shard", name);
        need(shard >= 0 && (uint64_t) shard < f_.shards_.size(), name + ": shard");
        r.shard = (uint32_t) shard;
        for (const int64_t d : r.shape) need(d > 0, name + ": shape");

        if (want.count("code") != 0) {
            need(fitq2_find_code(str(j, "code", name), r.code), name + ": code \"" + str(j, "code", name) + "\" is not one of FITQ 2.0");
            const fitq_json * u = j.get("unit");
            need(u->is_number() && u->as_double() > 0 && (double) (float) u->as_double() == u->as_double(), name + ": unit");
            r.unit = (float) u->as_double();
        }
        const fitq_json & parts = get(j, "parts", fitq_json::kind::obj_v, name);
        const bool two = r.shape.size() == 2;
        const int64_t n = two ? r.shape[0] : 0, k = two ? r.shape[1] : 0;
        switch (r.kind) {
            case fitq_kind::packed:
            case fitq_kind::plain8:
                need(two && n % 16 == 0 && k % 16 == 0, name + ": shape");
                r.rot_in  = integer(j, "rot_in", name);
                r.rot_out = integer(j, "rot_out", name);
                need(is_pow2(r.rot_in) && k % r.rot_in == 0 && is_pow2(r.rot_out) && n % r.rot_out == 0 &&
                         std::max(r.rot_in, r.rot_out) <= (1 << 30),
                     name + ": rotation");
                if (r.rot_in > 1) r.sign_in = str(j, "sign_in", name);
                else need(j.get("sign_in")->is_null(), name + ": sign_in without a rotation");
                if (r.kind == fitq_kind::packed) {
                    need(str(j, "tile_order", name) == "input_major", name + ": tile_order");
                    add_part(r, parts, "streams", name + ".streams", "U32", {k / 16, n / 16, k_codes[r.code].W});
                } else {
                    add_part(r, parts, "u8", name + ".q", "U8", r.shape);
                }
                add_part(r, parts, "s_row", name + ".s_row", "F32", {n});
                if (r.rot_out > 1) add_part(r, parts, "out_signs", name + ".out_signs", "U32", {(n + 31) / 32});
                break;
            case fitq_kind::int8row:
            case fitq_kind::packedrow:
                need(two, name + ": shape");
                if (r.kind == fitq_kind::int8row) {
                    add_part(r, parts, "u8", name + ".q", "U8", r.shape);
                } else {
                    const uint64_t w = fitq2_row_words(r.code, k);
                    need(w != 0, name + ": a row of " + std::to_string(k) + " values does not fit its code");
                    add_part(r, parts, "streams", name + ".streams", "U32", {n, (int64_t) w});
                }
                add_part(r, parts, "scale", name + ".scales", "F16", {n});
                break;
            case fitq_kind::signs:
                r.sign_block = integer(j, "block", name);
                need(r.shape.size() == 1 && r.shape[0] == integer(j, "n", name) && is_pow2(r.sign_block) &&
                         r.shape[0] % r.sign_block == 0,
                     name + ": n or block");
                add_part(r, parts, "bits", name + ".signs", "U32", {(r.shape[0] + 31) / 32});
                break;
            default:
                r.dtype = str(j, "dtype", name);
                add_part(r, parts, "data", name, r.dtype, r.shape);
                if (const fitq_json * b = j.get("block_float")) add_block_float(r, *b);
        }
        need(parts.obj.size() == r.parts.size(), name + ": parts");
        f_.index_[name] = f_.records_.size();
        f_.records_.push_back(std::move(r));
    }

    void add_block_float(fitq2_record & r, const fitq_json & b) const {
        keys(b, {"block", "format", "scale"}, r.name + ": block_float");
        r.block_format = str(b, "format", r.name);
        r.block_scale  = str(b, "scale", r.name);
        const bool fp8 = r.block_format == "fp8" && (r.dtype == "F8_E4M3" || r.dtype == "F8_E5M2");
        const bool fp4 = r.block_format == "fp4" && (r.dtype == "I8" || r.dtype == "U8");
        const auto d   = dims(get(b, "block", fitq_json::kind::arr_v, r.name), r.name);
        need((fp8 || fp4) && r.shape.size() == 2 && d.size() == 2 && d[0] > 0 && d[1] > 0, r.name + ": block_float");
        r.block_rows = d[0];
        r.block_cols = d[1];
    }

    // What a record says about other records.
    void check_links(const fitq2_record & r) {
        if (!r.sign_in.empty()) {
            const fitq2_record * s = f_.record(r.sign_in);
            need(s != nullptr && s->kind == fitq_kind::signs && s->shape[0] == r.shape[1] && s->sign_block == r.rot_in,
                 r.name + ": its input signs \"" + r.sign_in + "\"");
        }
        if (!r.block_scale.empty()) {
            const int64_t k = r.shape[1] * (r.block_format == "fp4" ? 2 : 1);
            const int64_t n_scales = ((r.shape[0] - 1) / r.block_rows + 1) * ((k - 1) / r.block_cols + 1);
            const fitq2_record * s = f_.record(r.block_scale);
            static const std::set<std::string> types = {"F8_E8M0", "U8", "F32", "F16", "BF16"};
            need(s != nullptr && s->kind == fitq_kind::exact && s->block_scale.empty() && types.count(s->dtype) != 0 &&
                     s->role == r.role && s->layer == r.layer && s->nbytes() == (uint64_t) n_scales * item_size(s->dtype),
                 r.name + ": its scale \"" + r.block_scale + "\"");
            need(scales_.insert(r.block_scale).second, r.block_scale + ": the scale of two weights");
        }
    }

    // Experts of one layer have one width, unless the checkpoint says otherwise and how.
    void check_experts() {
        std::map<std::string, std::map<int64_t, expert>> layers;
        for (const auto & r : f_.records_) {
            expert_name e;
            if ((r.kind == fitq_kind::packed || r.kind == fitq_kind::plain8) && parse_expert(r.name, names_, e)) {
                layers[e.layer][e.expert][e.proj] = &r;
            }
        }
        const fitq_json * info = root_.get("meta")->get(k_ragged);
        need((info != nullptr) == feature(k_ragged), std::string(k_ragged) + ": the feature and its summary go together");
        const fitq_json * listed = nullptr;
        if (info != nullptr) {
            keys(*info, {"align_blocks", "block", "layers"}, k_ragged);
            need(integer(*info, "block", k_ragged) == 128 && integer(*info, "align_blocks", k_ragged) == 1,
                 std::string(k_ragged) + ": only blocks of 128 in steps of 1 are defined");
            need(f_.a8_block_ == 0 || f_.a8_block_ == 128, std::string(k_ragged) + ": meta.a8_block_size");
            listed = &get(*info, "layers", fitq_json::kind::obj_v, k_ragged);
            need(!listed->obj.empty(), std::string(k_ragged) + ": no layers");
            for (const auto & e : listed->obj) need(layers.count(e.first) != 0, "layer " + e.first + ": listed, but it has no experts");
        }
        for (const auto & [layer, experts] : layers) {
            const fitq_json * s = listed != nullptr ? listed->get(layer) : nullptr;
            check_layer(layer, experts, s);
        }
    }

    void check_layer(const std::string & layer, const std::map<int64_t, expert> & experts, const fitq_json * summary) const {
        const std::string what = "layer " + layer;
        std::vector<int64_t> width;
        for (const auto & [id, parts] : experts) {
            const auto down = parts.find("down");
            need(down != parts.end(), what + " expert " + std::to_string(id) + " has no down matrix");
            const int64_t d = down->second->shape[0], i = down->second->shape[1];
            for (const auto & [proj, r] : parts) {
                const bool fused = proj == "gate_up" && r->shape[0] == 2 * i;
                need(proj == "down" || (r->shape[1] == d && (r->shape[0] == i || fused)), r->name + ": not as wide as its down matrix");
            }
            width.push_back(i);
        }
        if (summary == nullptr) {
            need(std::adjacent_find(width.begin(), width.end(), std::not_equal_to<>()) == width.end(),
                 what + ": experts of different widths, and the checkpoint does not declare " + k_ragged);
            return;
        }
        const int64_t full   = integer(*summary, "full_blocks", what);
        const auto &  blocks = get(*summary, "blocks", fitq_json::kind::arr_v, what).arr;
        need(blocks.size() == experts.size() && experts.rbegin()->first == (int64_t) blocks.size() - 1,
             what + ": the summary counts other experts");
        bool narrower = false;
        for (const auto & [id, parts] : experts) {
            const fitq_json & b = blocks[(size_t) id];
            need(b.is_int() && b.i >= 1 && b.i <= full, what + ": blocks");
            need(width[(size_t) id] == 128 * b.i, what + " expert " + std::to_string(id) + ": " + std::to_string(width[(size_t) id]) +
                                                      " neurons, the summary says " + std::to_string(b.i) + " blocks of 128");
            narrower = narrower || b.i < full;
            for (const auto & [proj, r] : parts) {
                need((proj == "down" ? r->rot_in : r->rot_out) == 128, r->name + ": rotation of a layer with narrower experts");
            }
        }
        need(narrower, what + ": listed, but no expert is narrower");
    }

    fitq2_folder &                               f_;
    bool                                         allow_partial_;
    std::string                                  text_;
    fitq_json                                    root_;
    fitq_names                                   names_;
    std::vector<std::map<std::string, st_entry>> entries_;
    std::set<std::string>                        scales_;
};

fitq2_folder fitq2_folder::open(const std::string & path, bool allow_partial) {
    fitq2_folder f;
    if (!fitq2_resolve_folder(path, f.dir_)) {
        throw error(path + ": no " + k_manifest);
    }
    fitq2_opener(f, allow_partial).run();
    return f;
}

const fitq2_record * fitq2_folder::record(const std::string & name) const {
    const auto it = index_.find(name);
    return it == index_.end() ? nullptr : &records_[it->second];
}

// =================================================================================================================
// Values

std::vector<uint8_t> fitq2_folder::read_part(const fitq2_record & rec, const std::string & part_name) const {
    const fitq2_part * p = rec.part(part_name);
    if (p == nullptr) {
        throw error(rec.name + ": no part \"" + part_name + "\"");
    }
    const fs::path       file = join(dir_, shards_.at(rec.shard).file);
    std::ifstream        f(file, std::ios::binary);
    std::vector<uint8_t> b((size_t) p->nbytes);
    if (!f.seekg((std::streamoff) p->offset) || !f.read((char *) b.data(), (std::streamsize) b.size())) {
        throw error(file.u8string() + ": cannot read " + rec.name);
    }
    return b;
}

std::vector<float> fitq2_folder::decode(const fitq2_record & rec, bool rotated) const {
    const bool matrix = rec.kind == fitq_kind::packed || rec.kind == fitq_kind::plain8;
    const bool table  = rec.kind == fitq_kind::int8row || rec.kind == fitq_kind::packedrow;
    if (!matrix && !table && rec.block_scale.empty()) {
        throw error(rec.name + ": nothing to decode, its bytes are its values");
    }
    const int64_t n = rec.shape[0], k = rec.shape[1] * (rec.block_format == "fp4" ? 2 : 1);

    if (!rec.block_scale.empty()) {
        const fitq2_record & srec  = *record(rec.block_scale);
        const auto           data  = read_part(rec, "data");
        const auto           scale = read_part(srec, "data");
        const int64_t        per_row = (k - 1) / rec.block_cols + 1;
        std::vector<float>   out((size_t) (n * k));
        for (int64_t r = 0; r < n; ++r) {
            for (int64_t c = 0; c < k; ++c) {
                const float s = block_scale_at(srec.dtype, scale, (size_t) (r / rec.block_rows * per_row + c / rec.block_cols));
                float       e = 0.0f;
                if (rec.block_format == "fp4") e = e2m1((uint32_t) data[(size_t) (r * (k / 2) + c / 2)] >> (c % 2 == 0 ? 0 : 4));
                else e = rec.dtype == "F8_E4M3" ? e4m3_to_fp32(data[(size_t) (r * k + c)]) : e5m2(data[(size_t) (r * k + c)]);
                const float v = e * s;
                if (!std::isfinite(v)) throw error(rec.name + ": a value or its scale is not finite");
                out[(size_t) (r * k + c)] = v;
            }
        }
        return out;
    }

    // code values, row by row
    std::vector<uint8_t> q;
    if (rec.kind == fitq_kind::plain8 || rec.kind == fitq_kind::int8row) {
        q = read_part(rec, "u8");
    } else {
        const auto            bytes = read_part(rec, "streams");
        std::vector<uint32_t> w(bytes.size() / 4);
        std::memcpy(w.data(), bytes.data(), bytes.size());
        q.resize((size_t) (n * k));
        if (matrix) {
            const size_t words = (size_t) k_codes[rec.code].W;
            uint8_t      tile[256];
            for (int64_t c = 0; c < k / 16; ++c) {
                for (int64_t s = 0; s < n / 16; ++s) {
                    fitq2_decode_ring_u8(rec.code, w.data() + (size_t) (c * (n / 16) + s) * words, 256, tile);
                    for (int64_t r = 0; r < 16; ++r) std::memcpy(q.data() + (16 * s + r) * k + 16 * c, tile + 16 * r, 16);
                }
            }
        } else {
            const size_t row = (size_t) fitq2_row_words(rec.code, k);
            for (int64_t r = 0; r < n; ++r) {
                const uint32_t * p = w.data() + (size_t) r * row;
                for (int64_t c = 0; c < k; c += 256) {
                    const auto vals = (int32_t) std::min<int64_t>(256, k - c);
                    if (!fitq2_check_pad_bits(rec.code, p, vals)) throw error(rec.name + ": unused bits are set");
                    fitq2_decode_ring_u8(rec.code, p, vals, q.data() + r * k + c);
                    p += k_codes[rec.code].W;
                }
            }
        }
    }

    const auto         scales = read_part(rec, matrix ? "s_row" : "scale");
    const bool         bytes8 = rec.code == FITQ2_PLAIN8;
    const float        centre = bytes8 ? 128.0f : k_codes[rec.code].centre;
    std::vector<float> out((size_t) (n * k));
    for (int64_t r = 0; r < n; ++r) {
        const float s = matrix ? pod_at<float>(scales, (size_t) r) : fp16_to_fp32(pod_at<uint16_t>(scales, (size_t) r));
        for (int64_t c = 0; c < k; ++c) {
            const float v = (float) q[(size_t) (r * k + c)] - centre;
            out[(size_t) (r * k + c)] = bytes8 ? s * v : (v * rec.unit) * s;
        }
    }
    if (rotated || (rec.rot_in == 1 && rec.rot_out == 1)) return out;

    // W = S_out H_out W~ H_in S_in in FP64, rounded once
    const auto signs_of = [&](const fitq2_record & r, const char * part) {
        const auto            b = read_part(r, part);
        std::vector<uint32_t> w(b.size() / 4);
        std::memcpy(w.data(), b.data(), b.size());
        return w;
    };
    std::vector<double> w(out.begin(), out.end());
    if (rec.rot_in > 1) {
        const auto signs = signs_of(*record(rec.sign_in), "bits");
        for (int64_t r = 0; r < n; ++r) {
            fitq_fwht_f64(w.data() + r * k, k, (int32_t) rec.rot_in);
            fitq_apply_signs_f64(w.data() + r * k, k, signs.data());
        }
    }
    if (rec.rot_out > 1) {
        const auto          signs = signs_of(rec, "out_signs");
        std::vector<double> col((size_t) n);
        for (int64_t c = 0; c < k; ++c) {
            for (int64_t r = 0; r < n; ++r) col[(size_t) r] = w[(size_t) (r * k + c)];
            fitq_fwht_f64(col.data(), n, (int32_t) rec.rot_out);
            fitq_apply_signs_f64(col.data(), n, signs.data());
            for (int64_t r = 0; r < n; ++r) w[(size_t) (r * k + c)] = col[(size_t) r];
        }
    }
    for (size_t i = 0; i < w.size(); ++i) out[i] = (float) w[i];
    return out;
}

void fitq2_folder::verify() const {
    for (const auto & r : records_) {
        // the hash runs over the parts in the order of their names
        std::vector<const fitq2_part *> order;
        for (const auto & p : r.parts) order.push_back(&p);
        std::sort(order.begin(), order.end(), [](const auto * a, const auto * b) { return a->name < b->name; });
        sha256_state h;
        for (const auto * p : order) {
            const auto b = read_part(r, p->name);
            h.update(b.data(), b.size());
            bool ok = true;
            if (p->name == "s_row") {
                for (size_t i = 0; i < b.size() / 4; ++i) ok = ok && std::isnormal(pod_at<float>(b, i));
            } else if (p->name == "scale") {
                for (size_t i = 0; i < b.size() / 2; ++i) {
                    const uint32_t mag = pod_at<uint16_t>(b, i) & 0x7FFFu;
                    ok = ok && mag != 0 && mag < 0x7C00u;
                }
            } else if (p->name == "bits" || p->name == "out_signs") {
                const int64_t used = r.shape[0] % 32;
                ok = used == 0 || (pod_at<uint32_t>(b, b.size() / 4 - 1) >> used) == 0;
            }
            if (!ok) throw error(r.name + ": a value of \"" + p->name + "\" is not allowed");
        }
        if (h.finish_hex() != tensor_sha256_.at(r.name)) {
            throw error(r.name + ": its bytes do not match the manifest");
        }
    }
}

}  // namespace q4
