// Project Maya - Maya-Core
// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/fitq2.md
//
// FITQ 2.0: the decoder of the 15 codes, a small folder written here and read back, what must be refused, and what
// --inspect says. With MAYA_FITQ2_VECTORS=<fitq checkout>/vectors_v2 also the format's own conformance vectors.

#include "q4_fitq2.h"
#include "q4_gguf.h"
#include "q4_quant.h"
#include "src/exec/inspect.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <map>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

int g_checks = 0, g_fails = 0;

void check(bool ok, const std::string & what) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        std::cerr << "FAIL " << what << "\n";
    }
}

// The call must throw, with `want` in the message.
void refused(const std::string & what, const std::string & want, const std::function<void()> & fn) {
    std::string got = "nothing thrown";
    try {
        fn();
    } catch (const std::exception & e) {
        got = e.what();
        if (got.find(want) != std::string::npos) return check(true, what);
    }
    check(false, what + ": expected \"" + want + "\", got \"" + got + "\"");
}

struct xorshift {
    uint32_t s;
    uint32_t next() {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        return s;
    }
};

using bytes = std::vector<uint8_t>;

template <typename T>
bytes raw(const std::vector<T> & v) {
    bytes b(v.size() * sizeof(T));
    std::memcpy(b.data(), v.data(), b.size());
    return b;
}

std::string sha(const bytes & b) { return q4::fitq_sha256_hex(b.data(), b.size()); }

std::string slurp(const fs::path & p) {
    std::ifstream f(p, std::ios::binary);
    return {std::istreambuf_iterator<char>(f), {}};
}
void spill(const fs::path & p, const std::string & s) { std::ofstream(p, std::ios::binary).write(s.data(), (std::streamsize) s.size()); }

// ---------------------------------------------------------------------------------------------------------------------

void test_codes() {
    // first 16 digits of the SHA-256 of eight decoded tiles, from the format's Python reader (reader2)
    const char * golden[q4::FITQ2_N_CODES] = {
        "3f126a9fe66b8616", "44afa322f545dc57", "624420f046ee7c85", "f91e862688e80722", "0b11753e770b2978",
        "e9f83bab08c7683d", "e51e1c1aa9572bfc", "c9b41db6d6a40b4c", "8eadd75d0d81763e", "c2703cbaf5e95c02",
        "0f0d28c49b22a3e0", "35407621b8a9c9fd", "7a9f99311752b420", "05f324bf32cf62c8", "243a9f96a43bc528",
    };
    for (int8_t c = 0; c < q4::FITQ2_N_CODES; ++c) {
        const auto * info = q4::fitq2_code_spec(c);
        int8_t       back = -1;
        check(q4::fitq2_find_code(info->name, back) && back == c, std::string(info->name) + ": name");
        check(q4::fitq2_ring_words(c, 256) == (uint32_t) info->W, std::string(info->name) + ": words of a tile");
        xorshift              rng{0x1234567u + (uint32_t) c};
        std::vector<uint32_t> w((size_t) (8 * info->W));
        for (auto & x : w) x = rng.next();
        bytes q(8 * 256);
        for (int i = 0; i < 8; ++i) q4::fitq2_decode_ring_u8(c, w.data() + i * info->W, 256, q.data() + 256 * i);
        check(sha(q).substr(0, 16) == golden[c], std::string(info->name) + ": decoded tiles");
    }
    int8_t c = -1;
    check(!q4::fitq2_find_code("t4", c), "a 1.0 name is not a 2.0 code");
    // fq3p5, fq4 and fq5 are 1.0's t3p5, t4 and t5: the same words give the same values
    const std::pair<const char *, int8_t> same[] = {{"fq3p5", q4::FITQ_T3P5}, {"fq4", q4::FITQ_T4}, {"fq5", q4::FITQ_T5}};
    for (const auto & [name, old] : same) {
        q4::fitq2_find_code(name, c);
        xorshift rng{77};
        uint32_t w[48];
        for (auto & x : w) x = rng.next();
        uint8_t a[256], b[256];
        q4::fitq2_decode_ring_u8(c, w, 256, a);
        q4::fitq_decode_tile_u8(old, w, b);
        check(std::memcmp(a, b, 256) == 0, std::string(name) + " against FITQ 1.0");
    }
    q4::fitq2_find_code("fq0p5", c);
    check(q4::fitq2_row_words(c, 96) == 0 && q4::fitq2_row_words(c, 64) == 1, "fq0p5: row widths");
    q4::fitq2_find_code("fq5", c);
    check(q4::fitq2_row_words(c, 272) == 0 && q4::fitq2_row_words(c, 288) == 40 + 2 + 3, "fq5: row widths");
    // 32 values of fq1p75: eight steps of seven bits, so the low eight bits of the second word are unused
    uint32_t ring[2] = {0xFFFFFFFFu, 0xFFFFFF00u};
    q4::fitq2_find_code("fq1p75", c);
    check(q4::fitq2_ring_words(c, 32) == 2 && q4::fitq2_check_pad_bits(c, ring, 32), "fq1p75: clear pad bits");
    ring[1] |= 1u;
    check(!q4::fitq2_check_pad_bits(c, ring, 32), "fq1p75: a pad bit that is set");
}

// ---------------------------------------------------------------------------------------------------------------------
// A folder of one shard. Members are kept sorted, so the JSON is canonical.

using members = std::map<std::string, std::string>;  // key -> JSON text

std::string quoted(const std::string & s) { return "\"" + s + "\""; }
std::string object(const members & m) {
    std::string s = "{";
    for (const auto & e : m) s += (s.size() > 1 ? "," : "") + quoted(e.first) + ":" + e.second;
    return s + "}";
}

struct folder_writer {
    struct part { std::string key, st_name, dtype, shape; bytes data; };
    struct tensor { members rec; std::string unit_hex; std::vector<part> parts; };
    std::map<std::string, tensor> tensors;
    members                       meta = {
        {"a8_block_size", "128"}, {"partial", "null"}, {"snapshot", quoted("2.0")},
        {"model", object({{"model_type", quoted("toy")}})},
        {"names", object({{"embedding", quoted("embed")}, {"experts", quoted("mlp.experts")}, {"head", quoted("head")}, {"layers", quoted("layers.")}})}};

    tensor & add(const std::string & name, const std::string & kind, const std::string & shape) {
        tensor & t = tensors[name];
        t.rec = {{"kind", quoted(kind)}, {"layer", "0"}, {"role", quoted("attn")}, {"shape", shape}, {"shard", "0"}};
        return t;
    }
    void add_signs(const std::string & name, int n, int block, std::vector<uint32_t> w) {
        tensor & t = add(name, "signs", "[" + std::to_string(n) + "]");
        t.rec["n"] = std::to_string(n);
        t.rec["block"] = std::to_string(block);
        t.parts = {{"bits", name + ".signs", "U32", "[" + std::to_string(w.size()) + "]", raw(w)}};
    }
    void add_matrix(const std::string & name, const std::string & code, int n, int k, int rot_in, int rot_out,
                    const std::string & sign_in, xorshift & rng) {
        int8_t c = -1;
        q4::fitq2_find_code(code, c);
        const int N = n / 16, K = k / 16, W = q4::fitq2_code_spec(c)->W;
        std::vector<uint32_t> w((size_t) (N * K * W)), out((size_t) ((n + 31) / 32));
        std::vector<float>    s((size_t) n);
        for (auto & x : w) x = rng.next();
        for (auto & x : out) x = rng.next();
        if (n % 32 != 0) out.back() &= 0xFFFFu;
        for (auto & x : s) x = 0.5f + (float) (rng.next() % 1000) * 0.001f;
        tensor & t = add(name, "packed", "[" + std::to_string(n) + "," + std::to_string(k) + "]");
        t.rec.insert({{"code", quoted(code)}, {"effort", quoted("1x")}, {"rot_in", std::to_string(rot_in)},
                      {"rot_out", std::to_string(rot_out)}, {"sign_in", sign_in.empty() ? "null" : quoted(sign_in)},
                      {"tile_order", quoted("input_major")}, {"unit", "0.125"}});
        t.unit_hex = "3e000000";
        t.parts = {{"streams", name + ".streams", "U32", "[" + std::to_string(K) + "," + std::to_string(N) + "," + std::to_string(W) + "]", raw(w)},
                   {"s_row", name + ".s_row", "F32", "[" + std::to_string(n) + "]", raw(s)}};
        if (rot_out > 1) t.parts.push_back({"out_signs", name + ".out_signs", "U32", "[" + std::to_string(out.size()) + "]", raw(out)});
    }

    void write(const fs::path & dir) const {
        fs::create_directories(dir);
        members     head = {{"__metadata__", object({{"format", quoted("fitq")}, {"tile_order", quoted("input_major")}})}};
        members     sums, recs, logical;
        std::string data;
        for (const auto & [name, t] : tensors) {
            members                parts;
            std::map<std::string, bytes> by_key;
            for (const auto & p : t.parts) {
                data.resize((data.size() + 255) / 256 * 256, '\0');
                const size_t at = data.size();
                data.append((const char *) p.data.data(), p.data.size());
                head[p.st_name] = object({{"dtype", quoted(p.dtype)}, {"shape", p.shape},
                                          {"data_offsets", "[" + std::to_string(at) + "," + std::to_string(data.size()) + "]"}});
                parts[p.key]  = quoted(p.st_name);
                by_key[p.key] = p.data;
            }
            bytes all;
            for (const auto & e : by_key) all.insert(all.end(), e.second.begin(), e.second.end());
            sums[name]    = quoted(sha(all));
            members rec   = t.rec;
            rec["parts"]  = object(parts);
            recs[name]    = object(rec);
            rec           = t.rec;
            rec.erase("shard");
            if (!t.unit_hex.empty()) rec["unit"] = quoted(t.unit_hex);
            logical[name] = object(rec);
        }
        std::string h = object(head);
        h.resize((h.size() + 8 + 255) / 256 * 256 - 8, ' ');
        const uint64_t n = h.size();
        const std::string shard = std::string((const char *) &n, 8) + h + data;
        spill(dir / "model.safetensors", shard);

        members m = meta;
        m["shards"] = "[" + object({{"bytes", std::to_string(shard.size())}, {"data_offset", std::to_string(8 + n)},
                                    {"file", quoted("model.safetensors")}}) + "]";
        m["tensor_sha256"]  = object(sums);
        const std::string pre = object({{"tensor_sha256", object(sums)}, {"tensors", object(logical)}});
        m["weights_sha256"] = quoted(q4::fitq_sha256_hex(pre.data(), pre.size()));
        m["signature"]      = quoted(std::string(64, '0'));
        write_manifest(dir, object({{"format", quoted("FITQ")}, {"meta", object(m)}, {"tensors", object(recs)},
                                    {"tile_order", quoted("input_major")}, {"version", "2"}}));
    }
    // signs a manifest whose signature is 64 zeros
    static void write_manifest(const fs::path & dir, std::string text) {
        const size_t at = text.find("\"signature\":\"") + 13;
        text.replace(at, 64, q4::fitq_sha256_hex(text.data(), text.size()));
        spill(dir / "fitq_manifest.json", text);
    }
};

folder_writer toy() {
    folder_writer f;
    xorshift      rng{4711};
    f.add_signs("in", 32, 16, {0xA5C3F00Fu});
    f.add_matrix("layers.0.a.weight", "fq4p5", 48, 32, 16, 16, "in", rng);
    f.add_matrix("layers.0.b.weight", "fq6", 16, 32, 1, 1, "", rng);

    auto & p = f.add("layers.0.c.weight", "plain8", "[16,16]");
    p.rec.insert({{"rot_in", "1"}, {"rot_out", "1"}, {"sign_in", "null"}});
    bytes u(256);
    for (size_t i = 0; i < u.size(); ++i) u[i] = (uint8_t) i;
    p.parts = {{"u8", "layers.0.c.weight.q", "U8", "[16,16]", u},
               {"s_row", "layers.0.c.weight.s_row", "F32", "[16]", raw(std::vector<float>(16, 0.25f))}};

    // FP4 elements, two a byte, one exponent byte for two rows and four columns; the last row's block is partial
    auto & w = f.add("layers.0.d.weight", "exact", "[3,4]");
    w.rec.insert({{"dtype", quoted("U8")}, {"block_float", object({{"block", "[2,4]"}, {"format", quoted("fp4")}, {"scale", quoted("layers.0.d.scale")}})}});
    w.parts = {{"data", "layers.0.d.weight", "U8", "[3,4]", {0x21, 0x43, 0x65, 0x87, 0xA9, 0xCB, 0xED, 0x0F, 0x10, 0x32, 0x54, 0x76}}};
    auto & s = f.add("layers.0.d.scale", "exact", "[2,2]");
    s.rec["dtype"] = quoted("F8_E8M0");
    s.parts = {{"data", "layers.0.d.scale", "F8_E8M0", "[2,2]", {127, 128, 126, 129}}};
    f.meta["required_features"] = "[" + quoted("exact_block_float") + "]";
    return f;
}

void edit(const fs::path & dir, const std::string & from, const std::string & to) {
    std::string t = slurp(dir / "fitq_manifest.json");
    const size_t at = t.find(from);
    check(at != std::string::npos, "test edit: " + from);
    if (at != std::string::npos) t.replace(at, from.size(), to);
    const size_t sig = t.find("\"signature\":\"") + 13;
    folder_writer::write_manifest(dir, t.replace(sig, 64, std::string(64, '0')));
}

void test_folder(const fs::path & tmp) {
    const fs::path dir = tmp / "good";
    toy().write(dir);
    const auto f = q4::fitq2_folder::open(dir.string());
    f.verify();
    check(f.records().size() == 6 && f.model_type() == "toy" && f.a8_block() == 128, "folder: what it says about itself");

    // the matrix by definition: every element of W = S_out H_out W~ H_in S_in as a plain sum
    const auto & a   = *f.record("layers.0.a.weight");
    const auto   rot = f.decode(a, true), w = f.decode(a);
    const auto   so  = f.read_part(a, "out_signs");
    const auto   h   = [](int i, int j) {
        int n = 0;
        for (int b = i & j; b != 0; b &= b - 1) ++n;
        return (n & 1) != 0 ? -0.25 : 0.25;  // Hadamard of 16, divided by its root
    };
    double worst = 0, largest = 0;
    for (int r = 0; r < 48; ++r) {
        for (int c = 0; c < 32; ++c) {
            double v = 0;
            for (int i = 0; i < 16; ++i)
                for (int j = 0; j < 16; ++j) v += h(r % 16, i) * (double) rot[(size_t) ((r / 16 * 16 + i) * 32 + c / 16 * 16 + j)] * h(j, c % 16);
            if (((0xA5C3F00Fu >> c) & 1u) != 0) v = -v;
            if (((so[(size_t) (r / 8)] >> (r % 8)) & 1u) != 0) v = -v;
            worst   = std::max(worst, std::fabs(v - (double) w[(size_t) (r * 32 + c)]));
            largest = std::max(largest, std::fabs(v));
        }
    }
    check(largest > 0 && worst <= largest * 1e-6, "rotated matrix in the original basis");

    // tiles lie input first: tile (strip 2, column 1) of [48, 32] is number 1 * 3 + 2
    int8_t code = -1;
    q4::fitq2_find_code("fq4p5", code);
    const auto st = f.read_part(a, "streams"), sr = f.read_part(a, "s_row");
    uint32_t   tw[36];
    uint8_t    q[256];
    float      scale = 0;
    std::memcpy(tw, st.data() + 5 * 144, 144);
    std::memcpy(&scale, sr.data() + 4 * (32 + 7), 4);
    q4::fitq2_decode_ring_u8(code, tw, 256, q);
    check(rot[(size_t) ((32 + 7) * 32 + 16 + 3)] == (((float) q[7 * 16 + 3] - 28.5f) * 0.125f) * scale, "tile order and row scale");

    const auto c = f.decode(*f.record("layers.0.c.weight"));
    check(c[0] == -32.0f && c[128] == 0.0f && c[255] == 31.75f, "plain8 values");
    const auto d = f.decode(*f.record("layers.0.d.weight"));
    check(d.size() == 24 && d[0] == 0.5f && d[1] == 1.0f && d[4] == 2 * 3.0f && d[7] == 2 * -0.0f && std::signbit(d[7]) &&
              d[8] == -0.5f && d[16] == 0.0f && d[17] == 0.25f && d[23] == 4 * 6.0f, "FP4 values with a scale per block");
    refused("signs have no values to decode", "nothing to decode", [&] { f.decode(*f.record("in")); });

    // what --inspect says, and what a start says
    const auto r = maya::exec::inspect_model(dir.string());
    check(r.format == "fitq2" && r.architecture == "toy" && !r.module.matched && r.files.size() == 1, "inspect: the format");
    check(r.tensor_types.count("fq4p5") == 1 && r.tensor_types.count("plain8") == 1 && r.metadata.at("fitq.version") == "2.0", "inspect: the codes");
    check(r.module.error.find("not run them") != std::string::npos, "inspect: that it does not run");
    refused("model path", "FITQ 2.0 weights", [&] { maya::exec::resolve_model_input_path(dir.string()); });
}

void test_refused(const fs::path & tmp) {
    const auto open = [](const fs::path & d) { return [d] { q4::fitq2_folder::open(d.string()); }; };
    int        n = 0;
    const auto edited = [&](const std::string & want, const std::string & from, const std::string & to) {
        const fs::path d = tmp / ("bad" + std::to_string(++n));
        toy().write(d);
        edit(d, from, to);
        refused("edit to " + to, want, open(d));
    };
    edited("not canonical", "\"version\":2", "\"version\": 2");
    edited("duplicate key", "\"version\":2", "\"version\":2,\"version\":2");
    edited("version 2", "\"version\":2", "\"version\":3");
    edited("only a part", "\"partial\":null", "\"partial\":{\"layers\":[0]}");
    edited("not known to this version", "[\"exact_block_float\"]", "[\"exact_block_float\",\"new_thing\"]");
    edited("weights_sha256", "\"rot_out\":16", "\"rot_out\":8");
    edited("weights_sha256", "\"unit\":0.125", "\"unit\":0.25");
    edited("a8_block_size", "\"a8_block_size\":128", "\"a8_block_size\":100");

    const auto changed = [&](const std::string & want, const std::function<void(folder_writer &)> & fn) {
        const fs::path d = tmp / ("bad" + std::to_string(++n));
        auto           f = toy();
        fn(f);
        f.write(d);
        refused("folder " + std::to_string(n), want, open(d));
    };
    changed("not one of FITQ 2.0", [](folder_writer & f) { f.tensors["layers.0.b.weight"].rec["code"] = "\"t6\""; });
    changed("type or shape", [](folder_writer & f) { f.tensors["layers.0.b.weight"].rec["code"] = "\"fq5\""; });
    changed("input signs", [](folder_writer & f) { f.tensors["in"].rec["block"] = "8"; });
    changed("rotation", [](folder_writer & f) { f.tensors["layers.0.a.weight"].rec["rot_out"] = "32"; });
    changed("do not agree", [](folder_writer & f) { f.meta.erase("required_features"); });
    changed("its scale", [](folder_writer & f) { f.tensors["layers.0.d.scale"].rec["role"] = "\"other\""; });
    changed("keys", [](folder_writer & f) { f.tensors["in"].rec["extra"] = "1"; });

    // experts of 256 and 128 neurons: refused as they are, accepted with the summary that fits
    const auto experts = [](folder_writer & f, const std::string & blocks) {
        xorshift rng{99};
        f.add_signs("e.in", 16, 16, {0x00000F0Fu});
        for (int e = 0; e < 2; ++e) {
            const int         width = e == 0 ? 256 : 128;
            const std::string id    = std::to_string(e);
            f.add_signs("e.down." + id, width, 128, std::vector<uint32_t>((size_t) (width / 32), 0x12345678u));
            f.add_matrix("layers.3.mlp.experts." + id + ".gate_up", "fq2", 2 * width, 16, 16, 128, "e.in", rng);
            f.add_matrix("layers.3.mlp.experts." + id + ".down", "fq3", 16, width, 128, 1, "e.down." + id, rng);
        }
        if (blocks.empty()) return;
        f.meta["required_features"] = "[\"exact_block_float\",\"ragged_expert_intermediate\"]";
        f.meta["ragged_expert_intermediate"] = "{\"align_blocks\":1,\"block\":128,\"layers\":{\"3\":{\"blocks\":" + blocks + ",\"full_blocks\":2}}}";
    };
    changed("different widths", [&](folder_writer & f) { experts(f, ""); });
    changed("the summary says 2", [&](folder_writer & f) { experts(f, "[2,2]"); });
    changed("counts other experts", [&](folder_writer & f) { experts(f, "[2]"); });
    {
        auto f = toy();
        experts(f, "[2,1]");
        f.write(tmp / "ragged");
        q4::fitq2_folder::open((tmp / "ragged").string()).verify();
        check(true, "experts of declared widths");
    }

    // files
    const fs::path d = tmp / "files";
    toy().write(d);
    std::string text = slurp(d / "fitq_manifest.json"), shard = slurp(d / "model.safetensors");
    const size_t sig = text.find("\"signature\":\"") + 13;
    text[sig] = text[sig] == '0' ? '1' : '0';
    spill(d / "fitq_manifest.json", text);
    refused("signature", "signature", open(d));
    toy().write(d);
    shard.back() = (char) (shard.back() ^ 1);
    spill(d / "model.safetensors", shard);
    refused("a flipped bit", "do not match the manifest", [&] { q4::fitq2_folder::open(d.string()).verify(); });
    spill(d / "model.safetensors", shard.substr(0, shard.size() - 1));
    refused("a short shard", "the manifest says", open(d));
    fs::remove(d / "model.safetensors");
    refused("no shard", "is missing", open(d));
}

// ---------------------------------------------------------------------------------------------------------------------
// The format's own vectors

bytes float_bytes(const std::vector<float> & v) { return raw(v); }

void test_vectors(const fs::path & dir) {
    const std::string    text = slurp(dir / "EXPECTED.json");
    const q4::fitq_json  want = q4::fitq_parse_json(text.data(), text.size(), "EXPECTED.json");
    int                  exact = 0, close = 0;
    for (const auto & file : want.get("files")->obj) {
        const auto f = q4::fitq2_folder::open((dir / file.first).string());
        f.verify();
        check(f.weights_sha256() == file.second.get("weights_sha256")->s, file.first + ": weights_sha256");
        for (const auto & t : file.second.get("tensors")->obj) {
            const std::string what = file.first + " " + t.first;
            const auto *      rec  = f.record(t.first);
            check(rec != nullptr, what);
            if (rec == nullptr) continue;
            const auto sum = [&](const char * key) { const auto * v = t.second.get(key); return v != nullptr ? v->s : std::string(); };
            if (!sum("rotated_f32_sha256").empty()) {
                check(sha(float_bytes(f.decode(*rec, true))) == sum("rotated_f32_sha256"), what + ": rotated");
                const auto got = f.decode(*rec);
                if (sha(float_bytes(got)) == sum("orig_f32_sha256")) {
                    ++exact;
                    continue;
                }
                // the format allows 2^-22 of the row's largest value; here against the first 16 values it lists
                ++close;
                float top = 0;
                for (int64_t i = 0; i < rec->shape[1]; ++i) top = std::max(top, std::fabs(got[(size_t) i]));
                const auto & ref = t.second.get("first16_orig")->arr;
                for (size_t i = 0; i < ref.size(); ++i) check(std::fabs(ref[i].as_double() - (double) got[i]) <= (double) top * 0x1p-22, what + ": original");
            } else if (!sum("values_f32_sha256").empty()) {
                check(sha(float_bytes(f.decode(*rec))) == sum("values_f32_sha256"), what + ": values");
            } else if (!sum("raw_sha256").empty()) {
                check(sha(f.read_part(*rec, "data")) == sum("raw_sha256"), what + ": bytes");
            }
        }
    }
    for (const auto & r : want.get("refused")->obj) {
        refused(r.first, r.first.find("align_blocks") != std::string::npos ? "steps of 1" : "", [&] { q4::fitq2_folder::open((dir / r.first).string()); });
    }
    std::cout << "test_fitq2: vectors: " << exact << " matrices bit for bit in the original basis, " << close << " within 2^-22\n";
}

}  // namespace

int main() {
    const fs::path  tmp = fs::temp_directory_path() / "maya_test_fitq2";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);
    try {
        test_codes();
        test_folder(tmp);
        test_refused(tmp);
        if (const char * v = std::getenv("MAYA_FITQ2_VECTORS")) test_vectors(fs::path(v));
        else std::cout << "test_fitq2: the format's vectors NOT tested (MAYA_FITQ2_VECTORS is not set)\n";
    } catch (const std::exception & e) {
        check(false, std::string("unexpected: ") + e.what());
    }
    fs::remove_all(tmp, ec);
    std::cout << "test_fitq2: " << g_checks << " checks, " << g_fails << " failures\n";
    return g_fails == 0 ? 0 : 1;
}
