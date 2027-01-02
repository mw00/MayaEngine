// Project Maya - Maya-Core
// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/fitq2.md
//
// FITQ 2.0: the container (a safetensors folder with fitq_manifest.json) and the exact values of its weights.
// Reading and checking only: no engine path runs these weights yet. FITQ 1.0 (model.fitq) is q4_fitq.h.

#pragma once

#include "q4_fitq.h"

#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace q4 {

// How a step's hashed state becomes coarse values.
enum class fitq2_family : uint8_t { lin16, tern16, u4x8, q2, q3, q4 };

struct fitq2_code_info {
    const char * name;
    fitq2_family family;
    int32_t      V;          // values per step
    int32_t      L;          // bits of the state window
    int32_t      kS_c;       // coarse bits per step
    int32_t      fine_bits;  // uncoded bits per value
    uint32_t     sc;         // value = sc * coarse + delta * fine
    uint32_t     delta;
    int32_t      W;          // u32 words of a 16x16 tile
    float        centre;
};

constexpr int8_t FITQ2_PLAIN8  = -1;
constexpr int8_t FITQ2_N_CODES = 15;  // fq0p5 .. fq6, in order of their rate

const fitq2_code_info * fitq2_code_spec(int8_t code);  // nullptr for plain8 and out of range
bool                    fitq2_find_code(const std::string & name, int8_t & out_code);
// u32 words of a ring of n_vals values, and of a packedrow table's row; 0 when the code cannot hold that width.
uint32_t fitq2_ring_words(int8_t code, int32_t n_vals);
uint64_t fitq2_row_words(int8_t code, int64_t d);
// Whether a ring's unused bits are zero, as the format requires.
bool     fitq2_check_pad_bits(int8_t code, const uint32_t * words, int32_t n_vals);
// A ring (256 values: a tile, row by row) -> unsigned code values.
void     fitq2_decode_ring_u8(int8_t code, const uint32_t * words, int32_t n_vals, uint8_t * out_q);

struct fitq2_part {
    std::string name;  // streams, u8, s_row, out_signs, scale, data, bits
    uint64_t    offset = 0;  // in the shard's file
    uint64_t    nbytes = 0;
};

struct fitq2_record {
    std::string             name;
    std::string             role;
    fitq_kind               kind    = fitq_kind::unknown;
    int64_t                 layer   = -1;
    std::vector<int64_t>    shape;
    int8_t                  code    = FITQ2_PLAIN8;
    float                   unit    = 1.0f;
    int64_t                 rot_in  = 1;
    int64_t                 rot_out = 1;
    std::string             sign_in;   // the signs record of the input side, empty without rotation
    std::string             dtype;     // exact records
    int64_t                 sign_block = 1;
    // exact records with one scale per block: fp8 / fp4, rows and columns of a block, the scale's record
    std::string             block_format;
    int64_t                 block_rows = 1;
    int64_t                 block_cols = 1;
    std::string             block_scale;
    uint32_t                shard = 0;
    std::vector<fitq2_part> parts;

    const fitq2_part * part(const std::string & part_name) const;
    uint64_t           nbytes() const;
};

struct fitq2_shard {
    std::string file;
    uint64_t    bytes = 0;
};

// Whether the path is a folder with fitq_manifest.json, or that file. Nothing else is looked at.
bool fitq2_resolve_folder(const std::string & path, std::string & out_dir);

class fitq2_folder {
  public:
    // Checks the manifest (form, signature, digest, every record) and the shards' headers; throws q4::error naming what
    // is wrong. Weights are not read.
    static fitq2_folder open(const std::string & path, bool allow_partial = false);

    const std::string &               dir() const { return dir_; }
    const std::string &               snapshot() const { return snapshot_; }
    const std::string &               model_type() const { return model_type_; }
    const std::string &               weights_sha256() const { return weights_sha256_; }
    int64_t                           a8_block() const { return a8_block_; }  // 0: one activation scale per row
    const std::vector<std::string> &  required_features() const { return features_; }
    const std::vector<fitq2_shard> &  shards() const { return shards_; }
    const std::vector<fitq2_record> & records() const { return records_; }
    const fitq2_record *              record(const std::string & name) const;

    std::vector<uint8_t> read_part(const fitq2_record & rec, const std::string & part_name) const;
    // A record's values as FP32, row by row: matrices in the original basis (`rotated`: as stored), tables and
    // block-scaled weights. Exact records without a block scale and signs have read_part.
    std::vector<float>   decode(const fitq2_record & rec, bool rotated = false) const;
    // Reads every weight: hashes, row scales, unused sign bits.
    void                 verify() const;

  private:
    std::string                        dir_, snapshot_, model_type_, weights_sha256_;
    int64_t                            a8_block_ = 128;
    std::vector<std::string>           features_;
    std::vector<fitq2_shard>           shards_;
    std::vector<fitq2_record>          records_;
    std::map<std::string, size_t>      index_;
    std::map<std::string, std::string> tensor_sha256_;

    friend class fitq2_opener;
};

}  // namespace q4
