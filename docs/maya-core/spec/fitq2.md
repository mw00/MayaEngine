<!-- SPDX-License-Identifier: Apache-2.0 -->
# FITQ 2.0 weights for Maya-Core

## Scope and status

`maya-core/q4_fitq2.h` opens FITQ 2.0 checkpoints, checks them and gives the exact values of their weights. `--inspect` uses it to describe a folder. No engine path runs these weights: there are no CPU lane, GPU kernels or model loader for them. FITQ 1.0 (`model.fitq`, [FITQ.md](../FITQ.md)) is a different container with other codes and is unchanged.

The format is defined by `FORMAT.md` of <https://github.com/Morrowmake/fitq>. This page restates what the reader relies on.

## Folder

A checkpoint is a folder of safetensors shards with `fitq_manifest.json`. The manifest is canonical ASCII JSON: sorted keys, no spaces. Its top level is `format` ("FITQ"), `version` (2), `tile_order` ("input_major"), `meta` and `tensors`.

The reader opens a folder in this order and refuses it at the first thing that is wrong, naming it:

1. **Form.** The text equals its own canonical form. Numbers keep their spelling, so a number written in an unusual way is not noticed here.
2. **Meta.** Snapshot 2.0 or 2.0-dev. The four names are there. `partial` and `trim` are empty. The activation block is null or a power of two of at least 16, and 128 when absent. Every required feature is one of the two below.
3. **Digests.** `signature` is the SHA-256 of the manifest with the signature's own digits set to zero. `weights_sha256` covers the records without their `parts` and `shard`, with `unit` as eight hexadecimal digits of its binary32 word, together with the tensors' hashes.
4. **Shards.** Name, size and header length are as the manifest says, and every entry's bytes fit its type, its shape and the file.
5. **Records.** Keys, shapes, rotations and parts are those of the kind, each part is in the named shard with the expected type and shape, and references to other records hold.
6. **Experts.** See below.

`verify()` also reads the weights: the hash of every tensor, row scales that are normal numbers, and sign bits past the end that are zero.

| Kind | Parts | Values |
| --- | --- | --- |
| `packed` | `streams`, `s_row` (FP32), `out_signs` if rotated | `((q - centre) * unit) * s_row` in the rotated basis |
| `plain8` | `u8`, `s_row` (FP32), `out_signs` if rotated | `s_row * (u - 128)` in the rotated basis |
| `packedrow` | `streams`, `scale` (FP16) | as `packed` with the row's scale, no rotation |
| `int8row` | `u8`, `scale` (FP16) | `scale * (u - 128)`, no rotation |
| `exact` | `data` | its bytes |
| `signs` | `bits` | one bit a column, lowest first, 1 = negative |

Products are binary32, from left to right as written. The original basis is `S_out H_out W H_in S_in`, where `H` is the normalized Hadamard transform in blocks of `rot_out` or `rot_in` and `S` the signs. It is computed in binary64 and rounded once.

## Codes

A tile is 16 x 16 values, row by row. On disk tiles lie input first: all strips of the first 16 columns, then the next 16. A tile is a ring of `256 / V` steps. Its coarse bits come first, the highest bit of a word first. The fine bits follow.

The state of step `t` is the `L` bits that end with the step's own `kS` bits, going round the ring. It is multiplied, modulo 2^32, by two constants that depend on `t mod 4`, giving words A and B. The family says how four values come out of them, a byte each:

| Family | Values |
| --- | --- |
| lin16 | A shifted by twice the quad's number, two bits a byte |
| tern16 | the same after `A - ((A >> 1) & 0x55555555)`, which maps the pairs 0, 1, 2, 3 to 0, 1, 1, 2 |
| u4x8 | the low nibbles of A, then its high nibbles |
| q2 | the two nibbles of each byte added, of A, then of B |
| q3 | the two nibbles of A and the low one of B added |
| q4 | both nibbles of A and of B added |

| Code | Family | V | L | kS | Fine bits | value = | Words a tile | Centre |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| fq0p5 | lin16 | 16 | 32 | 8 | 0 | c | 4 | 1.5 |
| fq0p75 | tern16 | 16 | 32 | 12 | 0 | c | 6 | 1 |
| fq1 | u4x8 | 8 | 32 | 8 | 0 | c | 8 | 7.5 |
| fq1p25 | q2 | 8 | 32 | 10 | 0 | c | 10 | 15 |
| fq1p5 | q2 | 8 | 32 | 12 | 0 | c | 12 | 15 |
| fq1p75 | q2 | 4 | 32 | 7 | 0 | c | 14 | 15 |
| fq2 | q3 | 4 | 32 | 8 | 0 | c | 16 | 22.5 |
| fq2p5 | q3 | 4 | 32 | 10 | 0 | c | 20 | 22.5 |
| fq3 | q2 | 4 | 32 | 8 | 1 | c + 8f | 24 | 19 |
| fq3p5 | q2 | 4 | 24 | 6 | 2 | c + 4f | 28 | 21 |
| fq4 | q3 | 4 | 32 | 8 | 2 | c + 4f | 32 | 28.5 |
| fq4p5 | q3 | 4 | 32 | 10 | 2 | c + 4f | 36 | 28.5 |
| fq5 | q3 | 4 | 32 | 8 | 3 | 4c + 7f | 40 | 114.5 |
| fq5p5 | q3 | 4 | 24 | 6 | 4 | 3c + 4f | 44 | 97.5 |
| fq6 | q4 | 4 | 32 | 8 | 4 | 3c + 4f | 48 | 120 |

fq3p5, fq4 and fq5 decode as t3p5, t4 and t5 of FITQ 1.0. The names t2 to t6 are not allowed in a 2.0 file.

Each of a step's four values has its fine bits in one byte lane of the words. A word holds eight, four or two steps for one, two or four bits. For three bits, three words hold eight steps: the first six in bits 0 to 5 of the lanes, and the last two in the lanes' bits 6 and 7 of the three words, taken in order.

A `packedrow` row has one ring for each 256 values and a shorter one for the rest. The width is a multiple of 32, and of 64 for V = 16. The short ring needs a number of steps divisible by four and at least `L` coarse bits. Unused low bits of its last coarse word are zero.

## Required features

- **`exact_block_float`.** An `exact` record with `block_float` holds FP8 (E4M3, E5M2) or FP4 (E2M1, two a byte, the left one in the low nibble) elements. Another `exact` record has one scale for each block of rows and columns, as F32, F16, BF16 or a byte `b` that means `2^(b - 127)`. The value is the element times the scale.
- **`ragged_expert_intermediate`.** Experts may keep fewer than the layer's intermediate neurons, in blocks of 128. `meta` lists the blocks of each expert in every such layer, and the reader compares that with the shapes. Without the feature, experts of different widths in one layer are refused.

## Tests

`tests/maya-core/test_fitq2.cpp` compares the decoder with digests made by the format's Python reader, writes a small folder and reads it back, and checks that damaged ones are refused. Set `MAYA_FITQ2_VECTORS` to the `vectors_v2` folder of a FITQ checkout to run the format's own conformance vectors too.
