// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Spec: docs/maya-core/GPU_DESIGN.md 4.3
// Project Maya - Maya-Core
//
// gpu/q4k_gemm_p4.h - Pascal (sm_6x) tiled GEMM for prompts, bit for bit q4k_gemm<256, TYPE>'s result.
//
// q4k_gemm computes an output as 16 chains of fused multiply-adds: chain l takes the 32-value segments l, l + 16, ...
// of the dot product in order, and q4_sum16 adds the 16 chains pairwise (distance 8, 4, 2, 1). There a lane holds one
// chain of 4 x 4 outputs, and each group of 4 rows is decoded again for every 4 columns. Here a thread owns RM x PN
// whole outputs of a 16 RM x 16 PN tile and walks the segments chain after chain. The chains are visited in the order
// in which the pairwise sum consumes them (0, 8, 4, 12, 2, ...), so four partial sums an output hold the tree: the same
// operations on the same values in the same order. Each weight is decoded once a tile.
//
// The tile's rows and columns are staged in shared memory K values at a time (16, or 32: a segment), in two buffers: a thread reads slice
// i + 1 into registers before it computes slice i, so there is one barrier a slice.
//
// For n_in a multiple of 32, >= 512 (segments of 32 values), and x and ldx on 16-byte boundaries: the launcher checks.

#pragma once

#include "q4k_gemm.h"

constexpr int q4k_gemm_p4_nt = 256;

// The chain that the pairwise sum consumes i-th: i's four bits reversed.
Q4_HD int q4k_gemm_p4_chain(int i) {
    return ((i & 1) << 3) | ((i & 2) << 1) | ((i & 4) >> 1) | ((i & 8) >> 3);
}

// The decoders: q4d<TYPE>::run's values, read with cached 16-bit loads (Pascal does not cache plain global loads in L1)
// and, for IQ3_S, with the grid in shared memory. Rows start at even addresses (the types' blocks have even sizes).
Q4_DEV uint32_t q4k_gemm_p4_u16(const uint8_t * p) {
    return (uint32_t) __ldg(reinterpret_cast<const uint16_t *>(p));
}

template <uint32_t TYPE> struct q4k_gemm_p4_dec;

template <> struct q4k_gemm_p4_dec<q4::T_BF16> {
    static constexpr int TAB = 0;  // words of shared memory for a table
    template <int N> static Q4_DEV void run(const uint8_t * row, int i, const uint32_t *, float (&v)[N]) {
        Q4_UNROLL
        for (int j = 0; j < N; ++j) {
            v[j] = q4_as_f32(q4k_gemm_p4_u16(row + 2 * (i + j)) << 16);
        }
    }
};

template <> struct q4k_gemm_p4_dec<q4::T_Q8_0> {
    static constexpr int TAB = 0;
    template <int N> static Q4_DEV void run(const uint8_t * row, int i, const uint32_t *, float (&v)[N]) {
        static_assert(N % 2 == 0, "q4k_gemm_p4: pairs of codes");
        const uint8_t * b = row + (uint64_t) (i >> 5) * 34u;
        const float     d = q4d_f16(q4k_gemm_p4_u16(b));
        Q4_UNROLL
        for (int j = 0; j < N; j += 2) {
            const uint32_t c = q4k_gemm_p4_u16(b + 2 + (i & 31) + j);
            v[j]     = (float) (int) (int8_t) (c & 255u) * d;
            v[j + 1] = (float) (int) (int8_t) (c >> 8) * d;
        }
    }
};

template <> struct q4k_gemm_p4_dec<q4::T_IQ3_S> {
    static constexpr int TAB = 512;
    template <int N> static Q4_DEV void run(const uint8_t * row, int i, const uint32_t * tab, float (&v)[N]) {
        static_assert(N == 4 || N == 8, "q4k_gemm_p4: one grid entry or two");
        const uint8_t * b  = row + (uint64_t) (i >> 8) * 110u;
        const int       o  = i & 255, t = o >> 5, l = (o >> 3) & 3;  // sub-block, and 8 values of it
        const uint32_t  sc = ((uint32_t) __ldg(b + 106 + (t >> 1)) >> (4 * (t & 1))) & 15u;
        const float     db = q4d_f16(q4k_gemm_p4_u16(b)) * (float) (int) (1u + 2u * sc);
        const uint32_t  hb = __ldg(b + 66 + t), sg = __ldg(b + 74 + 4 * t + l), q = q4k_gemm_p4_u16(b + 2 + 8 * t + 2 * l);
        Q4_UNROLL
        for (int k = 0; k < N; k += 4) {
            const int      h    = ((o >> 2) & 1) + (k >> 2);
            const uint32_t grid = tab[((q >> (8 * h)) & 255u) | ((hb << (8 - 2 * l - h)) & 256u)];
            Q4_UNROLL
            for (int j = 0; j < 4; ++j) {
                v[k + j] = db * q4d_byte(grid, j) * q4d_sign(sg, 4 * h + j);
            }
        }
    }
};

template <uint32_t TYPE, int RM, int PN, int K> constexpr size_t q4k_gemm_p4_lds() {
    return (size_t) 2 * 16 * (RM + PN) * (K + 1) * sizeof(float) + q4k_gemm_p4_dec<TYPE>::TAB * sizeof(uint32_t);
}

// Ungrouped: block (x, y) is rows 16 RM x .., columns 16 PN y ... Grouped (a.tiles): block y is tile y / (64 / 16 PN)
// and its columns; only the tiles with min_c <= columns <= max_c are computed.
template <uint32_t TYPE, int RM, int PN, int K>
Q4_DEV void q4k_gemm_p4(const q4_item & it, unsigned char * lds, const q4a_mm & a, int min_c, int max_c) {
    using D = q4k_gemm_p4_dec<TYPE>;
    constexpr int SW = K + 1;  // one float of padding a row against bank conflicts
    constexpr int BM = 16 * RM, BN = 16 * PN;
    constexpr int WN = BM * K / q4k_gemm_p4_nt;  // values a thread stages a slice
    constexpr int XN = BN * K / q4k_gemm_p4_nt < 4 ? 4 : BN * K / q4k_gemm_p4_nt;  // (4: some threads stage none)
    static_assert(WN >= 1 && XN >= 4 && XN % 4 == 0 && K % WN == 0 && K % XN == 0, "q4k_gemm_p4: tile shape");
    const int tid = it.tid(), tx = tid & 15, ty = tid >> 4;
    const int row0 = (int) it.bx() * BM, n = a.w.n_in, n_out = a.w.n_out, nseg = n >> 5;
    int       e_id = 0, c0 = (int) it.by() * BN, nc = a.T - c0;
    if (a.tiles != nullptr) {
        constexpr int per = BN < 64 ? 64 / BN : 1;  // blocks a tile (PN > 4 is never grouped)
        const int     ti  = (int) it.by() / per, nb = (int) it.by() % per;
        if (ti >= a.n_tiles) {
            return;
        }
        e_id           = a.tiles[3 * ti + 0];
        const int col0 = a.tiles[3 * ti + 1], ncol = a.tiles[3 * ti + 2];
        if (e_id < 0 || a.max_experts <= 0 || e_id >= a.max_experts || col0 < 0 || col0 >= a.T || ncol <= 0 ||
            ncol > 64 || (int64_t) col0 + (int64_t) ncol > (int64_t) a.T || ncol < min_c || ncol > max_c) {
            return;
        }
        c0 = col0 + nb * BN;
        nc = ncol - nb * BN;
    }
    nc = nc < BN ? nc : BN;
    const uint8_t * base = q4d_expert(a.w, e_id);
    if (nc <= 0 || base == nullptr) {
        return;
    }
    float * const sw = reinterpret_cast<float *>(lds);
    float * const sx = sw + 2 * BM * SW;
    uint32_t * const tab = reinterpret_cast<uint32_t *>(sx + 2 * BN * SW);
    if constexpr (D::TAB != 0) {
        for (int j = tid; j < D::TAB; j += q4k_gemm_p4_nt) {
            tab[j] = mq::grids.threeRows512[j];
        }
        q4_sync(it);
    }

    // what this thread stages: WN weights of one row and XN activations of one column
    const int       w_r = tid / (K / WN), w_o = (tid % (K / WN)) * WN;
    const int       x_c = tid / (K / XN), x_o = (tid % (K / XN)) * XN;
    const uint8_t * row = row0 + w_r < n_out ? base + (uint64_t) (row0 + w_r) * a.w.row_bytes : nullptr;
    const float *   xc  = nullptr;
    if (x_c < nc) {
        const int c = a.cols != nullptr ? a.cols[c0 + x_c] : c0 + x_c, lim = a.max_slots > 0 ? a.max_slots : a.T;
        if (a.tiles == nullptr || (c >= 0 && c < lim)) {
            xc = a.x + (int64_t) c * a.ldx;
        }
    }
    float rw[WN], rx[XN];
    auto  fetch = [&](int e) {  // the slice of values e .. e + K - 1
        if (row != nullptr) {
            D::template run<WN>(row, e + w_o, tab, rw);
        } else {
            Q4_UNROLL
            for (int j = 0; j < WN; ++j) {
                rw[j] = 0.0f;
            }
        }
        Q4_UNROLL
        for (int j = 0; j < XN; j += 4) {
            const float4 v = xc != nullptr ? *reinterpret_cast<const float4 *>(xc + e + x_o + j)
                                           : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            rx[j] = v.x, rx[j + 1] = v.y, rx[j + 2] = v.z, rx[j + 3] = v.w;
        }
    };
    auto store = [&](int buf) {
        Q4_UNROLL
        for (int j = 0; j < WN; ++j) {
            sw[(buf * BM + w_r) * SW + w_o + j] = rw[j];
        }
        Q4_UNROLL
        for (int j = 0; j < XN; ++j) {
            if (x_c < BN) {
                sx[(buf * BN + x_c) * SW + x_o + j] = rx[j];
            }
        }
    };

    const bool busy = ty * PN < nc;  // this thread has a column to compute (it stages for the others either way)
    float acc[RM][PN];
    float part[4][RM][PN];  // the pairwise sum's pending halves, touched once a chain
    int   buf = 0;
    fetch(0);
    store(0);
    q4_sync(it);
    for (int i = 0; i < 16; ++i) {
        const int l = q4k_gemm_p4_chain(i);
        Q4_UNROLL
        for (int r = 0; r < RM; ++r) {
            Q4_UNROLL
            for (int c = 0; c < PN; ++c) {
                acc[r][c] = 0.0f;
            }
        }
        for (int s = l; s < nseg; s += 16) {
            for (int h = 0; h < 32; h += K) {
                int next = -1;  // the slice after this one
                if (h + K < 32) {
                    next = s * 32 + h + K;
                } else if (s + 16 < nseg) {
                    next = (s + 16) * 32;
                } else if (i < 15) {
                    next = q4k_gemm_p4_chain(i + 1) * 32;
                }
                if (next >= 0) {
                    fetch(next);
                }
                if (busy) {
                    Q4_UNROLL
                    for (int k = 0; k < K; ++k) {
                        float wv[RM], xv[PN];
                        Q4_UNROLL
                        for (int r = 0; r < RM; ++r) {
                            wv[r] = sw[(buf * BM + tx + 16 * r) * SW + k];
                        }
                        Q4_UNROLL
                        for (int c = 0; c < PN; ++c) {
                            xv[c] = sx[(buf * BN + ty * PN + c) * SW + k];
                        }
                        Q4_UNROLL
                        for (int r = 0; r < RM; ++r) {
                            Q4_UNROLL
                            for (int c = 0; c < PN; ++c) {
                                acc[r][c] = q4_fma(wv[r], xv[c], acc[r][c]);
                            }
                        }
                    }
                }
                buf ^= 1;
                if (next >= 0) {
                    store(buf);
                }
                q4_sync(it);
            }
        }
        // add the finished chain to the pairwise sum: a binary counter of pending halves
        int lev = 0;
        for (int b = i; (b & 1) != 0; b >>= 1, ++lev) {
            Q4_UNROLL
            for (int r = 0; r < RM; ++r) {
                Q4_UNROLL
                for (int c = 0; c < PN; ++c) {
                    acc[r][c] = part[lev][r][c] + acc[r][c];
                }
            }
        }
        if (i < 15) {
            Q4_UNROLL
            for (int r = 0; r < RM; ++r) {
                Q4_UNROLL
                for (int c = 0; c < PN; ++c) {
                    part[lev][r][c] = acc[r][c];
                }
            }
        }
    }
    Q4_UNROLL
    for (int c = 0; c < PN; ++c) {
        if (ty * PN + c < nc) {
            Q4_UNROLL
            for (int r = 0; r < RM; ++r) {
                if (row0 + tx + 16 * r < n_out) {
                    q4k_mm_store<TYPE>(a, row0 + tx + 16 * r, c0 + ty * PN + c, acc[r][c]);
                }
            }
        }
    }
}
