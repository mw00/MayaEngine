// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// gpu/q4k_gemv_p4.h - Pascal (sm_6x) Q8_0 GEMV for decode, bit for bit q4k_gemvf_direct_q8_r2's result.
//
// Pascal fetches 32 bytes from L2 for a plain global load of 4, so the 34-byte blocks are read as whole 16-byte vectors
// into shared memory, and the quantised activations through L1 (__ldg). A warp computes a row, a lane one block of a
// round of 32. q4k_gemvf_direct_q8_r2's lane l owns the blocks 2l and 2l + 1 of each round; here the odd lane computes
// its block's term and hands it to the even lane, which adds both in the same order.
//
// For n_in a multiple of 512, and the matrix and its rows on 16-byte boundaries: the launcher checks.

#pragma once

#include "q4k_gemvf.h"

constexpr int q4k_gemv_p4_nt = 128;  // 4 rows

template <int P, int TC>
Q4_DEV void q4k_gemv_p4_q8(const q4_item & it, const q4a_mm & a, int bx0) {
    const int       w = it.tid() >> 5, lane = it.tid() & 31, odd = lane & 1;
    const int       r = 4 * ((int) it.bx() - bx0) + w, n = a.w.n_in, nb = n >> 5;
    const uint8_t * base = q4d_expert(a.w, 0);
    if (base == nullptr || r >= a.w.n_out) {
        return;
    }
    const uint8_t * row = base + (uint64_t) r * a.w.row_bytes;
    __shared__ uint32_t s_w[4][272];  // 32 blocks a row: 68 vectors
    uint4 * const          dst = reinterpret_cast<uint4 *>(s_w[w]);
    const uint32_t * const src = s_w[w] + (lane >> 1) * 17 + odd * 8;

    const float * x[TC];
    float         acc[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        x[t]   = a.x + (int64_t) q4k_mm_col(a, t < a.T ? t : 0) * a.ldx;
        acc[t] = 0.0f;
    }
    for (int b0 = 0; b0 < nb; b0 += 32) {
        const uint4 * v  = reinterpret_cast<const uint4 *>(row + (uint64_t) b0 * 34u);
        const int     nv = nb - b0 >= 32 ? 68 : 34;  // a round of 32 blocks, or a last one of 16
        Q4_UNROLL
        for (int k = 0; k < 96; k += 32) {
            if (k + lane < nv) {
                dst[k + lane] = __ldg(v + k + lane);
            }
        }
        __syncwarp();
        const int u = b0 + lane;
        if (u < nb) {
            uint32_t c[9];
            Q4_UNROLL
            for (int m = 0; m < 9; ++m) {
                c[m] = src[m];
            }
            const float sc = q4_f16_to_f32((uint16_t) (odd != 0 ? c[0] >> 16 : c[0] & 0xffffu));
            Q4_UNROLL
            for (int m = 0; m < 8; ++m) {
                c[m] = odd != 0 ? c[m + 1] : ((c[m] >> 16) | (c[m + 1] << 16));
            }
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                if (t < a.T) {
                    const uint4 * q = reinterpret_cast<const uint4 *>(x[t]) + 2 * P * u;
                    const float   d = __ldg(x[t] + P * (n >> 2) + u);
                    int           dot = 0;
                    Q4_UNROLL
                    for (int p = 0; p < P; ++p) {  // the high codes, then the low ones
                        const uint4 q0 = __ldg(q + 2 * p), q1 = __ldg(q + 2 * p + 1);
                        int         s = 0;
                        s   = q4_dp4a((int) c[0], (int) q0.x, s);
                        s   = q4_dp4a((int) c[1], (int) q0.y, s);
                        s   = q4_dp4a((int) c[2], (int) q0.z, s);
                        s   = q4_dp4a((int) c[3], (int) q0.w, s);
                        s   = q4_dp4a((int) c[4], (int) q1.x, s);
                        s   = q4_dp4a((int) c[5], (int) q1.y, s);
                        s   = q4_dp4a((int) c[6], (int) q1.z, s);
                        s   = q4_dp4a((int) c[7], (int) q1.w, s);
                        dot = 254 * dot + s;
                    }
                    const float f  = sc * (float) dot;
                    const float d1 = __shfl_xor_sync(nb - b0 >= 32 ? 0xffffffffu : 0xffffu, d, 1);
                    const float f1 = __shfl_xor_sync(nb - b0 >= 32 ? 0xffffffffu : 0xffffu, f, 1);
                    acc[t] = q4_fma(d, f, acc[t]);
                    acc[t] = q4_fma(d1, f1, acc[t]);  // (of use in the even lanes)
                }
            }
        }
        __syncwarp();
    }
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        if (t < a.T) {
            float v = acc[t];
            Q4_UNROLL
            for (int o = 16; o > 1; o >>= 1) {
                v = v + q4_shfl_xor(it, v, o);
            }
            if (lane == 0) {
                q4k_mm_store<q4::T_Q8_0>(a, r, t, v);
            }
        }
    }
}
