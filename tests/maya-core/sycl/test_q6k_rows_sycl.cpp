// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/test-runner.md
// Exercise both SG16 kernels without a model or a process-wide setting change.
#include "sycl/q4_sycl.h"

#if Q4_SYCL_SG == 16
#include "sycl/q4s_dec_mm.cpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

// The standalone launcher also declares telemetry for other weight types.
// Reaching any such paired launch is a dispatch error for this test.
void q4s_note_paired_mm_launch(uint32_t) {
    throw std::logic_error("unexpected non-Q6_K launch");
}

namespace {
struct buffers {
    sycl::queue & q;
    std::vector<void *> ptrs;
    template <class T> T * alloc(size_t count) {
        T * p = sycl::malloc_device<T>(count, q);
        if (!p) throw std::bad_alloc();
        ptrs.push_back(p);
        return p;
    }
    ~buffers() {
        q.wait();
        for (auto * p : ptrs) sycl::free(p, q);
    }
};

void compare(sycl::queue & q, int k, int rows, int offset, int epi, int tokens, int n, bool mixed = false) {
    buffers mem{q, {}};
    std::mt19937 rng(173 + k + rows + offset + epi);
    const int ldx = k + 3, ldy = rows + 8;
    const size_t rb = size_t(k / 256) * 210;
    const size_t span = size_t(tokens) * ldy;
    std::vector<uint8_t> weights(offset + n * rows * rb);
    for (auto & v : weights) v = uint8_t(rng());
    for (size_t j = offset + 209; j < weights.size(); j += 210) {
        weights[j] = uint8_t((rng() & 128) | (rng() % 46));  // finite half scales
    }
    std::vector<float> x(1 + tokens * ldx);
    for (auto & v : x) v = float(int(rng() % 2001) - 1000) * .001f;
    auto * w = mem.alloc<uint8_t>(weights.size());
    auto * dx = mem.alloc<float>(x.size());
    auto * dy = mem.alloc<float>(n * 2 * span);
    q.memcpy(w, weights.data(), weights.size());
    q.memcpy(dx, x.data(), x.size() * sizeof(float));
    q4a_mm a[3]{};
    for (int j = 0; j < n; ++j) {
        auto & m = a[j];
        m.T = tokens;
        m.x = dx + 1;  // no float4 alignment guarantee
        m.ldx = ldx;
        m.w.type = q4::T_Q6_K;
        m.w.n_in = k;
        m.w.n_out = rows - int(mixed && j == n - 1);
        m.w.data = w + offset + j * rows * rb;
        m.w.row_bytes = rb;
        m.y = dy + 2 * j * span + 1;
        m.ldy = m.ldy2 = ldy;
        m.epi = epi;
        m.alpha = -0.75f;
        m.col_scale = dx;
        m.n_lo = rows / 2;
        if (epi == q4_epi_scale_silu_lo) m.y2 = m.y + span;
        const bool expected = tokens == 1 && offset % 2 == 0 && m.w.n_out % 4 == 0;
        if (q6_four_rows::fits(m) != expected) throw std::runtime_error("unexpected Q6_K dispatch");
        auto bad = m;
        bad.cols = reinterpret_cast<const int32_t *>(dx);
        if (q6_four_rows::fits(bad)) throw std::runtime_error("indexed Q6_K accepted");
        bad = m;
        bad.w.expert_stride = rb * rows;
        if (q6_four_rows::fits(bad)) throw std::runtime_error("strided expert accepted");
    }

    std::vector<float> ref(n * 2 * span), got(ref.size());
    const size_t bytes = ref.size() * sizeof(float);
    q.memset(dy, 0xff, bytes);
    for (int j = 0; j < n; ++j) {
        const size_t grid = (a[j].w.n_out + 7) / 8;
        if (tokens == 1) launch_dec_q6k_sg16<8, 1>(q, a[j], grid);
        else launch_dec_q6k_sg16<8, 2>(q, a[j], grid);
    }
    q.memcpy(ref.data(), dy, bytes).wait_and_throw();
    for (int j = 0; j < n; ++j) {
        for (int t = 0; t < tokens; ++t) {
            for (int r = 0; r < a[j].w.n_out; ++r) {
                const int p = a[j].y2 && r >= a[j].n_lo ? int(span) + r - a[j].n_lo : r;
                if (!std::isfinite(ref[2 * j * span + t * ldy + 1 + p]))
                    throw std::runtime_error("missing or non-finite reference");
            }
        }
    }
    auto check = [&] {
        q.memcpy(got.data(), dy, bytes).wait_and_throw();
        if (std::memcmp(ref.data(), got.data(), bytes)) throw std::runtime_error("Q6_K output or guard mismatch");
    };
    if (std::all_of(a, a + n, q6_four_rows::fits)) {
        q.memset(dy, 0xff, bytes);
        for (int j = 0; j < n; ++j) q6_four_rows::launch(q, a[j]);
        check();
    }
    q.memset(dy, 0xff, bytes);
    if (n == 1) q4s_dec_mm(q, a[0]);
    else q4s_dec_mm_multi(q, a, n);
    check();
}
} // namespace
#endif

int main() {
#if Q4_SYCL_SG == 16
    if (sycl::device::get_devices().empty()) return 77;
    sycl::queue q{sycl::property::queue::in_order{}};
    if (!sycl::is_compatible<q4s_k_dec_q6k_four_rows>(q.get_device())) return 77;
    for (int k : {256, 512, 1280, 2304, 5120, 8192, 17408}) {
        for (int rows : {4, 12, 16, 20, 64}) {
            for (int off : {0, 2}) compare(q, k, rows, off, q4_epi_none, 1, 1);
        }
    }
    for (int epi : {q4_epi_scale, q4_epi_col, q4_epi_scale_silu_lo}) {
        for (int n : {1, 2, 3}) compare(q, 1280, 20, 2, epi, 1, n);
    }
    compare(q, 256, 20, 0, q4_epi_none, 1, 3, true);
    compare(q, 512, 17, 0, q4_epi_none, 1, 1);
    compare(q, 512, 16, 1, q4_epi_none, 1, 1);
    compare(q, 512, 16, 0, q4_epi_none, 2, 1);
    std::puts("Q6_K SG16 output and padding matched");
    return 0;
#else
    return 77;  // The four-row path is compiled only for SG16.
#endif
}
