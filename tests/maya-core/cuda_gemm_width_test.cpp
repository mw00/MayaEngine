// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/GPU_DESIGN.md
//
// The canonical GEMM's contract: a column's bits do not depend on how many columns are launched with it, nor on the
// grouping. Each product runs whole, then in parts of 16 columns (grouped: one column). On Pascal the whole run takes the
// tiled body (gpu/q4k_gemm_p4.h) and the parts take q4k_gemm or the GEMV, so this compares the kernels bit for bit.

#include "q4_dev.h"
#include "q4_gguf.h"
#include "q4_quant.h"
#include "q4a_mm.h"
#include "src/backend/backend_abi.h"
#include "src/backend/client.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Case {
    int n_in, n_out, T, experts;  // experts 0: one matrix, no tiles
    int epi;
};

void run(q4_dev_ops &be, uint32_t type, const Case &c, std::mt19937_64 &rng) {
    q4_launch l{};
    l.queue = q4_queue_compute;
    const size_t rb = static_cast<size_t>(q4::row_bytes(type, c.n_in)), block = static_cast<size_t>(q4::get_type_info(type)->bytes);
    const size_t ne = static_cast<size_t>(std::max(c.experts, 1)), T = static_cast<size_t>(c.T);
    std::vector<uint8_t> w(rb * static_cast<size_t>(c.n_out) * ne);
    for (uint8_t &b : w) b = static_cast<uint8_t>(rng());
    for (size_t i = 0; i < w.size(); i += block) {  // finite: the FP16 scale, or both of the BF16's bytes
        w[i + 1] = static_cast<uint8_t>(type == q4::T_BF16 ? (w[i + 1] & 0x80) | 0x3c : (w[i + 1] & 0x83) | 0x10);
    }
    const int ldx = c.n_in + 4, ldy = c.n_out + 3;
    std::normal_distribution<float> normal;
    std::vector<float> x(T * static_cast<size_t>(ldx)), scale(T), y0(T * static_cast<size_t>(ldy), 7.0f), whole(y0), parts(y0);
    for (float &v : x) v = normal(rng);
    for (float &v : scale) v = normal(rng);
    std::vector<int32_t> cols(T), tiles;
    for (size_t t = 0; t < T; ++t) cols[t] = static_cast<int32_t>(T - 1 - t);
    const int widths[] = {1, 64, 7, 33, 16, 32, 50, 17};
    for (int t = 0, i = 0; c.experts > 0 && t < c.T; ++i) {
        const int n = std::min(widths[i % 8], c.T - t);
        tiles.insert(tiles.end(), {(i * 5) % c.experts, t, n});
        t += n;
    }

    std::vector<void *> mem;
    auto up = [&](const void *p, size_t n) {
        void *d = be.alloc(0, std::max<size_t>(n, 4), q4_mem::device);
        mem.push_back(d);
        if (n) be.copy(l, d, p, n);
        return d;
    };
    q4a_mm a{};
    a.w.data = static_cast<uint8_t *>(up(w.data(), w.size()));
    a.w.row_bytes = rb;
    a.w.type = type;
    a.w.n_in = c.n_in;
    a.w.n_out = c.n_out;
    a.x = static_cast<float *>(up(x.data(), x.size() * 4));
    a.ldx = ldx;
    a.ldy = ldy;
    a.T = c.T;
    a.epi = c.epi;
    a.alpha = 0.37f;
    a.col_scale = static_cast<float *>(up(scale.data(), scale.size() * 4));
    float *dy = static_cast<float *>(up(y0.data(), y0.size() * 4));
    a.y = dy;
    if (c.experts > 0) {
        a.w.expert_stride = rb * static_cast<size_t>(c.n_out);
        a.max_experts = c.experts;
        a.cols = static_cast<int32_t *>(up(cols.data(), cols.size() * 4));
        a.tiles = static_cast<int32_t *>(up(tiles.data(), tiles.size() * 4));
        a.n_tiles = static_cast<int32_t>(tiles.size() / 3);
    }
    be.mm(l, a);
    be.copy(l, whole.data(), dy, whole.size() * 4);
    be.sync(l);
    be.copy(l, dy, y0.data(), y0.size() * 4);
    q4a_mm p = a;  // the same columns in plain launches: 16 at a time, or one at a time where cols scatters them
    p.tiles = p.cols = nullptr;
    p.n_tiles = p.max_experts = 0;
    auto part = [&](int expert, int t, int row, int n) {
        p.w.data = a.w.data + a.w.expert_stride * static_cast<size_t>(expert);
        p.T = n;
        p.x = a.x + static_cast<int64_t>(row) * ldx;
        p.y = dy + static_cast<int64_t>(row) * ldy;
        p.col_scale = a.col_scale + t;
        be.mm(l, p);
    };
    for (int t = 0; c.experts == 0 && t < c.T; t += 16) part(0, t, t, std::min(16, c.T - t));
    for (size_t i = 0; i < tiles.size(); i += 3) {
        for (int t = tiles[i + 1]; t < tiles[i + 1] + tiles[i + 2]; ++t) part(tiles[i], t, cols[static_cast<size_t>(t)], 1);
    }
    be.copy(l, parts.data(), dy, parts.size() * 4);
    be.sync(l);
    for (void *p : mem) be.release(0, p, q4_mem::device);

    size_t differ = 0, written = 0;
    for (size_t i = 0; i < whole.size(); ++i) {
        differ += std::memcmp(&whole[i], &parts[i], 4) != 0;
        written += std::isfinite(whole[i]) && whole[i] != 7.0f;
    }
    std::printf("  %-6s n_in %4d n_out %4d T %4d experts %2d epi %d: %zu of %zu differ\n", q4::type_name(type), c.n_in,
                c.n_out, c.T, c.experts, c.epi, differ, whole.size());
    if (differ != 0 || written < T * static_cast<size_t>(c.n_out) * 9 / 10) {
        throw std::runtime_error("a column's bits depend on the launch width");
    }
}

}  // namespace

int main() {
    try {
        const maya_backend_ops_v1 *ops = maya_gpu_ops_v1();
        const auto devs = ops ? q4::probe_backend(ops) : std::vector<q4_dev_info>{};
        if (devs.empty()) {
            std::printf("SKIP q4_test_gemm_width: no GPU\n");
            return 77;
        }
        const Case cases[] = {{1536, 130, 200, 0, q4_epi_none}, {512, 17, 65, 0, q4_epi_col}, {768, 129, 33, 0, q4_epi_scale},
                              {768, 200, 300, 5, q4_epi_none}, {2048, 65, 221, 3, q4_epi_none}};
        std::vector<int> seen;
        for (size_t d = 0; d < devs.size(); ++d) {
            if (std::find(seen.begin(), seen.end(), devs[d].cc) != seen.end()) continue;
            seen.push_back(devs[d].cc);
            std::printf("%s\n", devs[d].name.c_str());
            q4::gpu_backend_options o{};
            o.devices = {static_cast<int>(d)};
            o.repeatable = true;  // the canonical kernels
            auto be = q4::open_backend(ops, o);
            std::mt19937_64 rng(7);
            for (uint32_t type : {q4::T_Q8_0, q4::T_IQ3_S, q4::T_BF16}) {
                for (const Case &c : cases) run(*be, type, c, rng);
            }
        }
        std::printf("q4_test_gemm_width: ALL PASSED\n");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "q4_test_gemm_width FAIL: %s\n", e.what());
        return 1;
    }
}
