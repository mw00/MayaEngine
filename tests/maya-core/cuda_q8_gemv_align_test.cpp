// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/GPU_DESIGN.md
//
// The fast Q8_0 GEMV's bits do not depend on where the matrix lies. On Pascal a matrix on a 16-byte boundary takes the
// staged kernel (gpu/q4k_gemv_p4.h) and the same matrix 4 bytes further takes q4k_gemvf_direct_q8_r2, so this compares
// the two bit for bit, one matrix a launch and three.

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
#include <vector>

namespace {

void run(q4_dev_ops &be, int n_in, const std::vector<int> &rows, int T, std::mt19937_64 &rng) {
    q4_launch l{};
    l.queue = q4_queue_compute;
    const size_t rb = static_cast<size_t>(q4::row_bytes(q4::T_Q8_0, n_in));
    std::vector<float> x(static_cast<size_t>(T) * static_cast<size_t>(n_in));
    std::normal_distribution<float> normal;
    for (float &v : x) v = normal(rng);
    float *dx = static_cast<float *>(be.alloc(0, x.size() * 4, q4_mem::device));
    be.copy(l, dx, x.data(), x.size() * 4);

    std::vector<q4a_mm> mm(rows.size());
    std::vector<std::vector<uint8_t>> w(rows.size());
    std::vector<uint8_t *> dw(rows.size());
    for (size_t i = 0; i < rows.size(); ++i) {
        w[i].resize(rb * static_cast<size_t>(rows[i]));
        for (uint8_t &b : w[i]) b = static_cast<uint8_t>(rng());
        for (size_t b = 0; b < w[i].size(); b += 34) w[i][b + 1] = static_cast<uint8_t>((w[i][b + 1] & 0x83) | 0x10);
        dw[i] = static_cast<uint8_t *>(be.alloc(0, w[i].size() + 16, q4_mem::device));
        mm[i].w.row_bytes = rb;
        mm[i].w.type = q4::T_Q8_0;
        mm[i].w.n_in = n_in;
        mm[i].w.n_out = rows[i];
        mm[i].x = dx;
        mm[i].ldx = n_in;
        mm[i].ldy = rows[i];
        mm[i].T = T;
        mm[i].y = static_cast<float *>(be.alloc(0, static_cast<size_t>(T) * static_cast<size_t>(rows[i]) * 4, q4_mem::device));
    }
    std::vector<std::vector<float>> y[2];
    for (int off = 0; off < 2; ++off) {
        for (size_t i = 0; i < rows.size(); ++i) {
            mm[i].w.data = dw[i] + 4 * off;
            be.copy(l, dw[i] + 4 * off, w[i].data(), w[i].size());
        }
        if (mm.size() == 1) {
            be.mm(l, mm[0]);
        } else {
            be.mm_multi(l, mm.data(), static_cast<int>(mm.size()));
        }
        for (const q4a_mm &m : mm) {
            y[off].emplace_back(static_cast<size_t>(T) * static_cast<size_t>(m.w.n_out));
            be.copy(l, y[off].back().data(), m.y, y[off].back().size() * 4);
        }
        be.sync(l);
    }
    size_t differ = 0, zero = 0, total = 0;
    for (size_t i = 0; i < rows.size(); ++i) {
        for (size_t j = 0; j < y[0][i].size(); ++j, ++total) {
            differ += std::memcmp(&y[0][i][j], &y[1][i][j], 4) != 0;
            zero += y[0][i][j] == 0.0f || !std::isfinite(y[0][i][j]);
        }
        be.release(0, dw[i], q4_mem::device);
        be.release(0, mm[i].y, q4_mem::device);
    }
    be.release(0, dx, q4_mem::device);
    std::printf("  n_in %5d matrices %zu T %d: %zu of %zu differ\n", n_in, rows.size(), T, differ, total);
    if (differ != 0 || zero > total / 10) throw std::runtime_error("the bits depend on the matrix's address");
}

}  // namespace

int main() {
    try {
        const maya_backend_ops_v1 *ops = maya_gpu_ops_v1();
        const auto devs = ops ? q4::probe_backend(ops) : std::vector<q4_dev_info>{};
        if (devs.empty()) {
            std::printf("SKIP q4_test_q8_gemv_align: no GPU\n");
            return 77;
        }
        std::vector<int> seen;
        for (size_t d = 0; d < devs.size(); ++d) {
            if (std::find(seen.begin(), seen.end(), devs[d].cc) != seen.end()) continue;
            seen.push_back(devs[d].cc);
            std::printf("%s\n", devs[d].name.c_str());
            q4::gpu_backend_options o{};
            o.devices = {static_cast<int>(d)};
            o.repeatable = false;
            auto be = q4::open_backend(ops, o);
            be->reserve_fast(0, 32ull << 20);
            std::mt19937_64 rng(7);
            for (int n_in : {512, 1536, 3072, 4096}) {
                for (int T : {1, 2, 3, 7}) {
                    run(*be, n_in, {1538}, T, rng);
                    run(*be, n_in, {1030, 2049, 1536}, T, rng);
                }
            }
        }
        std::printf("q4_test_q8_gemv_align: ALL PASSED\n");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "q4_test_q8_gemv_align FAIL: %s\n", e.what());
        return 1;
    }
}
