#include "avery_cartridge.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>

static bool read_exact(const uint8_t * & p, const uint8_t * end, void * dst, size_t n) {
    if (static_cast<size_t>(end - p) < n) return false;
    std::memcpy(dst, p, n);
    p += n;
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        std::cerr << "Usage: test_avery_p3_parity <avp3_path> <par3_path>\n";
        return 2;
    }
    const std::string avp_path = argv[1];
    const std::string par_path = argv[2];

    avery::AveryCartridgeEngine eng;
    std::string err;
    if (!eng.load_avp(avp_path, &err)) {
        std::cerr << "FAIL load_avp: " << err << "\n";
        return 1;
    }
    if (!eng.has_plato()) {
        std::cerr << "FAIL: has_plato() == false\n";
        return 1;
    }
    std::cout << "Loaded AVP3 ok | cuda=" << (eng.has_cuda() ? "yes" : "no")
              << " | version=" << eng.header().version
              << " | plato_dim=" << eng.header().plato_dim
              << " | keep_rank=" << eng.header().keep_rank
              << " | packets=" << eng.header().n_plato_packets << "\n";

    std::ifstream ifs(par_path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        std::cerr << "FAIL open par3: " << par_path << "\n";
        return 1;
    }
    std::streamsize sz = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    ifs.read(reinterpret_cast<char *>(buf.data()), sz);
    const uint8_t * p = buf.data();
    const uint8_t * end = buf.data() + buf.size();

    char magic[4] = {0};
    uint32_t D = 0, PD = 0, K = 0;
    float lam = 0.0f, gam = 0.0f;
    if (!read_exact(p, end, magic, 4) || std::memcmp(magic, "PAR3", 4) != 0 ||
        !read_exact(p, end, &D, 4) || !read_exact(p, end, &PD, 4) || !read_exact(p, end, &K, 4) ||
        !read_exact(p, end, &lam, 4) || !read_exact(p, end, &gam, 4)) {
        std::cerr << "FAIL PAR3 header\n";
        return 1;
    }
    std::vector<float> z_test(PD), exp_vec(D), X_par(K * D), dH_par(K * D), x_probe(D), delta_par(D);
    if (!read_exact(p, end, z_test.data(), PD * 4) ||
        !read_exact(p, end, exp_vec.data(), D * 4) ||
        !read_exact(p, end, X_par.data(), K * D * 4) ||
        !read_exact(p, end, dH_par.data(), K * D * 4) ||
        !read_exact(p, end, x_probe.data(), D * 4) ||
        !read_exact(p, end, delta_par.data(), D * 4)) {
        std::cerr << "FAIL PAR3 payload\n";
        return 1;
    }

    // 1. Plato's Key 512D -> 2560D decode parity
    std::vector<float> got_vec;
    if (!eng.decode_plato_z(6, z_test.data(), 0, got_vec)) {
        std::cerr << "FAIL decode_plato_z\n";
        return 1;
    }
    float max_dec_err = 0.0f;
    for (uint32_t d = 0; d < D; ++d) {
        float e = std::fabs(got_vec[d] - exp_vec[d]);
        if (e > max_dec_err) max_dec_err = e;
    }
    std::cout << "PAR3 Plato Decode L6: max_err=" << max_dec_err << "\n";
    if (max_dec_err > 1e-4f) return 1;

    // 2. Woodbury Null-Space Rank-K compiler + CPU & CUDA patch apply parity
    std::vector<float> zeros(K * D, 0.0f);
    std::string st;
    if (!eng.compile_rank_k_edit(2, X_par.data(), dH_par.data(), zeros.data(), K, lam, gam, "PAR3_TEST", &st)) {
        std::cerr << "FAIL compile_rank_k_edit: " << st << "\n";
        return 1;
    }
    std::vector<float> h_cpu(D, 0.0f), h_gpu(D, 0.0f);
    eng.apply_patch_cpu_test(2, x_probe.data(), h_cpu.data());
    eng.apply_patch_gpu_test(2, x_probe.data(), h_gpu.data());
    float err_cpu = 0.0f, err_gpu = 0.0f, mask_gpu = 0.0f;
    for (uint32_t d = 0; d < D; ++d) {
        err_cpu = std::max(err_cpu, std::fabs(h_cpu[d] - delta_par[d]));
        err_gpu = std::max(err_gpu, std::fabs(h_gpu[d] - delta_par[d]));
        if (d < eng.header().circ_mask_dims) mask_gpu = std::max(mask_gpu, std::fabs(h_gpu[d]));
    }
    std::cout << "PAR3 Woodbury Edit L31: err_cpu=" << err_cpu << " err_gpu=" << err_gpu << " mask_0_255=" << mask_gpu << "\n";
    if (err_cpu > 1e-4f || err_gpu > 1e-4f || mask_gpu != 0.0f) return 1;

    // 3. Hardware 80B FSM edit-block check
    eng.swap_fsm_by_name("FSM1_HYSTERESIS_EVAC");
    eng.set_fsm_state(2);
    eng.set_patch_guard(true);
    bool blocked_ok = !eng.compile_rank_k_edit(2, X_par.data(), dH_par.data(), zeros.data(), K, lam, gam, "BLOCK_ME", &st);
    std::cout << "PAR3 FSM Block Check: blocked=" << (blocked_ok ? "yes" : "no") << " status=" << st << "\n";
    if (!blocked_ok || st != "blocked_by_fsm") return 1;

    // 4. Rollback restores clean state
    if (!eng.rollback_weight_patch(31)) {
        std::cerr << "FAIL rollback_weight_patch\n";
        return 1;
    }
    std::vector<float> h_after(D, 0.0f);
    eng.apply_patch_gpu_test(2, x_probe.data(), h_after.data());
    float max_after = 0.0f;
    for (uint32_t d = 0; d < D; ++d) max_after = std::max(max_after, std::fabs(h_after[d]));
    std::cout << "PAR3 Rollback Clean: max_residual=" << max_after << "\n";
    if (max_after != 0.0f) return 1;

    // 5. Sanity AVP2 FPGA CPU vs CUDA parity on synthetic sequence
    std::vector<float> h15(8 * D), h19(8 * D);
    for (size_t i = 0; i < h15.size(); ++i) {
        h15[i] = std::sin(static_cast<float>(i) * 0.013f);
        h19[i] = std::cos(static_cast<float>(i) * 0.017f);
    }
    eng.set_chip_mode("4lut");
    auto ec = eng.eval_fpga(h15.data(), h19.data(), 8, false);
    auto eg = eng.eval_fpga_cuda_test(h15.data(), h19.data(), 8, false, 0);
    float f_err = 0.0f;
    for (int f = 0; f < 8; ++f) f_err = std::max(f_err, std::fabs(ec.flag_probs[f] - eg.flag_probs[f]));
    std::cout << "PAR1/PAR2 Regression Check: flag_err=" << f_err
              << " act_eq=" << (ec.pred_action == eg.pred_action ? "yes" : "no") << "\n";
    if (f_err > 1e-4f || ec.pred_action != eg.pred_action) return 1;

    std::cout << "ALL AVP3 PARITY CHECKS PASSED\n";
    return 0;
}
