#include "openfhe.h"
#include "scheme/ckksrns/ckksrns-fhe.h"

#include "cereal/external/rapidjson/document.h"
#include "cereal/external/rapidjson/istreamwrapper.h"
#include "cereal/external/rapidjson/stringbuffer.h"
#include "cereal/external/rapidjson/writer.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <omp.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace lbcrypto;
using Clock = std::chrono::steady_clock;

static constexpr double kPi = 3.1415926535897932384626433832795;

struct RSNO2DWeights {
    uint32_t H = 64;
    uint32_t W = 64;
    uint32_t C = 2;
    uint32_t C_spec = 4;
    uint32_t r_y = 10;
    uint32_t k_x = 32;
    uint32_t c_even_wide = 16;
    uint32_t c_eq_wide = 12;
    uint32_t c_odd_wide = 8;
    double Lx = 40.0;
    double Ly = 40.0;
    double dt_sample = 1.0;
    std::vector<double> ch_scale;  // [C]

    std::vector<double> poly_c;                                      // [4]
    std::vector<std::vector<std::vector<std::vector<double>>>> R;    // [C_spec][C][r_y][k_x]
    std::vector<std::vector<double>> W_lin;                          // [C][C_spec]

    std::vector<std::vector<double>> W_even_up;                      // [c_even_wide][C_spec]
    std::vector<double> b_e;                                         // [c_even_wide]
    std::vector<std::vector<double>> W_even_down;                    // [C][c_even_wide]
    std::vector<double> gamma_e;                                     // [C]

    std::vector<std::vector<double>> W_eq_up;                        // [c_eq_wide][C_spec]
    std::vector<double> b_eq;                                        // [c_eq_wide]
    std::vector<std::vector<double>> W_eq_down;                      // [C][c_eq_wide]
    std::vector<double> gamma_eq;                                    // [C]

    std::vector<std::vector<double>> W_ox_up;                        // [c_odd_wide][C_spec]
    std::vector<std::vector<double>> W_ox_down;                      // [C][c_odd_wide]
    std::vector<double> gamma_ox;                                    // [C]

    std::vector<std::vector<double>> W_oy_up;                        // [c_odd_wide][C_spec]
    std::vector<std::vector<double>> W_oy_down;                      // [C][c_odd_wide]
    std::vector<double> gamma_oy;                                    // [C]

    bool use_hoo = false;
    uint32_t c_oo_wide = 0;
    std::vector<std::vector<double>> W_lin_oo;                       // [C][C_spec]
    std::vector<std::vector<double>> W_oo_up;                        // [c_oo_wide][C_spec]
    std::vector<std::vector<double>> W_oo_down;                      // [C][c_oo_wide]
    std::vector<double> gamma_oo;                                    // [C]

    std::vector<double> b_out;                                       // [C]

    // Verification trajectories
    uint32_t ver_n_traj = 0;
    uint32_t ver_n_steps = 0;
    // [traj][C][H][W]
    std::vector<std::vector<std::vector<std::vector<double>>>> x_norm_init;
    std::vector<std::vector<std::vector<std::vector<double>>>> step1_out_norm;
    // [traj][steps+1][C][H][W]
    std::vector<std::vector<std::vector<std::vector<std::vector<double>>>>> rollout_norm;
    std::vector<std::vector<std::vector<std::vector<std::vector<double>>>>> true_phys;
};

struct GaloisMap {
    uint32_t s = 0;
    std::vector<uint32_t> p_l;
    std::vector<uint32_t> j_of_l;
    std::vector<double> sign_of_l;
};

static GaloisMap BuildSparseGaloisMap(uint32_t s) {
    GaloisMap gm;
    gm.s = s;
    gm.p_l.resize(s);
    gm.j_of_l.resize(s);
    gm.sign_of_l.resize(s);
    const uint32_t M_sub = 4 * s;
    uint32_t p = 1;
    for (uint32_t l = 0; l < s; ++l) {
        gm.p_l[l] = p;
        if (p < 2 * s) {
            gm.j_of_l[l] = (p - 1) / 2;
            gm.sign_of_l[l] = 1.0;
        } else {
            gm.j_of_l[l] = (M_sub - p - 1) / 2;
            gm.sign_of_l[l] = -1.0;
        }
        p = (p * 5) % M_sub;
    }
    return gm;
}

static std::vector<double> Read1D(const rapidjson::Value& arr) {
    std::vector<double> out;
    out.reserve(arr.Size());
    for (rapidjson::SizeType i = 0; i < arr.Size(); ++i) out.push_back(arr[i].GetDouble());
    return out;
}

static std::vector<std::vector<double>> Read2D(const rapidjson::Value& arr) {
    std::vector<std::vector<double>> out;
    out.reserve(arr.Size());
    for (rapidjson::SizeType i = 0; i < arr.Size(); ++i) out.push_back(Read1D(arr[i]));
    return out;
}

static std::vector<std::vector<std::vector<double>>> Read3D(const rapidjson::Value& arr) {
    std::vector<std::vector<std::vector<double>>> out;
    out.reserve(arr.Size());
    for (rapidjson::SizeType i = 0; i < arr.Size(); ++i) out.push_back(Read2D(arr[i]));
    return out;
}

static std::vector<std::vector<std::vector<std::vector<double>>>> Read4D(const rapidjson::Value& arr) {
    std::vector<std::vector<std::vector<std::vector<double>>>> out;
    out.reserve(arr.Size());
    for (rapidjson::SizeType i = 0; i < arr.Size(); ++i) out.push_back(Read3D(arr[i]));
    return out;
}

static std::vector<std::vector<std::vector<std::vector<std::vector<double>>>>> Read5D(const rapidjson::Value& arr) {
    std::vector<std::vector<std::vector<std::vector<std::vector<double>>>>> out;
    out.reserve(arr.Size());
    for (rapidjson::SizeType i = 0; i < arr.Size(); ++i) out.push_back(Read4D(arr[i]));
    return out;
}

static RSNO2DWeights LoadWeights2D(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) throw std::runtime_error("Cannot open JSON file: " + path);
    rapidjson::IStreamWrapper isw(ifs);
    rapidjson::Document doc;
    doc.ParseStream(isw);
    if (doc.HasParseError() || !doc.IsObject()) throw std::runtime_error("JSON parse error: " + path);

    RSNO2DWeights w;
    const auto& meta = doc["meta"];
    w.H = meta["H"].GetUint();
    w.W = meta["W"].GetUint();
    w.C = meta["C"].GetUint();
    w.C_spec = meta.HasMember("C_spec") ? meta["C_spec"].GetUint() : w.C;
    w.r_y = meta["r_y"].GetUint();
    w.k_x = meta["k_x"].GetUint();
    w.c_even_wide = meta["c_even_wide"].GetUint();
    w.c_eq_wide = meta["c_eq_wide"].GetUint();
    w.c_odd_wide = meta["c_odd_wide"].GetUint();
    w.use_hoo = meta.HasMember("use_hoo") && meta["use_hoo"].GetBool();
    w.c_oo_wide = meta.HasMember("c_oo_wide") ? meta["c_oo_wide"].GetUint() : 0;
    w.Lx = meta["Lx"].GetDouble();
    w.Ly = meta["Ly"].GetDouble();
    w.dt_sample = meta["dt_sample"].GetDouble();
    w.ch_scale = Read1D(meta["ch_scale"]);

    const auto& wt = doc["weights"];
    w.poly_c = Read1D(wt["poly_c"]);
    w.R = Read4D(wt["R"]);
    w.W_lin = Read2D(wt["W_lin"]);
    w.W_even_up = Read2D(wt["W_even_up"]);
    w.b_e = Read1D(wt["b_e"]);
    w.W_even_down = Read2D(wt["W_even_down"]);
    w.gamma_e = Read1D(wt["gamma_e"]);
    w.W_eq_up = Read2D(wt["W_eq_up"]);
    w.b_eq = Read1D(wt["b_eq"]);
    w.W_eq_down = Read2D(wt["W_eq_down"]);
    w.gamma_eq = Read1D(wt["gamma_eq"]);
    w.W_ox_up = Read2D(wt["W_ox_up"]);
    w.W_ox_down = Read2D(wt["W_ox_down"]);
    w.gamma_ox = Read1D(wt["gamma_ox"]);
    w.W_oy_up = Read2D(wt["W_oy_up"]);
    w.W_oy_down = Read2D(wt["W_oy_down"]);
    w.gamma_oy = Read1D(wt["gamma_oy"]);
    if (w.use_hoo) {
        w.W_lin_oo = Read2D(wt["W_lin_oo"]);
        w.W_oo_up = Read2D(wt["W_oo_up"]);
        w.W_oo_down = Read2D(wt["W_oo_down"]);
        w.gamma_oo = Read1D(wt["gamma_oo"]);
    }
    w.b_out = Read1D(wt["b_out"]);

    const auto& ver = doc["verification"];
    w.ver_n_traj = ver["n_traj"].GetUint();
    w.ver_n_steps = ver["n_steps"].GetUint();
    w.x_norm_init = Read4D(ver["x_norm_init"]);
    w.step1_out_norm = Read4D(ver["step1_out_norm"]);
    w.rollout_norm = Read5D(ver["rollout_norm"]);
    w.true_phys = Read5D(ver["true_phys"]);
    return w;
}

static uint32_t BitReverse(uint32_t x, uint32_t bits) {
    uint32_t r = 0;
    for (uint32_t i = 0; i < bits; ++i) r = (r << 1) | ((x >> i) & 1U);
    return r;
}

static uint32_t Log2Pow2(uint32_t x) {
    uint32_t r = 0;
    while ((1U << r) < x) ++r;
    return r;
}

static double GetVmHWM_MB() {
    std::ifstream ifs("/proc/self/status");
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.rfind("VmHWM:", 0) == 0) {
            std::istringstream iss(line.substr(6));
            double kb = 0.0;
            iss >> kb;
            return kb / 1024.0;
        }
    }
    return -1.0;
}

static double ComputeLog2QP(const CryptoContext<DCRTPoly>& cc, double& outLog2Q, double& outLog2P) {
    auto cp = std::dynamic_pointer_cast<CryptoParametersCKKSRNS>(cc->GetCryptoParameters());
    outLog2Q = 0.0;
    for (const auto& p : cp->GetElementParams()->GetParams()) {
        outLog2Q += std::log2(p->GetModulus().ConvertToDouble());
    }
    outLog2P = 0.0;
    if (cp->GetParamsP()) {
        for (const auto& p : cp->GetParamsP()->GetParams()) {
            outLog2P += std::log2(p->GetModulus().ConvertToDouble());
        }
    }
    return outLog2Q + outLog2P;
}

static Ciphertext<DCRTPoly> PrepareForBoot(
    const CryptoContext<DCRTPoly>& cc,
    ConstCiphertext<DCRTPoly>& ct,
    uint32_t totalDepth) {
    Ciphertext<DCRTPoly> out = ct->Clone();
    if (out->GetNoiseScaleDeg() > 1) {
        cc->GetScheme()->ModReduceInternalInPlace(out, out->GetNoiseScaleDeg() - 1);
    }
    if (out->GetLevel() < totalDepth - 1) {
        out = cc->LevelReduce(out, nullptr, (totalDepth - 1) - out->GetLevel());
    }
    return out;
}

static Ciphertext<DCRTPoly> NormalizeAfterBoot(
    const CryptoContext<DCRTPoly>& cc,
    Ciphertext<DCRTPoly> ct) {
    if (ct->GetNoiseScaleDeg() > 1) {
        cc->GetScheme()->ModReduceInternalInPlace(ct, ct->GetNoiseScaleDeg() - 1);
    }
    return ct;
}

static std::vector<double> DecryptRealPhysical(
    const CryptoContext<DCRTPoly>& cc,
    const PrivateKey<DCRTPoly>& sk,
    const Ciphertext<DCRTPoly>& ct,
    uint32_t s,
    const GaloisMap* gm,
    double& outMaxIm) {
    Plaintext pt;
    cc->Decrypt(sk, ct, &pt);
    pt->SetLength(s);
    auto vec = pt->GetCKKSPackedValue();
    std::vector<double> out(s, 0.0);
    outMaxIm = 0.0;
    if (gm != nullptr) {
        for (uint32_t l = 0; l < s; ++l) {
            out[gm->j_of_l[l]] = vec[l].real();
            outMaxIm = std::max(outMaxIm, std::abs(vec[l].imag()));
        }
    } else {
        for (uint32_t j = 0; j < s; ++j) {
            out[j] = vec[j].real();
            outMaxIm = std::max(outMaxIm, std::abs(vec[j].imag()));
        }
    }
    return out;
}

static void ComputeFieldErrors(
    const std::vector<std::vector<std::vector<double>>>& pred,
    const std::vector<std::vector<std::vector<double>>>& ref,
    uint32_t C,
    uint32_t H,
    uint32_t W,
    std::vector<double>& outMaxErrPerCh,
    std::vector<double>& outRmsePerCh) {
    outMaxErrPerCh.assign(C, 0.0);
    outRmsePerCh.assign(C, 0.0);
    for (uint32_t c = 0; c < C; ++c) {
        double s2 = 0.0;
        double mx = 0.0;
        for (uint32_t y = 0; y < H; ++y) {
            for (uint32_t x = 0; x < W; ++x) {
                double d = std::abs(pred[c][y][x] - ref[c][y][x]);
                mx = std::max(mx, d);
                s2 += d * d;
            }
        }
        outMaxErrPerCh[c] = mx;
        outRmsePerCh[c] = std::sqrt(s2 / static_cast<double>(H * W));
    }
}

// Batched weighted sum over ciphertexts sharing level/noiseDeg: exact scalar-limb accumulation + single ModReduce
static std::vector<Ciphertext<DCRTPoly>> BatchScalarWeightedSum(
    const CryptoContext<DCRTPoly>& cc,
    const std::vector<Ciphertext<DCRTPoly>>& cts,
    const std::vector<std::vector<double>>& W_mat) {
    uint32_t M = static_cast<uint32_t>(W_mat.size());
    uint32_t K = static_cast<uint32_t>(cts.size());
    if (M == 0 || K == 0) return {};

    uint32_t refLevel = cts[0]->GetLevel();
    uint32_t refDeg = cts[0]->GetNoiseScaleDeg();
    for (uint32_t k = 1; k < K; ++k) {
        if (cts[k]->GetLevel() != refLevel || cts[k]->GetNoiseScaleDeg() != refDeg) {
            throw std::runtime_error("BatchScalarWeightedSum requires uniform level and noiseScaleDeg across inputs");
        }
    }

    const auto cryptoParams = std::dynamic_pointer_cast<CryptoParametersCKKSRNS>(cts[0]->GetCryptoParameters());
    double scFactor = cryptoParams->GetScalingFactorReal(refLevel);
    const auto& cv0 = cts[0]->GetElements();
    uint32_t numParts = static_cast<uint32_t>(cv0.size());
    uint32_t numTowers = static_cast<uint32_t>(cv0[0].GetNumOfElements());
    uint32_t ringDim = cc->GetRingDimension();

    std::vector<uint64_t> moduli(numTowers);
    for (uint32_t t = 0; t < numTowers; ++t) {
        moduli[t] = cv0[0].GetElementAtIndex(t).GetModulus().ConvertToInt();
    }

    struct ActiveTerm {
        uint32_t k;
        std::vector<uint64_t> f;
    };
    std::vector<std::vector<ActiveTerm>> activePerRow(M);
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t k = 0; k < K; ++k) {
            double w = W_mat[m][k];
            if (std::abs(w) < 1e-15) continue;
            double val = w * scFactor;
            __int128 large;
            if (std::fabs(val) < 4.5e18) {
                large = static_cast<__int128>(std::llround(val));
            } else {
                large = static_cast<__int128>(val + (val >= 0.0 ? 0.5 : -0.5));
            }
            ActiveTerm term;
            term.k = k;
            term.f.resize(numTowers);
            for (uint32_t t = 0; t < numTowers; ++t) {
                __int128 qt128 = static_cast<__int128>(moduli[t]);
                __int128 rem = large % qt128;
                term.f[t] = static_cast<uint64_t>(rem < 0 ? rem + qt128 : rem);
            }
            activePerRow[m].push_back(std::move(term));
        }
    }

    std::vector<Ciphertext<DCRTPoly>> out(M);
    for (uint32_t m = 0; m < M; ++m) {
        out[m] = cts[0]->Clone();
    }

    constexpr uint32_t kTile = 4096;
    uint32_t nTiles = (ringDim + kTile - 1) / kTile;

#pragma omp parallel for collapse(3) schedule(static)
    for (uint32_t p = 0; p < numParts; ++p) {
        for (uint32_t t = 0; t < numTowers; ++t) {
            for (uint32_t tile = 0; tile < nTiles; ++tile) {
                const uint64_t qt = moduli[t];
                const uint32_t jStart = tile * kTile;
                const uint32_t jEnd = std::min(jStart + kTile, ringDim);
                std::vector<const DCRTPoly::PolyType*> inPolys(K);
                for (uint32_t k = 0; k < K; ++k) {
                    inPolys[k] = &cts[k]->GetElements()[p].GetAllElements()[t];
                }
                for (uint32_t m = 0; m < M; ++m) {
                    auto& outPoly = out[m]->GetElements()[p].GetAllElements()[t];
                    const auto& terms = activePerRow[m];
                    if (terms.empty()) {
                        for (uint32_t j = jStart; j < jEnd; ++j) {
                            outPoly[j] = NativeInteger(0);
                        }
                        continue;
                    }
                    const size_t nT = terms.size();
                    for (uint32_t j = jStart; j < jEnd; ++j) {
                        unsigned __int128 acc = 0;
                        for (size_t idx = 0; idx < nT; ++idx) {
                            acc += static_cast<unsigned __int128>((*inPolys[terms[idx].k])[j].ConvertToInt()) *
                                   static_cast<unsigned __int128>(terms[idx].f[t]);
                        }
                        outPoly[j] = NativeInteger(static_cast<uint64_t>(acc % qt));
                    }
                }
            }
        }
    }

    double outScale = cts[0]->GetScalingFactor() * scFactor;
    for (uint32_t m = 0; m < M; ++m) {
        out[m]->SetNoiseScaleDeg(refDeg + 1);
        out[m]->SetScalingFactor(outScale);
        cc->GetScheme()->ModReduceInternalInPlace(out[m], 1);
    }
    return out;
}

// Evaluate fused Inv y-DCT + Parity-Exact bottlenecks for ALL rows y=0..H-1, plus residual v_in.
// H_even_modes[c*r_y + ky] (at lvl w_lvl)
// H_diff_real[c*r_y + ky] (already multiplied by (-i * oddSign), so real! at lvl w_lvl + 1)
static std::vector<std::vector<Ciphertext<DCRTPoly>>> EvalRowsBottleneckAndSkip(
    const CryptoContext<DCRTPoly>& cc,
    const RSNO2DWeights& wt,
    const std::vector<std::vector<Ciphertext<DCRTPoly>>>& v_in,
    const std::vector<Ciphertext<DCRTPoly>>& H_even_flat,
    const std::vector<Ciphertext<DCRTPoly>>& H_diff_real_flat,
    double* outRowsLinMs = nullptr,
    double* outRowsPolyMs = nullptr) {
    uint32_t H = wt.H;
    uint32_t C = wt.C;
    uint32_t C_spec = wt.C_spec;
    uint32_t r_y = wt.r_y;
    uint32_t nModes = C_spec * r_y;
    double c1 = wt.poly_c[1];
    double c3 = wt.poly_c[3];
    double ratio = c1 / c3;

    // Precompute C_syn_y and S_syn_y
    std::vector<std::vector<double>> C_syn_y(H, std::vector<double>(r_y));
    std::vector<std::vector<double>> S_syn_y(H, std::vector<double>(r_y));
    for (uint32_t y = 0; y < H; ++y) {
        for (uint32_t ky = 0; ky < r_y; ++ky) {
            double ang = kPi * static_cast<double>(2 * y + 1) * static_cast<double>(ky) / (2.0 * static_cast<double>(H));
            C_syn_y[y][ky] = (ky == 0) ? 1.0 : 2.0 * std::cos(ang);
            S_syn_y[y][ky] = 2.0 * std::sin(ang);
        }
    }

    std::vector<std::vector<Ciphertext<DCRTPoly>>> v_out(C, std::vector<Ciphertext<DCRTPoly>>(H));
    double rowsLinMs = 0.0;
    double rowsPolyMs = 0.0;

    uint32_t we_off = C;
    uint32_t wq_off = we_off + wt.c_even_wide;
    uint32_t woy_off = wq_off + wt.c_eq_wide;
    uint32_t totalEvenRows = woy_off + wt.c_odd_wide;

    uint32_t lin_oo_off = wt.c_odd_wide;
    uint32_t woo_off = lin_oo_off + C;
    uint32_t totalOddRows = wt.c_odd_wide + (wt.use_hoo ? (C + wt.c_oo_wide) : 0);

    std::vector<std::vector<double>> W_even_down_scaled(C, std::vector<double>(wt.c_even_wide));
    std::vector<std::vector<double>> W_eq_down_scaled(C, std::vector<double>(wt.c_eq_wide));
    std::vector<std::vector<double>> W_ox_down_scaled(C, std::vector<double>(wt.c_odd_wide));
    std::vector<std::vector<double>> W_oy_down_scaled(C, std::vector<double>(wt.c_odd_wide));
    std::vector<std::vector<double>> W_oo_down_scaled;
    if (wt.use_hoo) {
        W_oo_down_scaled.assign(C, std::vector<double>(wt.c_oo_wide));
    }
    for (uint32_t co = 0; co < C; ++co) {
        double g = c3 * wt.gamma_e[co];
        for (uint32_t we = 0; we < wt.c_even_wide; ++we) W_even_down_scaled[co][we] = wt.W_even_down[co][we] * g;
        for (uint32_t wq = 0; wq < wt.c_eq_wide; ++wq) W_eq_down_scaled[co][wq] = wt.W_eq_down[co][wq] * wt.gamma_eq[co];
        for (uint32_t wo = 0; wo < wt.c_odd_wide; ++wo) {
            W_ox_down_scaled[co][wo] = wt.W_ox_down[co][wo] * wt.gamma_ox[co];
            W_oy_down_scaled[co][wo] = wt.W_oy_down[co][wo] * wt.gamma_oy[co];
        }
        if (wt.use_hoo) {
            for (uint32_t wo = 0; wo < wt.c_oo_wide; ++wo) {
                W_oo_down_scaled[co][wo] = wt.W_oo_down[co][wo] * wt.gamma_oo[co];
            }
        }
    }

    for (uint32_t y = 0; y < H; ++y) {
        auto tl0 = Clock::now();
        // 1. Combined linear upward projections on H_even_flat: [lin_res(C), ze(c_even_wide), zq(c_eq_wide), zoy(c_odd_wide)]
        std::vector<std::vector<double>> W_even_all(totalEvenRows, std::vector<double>(nModes, 0.0));
        for (uint32_t co = 0; co < C; ++co) {
            for (uint32_t c = 0; c < C_spec; ++c) {
                for (uint32_t ky = 0; ky < r_y; ++ky) {
                    W_even_all[co][c * r_y + ky] = wt.W_lin[co][c] * C_syn_y[y][ky];
                }
            }
        }
        for (uint32_t we = 0; we < wt.c_even_wide; ++we) {
            for (uint32_t c = 0; c < C_spec; ++c) {
                for (uint32_t ky = 0; ky < r_y; ++ky) {
                    W_even_all[we_off + we][c * r_y + ky] = wt.W_even_up[we][c] * C_syn_y[y][ky];
                }
            }
        }
        for (uint32_t wq = 0; wq < wt.c_eq_wide; ++wq) {
            for (uint32_t c = 0; c < C_spec; ++c) {
                for (uint32_t ky = 0; ky < r_y; ++ky) {
                    W_even_all[wq_off + wq][c * r_y + ky] = wt.W_eq_up[wq][c] * C_syn_y[y][ky];
                }
            }
        }
        for (uint32_t wo = 0; wo < wt.c_odd_wide; ++wo) {
            for (uint32_t c = 0; c < C_spec; ++c) {
                for (uint32_t ky = 0; ky < r_y; ++ky) {
                    W_even_all[woy_off + wo][c * r_y + ky] = wt.W_oy_up[wo][c] * S_syn_y[y][ky];
                }
            }
        }
        auto evenProj = BatchScalarWeightedSum(cc, H_even_flat, W_even_all);

        std::vector<std::vector<double>> W_odd_all(totalOddRows, std::vector<double>(nModes, 0.0));
        for (uint32_t wo = 0; wo < wt.c_odd_wide; ++wo) {
            for (uint32_t c = 0; c < C_spec; ++c) {
                for (uint32_t ky = 0; ky < r_y; ++ky) {
                    W_odd_all[wo][c * r_y + ky] = wt.W_ox_up[wo][c] * C_syn_y[y][ky];
                }
            }
        }
        if (wt.use_hoo) {
            for (uint32_t co = 0; co < C; ++co) {
                for (uint32_t c = 0; c < C_spec; ++c) {
                    for (uint32_t ky = 0; ky < r_y; ++ky) {
                        W_odd_all[lin_oo_off + co][c * r_y + ky] = wt.W_lin_oo[co][c] * S_syn_y[y][ky];
                    }
                }
            }
            for (uint32_t wo = 0; wo < wt.c_oo_wide; ++wo) {
                for (uint32_t c = 0; c < C_spec; ++c) {
                    for (uint32_t ky = 0; ky < r_y; ++ky) {
                        W_odd_all[woo_off + wo][c * r_y + ky] = wt.W_oo_up[wo][c] * S_syn_y[y][ky];
                    }
                }
            }
        }
        auto oddProj = BatchScalarWeightedSum(cc, H_diff_real_flat, W_odd_all);
        auto tl1 = Clock::now();
        rowsLinMs += std::chrono::duration<double, std::milli>(tl1 - tl0).count();

        auto tp0 = Clock::now();
        // 2. Nonlinear activations (EvalSquare + cubic tanh)
        std::vector<Ciphertext<DCRTPoly>> u_even(wt.c_even_wide);
        for (uint32_t we = 0; we < wt.c_even_wide; ++we) {
            auto& ze = evenProj[we_off + we];
            cc->EvalAddInPlace(ze, wt.b_e[we]);
            auto ze2 = cc->EvalSquare(ze);
            cc->GetScheme()->ModReduceInternalInPlace(ze2, 1);
            auto t = cc->EvalAdd(ze2, ratio);
            auto ue = cc->EvalMult(ze, t);
            cc->GetScheme()->ModReduceInternalInPlace(ue, 1);
            u_even[we] = std::move(ue);
        }
        std::vector<Ciphertext<DCRTPoly>> a_eq(wt.c_eq_wide);
        for (uint32_t wq = 0; wq < wt.c_eq_wide; ++wq) {
            auto& zq = evenProj[wq_off + wq];
            cc->EvalAddInPlace(zq, wt.b_eq[wq]);
            auto sq = cc->EvalSquare(zq);
            cc->GetScheme()->ModReduceInternalInPlace(sq, 1);
            a_eq[wq] = std::move(sq);
        }
        std::vector<Ciphertext<DCRTPoly>> a_ox(wt.c_odd_wide);
        for (uint32_t wo = 0; wo < wt.c_odd_wide; ++wo) {
            auto sq = cc->EvalSquare(oddProj[wo]);
            cc->GetScheme()->ModReduceInternalInPlace(sq, 1);
            a_ox[wo] = std::move(sq);
        }
        std::vector<Ciphertext<DCRTPoly>> a_oy(wt.c_odd_wide);
        for (uint32_t wo = 0; wo < wt.c_odd_wide; ++wo) {
            auto sq = cc->EvalSquare(evenProj[woy_off + wo]);
            cc->GetScheme()->ModReduceInternalInPlace(sq, 1);
            a_oy[wo] = std::move(sq);
        }
        std::vector<Ciphertext<DCRTPoly>> a_oo;
        if (wt.use_hoo) {
            a_oo.resize(wt.c_oo_wide);
            for (uint32_t wo = 0; wo < wt.c_oo_wide; ++wo) {
                auto sq = cc->EvalSquare(oddProj[woo_off + wo]);
                cc->GetScheme()->ModReduceInternalInPlace(sq, 1);
                a_oo[wo] = std::move(sq);
            }
        }
        auto tp1 = Clock::now();
        rowsPolyMs += std::chrono::duration<double, std::milli>(tp1 - tp0).count();

        auto tl2 = Clock::now();
        // 3. Down-projections via BatchScalarWeightedSum
        auto y_e = BatchScalarWeightedSum(cc, u_even, W_even_down_scaled);
        auto y_eq = BatchScalarWeightedSum(cc, a_eq, W_eq_down_scaled);
        auto y_ox = BatchScalarWeightedSum(cc, a_ox, W_ox_down_scaled);
        auto y_oy = BatchScalarWeightedSum(cc, a_oy, W_oy_down_scaled);
        std::vector<Ciphertext<DCRTPoly>> y_oo;
        if (wt.use_hoo) {
            y_oo = BatchScalarWeightedSum(cc, a_oo, W_oo_down_scaled);
        }
        auto tl3 = Clock::now();
        rowsLinMs += std::chrono::duration<double, std::milli>(tl3 - tl2).count();

        auto tp2 = Clock::now();
        // 4. Sum delta + b_out + Euler skip v_in[co][y]
        for (uint32_t co = 0; co < C; ++co) {
            auto delta = cc->EvalAdd(evenProj[co], y_e[co]);
            cc->EvalAddInPlace(delta, y_eq[co]);
            cc->EvalAddInPlace(delta, y_ox[co]);
            cc->EvalAddInPlace(delta, y_oy[co]);
            if (wt.use_hoo) {
                cc->EvalAddInPlace(delta, oddProj[lin_oo_off + co]);
                cc->EvalAddInPlace(delta, y_oo[co]);
            }
            cc->EvalAddInPlace(delta, wt.b_out[co]);
            v_out[co][y] = cc->EvalAdd(v_in[co][y], delta);
        }
        auto tp3 = Clock::now();
        rowsPolyMs += std::chrono::duration<double, std::milli>(tp3 - tp2).count();
    }
    if (outRowsLinMs) *outRowsLinMs = rowsLinMs;
    if (outRowsPolyMs) *outRowsPolyMs = rowsPolyMs;
    return v_out;
}

static std::vector<std::vector<Ciphertext<DCRTPoly>>> ForwardYDCT(
    const CryptoContext<DCRTPoly>& cc,
    const std::vector<std::vector<Ciphertext<DCRTPoly>>>& v_in,
    uint32_t H,
    uint32_t r_y) {
    uint32_t C = v_in.size();
    std::vector<std::vector<double>> W_dct(r_y, std::vector<double>(H));
    for (uint32_t ky = 0; ky < r_y; ++ky) {
        for (uint32_t y = 0; y < H; ++y) {
            double ang = kPi * static_cast<double>(2 * y + 1) * static_cast<double>(ky) / (2.0 * static_cast<double>(H));
            W_dct[ky][y] = std::cos(ang) / static_cast<double>(H);
        }
    }
    std::vector<std::vector<Ciphertext<DCRTPoly>>> y_in(C);
    for (uint32_t c = 0; c < C; ++c) {
        y_in[c] = BatchScalarWeightedSum(cc, v_in[c], W_dct);
    }
    return y_in;
}

using BSGS2DDiagTensor = std::vector<std::vector<std::vector<std::vector<std::vector<std::complex<double>>>>>>;

static BSGS2DDiagTensor BuildBSGS2DDiags(const RSNO2DWeights& wt, uint32_t s, uint32_t k_x, uint32_t b1, uint32_t g1) {
    uint32_t C_spec = wt.C_spec, C = wt.C, r_y = wt.r_y;
    std::vector<std::vector<double>> cosM(s, std::vector<double>(k_x));
    std::vector<std::vector<double>> sinM(s, std::vector<double>(k_x));
    for (uint32_t j = 0; j < s; ++j) {
        for (uint32_t kx = 0; kx < k_x; ++kx) {
            double ang = kPi * static_cast<double>(2 * j + 1) * static_cast<double>(kx) / (2.0 * static_cast<double>(s));
            cosM[j][kx] = std::cos(ang);
            sinM[j][kx] = std::sin(ang);
        }
    }
    double invS = 1.0 / static_cast<double>(s);
    BSGS2DDiagTensor bsgsDiags(
        C_spec, std::vector<std::vector<std::vector<std::vector<std::complex<double>>>>>(
                    C, std::vector<std::vector<std::vector<std::complex<double>>>>(
                           r_y, std::vector<std::vector<std::complex<double>>>(s, std::vector<std::complex<double>>(s)))));
    for (uint32_t co = 0; co < C_spec; ++co) {
        for (uint32_t ci = 0; ci < C; ++ci) {
            for (uint32_t ky = 0; ky < r_y; ++ky) {
                std::vector<std::vector<std::complex<double>>> KC(s, std::vector<std::complex<double>>(s));
                for (uint32_t j = 0; j < s; ++j) {
                    for (uint32_t l = 0; l < s; ++l) {
                        double re = 0.5 * wt.R[co][ci][ky][0];
                        double im = 0.0;
                        for (uint32_t kx = 1; kx < k_x; ++kx) {
                            double c = wt.R[co][ci][ky][kx] * cosM[l][kx];
                            re += c * cosM[j][kx];
                            im += c * sinM[j][kx];
                        }
                        KC[j][l] = std::complex<double>(invS * re, invS * im);
                    }
                }
                for (uint32_t g = 0; g < g1; ++g) {
                    uint32_t rotG = g * b1;
                    for (uint32_t b = 0; b < b1; ++b) {
                        uint32_t d = rotG + b;
                        for (uint32_t r = 0; r < s; ++r) {
                            bsgsDiags[co][ci][ky][d][r] = KC[(r + s - rotG) % s][(r + b) % s];
                        }
                    }
                }
            }
        }
    }
    return bsgsDiags;
}

static void RunComplexXBSGS_S64(
    const CryptoContext<DCRTPoly>& cc,
    const std::map<uint32_t, EvalKey<DCRTPoly>>& autoKeys,
    const RSNO2DWeights& wt,
    const BSGS2DDiagTensor& bsgsDiags,
    const std::vector<std::vector<Ciphertext<DCRTPoly>>>& y_in,
    uint32_t N,
    uint32_t s,
    uint32_t b1,
    uint32_t g1,
    std::vector<Ciphertext<DCRTPoly>>& H_even_flat,
    std::vector<Ciphertext<DCRTPoly>>& H_diff_real_flat,
    double& encodeMs) {
    uint32_t C = wt.C, C_spec = wt.C_spec, r_y = wt.r_y;
    uint32_t bsgsLvl = y_in[0][0]->GetLevel();
    H_even_flat.resize(C_spec * r_y);
    H_diff_real_flat.resize(C_spec * r_y);
    std::vector<std::complex<double>> negIVec(s, std::complex<double>(0.0, -1.0));
    Plaintext ptNegI = cc->MakeCKKSPackedPlaintext(negIVec, 1, bsgsLvl + 1, nullptr, s);
    ptNegI->SetFormat(Format::EVALUATION);

    for (uint32_t ky = 0; ky < r_y; ++ky) {
        std::vector<std::vector<Ciphertext<DCRTPoly>>> baby(C, std::vector<Ciphertext<DCRTPoly>>(b1));
        for (uint32_t ci = 0; ci < C; ++ci) {
            baby[ci][0] = y_in[ci][ky];
            auto pre = cc->EvalFastRotationPrecompute(y_in[ci][ky]);
            for (uint32_t b = 1; b < b1; ++b) {
                baby[ci][b] = cc->EvalFastRotation(y_in[ci][ky], b, 2 * N, pre);
            }
        }
        for (uint32_t co = 0; co < C_spec; ++co) {
            Ciphertext<DCRTPoly> w;
            for (uint32_t g = 0; g < g1; ++g) {
                Ciphertext<DCRTPoly> inner;
                bool hasInner = false;
                for (uint32_t ci = 0; ci < C; ++ci) {
                    for (uint32_t b = 0; b < b1; ++b) {
                        uint32_t d = g * b1 + b;
                        auto te0 = Clock::now();
                        Plaintext pt = cc->MakeCKKSPackedPlaintext(bsgsDiags[co][ci][ky][d], 1, bsgsLvl, nullptr, s);
                        pt->SetFormat(Format::EVALUATION);
                        auto te1 = Clock::now();
                        encodeMs += std::chrono::duration<double, std::milli>(te1 - te0).count();
                        auto prod = cc->EvalMult(baby[ci][b], pt);
                        if (!hasInner) {
                            inner = prod;
                            hasInner = true;
                        } else {
                            cc->EvalAddInPlace(inner, prod);
                        }
                    }
                }
                if (g > 0) inner = cc->EvalRotate(inner, static_cast<int32_t>(g * b1));
                if (g == 0) w = inner;
                else cc->EvalAddInPlace(w, inner);
            }
            cc->GetScheme()->ModReduceInternalInPlace(w, 1);
            auto w_bar = cc->EvalAutomorphism(w, 2 * N - 1, autoKeys);
            uint32_t idx = co * r_y + ky;
            H_even_flat[idx] = cc->EvalAdd(w, w_bar);
            auto diff = cc->EvalSub(w, w_bar);
            auto diffReal = cc->EvalMult(diff, ptNegI);
            cc->GetScheme()->ModReduceInternalInPlace(diffReal, 1);
            H_diff_real_flat[idx] = std::move(diffReal);
        }
    }
}

struct Stride64DiagSet {
    std::vector<std::vector<std::vector<std::complex<double>>>> diags;  // [8][8][4096]
    std::vector<std::vector<bool>> active;                              // [8][8]
    uint32_t nonzero_count = 0;
};

static Stride64DiagSet BuildStride64YDiags(
    const std::vector<std::vector<std::complex<double>>>& mat,
    uint32_t H,
    uint32_t s) {
    Stride64DiagSet out;
    out.diags.assign(8, std::vector<std::vector<std::complex<double>>>(
                            8, std::vector<std::complex<double>>(H * s, {0.0, 0.0})));
    out.active.assign(8, std::vector<bool>(8, false));
    for (uint32_t g = 0; g < 8; ++g) {
        uint32_t rotG = g * 8;
        for (uint32_t b = 0; b < 8; ++b) {
            bool nz = false;
            for (uint32_t r = 0; r < H; ++r) {
                uint32_t rowOut = (r + H - rotG) % H;
                uint32_t colIn = (r + b) % H;
                std::complex<double> v = mat[rowOut][colIn];
                if (std::abs(v) > 1e-14) {
                    nz = true;
                    for (uint32_t x = 0; x < s; ++x) {
                        out.diags[g][b][r * s + x] = v;
                    }
                }
            }
            out.active[g][b] = nz;
            if (nz) out.nonzero_count++;
        }
    }
    return out;
}

static std::vector<Ciphertext<DCRTPoly>> ComputeStride64BabySteps(
    const CryptoContext<DCRTPoly>& cc,
    const Ciphertext<DCRTPoly>& ct,
    uint32_t s,
    uint32_t N) {
    std::vector<Ciphertext<DCRTPoly>> baby(8);
    baby[0] = ct;
    auto pre = cc->EvalFastRotationPrecompute(ct);
    for (uint32_t b = 1; b < 8; ++b) {
        baby[b] = cc->EvalFastRotation(ct, static_cast<int32_t>(b * s), 2 * N, pre);
    }
    return baby;
}

static Ciphertext<DCRTPoly> EvalStride64FromBaby(
    const CryptoContext<DCRTPoly>& cc,
    const std::vector<Ciphertext<DCRTPoly>>& baby,
    const Stride64DiagSet& ds,
    uint32_t H,
    uint32_t s,
    double& encodeMs) {
    uint32_t lvl = baby[0]->GetLevel();
    uint32_t slots = H * s;
    Ciphertext<DCRTPoly> acc;
    bool hasAcc = false;
    for (uint32_t g = 0; g < 8; ++g) {
        Ciphertext<DCRTPoly> inner;
        bool hasInner = false;
        for (uint32_t b = 0; b < 8; ++b) {
            if (!ds.active[g][b]) continue;
            auto te0 = Clock::now();
            Plaintext pt = cc->MakeCKKSPackedPlaintext(ds.diags[g][b], 1, lvl, nullptr, slots);
            pt->SetFormat(Format::EVALUATION);
            auto te1 = Clock::now();
            encodeMs += std::chrono::duration<double, std::milli>(te1 - te0).count();
            auto prod = cc->EvalMult(baby[b], pt);
            if (!hasInner) {
                inner = prod;
                hasInner = true;
            } else {
                cc->EvalAddInPlace(inner, prod);
            }
        }
        if (!hasInner) continue;
        if (g > 0) {
            inner = cc->EvalRotate(inner, static_cast<int32_t>(g * 8 * s));
        }
        if (!hasAcc) {
            acc = inner;
            hasAcc = true;
        } else {
            cc->EvalAddInPlace(acc, inner);
        }
    }
    cc->GetScheme()->ModReduceInternalInPlace(acc, 1);
    return acc;
}

static std::vector<Ciphertext<DCRTPoly>> Eval4096BottleneckAndSkip(
    const CryptoContext<DCRTPoly>& cc,
    const RSNO2DWeights& wt,
    const std::vector<Ciphertext<DCRTPoly>>& v_boot,
    const std::vector<Ciphertext<DCRTPoly>>& H_ee,
    const std::vector<Ciphertext<DCRTPoly>>& H_eo,
    const std::vector<Ciphertext<DCRTPoly>>& H_oe,
    const std::vector<Ciphertext<DCRTPoly>>& H_oo,
    double& outLinMs,
    double& outPolyMs) {
    uint32_t C = wt.C;
    uint32_t C_spec = wt.C_spec;
    double c1 = wt.poly_c[1];
    double c3 = wt.poly_c[3];
    double ratio = c1 / c3;

    // Combine [H_ee (C_spec), H_eo (C_spec), H_oe (C_spec), (H_oo (C_spec))] at uniform lvl
    std::vector<Ciphertext<DCRTPoly>> allSpec;
    allSpec.insert(allSpec.end(), H_ee.begin(), H_ee.end());
    allSpec.insert(allSpec.end(), H_eo.begin(), H_eo.end());
    allSpec.insert(allSpec.end(), H_oe.begin(), H_oe.end());
    uint32_t off_ee = 0;
    uint32_t off_eo = C_spec;
    uint32_t off_oe = 2 * C_spec;
    uint32_t off_oo = 3 * C_spec;
    if (wt.use_hoo) {
        allSpec.insert(allSpec.end(), H_oo.begin(), H_oo.end());
    }
    uint32_t K_spec = static_cast<uint32_t>(allSpec.size());

    uint32_t lin_ee_off = 0;
    uint32_t ze_off = C;
    uint32_t zq_off = ze_off + wt.c_even_wide;
    uint32_t zox_off = zq_off + wt.c_eq_wide;
    uint32_t zoy_off = zox_off + wt.c_odd_wide;
    uint32_t lin_oo_off = zoy_off + wt.c_odd_wide;
    uint32_t zoo_off = lin_oo_off + C;
    uint32_t totalUpRows = zoy_off + wt.c_odd_wide + (wt.use_hoo ? (C + wt.c_oo_wide) : 0);

    std::vector<std::vector<double>> W_up_all(totalUpRows, std::vector<double>(K_spec, 0.0));
    for (uint32_t co = 0; co < C; ++co) {
        for (uint32_t c = 0; c < C_spec; ++c) {
            W_up_all[lin_ee_off + co][off_ee + c] = wt.W_lin[co][c];
        }
    }
    for (uint32_t we = 0; we < wt.c_even_wide; ++we) {
        for (uint32_t c = 0; c < C_spec; ++c) {
            W_up_all[ze_off + we][off_ee + c] = wt.W_even_up[we][c];
        }
    }
    for (uint32_t wq = 0; wq < wt.c_eq_wide; ++wq) {
        for (uint32_t c = 0; c < C_spec; ++c) {
            W_up_all[zq_off + wq][off_ee + c] = wt.W_eq_up[wq][c];
        }
    }
    for (uint32_t wo = 0; wo < wt.c_odd_wide; ++wo) {
        for (uint32_t c = 0; c < C_spec; ++c) {
            W_up_all[zox_off + wo][off_oe + c] = wt.W_ox_up[wo][c];
            W_up_all[zoy_off + wo][off_eo + c] = wt.W_oy_up[wo][c];
        }
    }
    if (wt.use_hoo) {
        for (uint32_t co = 0; co < C; ++co) {
            for (uint32_t c = 0; c < C_spec; ++c) {
                W_up_all[lin_oo_off + co][off_oo + c] = wt.W_lin_oo[co][c];
            }
        }
        for (uint32_t wo = 0; wo < wt.c_oo_wide; ++wo) {
            for (uint32_t c = 0; c < C_spec; ++c) {
                W_up_all[zoo_off + wo][off_oo + c] = wt.W_oo_up[wo][c];
            }
        }
    }

    auto tl0 = Clock::now();
    auto upProj = BatchScalarWeightedSum(cc, allSpec, W_up_all);
    auto tl1 = Clock::now();
    outLinMs = std::chrono::duration<double, std::milli>(tl1 - tl0).count();

    auto tp0 = Clock::now();
    std::vector<Ciphertext<DCRTPoly>> u_even(wt.c_even_wide);
    for (uint32_t we = 0; we < wt.c_even_wide; ++we) {
        auto& ze = upProj[ze_off + we];
        cc->EvalAddInPlace(ze, wt.b_e[we]);
        auto ze2 = cc->EvalSquare(ze);
        cc->GetScheme()->ModReduceInternalInPlace(ze2, 1);
        auto t = cc->EvalAdd(ze2, ratio);
        auto ue = cc->EvalMult(ze, t);
        cc->GetScheme()->ModReduceInternalInPlace(ue, 1);
        u_even[we] = std::move(ue);
    }

    std::vector<Ciphertext<DCRTPoly>> quadAll;
    quadAll.reserve(wt.c_eq_wide + 2 * wt.c_odd_wide + (wt.use_hoo ? wt.c_oo_wide : 0));
    for (uint32_t wq = 0; wq < wt.c_eq_wide; ++wq) {
        auto& zq = upProj[zq_off + wq];
        cc->EvalAddInPlace(zq, wt.b_eq[wq]);
        auto sq = cc->EvalSquare(zq);
        cc->GetScheme()->ModReduceInternalInPlace(sq, 1);
        quadAll.push_back(std::move(sq));
    }
    for (uint32_t wo = 0; wo < wt.c_odd_wide; ++wo) {
        auto sq = cc->EvalSquare(upProj[zox_off + wo]);
        cc->GetScheme()->ModReduceInternalInPlace(sq, 1);
        quadAll.push_back(std::move(sq));
    }
    for (uint32_t wo = 0; wo < wt.c_odd_wide; ++wo) {
        auto sq = cc->EvalSquare(upProj[zoy_off + wo]);
        cc->GetScheme()->ModReduceInternalInPlace(sq, 1);
        quadAll.push_back(std::move(sq));
    }
    if (wt.use_hoo) {
        for (uint32_t wo = 0; wo < wt.c_oo_wide; ++wo) {
            auto sq = cc->EvalSquare(upProj[zoo_off + wo]);
            cc->GetScheme()->ModReduceInternalInPlace(sq, 1);
            quadAll.push_back(std::move(sq));
        }
    }
    auto tp1 = Clock::now();
    outPolyMs = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

    std::vector<std::vector<double>> W_e_dn(C, std::vector<double>(wt.c_even_wide));
    std::vector<std::vector<double>> W_q_dn(C, std::vector<double>(quadAll.size(), 0.0));
    for (uint32_t co = 0; co < C; ++co) {
        double g = c3 * wt.gamma_e[co];
        for (uint32_t we = 0; we < wt.c_even_wide; ++we) W_e_dn[co][we] = wt.W_even_down[co][we] * g;
        uint32_t qIdx = 0;
        for (uint32_t wq = 0; wq < wt.c_eq_wide; ++wq) W_q_dn[co][qIdx++] = wt.W_eq_down[co][wq] * wt.gamma_eq[co];
        for (uint32_t wo = 0; wo < wt.c_odd_wide; ++wo) W_q_dn[co][qIdx++] = wt.W_ox_down[co][wo] * wt.gamma_ox[co];
        for (uint32_t wo = 0; wo < wt.c_odd_wide; ++wo) W_q_dn[co][qIdx++] = wt.W_oy_down[co][wo] * wt.gamma_oy[co];
        if (wt.use_hoo) {
            for (uint32_t wo = 0; wo < wt.c_oo_wide; ++wo) W_q_dn[co][qIdx++] = wt.W_oo_down[co][wo] * wt.gamma_oo[co];
        }
    }

    auto tl2 = Clock::now();
    auto y_e = BatchScalarWeightedSum(cc, u_even, W_e_dn);
    auto y_q = BatchScalarWeightedSum(cc, quadAll, W_q_dn);
    auto tl3 = Clock::now();
    outLinMs += std::chrono::duration<double, std::milli>(tl3 - tl2).count();

    auto tp2 = Clock::now();
    std::vector<Ciphertext<DCRTPoly>> v_out(C);
    for (uint32_t co = 0; co < C; ++co) {
        auto delta = cc->EvalAdd(upProj[lin_ee_off + co], y_e[co]);
        cc->EvalAddInPlace(delta, y_q[co]);
        if (wt.use_hoo) {
            cc->EvalAddInPlace(delta, upProj[lin_oo_off + co]);
        }
        cc->EvalAddInPlace(delta, wt.b_out[co]);
        v_out[co] = cc->EvalAdd(v_boot[co], delta);
    }
    auto tp3 = Clock::now();
    outPolyMs += std::chrono::duration<double, std::milli>(tp3 - tp2).count();
    return v_out;
}

static void WriteSummaryJSON(const std::string& path, const std::string& jsonBody) {
    std::ofstream ofs(path);
    ofs << jsonBody << "\n";
}

int main(int argc, char** argv) {
  try {
    std::string mode = "rsno2d";
    std::string weightsPath = "gate2/weights/rsno_2d_cardiac_v2_64x64.json";
    std::string outPath = "";
    uint32_t trajIdx = 0;
    uint32_t nSteps = 1;
    std::vector<uint32_t> levelBudget = {3, 3};
    uint32_t numDigits = 4;
    uint32_t scaleMod = 49;
    uint32_t firstMod = 58;
    uint32_t levelsRem = 7;
    int pathMode = 2;
    int32_t startLvlArg = -1;
    std::string keyDistStr = "UNIFORM_TERNARY";
    std::string weights2Path;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--weights" && i + 1 < argc) weightsPath = argv[++i];
        else if (a == "--weights2" && i + 1 < argc) weights2Path = argv[++i];
        else if (a == "--out" && i + 1 < argc) outPath = argv[++i];
        else if (a == "--traj" && i + 1 < argc) trajIdx = std::stoul(argv[++i]);
        else if (a == "--steps" && i + 1 < argc) nSteps = std::stoul(argv[++i]);
        else if (a == "--digits" && i + 1 < argc) numDigits = std::stoul(argv[++i]);
        else if (a == "--scale" && i + 1 < argc) scaleMod = std::stoul(argv[++i]);
        else if (a == "--first" && i + 1 < argc) firstMod = std::stoul(argv[++i]);
        else if (a == "--rem" && i + 1 < argc) levelsRem = std::stoul(argv[++i]);
        else if (a == "--path" && i + 1 < argc) pathMode = std::stoi(argv[++i]);
        else if (a == "--start_lvl" && i + 1 < argc) startLvlArg = std::stoi(argv[++i]);
        else if (a == "--keydist" && i + 1 < argc) keyDistStr = argv[++i];
        else if (a == "--lb" && i + 2 < argc) {
            levelBudget[0] = std::stoul(argv[++i]);
            levelBudget[1] = std::stoul(argv[++i]);
        }
    }
    SecretKeyDist skDist = (keyDistStr == "SPARSE_ENCAPSULATED") ? SPARSE_ENCAPSULATED : UNIFORM_TERNARY;

    RSNO2DWeights wt = LoadWeights2D(weightsPath);
    const uint32_t s = wt.W;  // s = 64
    const uint32_t H = wt.H;  // 64
    const uint32_t C = wt.C;  // 2
    const uint32_t C_spec = wt.C_spec;  // 4
    const uint32_t r_y = wt.r_y;
    const uint32_t k_x = wt.k_x;
    const uint32_t N = 65536;
    const uint32_t log2s = Log2Pow2(s);
    const uint32_t batchSlots = (mode == "bsgs2d_4096" || mode == "bsgs2d_4096_2l") ? (H * s) : s;
    std::vector<uint32_t> bsgsDim = {0, 0};

    uint32_t bootDepth = FHECKKSRNS::GetBootstrapDepth(levelBudget, skDist);
    uint32_t totalDepth = bootDepth + levelsRem;

    std::cout << "=== RSNO Gate 2 (2D Cardiac 64x64) Evaluator ===\n";
    std::cout << "Mode: " << mode << " | N=" << N << " | H=" << H << " W=s=" << s << " batchSlots=" << batchSlots
              << " | C_spec=" << C_spec << " r_y=" << r_y << " k_x=" << k_x
              << " | lb={" << levelBudget[0] << "," << levelBudget[1] << "}"
              << " | keydist=" << keyDistStr
              << " | bootDepth=" << bootDepth << " rem=" << levelsRem << " totalDepth=" << totalDepth
              << " | digits=" << numDigits << " scale=" << scaleMod << " first=" << firstMod
              << " | steps=" << nSteps << " traj=" << trajIdx << std::endl;

    CCParams<CryptoContextCKKSRNS> parameters;
    parameters.SetSecretKeyDist(skDist);
    parameters.SetSecurityLevel(HEStd_NotSet);
    parameters.SetCKKSDataType(COMPLEX);
    parameters.SetRingDim(N);
    parameters.SetBatchSize(batchSlots);
    parameters.SetScalingTechnique(FLEXIBLEAUTO);
    parameters.SetScalingModSize(scaleMod);
    parameters.SetFirstModSize(firstMod);
    parameters.SetNumLargeDigits(numDigits);
    parameters.SetKeySwitchTechnique(HYBRID);
    parameters.SetMultiplicativeDepth(totalDepth);

    CryptoContext<DCRTPoly> cc = GenCryptoContext(parameters);
    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);
    cc->Enable(ADVANCEDSHE);
    cc->Enable(FHE);

    double log2Q = 0.0, log2P = 0.0;
    double log2QP = ComputeLog2QP(cc, log2Q, log2P);
    std::cout << std::fixed << std::setprecision(2)
              << "log2(Q)=" << log2Q << " | log2(P)=" << log2P
              << " | log2(QP)=" << log2QP << " (128-bit UNIFORM_TERNARY limit <= 1747.0)" << std::endl;
    if (log2QP > 1747.0) {
        std::cerr << "[FAIL] log2(QP) exceeds 1747 bits for N=65536 128-bit security!" << std::endl;
        return 2;
    }

    auto kp = cc->KeyGen();
    cc->EvalMultKeyGen(kp.secretKey);
    cc->EvalAutomorphismKeyGen(kp.secretKey, {2 * N - 1});

    auto fhe = std::dynamic_pointer_cast<FHECKKSRNS>(cc->GetScheme()->GetFHE());
    if (mode == "rsno2d" || mode == "rsno2d_2l" || mode == "boot_only_s64") {
        cc->EvalBootstrapSetup(levelBudget, bsgsDim, s);
        cc->EvalBootstrapKeyGen(kp.secretKey, s);
        if (mode == "rsno2d" || mode == "rsno2d_2l") {
            fhe->EvalBootstrapRSNOPrecompute(*cc, s);
        }
    } else if (mode == "bsgs2d_op") {
        // b1 = 8, g1 = 8 for s = 64 -> 7 baby + 7 giant = 14 rotations
        std::vector<int32_t> rotIdx;
        for (uint32_t b = 1; b < 8; ++b) rotIdx.push_back(static_cast<int32_t>(b));
        for (uint32_t g = 1; g < 8; ++g) rotIdx.push_back(static_cast<int32_t>(g * 8));
        cc->EvalRotateKeyGen(kp.secretKey, rotIdx);
    } else if (mode == "bsgs2d_closed") {
        cc->EvalBootstrapSetup(levelBudget, bsgsDim, s);
        cc->EvalBootstrapKeyGen(kp.secretKey, s);
        std::vector<int32_t> rotIdx;
        for (uint32_t b = 1; b < 8; ++b) rotIdx.push_back(static_cast<int32_t>(b));
        for (uint32_t g = 1; g < 8; ++g) rotIdx.push_back(static_cast<int32_t>(g * 8));
        cc->EvalRotateKeyGen(kp.secretKey, rotIdx);
    } else if (mode == "bsgs2d_4096" || mode == "bsgs2d_4096_2l") {
        cc->EvalBootstrapSetup(levelBudget, bsgsDim, batchSlots);
        cc->EvalBootstrapKeyGen(kp.secretKey, batchSlots);
        std::vector<int32_t> rotIdx;
        for (uint32_t b = 1; b < 8; ++b) rotIdx.push_back(static_cast<int32_t>(b * s));
        for (uint32_t g = 1; g < 8; ++g) rotIdx.push_back(static_cast<int32_t>(g * 8 * s));
        for (uint32_t b = 1; b < 8; ++b) rotIdx.push_back(static_cast<int32_t>(b));
        for (uint32_t g = 1; g < 8; ++g) rotIdx.push_back(static_cast<int32_t>(g * 8));
        for (uint32_t g = 1; g <= 8; ++g) rotIdx.push_back(-static_cast<int32_t>(g * 8));
        std::sort(rotIdx.begin(), rotIdx.end());
        rotIdx.erase(std::unique(rotIdx.begin(), rotIdx.end()), rotIdx.end());
        cc->EvalRotateKeyGen(kp.secretKey, rotIdx);
    } else {
        throw std::runtime_error("Unknown mode: " + mode);
    }

    const auto& autoKeys = cc->GetEvalAutomorphismKeyMap(kp.publicKey->GetKeyTag());
    const GaloisMap gm = BuildSparseGaloisMap(s);
    std::cout << "KeyGen complete | VmHWM = " << GetVmHWM_MB() << " MB" << std::endl;

    if (mode == "boot_only_s64") {
        // Benchmark s=64 bootstrapping on row 32 of Voltage
        const auto& rowVec = wt.x_norm_init.at(trajIdx)[0][H / 2];
        Plaintext pt0 = cc->MakeCKKSPackedPlaintext(rowVec, 1, totalDepth - 1, nullptr, s);
        Ciphertext<DCRTPoly> ct = cc->Encrypt(kp.publicKey, pt0);

        auto t0 = Clock::now();
        auto b1 = NormalizeAfterBoot(cc, cc->EvalBootstrap(ct));
        auto t1 = Clock::now();
        double bootMs1 = std::chrono::duration<double, std::milli>(t1 - t0).count();

        auto prep2 = PrepareForBoot(cc, ct, totalDepth);
        auto t2 = Clock::now();
        auto b2 = NormalizeAfterBoot(cc, cc->EvalBootstrap(prep2));
        auto t3 = Clock::now();
        double bootMs2 = std::chrono::duration<double, std::milli>(t3 - t2).count();
        double bootMs = 0.5 * (bootMs1 + bootMs2);

        double maxIm = 0.0;
        auto dec = DecryptRealPhysical(cc, kp.secretKey, b2, s, nullptr, maxIm);
        double maxErr = 0.0, s2 = 0.0;
        for (uint32_t j = 0; j < s; ++j) {
            double d = std::abs(dec[j] - rowVec[j]);
            maxErr = std::max(maxErr, d);
            s2 += d * d;
        }
        double rmse = std::sqrt(s2 / static_cast<double>(s));
        double precBits = -std::log2(std::max(maxErr, 1e-16));
        // Spectral DCT-II mode noise over k=0..k_x-1
        double sig2 = 0.0;
        for (uint32_t k = 0; k < k_x; ++k) {
            double acc = 0.0;
            for (uint32_t j = 0; j < s; ++j) {
                acc += (dec[j] - rowVec[j]) * std::cos(kPi * (2.0 * j + 1.0) * k / (2.0 * s));
            }
            double dm = acc / static_cast<double>(s);
            sig2 += dm * dm;
        }
        double sigModeRms = std::sqrt(sig2 / static_cast<double>(k_x));
        uint32_t bootLvl = b2->GetLevel();

        std::cout << "[BOOT_ONLY_S64] boot_ms=" << std::fixed << std::setprecision(1) << bootMs
                  << " (run1=" << bootMs1 << ", run2=" << bootMs2 << ")"
                  << " | boot_lvl=" << bootLvl << " rem_after=" << (totalDepth - bootLvl)
                  << " | prec_bits=" << std::setprecision(2) << precBits
                  << " | max_err=" << std::scientific << std::setprecision(3) << maxErr
                  << " | rmse=" << rmse << " | sigma_mode_rms=" << sigModeRms
                  << " | VmHWM=" << std::fixed << std::setprecision(1) << GetVmHWM_MB() << " MB" << std::endl;

        if (!outPath.empty()) {
            rapidjson::Document d;
            d.SetObject();
            auto& alloc = d.GetAllocator();
            d.AddMember("mode", "boot_only_s64", alloc);
            d.AddMember("N", N, alloc);
            d.AddMember("s", s, alloc);
            d.AddMember("total_depth", totalDepth, alloc);
            d.AddMember("boot_depth", bootDepth, alloc);
            d.AddMember("rem_levels", levelsRem, alloc);
            d.AddMember("scale_mod", scaleMod, alloc);
            d.AddMember("first_mod", firstMod, alloc);
            d.AddMember("log2_QP", log2QP, alloc);
            d.AddMember("boot_ms", bootMs, alloc);
            d.AddMember("boot_ms_1", bootMs1, alloc);
            d.AddMember("boot_ms_2", bootMs2, alloc);
            d.AddMember("boot_lvl", bootLvl, alloc);
            d.AddMember("boot_prec_bits", precBits, alloc);
            d.AddMember("boot_max_err", maxErr, alloc);
            d.AddMember("boot_rmse", rmse, alloc);
            d.AddMember("boot_sigma_mode_rms", sigModeRms, alloc);
            d.AddMember("vmhwm_mb", GetVmHWM_MB(), alloc);
            rapidjson::StringBuffer sb;
            rapidjson::Writer<rapidjson::StringBuffer> writer(sb);
            d.Accept(writer);
            WriteSummaryJSON(outPath, sb.GetString());
        }
        return 0;
    }

    if (mode == "rsno2d") {
        // State stays at level = totalDepth - 2 (e.g., 25 when totalDepth = 27)
        uint32_t stateLvl = totalDepth - 2;
        std::vector<std::vector<Ciphertext<DCRTPoly>>> v_cur(C, std::vector<Ciphertext<DCRTPoly>>(H));
        for (uint32_t c = 0; c < C; ++c) {
            for (uint32_t y = 0; y < H; ++y) {
                std::vector<std::complex<double>> x_slots(s);
                for (uint32_t l = 0; l < s; ++l) {
                    double v0 = wt.x_norm_init[trajIdx][c][y][gm.j_of_l[l]];
                    if (std::abs(v0) < 1e-12) v0 = 0.0;
                    x_slots[l] = std::complex<double>(v0, 0.0);
                }
                Plaintext pt = cc->MakeCKKSPackedPlaintext(x_slots, 1, stateLvl, nullptr, s);
                v_cur[c][y] = cc->Encrypt(kp.publicKey, pt);
            }
        }

        // Precompute spectral kernel plaintexts & odd-sign plaintext lazily on step 1
        bool cachesBuilt = false;
        std::vector<std::vector<std::vector<std::vector<Plaintext>>>> ptxtR;  // [C_spec][C][r_y][1]
        Plaintext ptxtOddSign;

        // Keep step predictions [step][C][H][W]
        std::vector<std::vector<std::vector<std::vector<double>>>> preds;
        preds.push_back(wt.x_norm_init[trajIdx]);
        std::vector<double> stepTimesMs;
        std::vector<double> tFwdYList, tHalfEncList, tSpecHalfDecList, tRowsLinList, tRowsPolyList;
        std::vector<double> stepMaxErrV, stepMaxErrR, stepRmseV, stepRmseR;

        for (uint32_t st = 1; st <= nSteps; ++st) {
            auto t0 = Clock::now();
            // 1. Forward y-DCT: 64 -> r_y (lvl stateLvl -> totalDepth - 1)
            auto y_in = ForwardYDCT(cc, v_cur, H, r_y);
            auto tAfterFwdY = Clock::now();

            // 2. r_y * C HalfEnc calls
            std::vector<std::vector<Ciphertext<DCRTPoly>>> enc(C, std::vector<Ciphertext<DCRTPoly>>(r_y));
            std::vector<std::vector<uint32_t>> corr(C, std::vector<uint32_t>(r_y, 0));
            for (uint32_t c = 0; c < C; ++c) {
                for (uint32_t ky = 0; ky < r_y; ++ky) {
                    auto ctPrep = PrepareForBoot(cc, y_in[c][ky], totalDepth);
                    enc[c][ky] = fhe->EvalBootstrapHalfEnc(ctPrep, &corr[c][ky]);
                    enc[c][ky]->SetSlots(2 * s);
                }
            }
            auto tAfterHalfEnc = Clock::now();

            if (!cachesBuilt) {
                uint32_t encLvl = enc[0][0]->GetLevel();
                ptxtR.assign(C_spec, std::vector<std::vector<std::vector<Plaintext>>>(
                                     C, std::vector<std::vector<Plaintext>>(r_y, std::vector<Plaintext>(1))));
                for (uint32_t co = 0; co < C_spec; ++co) {
                    for (uint32_t ci = 0; ci < C; ++ci) {
                        for (uint32_t ky = 0; ky < r_y; ++ky) {
                            std::vector<std::complex<double>> vec(2 * s, {0.0, 0.0});
                            // DC mode k_x = 0 gets exact 0.5 factor!
                            double r0 = 0.5 * wt.R[co][ci][ky][0];
                            if (std::abs(r0) < 1e-12) r0 = 0.0;
                            vec[BitReverse(0, log2s)] = std::complex<double>(r0, 0.0);
                            for (uint32_t kx = 1; kx < k_x; ++kx) {
                                double rk = wt.R[co][ci][ky][kx];
                                if (std::abs(rk) < 1e-12) rk = 0.0;
                                vec[BitReverse(kx, log2s)] = std::complex<double>(rk, 0.0);
                            }
                            Plaintext pt = cc->MakeCKKSPackedPlaintext(vec, 1, encLvl, nullptr, 2 * s);
                            pt->SetFormat(Format::EVALUATION);
                            ptxtR[co][ci][ky][0] = pt;
                        }
                    }
                }
            }

            // 3. 2D spectral mixing + HalfDec + Conjugation
            std::vector<Ciphertext<DCRTPoly>> H_even_flat(C_spec * r_y);
            std::vector<Ciphertext<DCRTPoly>> H_diff_real_flat(C_spec * r_y);
            for (uint32_t co = 0; co < C_spec; ++co) {
                for (uint32_t ky = 0; ky < r_y; ++ky) {
                    Ciphertext<DCRTPoly> acc;
                    for (uint32_t ci = 0; ci < C; ++ci) {
                        auto prod = cc->EvalMult(enc[ci][ky], ptxtR[co][ci][ky][0]);
                        if (ci == 0) acc = prod;
                        else cc->EvalAddInPlace(acc, prod);
                    }
                    cc->GetScheme()->ModReduceInternalInPlace(acc, 1);
                    if (pathMode == 2) {
                        cc->EvalAddInPlaceNoCheck(acc, cc->EvalRotate(acc, static_cast<int32_t>(s)));
                    }
                    acc->SetSlots(s);

                    auto w = fhe->EvalBootstrapHalfDec(acc, pathMode, corr[0][0]);
                    w = NormalizeAfterBoot(cc, std::move(w));
                    if (!cachesBuilt && co == 0 && ky == 0) {
                        uint32_t wLvl = w->GetLevel();
                        std::vector<std::complex<double>> svec(s);
                        for (uint32_t l = 0; l < s; ++l) {
                            svec[l] = std::complex<double>(0.0, -gm.sign_of_l[l]);
                        }
                        ptxtOddSign = cc->MakeCKKSPackedPlaintext(svec, 1, wLvl, nullptr, s);
                        ptxtOddSign->SetFormat(Format::EVALUATION);
                        cachesBuilt = true;
                    }
                    auto w_bar = cc->EvalAutomorphism(w, 2 * N - 1, autoKeys);
                    uint32_t idx = co * r_y + ky;
                    H_even_flat[idx] = cc->EvalAdd(w, w_bar);
                    auto diff = cc->EvalSub(w, w_bar);
                    auto diffReal = cc->EvalMult(diff, ptxtOddSign);
                    cc->GetScheme()->ModReduceInternalInPlace(diffReal, 1);
                    H_diff_real_flat[idx] = std::move(diffReal);
                }
            }
            auto tAfterSpecHalfDec = Clock::now();

            // 4. Row-loop fused Inv y-DCT + Parity-Exact bottlenecks + Euler skip
            double rowsLinMs = 0.0, rowsPolyMs = 0.0;
            v_cur = EvalRowsBottleneckAndSkip(cc, wt, v_cur, H_even_flat, H_diff_real_flat, &rowsLinMs, &rowsPolyMs);

            auto t1 = Clock::now();
            double fwdYMs = std::chrono::duration<double, std::milli>(tAfterFwdY - t0).count();
            double halfEncMs = std::chrono::duration<double, std::milli>(tAfterHalfEnc - tAfterFwdY).count();
            double specHalfDecMs = std::chrono::duration<double, std::milli>(tAfterSpecHalfDec - tAfterHalfEnc).count();
            double dtMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
            stepTimesMs.push_back(dtMs);
            tFwdYList.push_back(fwdYMs);
            tHalfEncList.push_back(halfEncMs);
            tSpecHalfDecList.push_back(specHalfDecMs);
            tRowsLinList.push_back(rowsLinMs);
            tRowsPolyList.push_back(rowsPolyMs);

            // Decrypt full 64x64x2 state to verify accuracy against PyTorch plaintext
            std::vector<std::vector<std::vector<double>>> decField(
                C, std::vector<std::vector<double>>(H, std::vector<double>(s, 0.0)));
            double worstIm = 0.0;
            for (uint32_t c = 0; c < C; ++c) {
                for (uint32_t y = 0; y < H; ++y) {
                    double im = 0.0;
                    decField[c][y] = DecryptRealPhysical(cc, kp.secretKey, v_cur[c][y], s, &gm, im);
                    worstIm = std::max(worstIm, im);
                }
            }
            preds.push_back(decField);
            std::vector<double> mxE, rmE;
            ComputeFieldErrors(decField, wt.rollout_norm[trajIdx][st], C, H, s, mxE, rmE);
            stepMaxErrV.push_back(mxE[0]);
            stepMaxErrR.push_back(mxE[1]);
            stepRmseV.push_back(rmE[0]);
            stepRmseR.push_back(rmE[1]);

            std::cout << "Step " << std::setw(2) << st
                      << " | dt=" << std::fixed << std::setprecision(1) << dtMs << " ms"
                      << " (fwdY=" << fwdYMs << ", halfEnc=" << halfEncMs
                      << ", specHalfDec=" << specHalfDecMs << ", rowsLin=" << rowsLinMs
                      << ", rowsPoly=" << rowsPolyMs << ")"
                      << " | lvl=" << v_cur[0][0]->GetLevel()
                      << " | V_max_err=" << std::scientific << std::setprecision(3) << mxE[0]
                      << " (rmse=" << rmE[0] << ")"
                      << " | r_max_err=" << mxE[1] << " (rmse=" << rmE[1] << ")"
                      << " | VmHWM=" << std::fixed << std::setprecision(1) << GetVmHWM_MB() << " MB"
                      << std::endl;

            if (!outPath.empty()) {
                auto meanVecStep = [](const std::vector<double>& v) {
                    return v.empty() ? 0.0 : std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
                };
                rapidjson::Document d;
                d.SetObject();
                auto& alloc = d.GetAllocator();
                d.AddMember("mode", "rsno2d", alloc);
                d.AddMember("N", N, alloc);
                d.AddMember("H", H, alloc);
                d.AddMember("W", s, alloc);
                d.AddMember("C_spec", C_spec, alloc);
                d.AddMember("r_y", r_y, alloc);
                d.AddMember("k_x", k_x, alloc);
                d.AddMember("use_hoo", wt.use_hoo, alloc);
                d.AddMember("c_oo_wide", wt.c_oo_wide, alloc);
                d.AddMember("log2_QP", log2QP, alloc);
                d.AddMember("scale_mod", scaleMod, alloc);
                d.AddMember("first_mod", firstMod, alloc);
                d.AddMember("rem_levels", levelsRem, alloc);
                d.AddMember("n_steps", nSteps, alloc);
                d.AddMember("completed_steps", static_cast<uint32_t>(stepTimesMs.size()), alloc);
                d.AddMember("traj_idx", trajIdx, alloc);
                d.AddMember("mean_step_ms", meanVecStep(stepTimesMs), alloc);
                d.AddMember("vmhwm_mb", GetVmHWM_MB(), alloc);

                rapidjson::Value ptimes(rapidjson::kObjectType);
                ptimes.AddMember("fwdY_ms", meanVecStep(tFwdYList), alloc);
                ptimes.AddMember("halfEnc_ms", meanVecStep(tHalfEncList), alloc);
                ptimes.AddMember("specHalfDec_ms", meanVecStep(tSpecHalfDecList), alloc);
                ptimes.AddMember("rowsLin_ms", meanVecStep(tRowsLinList), alloc);
                ptimes.AddMember("rowsPoly_ms", meanVecStep(tRowsPolyList), alloc);
                ptimes.AddMember("total_ms", meanVecStep(stepTimesMs), alloc);
                d.AddMember("phase_times_ms", ptimes, alloc);

                auto pushVec = [&](const char* k, const std::vector<double>& v) {
                    rapidjson::Value a(rapidjson::kArrayType);
                    for (double x : v) a.PushBack(x, alloc);
                    d.AddMember(rapidjson::Value(k, alloc), a, alloc);
                };
                pushVec("step_times_ms", stepTimesMs);
                pushVec("step_max_err_V", stepMaxErrV);
                pushVec("step_max_err_r", stepMaxErrR);
                pushVec("step_rmse_V", stepRmseV);
                pushVec("step_rmse_r", stepRmseR);

                rapidjson::Value p5(rapidjson::kArrayType);
                for (const auto& stV : preds) {
                    rapidjson::Value p4(rapidjson::kArrayType);
                    for (const auto& chV : stV) {
                        rapidjson::Value p3(rapidjson::kArrayType);
                        for (const auto& rowV : chV) {
                            rapidjson::Value p2(rapidjson::kArrayType);
                            for (double val : rowV) p2.PushBack(val, alloc);
                            p3.PushBack(p2, alloc);
                        }
                        p4.PushBack(p3, alloc);
                    }
                    p5.PushBack(p4, alloc);
                }
                d.AddMember("pred_norm", p5, alloc);

                rapidjson::StringBuffer sb;
                rapidjson::Writer<rapidjson::StringBuffer> writer(sb);
                d.Accept(writer);
                WriteSummaryJSON(outPath, sb.GetString());
            }
        }

        auto meanVec = [](const std::vector<double>& v) {
            return v.empty() ? 0.0 : std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
        };
        double meanStepMs = meanVec(stepTimesMs);
        std::cout << "Summary [RSNO2D]: mean_step_ms=" << std::fixed << std::setprecision(1) << meanStepMs
                  << " | step1_V_max=" << std::scientific << stepMaxErrV[0]
                  << " | step1_r_max=" << stepMaxErrR[0]
                  << " | VmHWM=" << std::fixed << std::setprecision(1) << GetVmHWM_MB() << " MB" << std::endl;
        if (!outPath.empty()) {
            std::cout << "Saved RSNO2D output to " << outPath << std::endl;
        }
    } else if (mode == "bsgs2d_op") {
        // Matched Mode-Compressed 2D 1-Way Complex BSGS operator (b1=8, g1=8 for s=64), no bootstrap keys
        uint32_t startLvl = (startLvlArg >= 0) ? static_cast<uint32_t>(startLvlArg) : bootDepth;
        uint32_t b1 = 8, g1 = 8;
        auto bsgsDiags = BuildBSGS2DDiags(wt, s, k_x, b1, g1);

        std::vector<std::vector<Ciphertext<DCRTPoly>>> v_cur(C, std::vector<Ciphertext<DCRTPoly>>(H));
        for (uint32_t c = 0; c < C; ++c) {
            for (uint32_t y = 0; y < H; ++y) {
                std::vector<double> x_row(wt.x_norm_init[trajIdx][c][y]);
                for (double& v0 : x_row) {
                    if (std::abs(v0) < 1e-12) v0 = 0.0;
                }
                Plaintext pt = cc->MakeCKKSPackedPlaintext(x_row, 1, startLvl, nullptr, s);
                v_cur[c][y] = cc->Encrypt(kp.publicKey, pt);
            }
        }

        auto t0 = Clock::now();
        auto y_in = ForwardYDCT(cc, v_cur, H, r_y);  // lvl startLvl + 1
        uint32_t bsgsLvl = y_in[0][0]->GetLevel();

        double encodeMs = 0.0;
        std::vector<Ciphertext<DCRTPoly>> H_even_flat, H_diff_real_flat;
        RunComplexXBSGS_S64(cc, autoKeys, wt, bsgsDiags, y_in, N, s, b1, g1, H_even_flat, H_diff_real_flat, encodeMs);

        auto v_out = EvalRowsBottleneckAndSkip(cc, wt, v_cur, H_even_flat, H_diff_real_flat);
        auto t1 = Clock::now();
        double wallMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
        double pureEvalMs = wallMs - encodeMs;

        std::vector<std::vector<std::vector<double>>> decField(
            C, std::vector<std::vector<double>>(H, std::vector<double>(s, 0.0)));
        double worstIm = 0.0;
        for (uint32_t c = 0; c < C; ++c) {
            for (uint32_t y = 0; y < H; ++y) {
                double im = 0.0;
                decField[c][y] = DecryptRealPhysical(cc, kp.secretKey, v_out[c][y], s, nullptr, im);
                worstIm = std::max(worstIm, im);
            }
        }
        std::vector<double> mxE, rmE;
        ComputeFieldErrors(decField, wt.step1_out_norm[trajIdx], C, H, s, mxE, rmE);

        double towersAtBsgs = static_cast<double>(totalDepth + 1 - bsgsLvl);
        double cachedPtxtMB = (static_cast<double>(C_spec * C * r_y * s) * towersAtBsgs * static_cast<double>(N) * 8.0) / (1024.0 * 1024.0);

        std::cout << "Summary [BSGS2D_OP]: pure_eval_ms=" << std::fixed << std::setprecision(1) << pureEvalMs
                  << " (encode=" << encodeMs << ") | out_lvl=" << v_out[0][0]->GetLevel()
                  << " | step1_V_max_err=" << std::scientific << mxE[0]
                  << " | step1_r_max_err=" << mxE[1]
                  << " | est_cached_ptxt_MB=" << std::fixed << std::setprecision(1) << cachedPtxtMB
                  << " | VmHWM=" << GetVmHWM_MB() << " MB" << std::endl;

        if (!outPath.empty()) {
            rapidjson::Document d;
            d.SetObject();
            auto& alloc = d.GetAllocator();
            d.AddMember("mode", "bsgs2d_op", alloc);
            d.AddMember("N", N, alloc);
            d.AddMember("r_y", r_y, alloc);
            d.AddMember("k_x", k_x, alloc);
            d.AddMember("start_lvl", startLvl, alloc);
            d.AddMember("total_depth", totalDepth, alloc);
            d.AddMember("log2_QP", log2QP, alloc);
            d.AddMember("pure_eval_step_ms", pureEvalMs, alloc);
            d.AddMember("encode_ms", encodeMs, alloc);
            d.AddMember("step1_max_err_V", mxE[0], alloc);
            d.AddMember("step1_max_err_r", mxE[1], alloc);
            d.AddMember("step1_rmse_V", rmE[0], alloc);
            d.AddMember("step1_rmse_r", rmE[1], alloc);
            d.AddMember("est_cached_ptxt_mb", cachedPtxtMB, alloc);
            d.AddMember("vmhwm_mb", GetVmHWM_MB(), alloc);
            rapidjson::StringBuffer sb;
            rapidjson::Writer<rapidjson::StringBuffer> writer(sb);
            d.Accept(writer);
            WriteSummaryJSON(outPath, sb.GetString());
        }
    } else if (mode == "bsgs2d_closed") {
        uint32_t b1 = 8, g1 = 8;
        auto bsgsDiags = BuildBSGS2DDiags(wt, s, k_x, b1, g1);

        uint32_t stateLvl = totalDepth - 2;
        std::vector<std::vector<Ciphertext<DCRTPoly>>> v_cur(C, std::vector<Ciphertext<DCRTPoly>>(H));
        for (uint32_t c = 0; c < C; ++c) {
            for (uint32_t y = 0; y < H; ++y) {
                std::vector<double> x_row(wt.x_norm_init[trajIdx][c][y]);
                for (double& v0 : x_row) {
                    if (std::abs(v0) < 1e-12) v0 = 0.0;
                }
                Plaintext pt = cc->MakeCKKSPackedPlaintext(x_row, 1, stateLvl, nullptr, s);
                v_cur[c][y] = cc->Encrypt(kp.publicKey, pt);
            }
        }

        std::vector<std::vector<std::vector<std::vector<double>>>> preds;
        preds.push_back(wt.x_norm_init[trajIdx]);
        std::vector<double> stepTimesMs, tFwdYList, tBootList, tBsgsList, tEncList, tRowsLinList, tRowsPolyList;
        std::vector<double> stepMaxErrV, stepMaxErrR, stepRmseV, stepRmseR;
        double bsgsLvlObserved = static_cast<double>(bootDepth);

        for (uint32_t st = 1; st <= nSteps; ++st) {
            auto t0 = Clock::now();
            auto y_in = ForwardYDCT(cc, v_cur, H, r_y);  // totalDepth - 1
            auto tAfterFwdY = Clock::now();

            std::vector<std::vector<Ciphertext<DCRTPoly>>> y_boot(C, std::vector<Ciphertext<DCRTPoly>>(r_y));
            for (uint32_t c = 0; c < C; ++c) {
                for (uint32_t ky = 0; ky < r_y; ++ky) {
                    auto ctPrep = PrepareForBoot(cc, y_in[c][ky], totalDepth);
                    y_boot[c][ky] = NormalizeAfterBoot(cc, cc->EvalBootstrap(ctPrep));
                }
            }
            auto tAfterBoot = Clock::now();
            bsgsLvlObserved = static_cast<double>(y_boot[0][0]->GetLevel());

            double encodeMs = 0.0;
            std::vector<Ciphertext<DCRTPoly>> H_even_flat, H_diff_real_flat;
            RunComplexXBSGS_S64(cc, autoKeys, wt, bsgsDiags, y_boot, N, s, b1, g1, H_even_flat, H_diff_real_flat, encodeMs);
            auto tAfterBsgs = Clock::now();

            double rowsLinMs = 0.0, rowsPolyMs = 0.0;
            v_cur = EvalRowsBottleneckAndSkip(cc, wt, v_cur, H_even_flat, H_diff_real_flat, &rowsLinMs, &rowsPolyMs);
            auto t1 = Clock::now();

            double fwdYMs = std::chrono::duration<double, std::milli>(tAfterFwdY - t0).count();
            double bootMs = std::chrono::duration<double, std::milli>(tAfterBoot - tAfterFwdY).count();
            double bsgsPureMs = std::chrono::duration<double, std::milli>(tAfterBsgs - tAfterBoot).count() - encodeMs;
            double dtPureMs = std::chrono::duration<double, std::milli>(t1 - t0).count() - encodeMs;
            stepTimesMs.push_back(dtPureMs);
            tFwdYList.push_back(fwdYMs);
            tBootList.push_back(bootMs);
            tBsgsList.push_back(bsgsPureMs);
            tEncList.push_back(encodeMs);
            tRowsLinList.push_back(rowsLinMs);
            tRowsPolyList.push_back(rowsPolyMs);

            std::vector<std::vector<std::vector<double>>> decField(
                C, std::vector<std::vector<double>>(H, std::vector<double>(s, 0.0)));
            double worstIm = 0.0;
            for (uint32_t c = 0; c < C; ++c) {
                for (uint32_t y = 0; y < H; ++y) {
                    double im = 0.0;
                    decField[c][y] = DecryptRealPhysical(cc, kp.secretKey, v_cur[c][y], s, nullptr, im);
                    worstIm = std::max(worstIm, im);
                }
            }
            preds.push_back(decField);
            std::vector<double> mxE, rmE;
            ComputeFieldErrors(decField, wt.rollout_norm[trajIdx][st], C, H, s, mxE, rmE);
            stepMaxErrV.push_back(mxE[0]);
            stepMaxErrR.push_back(mxE[1]);
            stepRmseV.push_back(rmE[0]);
            stepRmseR.push_back(rmE[1]);

            std::cout << "[BSGS2D_CLOSED] Step " << st
                      << " | dt_pure=" << std::fixed << std::setprecision(1) << dtPureMs << " ms"
                      << " (fwdY=" << fwdYMs << ", boot20=" << bootMs << ", bsgs_pure=" << bsgsPureMs
                      << ", enc=" << encodeMs << ", rowsLin=" << rowsLinMs << ", rowsPoly=" << rowsPolyMs << ")"
                      << " | lvl=" << v_cur[0][0]->GetLevel()
                      << " | V_max_err=" << std::scientific << std::setprecision(3) << mxE[0]
                      << " | r_max_err=" << mxE[1]
                      << " | VmHWM=" << std::fixed << std::setprecision(1) << GetVmHWM_MB() << " MB" << std::endl;

            if (!outPath.empty()) {
                auto meanVecStep = [](const std::vector<double>& v) {
                    return v.empty() ? 0.0 : std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
                };
                double towersAtBsgs = static_cast<double>(totalDepth + 1) - bsgsLvlObserved;
                double cachedPtxtMB = (static_cast<double>(C_spec * C * r_y * s) * towersAtBsgs * static_cast<double>(N) * 8.0) / (1024.0 * 1024.0);
                rapidjson::Document d;
                d.SetObject();
                auto& alloc = d.GetAllocator();
                d.AddMember("mode", "bsgs2d_closed", alloc);
                d.AddMember("N", N, alloc);
                d.AddMember("H", H, alloc);
                d.AddMember("W", s, alloc);
                d.AddMember("C_spec", C_spec, alloc);
                d.AddMember("r_y", r_y, alloc);
                d.AddMember("k_x", k_x, alloc);
                d.AddMember("log2_QP", log2QP, alloc);
                d.AddMember("scale_mod", scaleMod, alloc);
                d.AddMember("first_mod", firstMod, alloc);
                d.AddMember("rem_levels", levelsRem, alloc);
                d.AddMember("n_steps", nSteps, alloc);
                d.AddMember("completed_steps", static_cast<uint32_t>(stepTimesMs.size()), alloc);
                d.AddMember("traj_idx", trajIdx, alloc);
                d.AddMember("mean_step_ms", meanVecStep(stepTimesMs), alloc);
                d.AddMember("est_cached_ptxt_mb", cachedPtxtMB, alloc);
                d.AddMember("vmhwm_mb", GetVmHWM_MB(), alloc);

                rapidjson::Value ptimes(rapidjson::kObjectType);
                ptimes.AddMember("fwdY_ms", meanVecStep(tFwdYList), alloc);
                ptimes.AddMember("boot_ms", meanVecStep(tBootList), alloc);
                ptimes.AddMember("bsgs_ms", meanVecStep(tBsgsList), alloc);
                ptimes.AddMember("encode_ms", meanVecStep(tEncList), alloc);
                ptimes.AddMember("rowsLin_ms", meanVecStep(tRowsLinList), alloc);
                ptimes.AddMember("rowsPoly_ms", meanVecStep(tRowsPolyList), alloc);
                ptimes.AddMember("total_ms", meanVecStep(stepTimesMs), alloc);
                d.AddMember("phase_times_ms", ptimes, alloc);

                auto pushVec = [&](const char* k, const std::vector<double>& v) {
                    rapidjson::Value a(rapidjson::kArrayType);
                    for (double x : v) a.PushBack(x, alloc);
                    d.AddMember(rapidjson::Value(k, alloc), a, alloc);
                };
                pushVec("step_times_ms", stepTimesMs);
                pushVec("step_max_err_V", stepMaxErrV);
                pushVec("step_max_err_r", stepMaxErrR);
                pushVec("step_rmse_V", stepRmseV);
                pushVec("step_rmse_r", stepRmseR);

                rapidjson::Value p5(rapidjson::kArrayType);
                for (const auto& stV : preds) {
                    rapidjson::Value p4(rapidjson::kArrayType);
                    for (const auto& chV : stV) {
                        rapidjson::Value p3(rapidjson::kArrayType);
                        for (const auto& rowV : chV) {
                            rapidjson::Value p2(rapidjson::kArrayType);
                            for (double val : rowV) p2.PushBack(val, alloc);
                            p3.PushBack(p2, alloc);
                        }
                        p4.PushBack(p3, alloc);
                    }
                    p5.PushBack(p4, alloc);
                }
                d.AddMember("pred_norm", p5, alloc);
                rapidjson::StringBuffer sb;
                rapidjson::Writer<rapidjson::StringBuffer> writer(sb);
                d.Accept(writer);
                WriteSummaryJSON(outPath, sb.GetString());
            }
        }
    } else if (mode == "bsgs2d_4096") {
        if (levelsRem < 8) {
            std::cerr << "[FAIL] bsgs2d_4096 needs rem >= 8, got rem=" << levelsRem << std::endl;
            return 3;
        }
        const uint32_t slots = H * s;

        // 1. Precompute stride-64 FwdYDCT diagonals
        std::vector<std::vector<std::complex<double>>> M_fwdY(H, std::vector<std::complex<double>>(H, {0.0, 0.0}));
        for (uint32_t ky = 0; ky < r_y; ++ky) {
            for (uint32_t y = 0; y < H; ++y) {
                double ang = kPi * static_cast<double>(2 * y + 1) * static_cast<double>(ky) / (2.0 * static_cast<double>(H));
                M_fwdY[ky][y] = std::complex<double>(std::cos(ang) / static_cast<double>(H), 0.0);
            }
        }
        Stride64DiagSet fwdYDiags = BuildStride64YDiags(M_fwdY, H, s);

        // 2. Precompute wrap-safe intra-row ComplexXBSGS diagonals: [co][ci][gIdx][b][4096], G = -64 + 8*gIdx (gIdx=0..15)
        std::vector<std::vector<double>> cosM(s, std::vector<double>(k_x));
        std::vector<std::vector<double>> sinM(s, std::vector<double>(k_x));
        for (uint32_t j = 0; j < s; ++j) {
            for (uint32_t kx = 0; kx < k_x; ++kx) {
                double ang = kPi * static_cast<double>(2 * j + 1) * static_cast<double>(kx) / (2.0 * static_cast<double>(s));
                cosM[j][kx] = std::cos(ang);
                sinM[j][kx] = std::sin(ang);
            }
        }
        double invS = 1.0 / static_cast<double>(s);
        std::vector<std::vector<std::vector<std::vector<std::vector<std::complex<double>>>>>> xBsgsDiags(
            C_spec, std::vector<std::vector<std::vector<std::vector<std::complex<double>>>>>(
                        C, std::vector<std::vector<std::vector<std::complex<double>>>>(
                               16, std::vector<std::vector<std::complex<double>>>(
                                       8, std::vector<std::complex<double>>(slots, {0.0, 0.0})))));
        std::vector<std::vector<std::vector<std::vector<bool>>>> xBsgsActive(
            C_spec, std::vector<std::vector<std::vector<bool>>>(
                        C, std::vector<std::vector<bool>>(16, std::vector<bool>(8, false))));
        uint32_t xBsgsNonzero = 0;

        for (uint32_t co = 0; co < C_spec; ++co) {
            for (uint32_t ci = 0; ci < C; ++ci) {
                for (uint32_t ky = 0; ky < r_y; ++ky) {
                    for (uint32_t j = 0; j < s; ++j) {
                        for (uint32_t l = 0; l < s; ++l) {
                            double re = 0.5 * wt.R[co][ci][ky][0];
                            double im = 0.0;
                            for (uint32_t kx = 1; kx < k_x; ++kx) {
                                double c = wt.R[co][ci][ky][kx] * cosM[l][kx];
                                re += c * cosM[j][kx];
                                im += c * sinM[j][kx];
                            }
                            std::complex<double> val(invS * re, invS * im);
                            if (std::abs(val) < 1e-15) continue;
                            int32_t delta = static_cast<int32_t>(l) - static_cast<int32_t>(j);
                            int32_t b = ((delta % 8) + 8) % 8;
                            int32_t G = delta - b;
                            int32_t gIdx = (G + 64) / 8;
                            int32_t pos = static_cast<int32_t>(ky * s + j);
                            uint32_t u = static_cast<uint32_t>((pos + G + static_cast<int32_t>(slots)) % static_cast<int32_t>(slots));
                            xBsgsDiags[co][ci][gIdx][b][u] = val;
                            xBsgsActive[co][ci][gIdx][b] = true;
                        }
                    }
                }
                for (uint32_t gIdx = 0; gIdx < 16; ++gIdx) {
                    for (uint32_t b = 0; b < 8; ++b) {
                        if (xBsgsActive[co][ci][gIdx][b]) xBsgsNonzero++;
                    }
                }
            }
        }

        // 3. Precompute InvYDCT stride-64 diagonals (Cos, Sin, -i*Cos, and optionally -i*Sin)
        std::vector<std::vector<std::complex<double>>> M_invCos(H, std::vector<std::complex<double>>(H, {0.0, 0.0}));
        std::vector<std::vector<std::complex<double>>> M_invSin(H, std::vector<std::complex<double>>(H, {0.0, 0.0}));
        std::vector<std::vector<std::complex<double>>> M_invNegICos(H, std::vector<std::complex<double>>(H, {0.0, 0.0}));
        std::vector<std::vector<std::complex<double>>> M_invNegISin(H, std::vector<std::complex<double>>(H, {0.0, 0.0}));
        for (uint32_t y = 0; y < H; ++y) {
            for (uint32_t ky = 0; ky < r_y; ++ky) {
                double ang = kPi * static_cast<double>(2 * y + 1) * static_cast<double>(ky) / (2.0 * static_cast<double>(H));
                double cVal = (ky == 0) ? 1.0 : 2.0 * std::cos(ang);
                double sVal = 2.0 * std::sin(ang);
                M_invCos[y][ky] = std::complex<double>(cVal, 0.0);
                M_invSin[y][ky] = std::complex<double>(sVal, 0.0);
                M_invNegICos[y][ky] = std::complex<double>(0.0, -cVal);
                M_invNegISin[y][ky] = std::complex<double>(0.0, -sVal);
            }
        }
        Stride64DiagSet invYCosDiags = BuildStride64YDiags(M_invCos, H, s);
        Stride64DiagSet invYSinDiags = BuildStride64YDiags(M_invSin, H, s);
        Stride64DiagSet invYNegICosDiags = BuildStride64YDiags(M_invNegICos, H, s);
        Stride64DiagSet invYNegISinDiags;
        if (wt.use_hoo) invYNegISinDiags = BuildStride64YDiags(M_invNegISin, H, s);

        // 4. Mandatory plaintext self-check of 4096-slot FwdYDCT -> ComplexXBSGS -> InvYDCT vs direct 2D spectral reference
        {
            auto evalStridePlain = [&](const std::vector<std::complex<double>>& vec, const Stride64DiagSet& ds) {
                std::vector<std::complex<double>> out(slots, {0.0, 0.0});
                for (uint32_t g = 0; g < 8; ++g) {
                    int32_t rotG = static_cast<int32_t>(g * 8 * s);
                    std::vector<std::complex<double>> inner(slots, {0.0, 0.0});
                    for (uint32_t b = 0; b < 8; ++b) {
                        if (!ds.active[g][b]) continue;
                        uint32_t rotB = b * s;
                        for (uint32_t u = 0; u < slots; ++u) {
                            inner[u] += ds.diags[g][b][u] * vec[(u + rotB) % slots];
                        }
                    }
                    for (uint32_t pos = 0; pos < slots; ++pos) {
                        out[pos] += inner[(pos + rotG) % slots];
                    }
                }
                return out;
            };
            std::vector<std::vector<std::complex<double>>> xPack(C, std::vector<std::complex<double>>(slots));
            for (uint32_t c = 0; c < C; ++c) {
                for (uint32_t y = 0; y < H; ++y) {
                    for (uint32_t x = 0; x < s; ++x) xPack[c][y * s + x] = {wt.x_norm_init[trajIdx][c][y][x], 0.0};
                }
            }
            std::vector<std::vector<std::complex<double>>> yPlain(C);
            for (uint32_t c = 0; c < C; ++c) yPlain[c] = evalStridePlain(xPack[c], fwdYDiags);
            double selfCheckErr = 0.0;
            // Reference 2D DCT spectral transform + IDCT (H_ee, H_eo, H_oe)
            std::vector<std::vector<std::vector<double>>> yRef(C, std::vector<std::vector<double>>(r_y, std::vector<double>(k_x, 0.0)));
            for (uint32_t c = 0; c < C; ++c) {
                for (uint32_t ky = 0; ky < r_y; ++ky) {
                    for (uint32_t kx = 0; kx < k_x; ++kx) {
                        double acc = 0.0;
                        for (uint32_t y = 0; y < H; ++y) {
                            double cy = std::cos(kPi * (2 * y + 1) * ky / (2.0 * H));
                            for (uint32_t x = 0; x < s; ++x) {
                                acc += wt.x_norm_init[trajIdx][c][y][x] * cy * cosM[x][kx];
                            }
                        }
                        yRef[c][ky][kx] = acc / static_cast<double>(H * s);
                    }
                }
            }
            for (uint32_t co = 0; co < C_spec; ++co) {
                std::vector<std::complex<double>> wP(slots, {0.0, 0.0});
                for (uint32_t gIdx = 0; gIdx < 16; ++gIdx) {
                    int32_t G = -64 + 8 * static_cast<int32_t>(gIdx);
                    std::vector<std::complex<double>> inner(slots, {0.0, 0.0});
                    for (uint32_t ci = 0; ci < C; ++ci) {
                        for (uint32_t b = 0; b < 8; ++b) {
                            if (!xBsgsActive[co][ci][gIdx][b]) continue;
                            for (uint32_t u = 0; u < slots; ++u) {
                                inner[u] += xBsgsDiags[co][ci][gIdx][b][u] * yPlain[ci][(u + b) % slots];
                            }
                        }
                    }
                    for (uint32_t pos = 0; pos < slots; ++pos) {
                        uint32_t src = static_cast<uint32_t>((static_cast<int32_t>(pos) + G + static_cast<int32_t>(slots)) % static_cast<int32_t>(slots));
                        wP[pos] += inner[src];
                    }
                }
                std::vector<std::complex<double>> heP(slots), hdP(slots);
                for (uint32_t p = 0; p < slots; ++p) {
                    heP[p] = wP[p] + std::conj(wP[p]);
                    hdP[p] = wP[p] - std::conj(wP[p]);
                }
                auto hee = evalStridePlain(heP, invYCosDiags);
                auto heo = evalStridePlain(heP, invYSinDiags);
                auto hoe = evalStridePlain(hdP, invYNegICosDiags);
                for (uint32_t y = 0; y < H; ++y) {
                    for (uint32_t x = 0; x < s; ++x) {
                        double refEE = 0.0, refEO = 0.0, refOE = 0.0;
                        for (uint32_t ky = 0; ky < r_y; ++ky) {
                            double cy = (ky == 0) ? 1.0 : 2.0 * std::cos(kPi * (2 * y + 1) * ky / (2.0 * H));
                            double sy = 2.0 * std::sin(kPi * (2 * y + 1) * ky / (2.0 * H));
                            for (uint32_t kx = 0; kx < k_x; ++kx) {
                                double mix = 0.0;
                                for (uint32_t ci = 0; ci < C; ++ci) mix += wt.R[co][ci][ky][kx] * yRef[ci][ky][kx];
                                double facX = (kx == 0) ? 1.0 : 2.0;
                                double cx = facX * cosM[x][kx];
                                double sx = (kx == 0) ? 0.0 : 2.0 * sinM[x][kx];
                                refEE += mix * cy * cx;
                                refEO += mix * sy * cx;
                                refOE += mix * cy * sx;
                            }
                        }
                        uint32_t idx = y * s + x;
                        selfCheckErr = std::max(selfCheckErr, std::abs(hee[idx].real() - refEE));
                        selfCheckErr = std::max(selfCheckErr, std::abs(hee[idx].imag()));
                        selfCheckErr = std::max(selfCheckErr, std::abs(heo[idx].real() - refEO));
                        selfCheckErr = std::max(selfCheckErr, std::abs(hoe[idx].real() - refOE));
                        selfCheckErr = std::max(selfCheckErr, std::abs(hoe[idx].imag()));
                    }
                }
            }
            std::cout << "[BSGS2D_4096 Plaintext Self-Check] max_err = " << std::scientific << selfCheckErr << std::defaultfloat << std::endl;
            if (selfCheckErr > 1e-11) {
                std::cerr << "[FAIL] bsgs2d_4096 plaintext self-check exceeded 1e-11 (" << selfCheckErr << ")" << std::endl;
                return 4;
            }
        }

        // 5. Encrypt C=2 ciphertexts of 4096 slots at totalDepth - 1
        std::vector<Ciphertext<DCRTPoly>> v_cur(C);
        for (uint32_t c = 0; c < C; ++c) {
            std::vector<double> packed(slots, 0.0);
            for (uint32_t y = 0; y < H; ++y) {
                for (uint32_t x = 0; x < s; ++x) {
                    double v0 = wt.x_norm_init[trajIdx][c][y][x];
                    packed[y * s + x] = (std::abs(v0) < 1e-12) ? 0.0 : v0;
                }
            }
            Plaintext pt = cc->MakeCKKSPackedPlaintext(packed, 1, totalDepth - 1, nullptr, slots);
            v_cur[c] = cc->Encrypt(kp.publicKey, pt);
        }

        std::vector<std::vector<std::vector<std::vector<double>>>> preds;
        preds.push_back(wt.x_norm_init[trajIdx]);
        std::vector<double> stepTimesMs, tBootList, tFwdYList, tBsgsList, tInvYList, tEncList, tLinList, tPolyList;
        std::vector<double> stepMaxErrV, stepMaxErrR, stepRmseV, stepRmseR;
        double estCachedMB = 0.0;

        for (uint32_t st = 1; st <= nSteps; ++st) {
            auto t0 = Clock::now();
            std::vector<Ciphertext<DCRTPoly>> v_boot(C);
            for (uint32_t c = 0; c < C; ++c) {
                auto ctPrep = PrepareForBoot(cc, v_cur[c], totalDepth);
                v_boot[c] = NormalizeAfterBoot(cc, cc->EvalBootstrap(ctPrep));
            }
            auto tAfterBoot = Clock::now();
            uint32_t bLvl = v_boot[0]->GetLevel();

            double encMs = 0.0;
            std::vector<Ciphertext<DCRTPoly>> y_in(C);
            for (uint32_t c = 0; c < C; ++c) {
                auto babyY = ComputeStride64BabySteps(cc, v_boot[c], s, N);
                y_in[c] = EvalStride64FromBaby(cc, babyY, fwdYDiags, H, s, encMs);
            }
            auto tAfterFwdY = Clock::now();
            uint32_t xBsgsLvl = y_in[0]->GetLevel();

            // ComplexXBSGS ([2] -> [4])
            std::vector<std::vector<Ciphertext<DCRTPoly>>> xBaby(C, std::vector<Ciphertext<DCRTPoly>>(8));
            for (uint32_t ci = 0; ci < C; ++ci) {
                xBaby[ci][0] = y_in[ci];
                auto pre = cc->EvalFastRotationPrecompute(y_in[ci]);
                for (uint32_t b = 1; b < 8; ++b) {
                    xBaby[ci][b] = cc->EvalFastRotation(y_in[ci], static_cast<int32_t>(b), 2 * N, pre);
                }
            }
            std::vector<Ciphertext<DCRTPoly>> H_even_y(C_spec), H_diff_y(C_spec);
            for (uint32_t co = 0; co < C_spec; ++co) {
                Ciphertext<DCRTPoly> w;
                bool hasW = false;
                for (uint32_t gIdx = 0; gIdx < 16; ++gIdx) {
                    int32_t G = -64 + 8 * static_cast<int32_t>(gIdx);
                    Ciphertext<DCRTPoly> inner;
                    bool hasInner = false;
                    for (uint32_t ci = 0; ci < C; ++ci) {
                        for (uint32_t b = 0; b < 8; ++b) {
                            if (!xBsgsActive[co][ci][gIdx][b]) continue;
                            auto te0 = Clock::now();
                            Plaintext pt = cc->MakeCKKSPackedPlaintext(xBsgsDiags[co][ci][gIdx][b], 1, xBsgsLvl, nullptr, slots);
                            pt->SetFormat(Format::EVALUATION);
                            auto te1 = Clock::now();
                            encMs += std::chrono::duration<double, std::milli>(te1 - te0).count();
                            auto prod = cc->EvalMult(xBaby[ci][b], pt);
                            if (!hasInner) {
                                inner = prod;
                                hasInner = true;
                            } else {
                                cc->EvalAddInPlace(inner, prod);
                            }
                        }
                    }
                    if (!hasInner) continue;
                    if (G != 0) inner = cc->EvalRotate(inner, G);
                    if (!hasW) {
                        w = inner;
                        hasW = true;
                    } else {
                        cc->EvalAddInPlace(w, inner);
                    }
                }
                cc->GetScheme()->ModReduceInternalInPlace(w, 1);
                auto w_bar = cc->EvalAutomorphism(w, 2 * N - 1, autoKeys);
                H_even_y[co] = cc->EvalAdd(w, w_bar);
                H_diff_y[co] = cc->EvalSub(w, w_bar);
            }
            auto tAfterBsgs = Clock::now();
            uint32_t invYLvl = H_even_y[0]->GetLevel();

            // InvYDCT (4096 slots, shared baby steps per co)
            std::vector<Ciphertext<DCRTPoly>> H_ee(C_spec), H_eo(C_spec), H_oe(C_spec), H_oo;
            if (wt.use_hoo) H_oo.resize(C_spec);
            for (uint32_t co = 0; co < C_spec; ++co) {
                auto babyEven = ComputeStride64BabySteps(cc, H_even_y[co], s, N);
                H_ee[co] = EvalStride64FromBaby(cc, babyEven, invYCosDiags, H, s, encMs);
                H_eo[co] = EvalStride64FromBaby(cc, babyEven, invYSinDiags, H, s, encMs);

                auto babyDiff = ComputeStride64BabySteps(cc, H_diff_y[co], s, N);
                H_oe[co] = EvalStride64FromBaby(cc, babyDiff, invYNegICosDiags, H, s, encMs);
                if (wt.use_hoo) {
                    H_oo[co] = EvalStride64FromBaby(cc, babyDiff, invYNegISinDiags, H, s, encMs);
                }
            }
            auto tAfterInvY = Clock::now();

            double linMs = 0.0, polyMs = 0.0;
            v_cur = Eval4096BottleneckAndSkip(cc, wt, v_boot, H_ee, H_eo, H_oe, H_oo, linMs, polyMs);
            auto t1 = Clock::now();

            double bootMs = std::chrono::duration<double, std::milli>(tAfterBoot - t0).count();
            double fwdYMs = std::chrono::duration<double, std::milli>(tAfterFwdY - tAfterBoot).count();
            double bsgsMs = std::chrono::duration<double, std::milli>(tAfterBsgs - tAfterFwdY).count();
            double invYMs = std::chrono::duration<double, std::milli>(tAfterInvY - tAfterBsgs).count();
            double dtPureMs = std::chrono::duration<double, std::milli>(t1 - t0).count() - encMs;

            stepTimesMs.push_back(dtPureMs);
            tBootList.push_back(bootMs);
            tFwdYList.push_back(fwdYMs);
            tBsgsList.push_back(bsgsMs);
            tInvYList.push_back(invYMs);
            tEncList.push_back(encMs);
            tLinList.push_back(linMs);
            tPolyList.push_back(polyMs);

            if (st == 1) {
                double t0T = static_cast<double>(totalDepth + 1 - bLvl);
                double t1T = static_cast<double>(totalDepth + 1 - xBsgsLvl);
                double t2T = static_cast<double>(totalDepth + 1 - invYLvl);
                double invDiagCnt = static_cast<double>(invYCosDiags.nonzero_count + invYSinDiags.nonzero_count + invYNegICosDiags.nonzero_count + (wt.use_hoo ? invYNegISinDiags.nonzero_count : 0));
                double bytes = (static_cast<double>(fwdYDiags.nonzero_count) * t0T +
                                static_cast<double>(xBsgsNonzero) * t1T +
                                invDiagCnt * t2T) * static_cast<double>(N) * 8.0;
                estCachedMB = bytes / (1024.0 * 1024.0);
            }

            std::vector<std::vector<std::vector<double>>> decField(
                C, std::vector<std::vector<double>>(H, std::vector<double>(s, 0.0)));
            double worstIm = 0.0;
            for (uint32_t c = 0; c < C; ++c) {
                Plaintext ptDec;
                cc->Decrypt(kp.secretKey, v_cur[c], &ptDec);
                ptDec->SetLength(slots);
                auto vec = ptDec->GetCKKSPackedValue();
                for (uint32_t y = 0; y < H; ++y) {
                    for (uint32_t x = 0; x < s; ++x) {
                        uint32_t idx = y * s + x;
                        decField[c][y][x] = vec[idx].real();
                        worstIm = std::max(worstIm, std::abs(vec[idx].imag()));
                    }
                }
            }
            preds.push_back(decField);
            std::vector<double> mxE, rmE;
            ComputeFieldErrors(decField, wt.rollout_norm[trajIdx][st], C, H, s, mxE, rmE);
            stepMaxErrV.push_back(mxE[0]);
            stepMaxErrR.push_back(mxE[1]);
            stepRmseV.push_back(rmE[0]);
            stepRmseR.push_back(rmE[1]);

            std::cout << "[BSGS2D_4096] Step " << st
                      << " | dt_pure=" << std::fixed << std::setprecision(1) << dtPureMs << " ms"
                      << " (boot2=" << bootMs << ", fwdY=" << fwdYMs << ", xBSGS=" << bsgsMs
                      << ", invY=" << invYMs << ", lin=" << linMs << ", poly=" << polyMs << ", enc=" << encMs << ")"
                      << " | lvl=" << v_cur[0]->GetLevel()
                      << " | V_max_err=" << std::scientific << std::setprecision(3) << mxE[0]
                      << " | r_max_err=" << mxE[1]
                      << " | est_cached_ptxt_MB=" << std::fixed << std::setprecision(1) << estCachedMB
                      << " | VmHWM=" << GetVmHWM_MB() << " MB" << std::endl;

            if (!outPath.empty()) {
                auto meanVecStep = [](const std::vector<double>& v) {
                    return v.empty() ? 0.0 : std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
                };
                rapidjson::Document d;
                d.SetObject();
                auto& alloc = d.GetAllocator();
                d.AddMember("mode", "bsgs2d_4096", alloc);
                d.AddMember("N", N, alloc);
                d.AddMember("H", H, alloc);
                d.AddMember("W", s, alloc);
                d.AddMember("slots", slots, alloc);
                d.AddMember("C_spec", C_spec, alloc);
                d.AddMember("r_y", r_y, alloc);
                d.AddMember("k_x", k_x, alloc);
                d.AddMember("log2_QP", log2QP, alloc);
                d.AddMember("scale_mod", scaleMod, alloc);
                d.AddMember("first_mod", firstMod, alloc);
                d.AddMember("rem_levels", levelsRem, alloc);
                d.AddMember("n_steps", nSteps, alloc);
                d.AddMember("completed_steps", static_cast<uint32_t>(stepTimesMs.size()), alloc);
                d.AddMember("traj_idx", trajIdx, alloc);
                d.AddMember("mean_step_ms", meanVecStep(stepTimesMs), alloc);
                d.AddMember("nonzero_xbsgs_diags", xBsgsNonzero, alloc);
                d.AddMember("est_cached_ptxt_mb", estCachedMB, alloc);
                d.AddMember("vmhwm_mb", GetVmHWM_MB(), alloc);

                rapidjson::Value ptimes(rapidjson::kObjectType);
                ptimes.AddMember("boot_ms", meanVecStep(tBootList), alloc);
                ptimes.AddMember("fwdY_ms", meanVecStep(tFwdYList), alloc);
                ptimes.AddMember("xBSGS_ms", meanVecStep(tBsgsList), alloc);
                ptimes.AddMember("invY_ms", meanVecStep(tInvYList), alloc);
                ptimes.AddMember("encode_ms", meanVecStep(tEncList), alloc);
                ptimes.AddMember("lin_ms", meanVecStep(tLinList), alloc);
                ptimes.AddMember("poly_ms", meanVecStep(tPolyList), alloc);
                ptimes.AddMember("total_ms", meanVecStep(stepTimesMs), alloc);
                d.AddMember("phase_times_ms", ptimes, alloc);

                auto pushVec = [&](const char* k, const std::vector<double>& v) {
                    rapidjson::Value a(rapidjson::kArrayType);
                    for (double x : v) a.PushBack(x, alloc);
                    d.AddMember(rapidjson::Value(k, alloc), a, alloc);
                };
                pushVec("step_times_ms", stepTimesMs);
                pushVec("step_max_err_V", stepMaxErrV);
                pushVec("step_max_err_r", stepMaxErrR);
                pushVec("step_rmse_V", stepRmseV);
                pushVec("step_rmse_r", stepRmseR);

                rapidjson::Value p5(rapidjson::kArrayType);
                for (const auto& stV : preds) {
                    rapidjson::Value p4(rapidjson::kArrayType);
                    for (const auto& chV : stV) {
                        rapidjson::Value p3(rapidjson::kArrayType);
                        for (const auto& rowV : chV) {
                            rapidjson::Value p2(rapidjson::kArrayType);
                            for (double val : rowV) p2.PushBack(val, alloc);
                            p3.PushBack(p2, alloc);
                        }
                        p4.PushBack(p3, alloc);
                    }
                    p5.PushBack(p4, alloc);
                }
                d.AddMember("pred_norm", p5, alloc);
                rapidjson::StringBuffer sb;
                rapidjson::Writer<rapidjson::StringBuffer> writer(sb);
                d.Accept(writer);
                WriteSummaryJSON(outPath, sb.GetString());
            }
        }
    } else if (mode == "rsno2d_2l") {
        if (weights2Path.empty()) throw std::runtime_error("rsno2d_2l requires --weights2 <layer2.json>");
        RSNO2DWeights wt2 = LoadWeights2D(weights2Path);
        uint32_t stateLvl = totalDepth - 2;
        std::vector<std::vector<Ciphertext<DCRTPoly>>> v_cur(C, std::vector<Ciphertext<DCRTPoly>>(H));
        for (uint32_t c = 0; c < C; ++c) {
            for (uint32_t y = 0; y < H; ++y) {
                std::vector<std::complex<double>> x_slots(s);
                for (uint32_t l = 0; l < s; ++l) {
                    double v0 = wt.x_norm_init[trajIdx][c][y][gm.j_of_l[l]];
                    x_slots[l] = std::complex<double>((std::abs(v0) < 1e-12) ? 0.0 : v0, 0.0);
                }
                Plaintext pt = cc->MakeCKKSPackedPlaintext(x_slots, 1, stateLvl, nullptr, s);
                v_cur[c][y] = cc->Encrypt(kp.publicKey, pt);
            }
        }
        bool cachesBuilt1 = false, cachesBuilt2 = false;
        std::vector<std::vector<std::vector<std::vector<Plaintext>>>> ptxtR1, ptxtR2;
        Plaintext ptxtOddSign;
        bool oddSignBuilt = false;
        uint32_t encLvlObs = 0;

        auto evalOneLayer2D = [&](const std::vector<std::vector<Ciphertext<DCRTPoly>>>& v_in,
                                  const RSNO2DWeights& lw,
                                  bool& built,
                                  std::vector<std::vector<std::vector<std::vector<Plaintext>>>>& ptxtR) {
            auto y_in = ForwardYDCT(cc, v_in, H, r_y);
            std::vector<std::vector<Ciphertext<DCRTPoly>>> enc(C, std::vector<Ciphertext<DCRTPoly>>(r_y));
            std::vector<std::vector<uint32_t>> corr(C, std::vector<uint32_t>(r_y, 0));
            for (uint32_t c = 0; c < C; ++c) {
                for (uint32_t ky = 0; ky < r_y; ++ky) {
                    auto ctPrep = PrepareForBoot(cc, y_in[c][ky], totalDepth);
                    enc[c][ky] = fhe->EvalBootstrapHalfEnc(ctPrep, &corr[c][ky]);
                    enc[c][ky]->SetSlots(2 * s);
                }
            }
            if (!built) {
                encLvlObs = enc[0][0]->GetLevel();
                ptxtR.assign(C_spec, std::vector<std::vector<std::vector<Plaintext>>>(
                                     C, std::vector<std::vector<Plaintext>>(r_y, std::vector<Plaintext>(1))));
                for (uint32_t co = 0; co < C_spec; ++co) {
                    for (uint32_t ci = 0; ci < C; ++ci) {
                        for (uint32_t ky = 0; ky < r_y; ++ky) {
                            std::vector<std::complex<double>> vec(2 * s, {0.0, 0.0});
                            double r0 = 0.5 * lw.R[co][ci][ky][0];
                            vec[BitReverse(0, log2s)] = std::complex<double>((std::abs(r0) < 1e-12) ? 0.0 : r0, 0.0);
                            for (uint32_t kx = 1; kx < k_x; ++kx) {
                                double rk = lw.R[co][ci][ky][kx];
                                vec[BitReverse(kx, log2s)] = std::complex<double>((std::abs(rk) < 1e-12) ? 0.0 : rk, 0.0);
                            }
                            Plaintext pt = cc->MakeCKKSPackedPlaintext(vec, 1, encLvlObs, nullptr, 2 * s);
                            pt->SetFormat(Format::EVALUATION);
                            ptxtR[co][ci][ky][0] = pt;
                        }
                    }
                }
                built = true;
            }
            std::vector<Ciphertext<DCRTPoly>> H_even_flat(C_spec * r_y), H_diff_real_flat(C_spec * r_y);
            for (uint32_t co = 0; co < C_spec; ++co) {
                for (uint32_t ky = 0; ky < r_y; ++ky) {
                    Ciphertext<DCRTPoly> acc;
                    for (uint32_t ci = 0; ci < C; ++ci) {
                        auto prod = cc->EvalMult(enc[ci][ky], ptxtR[co][ci][ky][0]);
                        if (ci == 0) acc = prod;
                        else cc->EvalAddInPlace(acc, prod);
                    }
                    cc->GetScheme()->ModReduceInternalInPlace(acc, 1);
                    if (pathMode == 2) cc->EvalAddInPlaceNoCheck(acc, cc->EvalRotate(acc, static_cast<int32_t>(s)));
                    acc->SetSlots(s);
                    auto w = NormalizeAfterBoot(cc, fhe->EvalBootstrapHalfDec(acc, pathMode, corr[0][0]));
                    if (!oddSignBuilt) {
                        uint32_t wLvl = w->GetLevel();
                        std::vector<std::complex<double>> svec(s);
                        for (uint32_t l = 0; l < s; ++l) svec[l] = std::complex<double>(0.0, -gm.sign_of_l[l]);
                        ptxtOddSign = cc->MakeCKKSPackedPlaintext(svec, 1, wLvl, nullptr, s);
                        ptxtOddSign->SetFormat(Format::EVALUATION);
                        oddSignBuilt = true;
                    }
                    auto w_bar = cc->EvalAutomorphism(w, 2 * N - 1, autoKeys);
                    uint32_t idx = co * r_y + ky;
                    H_even_flat[idx] = cc->EvalAdd(w, w_bar);
                    auto diffReal = cc->EvalMult(cc->EvalSub(w, w_bar), ptxtOddSign);
                    cc->GetScheme()->ModReduceInternalInPlace(diffReal, 1);
                    H_diff_real_flat[idx] = std::move(diffReal);
                }
            }
            auto v_out = EvalRowsBottleneckAndSkip(cc, lw, v_in, H_even_flat, H_diff_real_flat);
            for (uint32_t c = 0; c < C; ++c) {
                for (uint32_t y = 0; y < H; ++y) {
                    if (v_out[c][y]->GetLevel() < stateLvl) {
                        v_out[c][y] = cc->LevelReduce(v_out[c][y], nullptr, stateLvl - v_out[c][y]->GetLevel());
                    }
                }
            }
            return v_out;
        };

        std::vector<double> stepTimesMs, stepMaxErrV, stepMaxErrR, stepRmseV, stepRmseR;
        for (uint32_t st = 1; st <= nSteps; ++st) {
            auto t0 = Clock::now();
            auto v_mid = evalOneLayer2D(v_cur, wt, cachesBuilt1, ptxtR1);
            v_cur = evalOneLayer2D(v_mid, wt2, cachesBuilt2, ptxtR2);
            auto t1 = Clock::now();
            double dtMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
            stepTimesMs.push_back(dtMs);

            std::vector<std::vector<std::vector<double>>> decField(C, std::vector<std::vector<double>>(H, std::vector<double>(s, 0.0)));
            for (uint32_t c = 0; c < C; ++c) {
                for (uint32_t y = 0; y < H; ++y) {
                    double im = 0.0;
                    decField[c][y] = DecryptRealPhysical(cc, kp.secretKey, v_cur[c][y], s, &gm, im);
                }
            }
            std::vector<double> mxE, rmE;
            ComputeFieldErrors(decField, wt.rollout_norm[trajIdx][st], C, H, s, mxE, rmE);
            stepMaxErrV.push_back(mxE[0]);
            stepMaxErrR.push_back(mxE[1]);
            stepRmseV.push_back(rmE[0]);
            stepRmseR.push_back(rmE[1]);
            std::cout << "[RSNO2D_2L Step " << st << "] dt=" << std::fixed << std::setprecision(1) << dtMs << " ms"
                      << " | lvl=" << v_cur[0][0]->GetLevel()
                      << " | V_max_err=" << std::scientific << std::setprecision(3) << mxE[0]
                      << " | r_max_err=" << mxE[1]
                      << " | VmHWM=" << std::fixed << std::setprecision(1) << GetVmHWM_MB() << " MB" << std::endl;
        }
        double meanMs = std::accumulate(stepTimesMs.begin(), stepTimesMs.end(), 0.0) / stepTimesMs.size();
        double towersR = static_cast<double>(totalDepth + 1 - encLvlObs);
        double estCachedMB = ((2.0 * C_spec * C * r_y * towersR + static_cast<double>(levelsRem)) * static_cast<double>(N) * 8.0) / (1024.0 * 1024.0);
        if (!outPath.empty()) {
            rapidjson::Document d;
            d.SetObject();
            auto& alloc = d.GetAllocator();
            d.AddMember("mode", "rsno2d_2l", alloc);
            d.AddMember("n_layers", 2, alloc);
            d.AddMember("N", N, alloc);
            d.AddMember("rem_levels", levelsRem, alloc);
            d.AddMember("scale_mod", scaleMod, alloc);
            d.AddMember("first_mod", firstMod, alloc);
            d.AddMember("num_digits", numDigits, alloc);
            d.AddMember("key_dist", rapidjson::Value(keyDistStr.c_str(), alloc), alloc);
            d.AddMember("log2_Q", log2Q, alloc);
            d.AddMember("log2_P", log2P, alloc);
            d.AddMember("log2_QP", log2QP, alloc);
            d.AddMember("traj_idx", trajIdx, alloc);
            d.AddMember("n_steps", nSteps, alloc);
            d.AddMember("mean_step_ms", meanMs, alloc);
            d.AddMember("est_cached_ptxt_mb", estCachedMB, alloc);
            d.AddMember("vmhwm_mb", GetVmHWM_MB(), alloc);
            auto pushVec = [&](const char* k, const std::vector<double>& v) {
                rapidjson::Value a(rapidjson::kArrayType);
                for (double x : v) a.PushBack(x, alloc);
                d.AddMember(rapidjson::Value(k, alloc), a, alloc);
            };
            pushVec("step_times_ms", stepTimesMs);
            pushVec("step_max_err_V", stepMaxErrV);
            pushVec("step_max_err_r", stepMaxErrR);
            pushVec("step_rmse_V", stepRmseV);
            pushVec("step_rmse_r", stepRmseR);
            rapidjson::StringBuffer sb;
            rapidjson::Writer<rapidjson::StringBuffer> writer(sb);
            d.Accept(writer);
            WriteSummaryJSON(outPath, sb.GetString());
        }
    } else if (mode == "bsgs2d_4096_2l") {
        if (weights2Path.empty()) throw std::runtime_error("bsgs2d_4096_2l requires --weights2 <layer2.json>");
        if (levelsRem < 15) {
            std::cerr << "[FAIL] bsgs2d_4096_2l requires rem >= 15, got rem=" << levelsRem << std::endl;
            return 3;
        }
        RSNO2DWeights wt2 = LoadWeights2D(weights2Path);
        const uint32_t slots = H * s;

        std::vector<std::vector<std::complex<double>>> M_fwdY(H, std::vector<std::complex<double>>(H, {0.0, 0.0}));
        for (uint32_t ky = 0; ky < r_y; ++ky)
            for (uint32_t y = 0; y < H; ++y)
                M_fwdY[ky][y] = std::complex<double>(std::cos(kPi * (2 * y + 1) * ky / (2.0 * H)) / H, 0.0);
        Stride64DiagSet fwdYDiags = BuildStride64YDiags(M_fwdY, H, s);

        std::vector<std::vector<double>> cosM(s, std::vector<double>(k_x)), sinM(s, std::vector<double>(k_x));
        for (uint32_t j = 0; j < s; ++j)
            for (uint32_t kx = 0; kx < k_x; ++kx) {
                double ang = kPi * (2 * j + 1) * kx / (2.0 * s);
                cosM[j][kx] = std::cos(ang);
                sinM[j][kx] = std::sin(ang);
            }

        auto buildXDiags = [&](const RSNO2DWeights& lw,
                               std::vector<std::vector<std::vector<std::vector<std::vector<std::complex<double>>>>>>& xDiags,
                               std::vector<std::vector<std::vector<std::vector<bool>>>>& xAct,
                               uint32_t& nz) {
            xDiags.assign(C_spec, std::vector<std::vector<std::vector<std::vector<std::complex<double>>>>>(
                C, std::vector<std::vector<std::vector<std::complex<double>>>>(
                    16, std::vector<std::vector<std::complex<double>>>(8, std::vector<std::complex<double>>(slots, {0.0, 0.0})))));
            xAct.assign(C_spec, std::vector<std::vector<std::vector<bool>>>(
                C, std::vector<std::vector<bool>>(16, std::vector<bool>(8, false))));
            nz = 0;
            double invS = 1.0 / static_cast<double>(s);
            for (uint32_t co = 0; co < C_spec; ++co) {
                for (uint32_t ci = 0; ci < C; ++ci) {
                    for (uint32_t ky = 0; ky < r_y; ++ky) {
                        for (uint32_t j = 0; j < s; ++j) {
                            for (uint32_t l = 0; l < s; ++l) {
                                double re = 0.5 * lw.R[co][ci][ky][0], im = 0.0;
                                for (uint32_t kx = 1; kx < k_x; ++kx) {
                                    double c = lw.R[co][ci][ky][kx] * cosM[l][kx];
                                    re += c * cosM[j][kx];
                                    im += c * sinM[j][kx];
                                }
                                std::complex<double> val(invS * re, invS * im);
                                if (std::abs(val) < 1e-15) continue;
                                int32_t delta = static_cast<int32_t>(l) - static_cast<int32_t>(j);
                                int32_t b = ((delta % 8) + 8) % 8;
                                int32_t G = delta - b;
                                int32_t gIdx = (G + 64) / 8;
                                int32_t pos = static_cast<int32_t>(ky * s + j);
                                uint32_t u = static_cast<uint32_t>((pos + G + static_cast<int32_t>(slots)) % static_cast<int32_t>(slots));
                                xDiags[co][ci][gIdx][b][u] = val;
                                xAct[co][ci][gIdx][b] = true;
                            }
                        }
                    }
                    for (uint32_t gIdx = 0; gIdx < 16; ++gIdx)
                        for (uint32_t b = 0; b < 8; ++b)
                            if (xAct[co][ci][gIdx][b]) nz++;
                }
            }
        };

        std::vector<std::vector<std::vector<std::vector<std::vector<std::complex<double>>>>>> xDiags1, xDiags2;
        std::vector<std::vector<std::vector<std::vector<bool>>>> xAct1, xAct2;
        uint32_t nz1 = 0, nz2 = 0;
        buildXDiags(wt, xDiags1, xAct1, nz1);
        buildXDiags(wt2, xDiags2, xAct2, nz2);

        std::vector<std::vector<std::complex<double>>> M_invCos(H, std::vector<std::complex<double>>(H, {0.0, 0.0})),
            M_invSin(H, std::vector<std::complex<double>>(H, {0.0, 0.0})),
            M_invNegICos(H, std::vector<std::complex<double>>(H, {0.0, 0.0}));
        for (uint32_t y = 0; y < H; ++y) {
            for (uint32_t ky = 0; ky < r_y; ++ky) {
                double ang = kPi * (2 * y + 1) * ky / (2.0 * H);
                double cVal = (ky == 0) ? 1.0 : 2.0 * std::cos(ang);
                double sVal = 2.0 * std::sin(ang);
                M_invCos[y][ky] = {cVal, 0.0};
                M_invSin[y][ky] = {sVal, 0.0};
                M_invNegICos[y][ky] = {0.0, -cVal};
            }
        }
        Stride64DiagSet invYCosDiags = BuildStride64YDiags(M_invCos, H, s);
        Stride64DiagSet invYSinDiags = BuildStride64YDiags(M_invSin, H, s);
        Stride64DiagSet invYNegICosDiags = BuildStride64YDiags(M_invNegICos, H, s);

        std::vector<Ciphertext<DCRTPoly>> v_cur(C);
        for (uint32_t c = 0; c < C; ++c) {
            std::vector<double> packed(slots, 0.0);
            for (uint32_t y = 0; y < H; ++y)
                for (uint32_t x = 0; x < s; ++x) {
                    double v0 = wt.x_norm_init[trajIdx][c][y][x];
                    packed[y * s + x] = (std::abs(v0) < 1e-12) ? 0.0 : v0;
                }
            Plaintext pt = cc->MakeCKKSPackedPlaintext(packed, 1, totalDepth - 1, nullptr, slots);
            v_cur[c] = cc->Encrypt(kp.publicKey, pt);
        }

        auto eval4096Layer = [&](const std::vector<Ciphertext<DCRTPoly>>& v_in,
                                 const RSNO2DWeights& lw,
                                 const std::vector<std::vector<std::vector<std::vector<std::vector<std::complex<double>>>>>>& xDiags,
                                 const std::vector<std::vector<std::vector<std::vector<bool>>>>& xAct,
                                 double& encMs, double& linMs, double& polyMs,
                                 uint32_t& outL0, uint32_t& outL1, uint32_t& outL2) {
            outL0 = v_in[0]->GetLevel();
            std::vector<Ciphertext<DCRTPoly>> y_in(C);
            for (uint32_t c = 0; c < C; ++c) {
                auto babyY = ComputeStride64BabySteps(cc, v_in[c], s, N);
                y_in[c] = EvalStride64FromBaby(cc, babyY, fwdYDiags, H, s, encMs);
            }
            outL1 = y_in[0]->GetLevel();
            std::vector<std::vector<Ciphertext<DCRTPoly>>> xBaby(C, std::vector<Ciphertext<DCRTPoly>>(8));
            for (uint32_t ci = 0; ci < C; ++ci) {
                xBaby[ci][0] = y_in[ci];
                auto pre = cc->EvalFastRotationPrecompute(y_in[ci]);
                for (uint32_t b = 1; b < 8; ++b) xBaby[ci][b] = cc->EvalFastRotation(y_in[ci], static_cast<int32_t>(b), 2 * N, pre);
            }
            std::vector<Ciphertext<DCRTPoly>> H_even_y(C_spec), H_diff_y(C_spec);
            for (uint32_t co = 0; co < C_spec; ++co) {
                Ciphertext<DCRTPoly> w;
                bool hasW = false;
                for (uint32_t gIdx = 0; gIdx < 16; ++gIdx) {
                    int32_t G = -64 + 8 * static_cast<int32_t>(gIdx);
                    Ciphertext<DCRTPoly> inner;
                    bool hasInner = false;
                    for (uint32_t ci = 0; ci < C; ++ci) {
                        for (uint32_t b = 0; b < 8; ++b) {
                            if (!xAct[co][ci][gIdx][b]) continue;
                            auto te0 = Clock::now();
                            Plaintext pt = cc->MakeCKKSPackedPlaintext(xDiags[co][ci][gIdx][b], 1, outL1, nullptr, slots);
                            pt->SetFormat(Format::EVALUATION);
                            auto te1 = Clock::now();
                            encMs += std::chrono::duration<double, std::milli>(te1 - te0).count();
                            auto prod = cc->EvalMult(xBaby[ci][b], pt);
                            if (!hasInner) { inner = prod; hasInner = true; } else cc->EvalAddInPlace(inner, prod);
                        }
                    }
                    if (!hasInner) continue;
                    if (G != 0) inner = cc->EvalRotate(inner, G);
                    if (!hasW) { w = inner; hasW = true; } else cc->EvalAddInPlace(w, inner);
                }
                cc->GetScheme()->ModReduceInternalInPlace(w, 1);
                auto w_bar = cc->EvalAutomorphism(w, 2 * N - 1, autoKeys);
                H_even_y[co] = cc->EvalAdd(w, w_bar);
                H_diff_y[co] = cc->EvalSub(w, w_bar);
            }
            outL2 = H_even_y[0]->GetLevel();
            std::vector<Ciphertext<DCRTPoly>> H_ee(C_spec), H_eo(C_spec), H_oe(C_spec), H_oo;
            for (uint32_t co = 0; co < C_spec; ++co) {
                auto babyEven = ComputeStride64BabySteps(cc, H_even_y[co], s, N);
                H_ee[co] = EvalStride64FromBaby(cc, babyEven, invYCosDiags, H, s, encMs);
                H_eo[co] = EvalStride64FromBaby(cc, babyEven, invYSinDiags, H, s, encMs);
                auto babyDiff = ComputeStride64BabySteps(cc, H_diff_y[co], s, N);
                H_oe[co] = EvalStride64FromBaby(cc, babyDiff, invYNegICosDiags, H, s, encMs);
            }
            return Eval4096BottleneckAndSkip(cc, lw, v_in, H_ee, H_eo, H_oe, H_oo, linMs, polyMs);
        };

        std::vector<double> stepTimesMs, bootTimesMs, encTimesMs, stepMaxErrV, stepMaxErrR, stepRmseV, stepRmseR;
        double estCachedMB = 0.0;
        for (uint32_t st = 1; st <= nSteps; ++st) {
            auto t0 = Clock::now();
            std::vector<Ciphertext<DCRTPoly>> v_boot(C);
            for (uint32_t c = 0; c < C; ++c) {
                auto ctPrep = PrepareForBoot(cc, v_cur[c], totalDepth);
                v_boot[c] = NormalizeAfterBoot(cc, cc->EvalBootstrap(ctPrep));
            }
            auto tAfterBoot = Clock::now();
            double encMs = 0.0, linMs = 0.0, polyMs = 0.0;
            uint32_t a0 = 0, a1 = 0, a2 = 0, b0 = 0, b1 = 0, b2 = 0;
            auto v_mid = eval4096Layer(v_boot, wt, xDiags1, xAct1, encMs, linMs, polyMs, a0, a1, a2);
            v_cur = eval4096Layer(v_mid, wt2, xDiags2, xAct2, encMs, linMs, polyMs, b0, b1, b2);
            auto t1 = Clock::now();

            double bootMs = std::chrono::duration<double, std::milli>(tAfterBoot - t0).count();
            double pureMs = std::chrono::duration<double, std::milli>(t1 - t0).count() - encMs;
            stepTimesMs.push_back(pureMs);
            bootTimesMs.push_back(bootMs);
            encTimesMs.push_back(encMs);
            if (st == 1) {
                double invCnt = static_cast<double>(invYCosDiags.nonzero_count + invYSinDiags.nonzero_count + invYNegICosDiags.nonzero_count);
                double limbs = fwdYDiags.nonzero_count * (totalDepth + 1 - a0) + nz1 * (totalDepth + 1 - a1) + invCnt * (totalDepth + 1 - a2)
                             + fwdYDiags.nonzero_count * (totalDepth + 1 - b0) + nz2 * (totalDepth + 1 - b1) + invCnt * (totalDepth + 1 - b2);
                estCachedMB = (limbs * static_cast<double>(N) * 8.0) / (1024.0 * 1024.0);
            }

            std::vector<std::vector<std::vector<double>>> decField(C, std::vector<std::vector<double>>(H, std::vector<double>(s, 0.0)));
            for (uint32_t c = 0; c < C; ++c) {
                Plaintext ptDec;
                cc->Decrypt(kp.secretKey, v_cur[c], &ptDec);
                ptDec->SetLength(slots);
                auto vec = ptDec->GetCKKSPackedValue();
                for (uint32_t y = 0; y < H; ++y)
                    for (uint32_t x = 0; x < s; ++x) decField[c][y][x] = vec[y * s + x].real();
            }
            std::vector<double> mxE, rmE;
            ComputeFieldErrors(decField, wt.rollout_norm[trajIdx][st], C, H, s, mxE, rmE);
            stepMaxErrV.push_back(mxE[0]);
            stepMaxErrR.push_back(mxE[1]);
            stepRmseV.push_back(rmE[0]);
            stepRmseR.push_back(rmE[1]);
            std::cout << "[BSGS2D_4096_2L Step " << st << "] dt_pure=" << std::fixed << std::setprecision(1) << pureMs
                      << " ms (boot=" << bootMs << ", enc=" << encMs << ") | lvl=" << v_cur[0]->GetLevel()
                      << " | V_max_err=" << std::scientific << std::setprecision(3) << mxE[0]
                      << " | r_max_err=" << mxE[1]
                      << " | est_cached_ptxt_MB=" << std::fixed << std::setprecision(1) << estCachedMB
                      << " | VmHWM=" << GetVmHWM_MB() << " MB" << std::endl;
        }
        double meanMs = std::accumulate(stepTimesMs.begin(), stepTimesMs.end(), 0.0) / stepTimesMs.size();
        if (!outPath.empty()) {
            rapidjson::Document d;
            d.SetObject();
            auto& alloc = d.GetAllocator();
            d.AddMember("mode", "bsgs2d_4096_2l", alloc);
            d.AddMember("n_layers", 2, alloc);
            d.AddMember("N", N, alloc);
            d.AddMember("rem_levels", levelsRem, alloc);
            d.AddMember("scale_mod", scaleMod, alloc);
            d.AddMember("first_mod", firstMod, alloc);
            d.AddMember("num_digits", numDigits, alloc);
            d.AddMember("key_dist", rapidjson::Value(keyDistStr.c_str(), alloc), alloc);
            d.AddMember("log2_Q", log2Q, alloc);
            d.AddMember("log2_P", log2P, alloc);
            d.AddMember("log2_QP", log2QP, alloc);
            d.AddMember("traj_idx", trajIdx, alloc);
            d.AddMember("n_steps", nSteps, alloc);
            d.AddMember("mean_step_ms", meanMs, alloc);
            d.AddMember("est_cached_ptxt_mb", estCachedMB, alloc);
            d.AddMember("vmhwm_mb", GetVmHWM_MB(), alloc);
            auto pushVec = [&](const char* k, const std::vector<double>& v) {
                rapidjson::Value a(rapidjson::kArrayType);
                for (double x : v) a.PushBack(x, alloc);
                d.AddMember(rapidjson::Value(k, alloc), a, alloc);
            };
            pushVec("step_times_ms", stepTimesMs);
            pushVec("boot_times_ms", bootTimesMs);
            pushVec("enc_times_ms", encTimesMs);
            pushVec("step_max_err_V", stepMaxErrV);
            pushVec("step_max_err_r", stepMaxErrR);
            pushVec("step_rmse_V", stepRmseV);
            pushVec("step_rmse_r", stepRmseR);
            rapidjson::StringBuffer sb;
            rapidjson::Writer<rapidjson::StringBuffer> writer(sb);
            d.Accept(writer);
            WriteSummaryJSON(outPath, sb.GetString());
        }
    }

    return 0;
  } catch (const std::exception& e) {
    std::cerr << "[EXCEPTION] " << e.what() << std::endl;
    return 1;
  }
}
