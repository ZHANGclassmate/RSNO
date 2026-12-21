#include "openfhe.h"
#include "scheme/ckksrns/ckksrns-fhe.h"
#include "ciphertext-ser.h"
#include "cryptocontext-ser.h"
#include "key/key-ser.h"
#include "scheme/ckksrns/ckksrns-ser.h"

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
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace lbcrypto;
using Clock = std::chrono::steady_clock;

static constexpr double kPi = 3.1415926535897932384626433832795;

struct RSNOLayerWeights {
    uint32_t c_in = 0;
    uint32_t c_out = 0;
    uint32_t s = 0;
    uint32_t k_res = 0;
    uint32_t c_even_wide = 0;
    uint32_t c_odd_wide = 0;
    std::vector<double> poly_c;                       // [4]
    std::vector<std::vector<std::vector<double>>> R;  // [c_out][c_in][k_res]
    std::vector<std::vector<double>> W_even_up;       // [c_even_wide][c_out]
    std::vector<double> b_e;                          // [c_even_wide]
    std::vector<std::vector<double>> W_even_down;     // [c_out][c_even_wide]
    std::vector<double> gamma_e;                      // [c_out]
    std::vector<std::vector<double>> W_odd_up;        // [c_odd_wide][c_out]
    std::vector<std::vector<double>> W_odd_down;      // [c_out][c_odd_wide]
    std::vector<double> gamma_o;                      // [c_out]
    std::vector<double> b_out;                        // [c_out]
};

struct RSNOModelJSON {
    uint32_t s = 256;
    double L = 50.0;
    double dt_sample = 0.5;
    double u_scale = 1.0;
    double lambda1 = 0.037562;
    uint32_t k_res = 32;
    uint32_t c_mid = 4;
    RSNOLayerWeights layer1;
    RSNOLayerWeights layer2;
    RSNOLayerWeights layer3;
    bool has_layer3 = false;

    uint32_t ver_n_traj = 0;
    uint32_t ver_n_steps = 0;
    std::vector<double> dm_rms_norm;                               // [traj] (optional)
    std::vector<double> hx_rms_norm;                               // [traj] (optional)
    std::vector<std::vector<double>> x_norm_init;                  // [traj][s]
    std::vector<std::vector<std::vector<double>>> step1_mid_norm;  // [traj][c_mid][s]
    std::vector<std::vector<double>> step1_out_norm;               // [traj][s]
    std::vector<std::vector<std::vector<double>>> rollout_norm;    // [traj][steps+1][s]
    std::vector<std::vector<std::vector<double>>> true_phys;       // [traj][steps+1][s]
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
    for (rapidjson::SizeType i = 0; i < arr.Size(); ++i) {
        out.push_back(arr[i].GetDouble());
    }
    return out;
}

static std::vector<std::vector<double>> Read2D(const rapidjson::Value& arr) {
    std::vector<std::vector<double>> out;
    out.reserve(arr.Size());
    for (rapidjson::SizeType i = 0; i < arr.Size(); ++i) {
        out.push_back(Read1D(arr[i]));
    }
    return out;
}

static std::vector<std::vector<std::vector<double>>> Read3D(const rapidjson::Value& arr) {
    std::vector<std::vector<std::vector<double>>> out;
    out.reserve(arr.Size());
    for (rapidjson::SizeType i = 0; i < arr.Size(); ++i) {
        out.push_back(Read2D(arr[i]));
    }
    return out;
}

static RSNOLayerWeights ParseLayer(const rapidjson::Value& obj) {
    RSNOLayerWeights w;
    w.c_in = obj["c_in"].GetUint();
    w.c_out = obj["c_out"].GetUint();
    w.s = obj["s"].GetUint();
    w.k_res = obj["k_res"].GetUint();
    w.c_even_wide = obj["c_even_wide"].GetUint();
    w.c_odd_wide = obj["c_odd_wide"].GetUint();
    w.poly_c = Read1D(obj["poly_c"]);
    w.R = Read3D(obj["R"]);
    w.W_even_up = Read2D(obj["W_even_up"]);
    w.b_e = Read1D(obj["b_e"]);
    w.W_even_down = Read2D(obj["W_even_down"]);
    w.gamma_e = Read1D(obj["gamma_e"]);
    w.W_odd_up = Read2D(obj["W_odd_up"]);
    w.W_odd_down = Read2D(obj["W_odd_down"]);
    w.gamma_o = Read1D(obj["gamma_o"]);
    w.b_out = Read1D(obj["b_out"]);
    return w;
}

static RSNOModelJSON LoadModelJSON(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        throw std::runtime_error("Cannot open JSON file: " + path);
    }
    rapidjson::IStreamWrapper isw(ifs);
    rapidjson::Document doc;
    doc.ParseStream(isw);
    if (doc.HasParseError() || !doc.IsObject()) {
        throw std::runtime_error("Failed to parse JSON file: " + path);
    }

    RSNOModelJSON m;
    const auto& meta = doc["meta"];
    m.s = meta["s"].GetUint();
    m.L = meta["L"].GetDouble();
    m.dt_sample = meta["dt_sample"].GetDouble();
    m.u_scale = meta["u_scale"].GetDouble();
    m.lambda1 = meta["lambda1"].GetDouble();
    m.k_res = meta["k_res"].GetUint();
    m.c_mid = meta["c_mid"].GetUint();

    m.layer1 = ParseLayer(doc["layer1"]);
    m.layer2 = ParseLayer(doc["layer2"]);
    if (doc.HasMember("layer3")) {
        m.layer3 = ParseLayer(doc["layer3"]);
        m.has_layer3 = true;
    }

    const auto& ver = doc["verification"];
    m.ver_n_traj = ver["n_traj"].GetUint();
    m.ver_n_steps = ver["n_steps"].GetUint();
    if (ver.HasMember("dm_rms_norm")) m.dm_rms_norm = Read1D(ver["dm_rms_norm"]);
    if (ver.HasMember("hx_rms_norm")) m.hx_rms_norm = Read1D(ver["hx_rms_norm"]);
    m.x_norm_init = Read2D(ver["x_norm_init"]);
    m.step1_mid_norm = Read3D(ver["step1_mid_norm"]);
    m.step1_out_norm = Read2D(ver["step1_out_norm"]);
    m.rollout_norm = Read3D(ver["rollout_norm"]);
    m.true_phys = Read3D(ver["true_phys"]);
    return m;
}

static uint32_t BitReverse(uint32_t x, uint32_t bits) {
    uint32_t r = 0;
    for (uint32_t i = 0; i < bits; ++i) {
        r = (r << 1) | ((x >> i) & 1U);
    }
    return r;
}

static uint32_t DigitReverse4(uint32_t x, uint32_t digits) {
    uint32_t r = 0;
    for (uint32_t i = 0; i < digits; ++i) {
        r = (r << 2) | (x & 3U);
        x >>= 2;
    }
    return r;
}

static uint32_t Log2Pow2(uint32_t x) {
    uint32_t r = 0;
    while ((1U << r) < x) {
        ++r;
    }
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

static double MaxAbsDiff(const std::vector<double>& a, const std::vector<double>& b, size_t n) {
    double m = 0.0;
    for (size_t i = 0; i < n; ++i) {
        m = std::max(m, std::abs(a[i] - b[i]));
    }
    return m;
}

static double RmseDiff(const std::vector<double>& a, const std::vector<double>& b, size_t n) {
    double s2 = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = a[i] - b[i];
        s2 += d * d;
    }
    return std::sqrt(s2 / static_cast<double>(n));
}

static void ComputeDCTModeNoise(
    const std::vector<double>& dec,
    const std::vector<double>& ref,
    uint32_t s,
    uint32_t k_res,
    double& outRms,
    double& outMax) {
    double sum2 = 0.0;
    outMax = 0.0;
    for (uint32_t k = 1; k <= k_res; ++k) {
        double acc = 0.0;
        for (uint32_t j = 0; j < s; ++j) {
            acc += (dec[j] - ref[j]) * std::cos(kPi * (2.0 * j + 1.0) * k / (2.0 * s));
        }
        double dm = acc / static_cast<double>(s);
        sum2 += dm * dm;
        outMax = std::max(outMax, std::abs(dm));
    }
    outRms = std::sqrt(sum2 / static_cast<double>(k_res));
}

static std::vector<double> ComputeNeumannHx(const std::vector<double>& h, uint32_t s, double L) {
    // Exact match to PotentialKSSolverDCT.phys_to_dct + derivative_hx(padded=False)
    std::vector<double> c(s, 0.0);
    for (uint32_t k = 1; k < s; ++k) {
        double acc = 0.0;
        for (uint32_t j = 0; j < s; ++j) {
            acc += h[j] * std::cos(kPi * static_cast<double>(k) * static_cast<double>(2 * j + 1) / (2.0 * static_cast<double>(s)));
        }
        c[k] = (2.0 / static_cast<double>(s)) * acc;
    }
    std::vector<double> hx(s, 0.0);
    for (uint32_t j = 0; j < s; ++j) {
        double acc = 0.0;
        for (uint32_t k = 1; k < s; ++k) {
            double omega = kPi * static_cast<double>(k) / L;
            acc -= omega * c[k] * std::sin(kPi * static_cast<double>(k) * static_cast<double>(2 * j + 1) / (2.0 * static_cast<double>(s)));
        }
        hx[j] = acc;
    }
    return hx;
}

static void ComputeStepVPTErrors(
    const std::vector<double>& pred_norm,
    const std::vector<double>& true_phys_st,
    double u_scale,
    uint32_t s,
    double L,
    double dm_rms_norm,
    double hx_rms_norm,
    double& outDmNrmse,
    double& outHxNrmse) {
    std::vector<double> pred_phys(s);
    double meanP = 0.0, meanT = 0.0;
    for (uint32_t j = 0; j < s; ++j) {
        pred_phys[j] = pred_norm[j] * u_scale;
        meanP += pred_phys[j];
        meanT += true_phys_st[j];
    }
    meanP /= static_cast<double>(s);
    meanT /= static_cast<double>(s);

    double dmSum2 = 0.0;
    for (uint32_t j = 0; j < s; ++j) {
        double d = (pred_phys[j] - meanP) - (true_phys_st[j] - meanT);
        dmSum2 += d * d;
    }
    outDmNrmse = std::sqrt(dmSum2) / std::max(dm_rms_norm, 1e-16);

    auto hxP = ComputeNeumannHx(pred_phys, s, L);
    auto hxT = ComputeNeumannHx(true_phys_st, s, L);
    double hxSum2 = 0.0;
    for (uint32_t j = 0; j < s; ++j) {
        double d = hxP[j] - hxT[j];
        hxSum2 += d * d;
    }
    outHxNrmse = std::sqrt(hxSum2) / std::max(hx_rms_norm, 1e-16);
}

static std::vector<uint32_t> ParseCsvUints(const std::string& csv) {
    std::vector<uint32_t> out;
    std::stringstream ss(csv);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(std::stoul(tok));
    }
    return out;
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
    double& outEstPrecisionBits) {
    Plaintext pt;
    cc->Decrypt(sk, ct, &pt);
    pt->SetLength(s);
    auto vec = pt->GetCKKSPackedValue();
    std::vector<double> out(s, 0.0);
    double maxIm = 0.0;
    if (gm != nullptr) {
        for (uint32_t l = 0; l < s; ++l) {
            out[gm->j_of_l[l]] = vec[l].real();
            maxIm = std::max(maxIm, std::abs(vec[l].imag()));
        }
    } else {
        for (uint32_t j = 0; j < s; ++j) {
            out[j] = vec[j].real();
            maxIm = std::max(maxIm, std::abs(vec[j].imag()));
        }
    }
    outEstPrecisionBits = (maxIm > 1e-16) ? -std::log2(maxIm) : 53.0;
    return out;
}

static uint32_t CalibrateMetaBTSPrec(
    const CryptoContext<DCRTPoly>& cc,
    const PrivateKey<DCRTPoly>& sk,
    const PublicKey<DCRTPoly>& pk,
    const std::vector<double>& xVec,
    uint32_t s,
    uint32_t totalDepth,
    uint32_t bootPrecArg) {
    if (bootPrecArg > 0) return bootPrecArg;
    Plaintext pt = cc->MakeCKKSPackedPlaintext(xVec, 1, totalDepth - 1, nullptr, s);
    auto ct = cc->Encrypt(pk, pt);
    auto ctB1 = NormalizeAfterBoot(cc, cc->EvalBootstrap(ct, 1, 0));
    double dummy = 0.0;
    auto dec1 = DecryptRealPhysical(cc, sk, ctB1, s, nullptr, dummy);
    double err1 = MaxAbsDiff(dec1, xVec, s);
    double bits = std::floor(-std::log2(std::max(err1, 1e-16))) - 1.0;
    uint32_t p = static_cast<uint32_t>(std::max(1.0, std::min(20.0, bits)));
    std::cout << "[Meta-BTS Calib] 1-iter max_err=" << std::scientific << err1
              << " -> calibrated precision=" << std::dec << p << std::defaultfloat << std::endl;
    return p;
}

// Parity-Exact Nonlinear Bottleneck (Even 3rd-deg cubic + Odd 2nd-deg quadratic).
// oddSign has length s: gm.sign_of_l for Galois slot order (RSNO), +1.0 for natural order (BSGS/Butterfly).
static std::vector<Ciphertext<DCRTPoly>> EvalNonlinearBottleneck(
    const CryptoContext<DCRTPoly>& cc,
    const RSNOLayerWeights& lw,
    const std::vector<Ciphertext<DCRTPoly>>& h_even,
    const std::vector<Ciphertext<DCRTPoly>>& diff,
    const std::vector<double>& oddSign) {
    uint32_t s = lw.s;
    uint32_t c_out = lw.c_out;
    uint32_t c_ew = lw.c_even_wide;
    uint32_t c_ow = lw.c_odd_wide;
    double c1 = lw.poly_c[1];
    double c3 = lw.poly_c[3];
    double ratio = c1 / c3;

    // 1. Even branch: z_e[we] = sum_co W_even_up[we][co] * h_even[co] + b_e[we] (level +1)
    std::vector<Ciphertext<DCRTPoly>> z_e(c_ew);
    for (uint32_t we = 0; we < c_ew; ++we) {
        Ciphertext<DCRTPoly> acc;
        bool has_term = false;
        for (uint32_t co = 0; co < c_out; ++co) {
            double w = lw.W_even_up[we][co];
            if (std::abs(w) < 1e-15) continue;
            auto term = cc->EvalMult(h_even[co], w);
            if (!has_term) {
                acc = term;
                has_term = true;
            } else {
                cc->EvalAddInPlace(acc, term);
            }
        }
        if (!has_term) {
            acc = cc->EvalMult(h_even[0], 0.0);
        }
        cc->GetScheme()->ModReduceInternalInPlace(acc, 1);
        cc->EvalAddInPlace(acc, lw.b_e[we]);
        z_e[we] = acc;
    }

    // z_e2 = z_e^2 (level +2), t = z_e2 + c1/c3, u = z_e * t (level +3)
    std::vector<Ciphertext<DCRTPoly>> u_even(c_ew);
    for (uint32_t we = 0; we < c_ew; ++we) {
        auto z2 = cc->EvalMult(z_e[we], z_e[we]);
        cc->GetScheme()->ModReduceInternalInPlace(z2, 1);
        auto t = cc->EvalAdd(z2, ratio);
        auto u = cc->EvalMult(z_e[we], t);
        cc->GetScheme()->ModReduceInternalInPlace(u, 1);
        u_even[we] = u;
    }

    // y_e[co] = sum_we (c3 * W_even_down[co][we] * gamma_e[co]) * u_even[we] (level +4)
    std::vector<Ciphertext<DCRTPoly>> y_e(c_out);
    for (uint32_t co = 0; co < c_out; ++co) {
        Ciphertext<DCRTPoly> acc;
        bool has_term = false;
        double g = c3 * lw.gamma_e[co];
        for (uint32_t we = 0; we < c_ew; ++we) {
            double w = lw.W_even_down[co][we] * g;
            if (std::abs(w) < 1e-15) continue;
            auto term = cc->EvalMult(u_even[we], w);
            if (!has_term) {
                acc = term;
                has_term = true;
            } else {
                cc->EvalAddInPlace(acc, term);
            }
        }
        cc->GetScheme()->ModReduceInternalInPlace(acc, 1);
        y_e[co] = acc;
    }

    // 2. Odd branch: fuse (-i * oddSign[l]) into complex plaintext for W_odd_up[wo][co].
    // Level +1 -> z_o; +2 -> a_o = z_o^2; +3 -> y_o.
    uint32_t diffLevel = diff[0]->GetLevel();
    uint32_t diffSlots = diff[0]->GetSlots();
    std::vector<Ciphertext<DCRTPoly>> z_o(c_ow);
    for (uint32_t wo = 0; wo < c_ow; ++wo) {
        Ciphertext<DCRTPoly> acc;
        bool has_term = false;
        for (uint32_t co = 0; co < c_out; ++co) {
            double w = lw.W_odd_up[wo][co];
            if (std::abs(w) < 1e-15) continue;
            std::vector<std::complex<double>> pvec(s);
            for (uint32_t l = 0; l < s; ++l) {
                pvec[l] = std::complex<double>(0.0, -oddSign[l] * w);
            }
            Plaintext pt = cc->MakeCKKSPackedPlaintext(pvec, 1, diffLevel, nullptr, diffSlots);
            auto term = cc->EvalMult(diff[co], pt);
            if (!has_term) {
                acc = term;
                has_term = true;
            } else {
                cc->EvalAddInPlace(acc, term);
            }
        }
        cc->GetScheme()->ModReduceInternalInPlace(acc, 1);
        z_o[wo] = acc;
    }

    std::vector<Ciphertext<DCRTPoly>> a_o(c_ow);
    for (uint32_t wo = 0; wo < c_ow; ++wo) {
        auto sq = cc->EvalMult(z_o[wo], z_o[wo]);
        cc->GetScheme()->ModReduceInternalInPlace(sq, 1);
        a_o[wo] = sq;
    }

    std::vector<Ciphertext<DCRTPoly>> y_o(c_out);
    for (uint32_t co = 0; co < c_out; ++co) {
        Ciphertext<DCRTPoly> acc;
        bool has_term = false;
        double g = lw.gamma_o[co];
        for (uint32_t wo = 0; wo < c_ow; ++wo) {
            double w = lw.W_odd_down[co][wo] * g;
            if (std::abs(w) < 1e-15) continue;
            auto term = cc->EvalMult(a_o[wo], w);
            if (!has_term) {
                acc = term;
                has_term = true;
            } else {
                cc->EvalAddInPlace(acc, term);
            }
        }
        cc->GetScheme()->ModReduceInternalInPlace(acc, 1);
        y_o[co] = acc;
    }

    // 3. Residual + scalar bias
    std::vector<Ciphertext<DCRTPoly>> out(c_out);
    for (uint32_t co = 0; co < c_out; ++co) {
        auto v = cc->EvalAdd(h_even[co], y_e[co]);
        cc->EvalAddInPlace(v, y_o[co]);
        cc->EvalAddInPlace(v, lw.b_out[co]);
        out[co] = v;
    }
    return out;
}

// ============================================================================
// RSNO Fused Mode
// ============================================================================
struct RSNOSpecCache {
    std::vector<std::vector<Plaintext>> ptxtR;  // [c_out][c_in], encoded with slots = 2*s
    uint32_t encLevel = 0;
    bool initialized = false;
};

static void BuildRSNOSpecCache(
    const CryptoContext<DCRTPoly>& cc,
    const RSNOLayerWeights& lw,
    uint32_t encLevel,
    RSNOSpecCache& cache) {
    uint32_t s = lw.s;
    uint32_t bits = Log2Pow2(s);
    cache.ptxtR.assign(lw.c_out, std::vector<Plaintext>(lw.c_in));
    for (uint32_t co = 0; co < lw.c_out; ++co) {
        for (uint32_t ci = 0; ci < lw.c_in; ++ci) {
            // Length 2*s: DC=0.0, BitReverse(k, log2s) = R[co][ci][k-1] for k=1..k_res, slots s..2s-1 strictly 0.0
            std::vector<std::complex<double>> vec(2 * s, std::complex<double>(0.0, 0.0));
            for (uint32_t k = 1; k <= lw.k_res; ++k) {
                uint32_t pos = BitReverse(k, bits);
                vec[pos] = std::complex<double>(lw.R[co][ci][k - 1], 0.0);
            }
            Plaintext pt = cc->MakeCKKSPackedPlaintext(vec, 1, encLevel, nullptr, 2 * s);
            pt->SetFormat(Format::EVALUATION);
            cache.ptxtR[co][ci] = pt;
        }
    }
    cache.encLevel = encLevel;
    cache.initialized = true;
}

static std::vector<Ciphertext<DCRTPoly>> EvalRSNOLayer(
    const CryptoContext<DCRTPoly>& cc,
    const std::shared_ptr<FHECKKSRNS>& fhe,
    const std::map<uint32_t, EvalKey<DCRTPoly>>& autoKeys,
    const RSNOLayerWeights& lw,
    const std::vector<Ciphertext<DCRTPoly>>& v_in,
    const GaloisMap& gm,
    uint32_t N,
    uint32_t totalDepth,
    int pathMode,
    RSNOSpecCache& cache) {
    uint32_t s = lw.s;
    uint32_t c_in = lw.c_in;
    uint32_t c_out = lw.c_out;

    // 1. Normalize each input to deg=1, level=totalDepth-1, run HalfEnc, expand slot view to 2*s
    std::vector<Ciphertext<DCRTPoly>> enc(c_in);
    std::vector<uint32_t> corr(c_in, 0);
    for (uint32_t ci = 0; ci < c_in; ++ci) {
        auto ctPrepared = PrepareForBoot(cc, v_in[ci], totalDepth);
        enc[ci] = fhe->EvalBootstrapHalfEnc(ctPrepared, &corr[ci]);
        enc[ci]->SetSlots(2 * s);
    }
    if (!cache.initialized) {
        BuildRSNOSpecCache(cc, lw, enc[0]->GetLevel(), cache);
    }

    // 2. Spectral linear mixing + HalfDec + Conjugate extraction
    std::vector<Ciphertext<DCRTPoly>> h_even(c_out);
    std::vector<Ciphertext<DCRTPoly>> diff(c_out);
    for (uint32_t co = 0; co < c_out; ++co) {
        Ciphertext<DCRTPoly> acc;
        for (uint32_t ci = 0; ci < c_in; ++ci) {
            auto prod = cc->EvalMult(enc[ci], cache.ptxtR[co][ci]);
            if (ci == 0) {
                acc = prod;
            } else {
                cc->EvalAddInPlace(acc, prod);
            }
        }
        cc->GetScheme()->ModReduceInternalInPlace(acc, 1);

        if (pathMode == 2) {
            // Path 2: recover (c, c) periodicity via +s rotation (generated by EvalBootstrapKeyGen)
            cc->EvalAddInPlaceNoCheck(acc, cc->EvalRotate(acc, static_cast<int32_t>(s)));
        }
        acc->SetSlots(s);

        auto w = fhe->EvalBootstrapHalfDec(acc, pathMode, corr[0]);
        w = NormalizeAfterBoot(cc, std::move(w));
        auto w_bar = cc->EvalAutomorphism(w, 2 * N - 1, autoKeys);
        h_even[co] = cc->EvalAdd(w, w_bar);
        diff[co] = cc->EvalSub(w, w_bar);
    }

    return EvalNonlinearBottleneck(cc, lw, h_even, diff, gm.sign_of_l);
}

// ============================================================================
// Baseline 1: 1-Way Offline-Fused Complex BSGS (K_even + i * K_odd)
// ============================================================================
struct BSGSDiagonals {
    uint32_t s = 256;
    uint32_t b1 = 16;
    uint32_t g1 = 16;
    std::vector<std::vector<std::vector<std::vector<std::complex<double>>>>> diags;  // [co][ci][g*b1+b][r]
};

static BSGSDiagonals BuildComplexBSGSDiagonalsMatched(const RSNOLayerWeights& lw) {
    uint32_t s = lw.s;
    uint32_t b1 = static_cast<uint32_t>(std::round(std::sqrt(static_cast<double>(s))));
    uint32_t g1 = (s + b1 - 1) / b1;
    BSGSDiagonals out;
    out.s = s;
    out.b1 = b1;
    out.g1 = g1;
    out.diags.assign(
        lw.c_out,
        std::vector<std::vector<std::vector<std::complex<double>>>>(
            lw.c_in, std::vector<std::vector<std::complex<double>>>(s, std::vector<std::complex<double>>(s))));

    std::vector<std::vector<double>> cosM(s, std::vector<double>(lw.k_res));
    std::vector<std::vector<double>> sinM(s, std::vector<double>(lw.k_res));
    for (uint32_t j = 0; j < s; ++j) {
        for (uint32_t k = 1; k <= lw.k_res; ++k) {
            double ang = kPi * static_cast<double>(2 * j + 1) * static_cast<double>(k) / (2.0 * static_cast<double>(s));
            cosM[j][k - 1] = std::cos(ang);
            sinM[j][k - 1] = std::sin(ang);
        }
    }

    // Scale = 1.0 / s => w = 0.5*h_even + 0.5*i*h_odd => w + w_bar = h_even, w - w_bar = i*h_odd
    double scale = 1.0 / static_cast<double>(s);
    for (uint32_t co = 0; co < lw.c_out; ++co) {
        for (uint32_t ci = 0; ci < lw.c_in; ++ci) {
            std::vector<std::vector<std::complex<double>>> KC(s, std::vector<std::complex<double>>(s));
            for (uint32_t j = 0; j < s; ++j) {
                for (uint32_t l = 0; l < s; ++l) {
                    double re = 0.0, im = 0.0;
                    for (uint32_t k = 0; k < lw.k_res; ++k) {
                        double c = lw.R[co][ci][k] * cosM[l][k];
                        re += c * cosM[j][k];
                        im += c * sinM[j][k];
                    }
                    KC[j][l] = std::complex<double>(scale * re, scale * im);
                }
            }
            for (uint32_t g = 0; g < g1; ++g) {
                uint32_t rotG = g * b1;
                for (uint32_t b = 0; b < b1; ++b) {
                    uint32_t d = rotG + b;
                    auto& vec = out.diags[co][ci][d];
                    for (uint32_t r = 0; r < s; ++r) {
                        uint32_t src_row = (r + s - rotG) % s;
                        uint32_t src_col = (r + b) % s;
                        vec[r] = KC[src_row][src_col];
                    }
                }
            }
        }
    }
    return out;
}

static std::vector<Ciphertext<DCRTPoly>> EvalBSGSLayer(
    const CryptoContext<DCRTPoly>& cc,
    const std::map<uint32_t, EvalKey<DCRTPoly>>& autoKeys,
    const RSNOLayerWeights& lw,
    const BSGSDiagonals& bd,
    const std::vector<Ciphertext<DCRTPoly>>& v_in,
    uint32_t N,
    double& outEncodeMs) {
    uint32_t s = bd.s;
    uint32_t b1 = bd.b1;
    uint32_t g1 = bd.g1;
    uint32_t lvl = v_in[0]->GetLevel();
    uint32_t slots = v_in[0]->GetSlots();

    std::vector<std::vector<Ciphertext<DCRTPoly>>> baby(lw.c_in, std::vector<Ciphertext<DCRTPoly>>(b1));
    for (uint32_t ci = 0; ci < lw.c_in; ++ci) {
        baby[ci][0] = v_in[ci];
        auto pre = cc->EvalFastRotationPrecompute(v_in[ci]);
        for (uint32_t b = 1; b < b1; ++b) {
            baby[ci][b] = cc->EvalFastRotation(v_in[ci], b, 2 * N, pre);
        }
    }

    std::vector<Ciphertext<DCRTPoly>> h_even(lw.c_out);
    std::vector<Ciphertext<DCRTPoly>> diff(lw.c_out);

    for (uint32_t co = 0; co < lw.c_out; ++co) {
        Ciphertext<DCRTPoly> w;
        for (uint32_t g = 0; g < g1; ++g) {
            Ciphertext<DCRTPoly> inner;
            bool has_inner = false;
            for (uint32_t ci = 0; ci < lw.c_in; ++ci) {
                for (uint32_t b = 0; b < b1; ++b) {
                    uint32_t d = g * b1 + b;
                    auto t0 = Clock::now();
                    Plaintext pt = cc->MakeCKKSPackedPlaintext(bd.diags[co][ci][d], 1, lvl, nullptr, slots);
                    pt->SetFormat(Format::EVALUATION);
                    auto t1 = Clock::now();
                    outEncodeMs += std::chrono::duration<double, std::milli>(t1 - t0).count();

                    auto prod = cc->EvalMult(baby[ci][b], pt);
                    if (!has_inner) {
                        inner = prod;
                        has_inner = true;
                    } else {
                        cc->EvalAddInPlace(inner, prod);
                    }
                }
            }
            if (g > 0) {
                inner = cc->EvalRotate(inner, static_cast<int32_t>(g * b1));
            }
            if (g == 0) {
                w = inner;
            } else {
                cc->EvalAddInPlace(w, inner);
            }
        }
        cc->GetScheme()->ModReduceInternalInPlace(w, 1);

        auto w_bar = cc->EvalAutomorphism(w, 2 * N - 1, autoKeys);
        h_even[co] = cc->EvalAdd(w, w_bar);
        diff[co] = cc->EvalSub(w, w_bar);
    }

    std::vector<double> ones(s, 1.0);
    return EvalNonlinearBottleneck(cc, lw, h_even, diff, ones);
}

// ============================================================================
// Baseline 2: Standalone Radix-4 Butterfly DCT-II + R_eff + Butterfly IDCT/IDST
// ============================================================================
struct SparseDiagMat {
    std::vector<int32_t> shifts;
    std::vector<std::vector<std::complex<double>>> vals;
};

static SparseDiagMat ExtractSparseDiags(const std::vector<std::vector<std::complex<double>>>& M, uint32_t s) {
    SparseDiagMat out;
    for (uint32_t d = 0; d < s; ++d) {
        bool nz = false;
        std::vector<std::complex<double>> vec(s);
        for (uint32_t r = 0; r < s; ++r) {
            uint32_t c = (r + d) % s;
            vec[r] = M[r][c];
            if (std::abs(vec[r]) > 1e-13) nz = true;
        }
        if (nz) {
            out.shifts.push_back(static_cast<int32_t>(d));
            out.vals.push_back(std::move(vec));
        }
    }
    return out;
}

static Ciphertext<DCRTPoly> ApplySparseDiagMat(
    const CryptoContext<DCRTPoly>& cc,
    const Ciphertext<DCRTPoly>& ct,
    const SparseDiagMat& mat,
    uint32_t N,
    double& outEncodeMs) {
    uint32_t lvl = ct->GetLevel();
    uint32_t slots = ct->GetSlots();
    auto pre = cc->EvalFastRotationPrecompute(ct);
    Ciphertext<DCRTPoly> acc;
    for (size_t idx = 0; idx < mat.shifts.size(); ++idx) {
        int32_t sh = mat.shifts[idx];
        Ciphertext<DCRTPoly> rct = (sh == 0) ? ct : cc->EvalFastRotation(ct, sh, 2 * N, pre);
        auto t0 = Clock::now();
        Plaintext pt = cc->MakeCKKSPackedPlaintext(mat.vals[idx], 1, lvl, nullptr, slots);
        pt->SetFormat(Format::EVALUATION);
        auto t1 = Clock::now();
        outEncodeMs += std::chrono::duration<double, std::milli>(t1 - t0).count();
        auto term = cc->EvalMult(rct, pt);
        if (idx == 0) acc = term;
        else cc->EvalAddInPlace(acc, term);
    }
    cc->GetScheme()->ModReduceInternalInPlace(acc, 1);
    return acc;
}

static Ciphertext<DCRTPoly> ApplyDenseBSGS(
    const CryptoContext<DCRTPoly>& cc,
    const std::vector<std::vector<std::complex<double>>>& M,
    const Ciphertext<DCRTPoly>& ct,
    uint32_t s,
    uint32_t N,
    double& outEncodeMs) {
    uint32_t b1 = 16, g1 = 16;
    uint32_t lvl = ct->GetLevel();
    uint32_t slots = ct->GetSlots();
    std::vector<Ciphertext<DCRTPoly>> baby(b1);
    baby[0] = ct;
    auto pre = cc->EvalFastRotationPrecompute(ct);
    for (uint32_t b = 1; b < b1; ++b) {
        baby[b] = cc->EvalFastRotation(ct, b, 2 * N, pre);
    }

    Ciphertext<DCRTPoly> out;
    for (uint32_t g = 0; g < g1; ++g) {
        uint32_t rotG = g * b1;
        Ciphertext<DCRTPoly> inner;
        bool has_inner = false;
        for (uint32_t b = 0; b < b1; ++b) {
            std::vector<std::complex<double>> vec(s);
            bool nz = false;
            for (uint32_t r = 0; r < s; ++r) {
                uint32_t src_row = (r + s - rotG) % s;
                uint32_t src_col = (r + b) % s;
                vec[r] = M[src_row][src_col];
                if (std::abs(vec[r]) > 1e-13) nz = true;
            }
            if (!nz) continue;
            auto t0 = Clock::now();
            Plaintext pt = cc->MakeCKKSPackedPlaintext(vec, 1, lvl, nullptr, slots);
            pt->SetFormat(Format::EVALUATION);
            auto t1 = Clock::now();
            outEncodeMs += std::chrono::duration<double, std::milli>(t1 - t0).count();
            auto term = cc->EvalMult(baby[b], pt);
            if (!has_inner) {
                inner = term;
                has_inner = true;
            } else {
                cc->EvalAddInPlace(inner, term);
            }
        }
        if (!has_inner) continue;
        if (g > 0) inner = cc->EvalRotate(inner, static_cast<int32_t>(rotG));
        if (!out) out = inner;
        else cc->EvalAddInPlace(out, inner);
    }
    cc->GetScheme()->ModReduceInternalInPlace(out, 1);
    return out;
}

static std::vector<SparseDiagMat> BuildRadix4DIFStages(uint32_t s, bool inverse) {
    uint32_t numStages = 4;
    std::vector<std::vector<std::vector<std::complex<double>>>> mats(
        numStages, std::vector<std::vector<std::complex<double>>>(s, std::vector<std::complex<double>>(s, {0.0, 0.0})));

    for (uint32_t st = 0; st < numStages; ++st) {
        uint32_t Nb = s >> (2 * st);
        uint32_t Q = Nb >> 2;
        for (uint32_t base = 0; base < s; base += Nb) {
            for (uint32_t q = 0; q < Q; ++q) {
                uint32_t idx[4] = {base + q, base + q + Q, base + q + 2 * Q, base + q + 3 * Q};
                std::complex<double> tw[4];
                for (int r = 0; r < 4; ++r) {
                    double ang = -2.0 * kPi * static_cast<double>(r * q) / static_cast<double>(Nb);
                    tw[r] = std::complex<double>(std::cos(ang), std::sin(ang));
                }
                for (int r = 0; r < 4; ++r) {
                    for (int c = 0; c < 4; ++c) {
                        int p = (r * c) % 4;
                        std::complex<double> coeff(1.0, 0.0);
                        if (p == 1) coeff = std::complex<double>(0.0, -1.0);
                        else if (p == 2) coeff = std::complex<double>(-1.0, 0.0);
                        else if (p == 3) coeff = std::complex<double>(0.0, 1.0);
                        mats[st][idx[r]][idx[c]] = coeff * tw[r];
                    }
                }
            }
        }
    }

    std::vector<SparseDiagMat> stages;
    if (!inverse) {
        for (uint32_t st = 0; st < numStages; ++st) {
            stages.push_back(ExtractSparseDiags(mats[st], s));
        }
    } else {
        for (int st = static_cast<int>(numStages) - 1; st >= 0; --st) {
            std::vector<std::vector<std::complex<double>>> H(
                s, std::vector<std::complex<double>>(s, {0.0, 0.0}));
            for (uint32_t r = 0; r < s; ++r) {
                for (uint32_t c = 0; c < s; ++c) {
                    H[r][c] = std::conj(mats[st][c][r]);
                }
            }
            stages.push_back(ExtractSparseDiags(H, s));
        }
    }
    return stages;
}

static std::vector<Ciphertext<DCRTPoly>> EvalButterflyLayer(
    const CryptoContext<DCRTPoly>& cc,
    const std::map<uint32_t, EvalKey<DCRTPoly>>& autoKeys,
    const RSNOLayerWeights& lw,
    const std::vector<Ciphertext<DCRTPoly>>& v_in,
    const std::vector<std::vector<std::complex<double>>>& permMakhoul,
    const std::vector<SparseDiagMat>& fwdStages,
    const std::vector<SparseDiagMat>& invStages,
    const std::vector<std::vector<std::complex<double>>>& invPermEven,
    const std::vector<std::vector<std::complex<double>>>& invPermOdd,
    uint32_t N,
    uint32_t totalDepth,
    bool doBootOut,
    double& outEncodeMs) {
    uint32_t s = lw.s;
    uint32_t c_in = lw.c_in;
    uint32_t c_out = lw.c_out;

    std::vector<Ciphertext<DCRTPoly>> spec_in(c_in);
    for (uint32_t ci = 0; ci < c_in; ++ci) {
        auto ct = ApplyDenseBSGS(cc, permMakhoul, v_in[ci], s, N, outEncodeMs);
        for (const auto& st : fwdStages) {
            ct = ApplySparseDiagMat(cc, ct, st, N, outEncodeMs);
        }
        spec_in[ci] = ct;
    }

    std::vector<Ciphertext<DCRTPoly>> h_even(c_out);
    std::vector<Ciphertext<DCRTPoly>> diff(c_out);

    for (uint32_t co = 0; co < c_out; ++co) {
        Ciphertext<DCRTPoly> acc;
        for (uint32_t ci = 0; ci < c_in; ++ci) {
            uint32_t lvl = spec_in[ci]->GetLevel();
            uint32_t slots = spec_in[ci]->GetSlots();
            std::vector<std::complex<double>> vecP(s, {0.0, 0.0});
            std::vector<std::complex<double>> vecM(s, {0.0, 0.0});
            // Scale = 0.5 / s so w + w_bar = h_even and w - w_bar = i * h_odd
            double inv2S = 0.5 / static_cast<double>(s);
            for (uint32_t k = 1; k <= lw.k_res; ++k) {
                uint32_t k_slot = DigitReverse4(k, 4);
                double ang = kPi * static_cast<double>(k) / static_cast<double>(s);
                double rval = lw.R[co][ci][k - 1] * inv2S;
                vecP[k_slot] = std::complex<double>(rval, 0.0);
                vecM[k_slot] = std::complex<double>(rval * std::cos(ang), rval * std::sin(ang));
            }
            auto t0 = Clock::now();
            Plaintext ptP = cc->MakeCKKSPackedPlaintext(vecP, 1, lvl, nullptr, slots);
            Plaintext ptM = cc->MakeCKKSPackedPlaintext(vecM, 1, lvl, nullptr, slots);
            ptP->SetFormat(Format::EVALUATION);
            ptM->SetFormat(Format::EVALUATION);
            auto t1 = Clock::now();
            outEncodeMs += std::chrono::duration<double, std::milli>(t1 - t0).count();
            auto z_bar = cc->EvalAutomorphism(spec_in[ci], 2 * N - 1, autoKeys);
            auto t1m = cc->EvalMult(spec_in[ci], ptP);
            auto t2m = cc->EvalMult(z_bar, ptM);
            cc->EvalAddInPlace(t1m, t2m);
            if (ci == 0) acc = t1m;
            else cc->EvalAddInPlace(acc, t1m);
        }
        cc->GetScheme()->ModReduceInternalInPlace(acc, 1);

        for (const auto& st : invStages) {
            acc = ApplySparseDiagMat(cc, acc, st, N, outEncodeMs);
        }

        auto acc_bar = cc->EvalAutomorphism(acc, 2 * N - 1, autoKeys);
        auto partE = ApplyDenseBSGS(cc, invPermEven, acc, s, N, outEncodeMs);
        auto partO = ApplyDenseBSGS(cc, invPermOdd, acc_bar, s, N, outEncodeMs);
        auto w = cc->EvalAdd(partE, partO);
        auto w_bar = cc->EvalAutomorphism(w, 2 * N - 1, autoKeys);
        h_even[co] = cc->EvalAdd(w, w_bar);
        diff[co] = cc->EvalSub(w, w_bar);
    }

    std::vector<double> ones(s, 1.0);
    auto v_out = EvalNonlinearBottleneck(cc, lw, h_even, diff, ones);
    if (doBootOut) {
        for (uint32_t co = 0; co < c_out; ++co) {
            auto prep = PrepareForBoot(cc, v_out[co], totalDepth);
            v_out[co] = NormalizeAfterBoot(cc, cc->EvalBootstrap(prep));
        }
    }
    return v_out;
}

static void WriteSummaryJSON(const std::string& path, const std::string& jsonBody) {
    std::ofstream ofs(path);
    ofs << jsonBody << "\n";
}

int main(int argc, char** argv) {
  try {
    std::string mode = "rsno";
    std::string weightsPath = "gate1/weights/rsno_ks_s256.json";
    std::string outPath = "";
    uint32_t trajIdx = 0;
    uint32_t nSteps = 1;
    std::vector<uint32_t> levelBudget = {3, 3};
    uint32_t numDigits = 4;
    uint32_t scaleMod = 50;
    uint32_t firstMod = 51;
    uint32_t levelsRem = 6;
    uint32_t periodP = 1;
    int pathMode = 2;
    int32_t startLvlArg = -1;
    std::string relayDir = "";
    std::string trajsCsv = "";
    double stopThresh = 0.0;
    uint32_t stepIdx = 1;
    uint32_t halfLayer = 0;
    std::string scalingStr = "FLEXIBLEAUTO";
    std::string keyDistStr = "UNIFORM_TERNARY";
    uint32_t ringDimArg = 65536;
    uint32_t bootIters = 1;
    uint32_t bootPrecArg = 0;
    bool freshStep1 = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--weights" && i + 1 < argc) weightsPath = argv[++i];
        else if (a == "--out" && i + 1 < argc) outPath = argv[++i];
        else if (a == "--traj" && i + 1 < argc) trajIdx = std::stoul(argv[++i]);
        else if (a == "--steps" && i + 1 < argc) nSteps = std::stoul(argv[++i]);
        else if (a == "--digits" && i + 1 < argc) numDigits = std::stoul(argv[++i]);
        else if (a == "--scale" && i + 1 < argc) scaleMod = std::stoul(argv[++i]);
        else if (a == "--first" && i + 1 < argc) firstMod = std::stoul(argv[++i]);
        else if (a == "--rem" && i + 1 < argc) levelsRem = std::stoul(argv[++i]);
        else if (a == "--period" && i + 1 < argc) periodP = std::stoul(argv[++i]);
        else if (a == "--path" && i + 1 < argc) pathMode = std::stoi(argv[++i]);
        else if (a == "--start_lvl" && i + 1 < argc) startLvlArg = std::stoi(argv[++i]);
        else if (a == "--relay_dir" && i + 1 < argc) relayDir = argv[++i];
        else if (a == "--trajs" && i + 1 < argc) trajsCsv = argv[++i];
        else if (a == "--stop_thresh" && i + 1 < argc) stopThresh = std::stod(argv[++i]);
        else if (a == "--step_idx" && i + 1 < argc) stepIdx = std::stoul(argv[++i]);
        else if (a == "--half_layer" && i + 1 < argc) halfLayer = std::stoul(argv[++i]);
        else if (a == "--scaling" && i + 1 < argc) scalingStr = argv[++i];
        else if (a == "--keydist" && i + 1 < argc) keyDistStr = argv[++i];
        else if (a == "--ringdim" && i + 1 < argc) ringDimArg = std::stoul(argv[++i]);
        else if (a == "--boot_iters" && i + 1 < argc) bootIters = std::stoul(argv[++i]);
        else if (a == "--boot_prec" && i + 1 < argc) bootPrecArg = std::stoul(argv[++i]);
        else if (a == "--fresh_step1") freshStep1 = true;
        else if (a == "--lb" && i + 2 < argc) {
            levelBudget[0] = std::stoul(argv[++i]);
            levelBudget[1] = std::stoul(argv[++i]);
        }
    }

    RSNOModelJSON model = LoadModelJSON(weightsPath);
    const uint32_t s = model.s;
    const uint32_t N = ringDimArg;
    double secLimitQP = (N >= 131072) ? 3523.0 : 1747.0;
    std::vector<uint32_t> bsgsDim = {0, 0};

    ScalingTechnique scalingTech = FLEXIBLEAUTO;
    if (scalingStr == "FIXEDMANUAL") scalingTech = FIXEDMANUAL;
    else if (scalingStr == "FIXEDAUTO") scalingTech = FIXEDAUTO;
    else if (scalingStr == "FLEXIBLEAUTO") scalingTech = FLEXIBLEAUTO;
    else if (scalingStr == "FLEXIBLEAUTOEXT") scalingTech = FLEXIBLEAUTOEXT;
    else throw std::runtime_error("Unknown --scaling: " + scalingStr);

    SecretKeyDist skDist = UNIFORM_TERNARY;
    if (keyDistStr == "UNIFORM_TERNARY") skDist = UNIFORM_TERNARY;
    else if (keyDistStr == "SPARSE_ENCAPSULATED") skDist = SPARSE_ENCAPSULATED;
    else if (keyDistStr == "SPARSE_TERNARY") skDist = SPARSE_TERNARY;
    else throw std::runtime_error("Unknown --keydist: " + keyDistStr);

    uint32_t bootDepth = FHECKKSRNS::GetBootstrapDepth(levelBudget, skDist);
    uint32_t totalDepth = bootDepth + levelsRem;

    std::cout << "=== RSNO Gate 1 Evaluator ===\n";
    std::cout << "Mode: " << mode << " | N=" << N << " | s=" << s
              << " | lb={" << levelBudget[0] << "," << levelBudget[1] << "}"
              << " | bootDepth=" << bootDepth << " | rem=" << levelsRem
              << " | totalDepth=" << totalDepth
              << " | digits=" << numDigits << " | scale=" << scaleMod
              << " | first=" << firstMod << " | scaling=" << scalingStr
              << " | keydist=" << keyDistStr << " | steps=" << nSteps
              << " | traj=" << trajIdx << " | path=" << pathMode << std::endl;

    std::vector<uint32_t> trajsList = trajsCsv.empty() ? std::vector<uint32_t>{trajIdx} : ParseCsvUints(trajsCsv);
    CryptoContext<DCRTPoly> cc;
    KeyPair<DCRTPoly> kp;
    double log2Q = 0.0, log2P = 0.0, log2QP = 0.0;

    bool isRelayWorker = (mode == "bsgs_relay_boot" || mode == "bsgs_relay_op");
    if (isRelayWorker) {
        if (relayDir.empty()) throw std::runtime_error("--relay_dir is required for " + mode);
        std::cout << "[Init] Deserializing cc/pk/sk from " << relayDir << "..." << std::endl;
        if (!Serial::DeserializeFromFile(relayDir + "/cc.bin", cc, SerType::BINARY)) {
            throw std::runtime_error("Failed to deserialize cc.bin from " + relayDir);
        }
        if (!Serial::DeserializeFromFile(relayDir + "/pk.bin", kp.publicKey, SerType::BINARY)) {
            throw std::runtime_error("Failed to deserialize pk.bin from " + relayDir);
        }
        if (!Serial::DeserializeFromFile(relayDir + "/sk.bin", kp.secretKey, SerType::BINARY)) {
            throw std::runtime_error("Failed to deserialize sk.bin from " + relayDir);
        }
        log2QP = ComputeLog2QP(cc, log2Q, log2P);
        std::cout << std::fixed << std::setprecision(2)
                  << "log2(Q)=" << log2Q << " | log2(P)=" << log2P
                  << " | log2(QP)=" << log2QP << " (128-bit UNIFORM_TERNARY limit <= " << secLimitQP << ")" << std::endl;
        if (log2QP > secLimitQP) {
            std::cerr << "[FAIL] log2(QP) exceeds " << secLimitQP << " bits for N=" << N << " 128-bit security!" << std::endl;
            return 2;
        }
    } else {
        CCParams<CryptoContextCKKSRNS> parameters;
        parameters.SetSecretKeyDist(skDist);
        parameters.SetSecurityLevel(HEStd_NotSet);
        parameters.SetCKKSDataType(COMPLEX);
        parameters.SetRingDim(N);
        parameters.SetBatchSize(s);
        parameters.SetScalingTechnique(scalingTech);
        parameters.SetScalingModSize(scaleMod);
        parameters.SetFirstModSize(firstMod);
        parameters.SetNumLargeDigits(numDigits);
        parameters.SetKeySwitchTechnique(HYBRID);
        parameters.SetMultiplicativeDepth(totalDepth);

        cc = GenCryptoContext(parameters);
        cc->Enable(PKE);
        cc->Enable(KEYSWITCH);
        cc->Enable(LEVELEDSHE);
        cc->Enable(ADVANCEDSHE);
        cc->Enable(FHE);

        log2QP = ComputeLog2QP(cc, log2Q, log2P);
        std::cout << std::fixed << std::setprecision(2)
                  << "log2(Q)=" << log2Q << " | log2(P)=" << log2P
                  << " | log2(QP)=" << log2QP << " (128-bit UNIFORM_TERNARY limit <= " << secLimitQP << ")" << std::endl;
        if (log2QP > secLimitQP) {
            std::cerr << "[FAIL] log2(QP) exceeds " << secLimitQP << " bits for N=" << N << " 128-bit security!" << std::endl;
            return 2;
        }

        std::cout << "[Init] Calling KeyGen..." << std::endl;
        kp = cc->KeyGen();
    }

    if (mode == "bsgs_relay_init") {
        if (relayDir.empty()) throw std::runtime_error("--relay_dir is required for bsgs_relay_init");
        auto ti0 = Clock::now();
        if (!Serial::SerializeToFile(relayDir + "/cc.bin", cc, SerType::BINARY)) {
            throw std::runtime_error("Failed to serialize cc.bin");
        }
        if (!Serial::SerializeToFile(relayDir + "/pk.bin", kp.publicKey, SerType::BINARY)) {
            throw std::runtime_error("Failed to serialize pk.bin");
        }
        if (!Serial::SerializeToFile(relayDir + "/sk.bin", kp.secretKey, SerType::BINARY)) {
            throw std::runtime_error("Failed to serialize sk.bin");
        }
        uint32_t initLvl = (startLvlArg >= 0) ? static_cast<uint32_t>(startLvlArg) : (totalDepth - 1);
        std::string initSuffix = (startLvlArg >= 0) ? "_boot.bin" : "_state.bin";
        for (uint32_t tIdx : trajsList) {
            const auto& xi = model.x_norm_init.at(tIdx);
            Plaintext pt = cc->MakeCKKSPackedPlaintext(xi, 1, initLvl, nullptr, s);
            auto ct = cc->Encrypt(kp.publicKey, pt);
            std::string ctFile = relayDir + "/ct_t" + std::to_string(tIdx) + initSuffix;
            if (!Serial::SerializeToFile(ctFile, ct, SerType::BINARY)) {
                throw std::runtime_error("Failed to serialize " + ctFile);
            }
        }
        auto ti1 = Clock::now();
        double initMs = std::chrono::duration<double, std::milli>(ti1 - ti0).count();
        std::cout << "[BSGS_RELAY_INIT] Initialized " << trajsList.size() << " trajs in " << initMs
                  << " ms | VmHWM=" << GetVmHWM_MB() << " MB" << std::endl;
        if (!outPath.empty()) {
            rapidjson::Document d;
            d.SetObject();
            auto& alloc = d.GetAllocator();
            d.AddMember("mode", "bsgs_relay_init", alloc);
            d.AddMember("N", N, alloc);
            d.AddMember("s", s, alloc);
            d.AddMember("total_depth", totalDepth, alloc);
            d.AddMember("rem_levels", levelsRem, alloc);
            d.AddMember("scale_mod", scaleMod, alloc);
            d.AddMember("first_mod", firstMod, alloc);
            d.AddMember("scaling_tech", rapidjson::Value(scalingStr.c_str(), alloc), alloc);
            d.AddMember("key_dist", rapidjson::Value(keyDistStr.c_str(), alloc), alloc);
            d.AddMember("boot_iters", bootIters, alloc);
            d.AddMember("boot_prec_arg", bootPrecArg, alloc);
            d.AddMember("log2_QP", log2QP, alloc);
            d.AddMember("init_ms", initMs, alloc);
            d.AddMember("vmhwm_mb", GetVmHWM_MB(), alloc);
            rapidjson::StringBuffer sb;
            rapidjson::Writer<rapidjson::StringBuffer> writer(sb);
            d.Accept(writer);
            WriteSummaryJSON(outPath, sb.GetString());
        }
        return 0;
    }

    std::cout << "[Init] Calling EvalMultKeyGen..." << std::endl;
    cc->EvalMultKeyGen(kp.secretKey);
    std::cout << "[Init] Calling EvalAutomorphismKeyGen..." << std::endl;
    cc->EvalAutomorphismKeyGen(kp.secretKey, {2 * N - 1});

    auto fhe = std::dynamic_pointer_cast<FHECKKSRNS>(cc->GetScheme()->GetFHE());
    bool needBootKeys = (mode == "rsno" || mode == "rsno_paired" || mode == "rsno_3l" || mode == "boot_only" || mode == "bsgs" || mode == "bsgs_3l" || mode == "bsgs_3l_perlayer" || mode == "bsgs_p05" || mode == "butterfly" || mode == "bsgs_relay_boot");
    if (needBootKeys) {
        std::cout << "[Init] Calling EvalBootstrapSetup..." << std::endl;
        cc->EvalBootstrapSetup(levelBudget, bsgsDim, s);
        std::cout << "[Init] Calling EvalBootstrapKeyGen..." << std::endl;
        cc->EvalBootstrapKeyGen(kp.secretKey, s);
        std::cout << "[Init] EvalBootstrapKeyGen done | VmHWM=" << GetVmHWM_MB() << " MB" << std::endl;
    }

    if (mode == "rsno" || mode == "rsno_paired" || mode == "rsno_3l") {
        fhe->EvalBootstrapRSNOPrecompute(*cc, s);
    } else if (mode == "boot_only" || mode == "bsgs_relay_boot") {
        // Bootstrap-only / boot-relay worker: no extra BSGS rotation keys
    } else if (mode == "bsgs" || mode == "bsgs_3l" || mode == "bsgs_3l_perlayer" || mode == "bsgs_op" || mode == "bsgs_relay_op" || mode == "bsgs_p05") {
        std::vector<int32_t> rotIdx;
        for (uint32_t b = 1; b < 16; ++b) rotIdx.push_back(static_cast<int32_t>(b));
        for (uint32_t g = 1; g < 16; ++g) rotIdx.push_back(static_cast<int32_t>(g * 16));
        cc->EvalRotateKeyGen(kp.secretKey, rotIdx);
    } else if (mode == "butterfly" || mode == "butterfly_op") {
        std::vector<int32_t> rotIdx;
        for (uint32_t b = 1; b < 16; ++b) rotIdx.push_back(static_cast<int32_t>(b));
        for (uint32_t g = 1; g < 16; ++g) rotIdx.push_back(static_cast<int32_t>(g * 16));
        for (uint32_t st = 0; st < 4; ++st) {
            int32_t Q = static_cast<int32_t>((s >> (2 * st)) >> 2);
            for (int r = -3; r <= 3; ++r) {
                if (r == 0) continue;
                int32_t sh = ((r * Q) % static_cast<int32_t>(s) + static_cast<int32_t>(s)) % static_cast<int32_t>(s);
                if (sh != 0) rotIdx.push_back(sh);
            }
        }
        std::sort(rotIdx.begin(), rotIdx.end());
        rotIdx.erase(std::unique(rotIdx.begin(), rotIdx.end()), rotIdx.end());
        cc->EvalRotateKeyGen(kp.secretKey, rotIdx);
    } else {
        throw std::runtime_error("Unknown mode: " + mode);
    }

    const auto& autoKeys = cc->GetEvalAutomorphismKeyMap(kp.publicKey->GetKeyTag());
    const GaloisMap gm = BuildSparseGaloisMap(s);
    std::cout << "KeyGen complete | VmHWM = " << GetVmHWM_MB() << " MB" << std::endl;

    const auto& x0 = model.x_norm_init.at(trajIdx);

    if (mode == "rsno") {
        // Encrypt in sparse Galois slot order at level = totalDepth - 1
        std::vector<std::complex<double>> x_slots(s);
        for (uint32_t l = 0; l < s; ++l) {
            x_slots[l] = std::complex<double>(x0[gm.j_of_l[l]], 0.0);
        }
        Plaintext pt0 = cc->MakeCKKSPackedPlaintext(x_slots, 1, totalDepth - 1, nullptr, s);
        Ciphertext<DCRTPoly> ct = cc->Encrypt(kp.publicKey, pt0);

        RSNOSpecCache cache1, cache2;
        std::vector<std::vector<double>> preds(nSteps + 1);
        preds[0] = x0;
        std::vector<double> stepTimesMs;
        std::vector<double> precBits;
        std::vector<double> stepMaxErrs;
        std::vector<double> stepRmses;
        double midMaxErr = 0.0;
        double step1MaxErr = 0.0;
        double step1SigmaRms = 0.0, step1SigmaMax = 0.0;

        for (uint32_t st = 1; st <= nSteps; ++st) {
            auto t0 = Clock::now();
            auto v1 = EvalRSNOLayer(cc, fhe, autoKeys, model.layer1, {ct}, gm, N, totalDepth, pathMode, cache1);
            if (st == 1) {
                for (uint32_t cm = 0; cm < model.c_mid; ++cm) {
                    double pb = 0.0;
                    auto dec = DecryptRealPhysical(cc, kp.secretKey, v1[cm], s, &gm, pb);
                    midMaxErr = std::max(midMaxErr, MaxAbsDiff(dec, model.step1_mid_norm[trajIdx][cm], s));
                }
            }
            auto v2 = EvalRSNOLayer(cc, fhe, autoKeys, model.layer2, v1, gm, N, totalDepth, pathMode, cache2);
            ct = v2[0];
            auto t1 = Clock::now();
            double dtMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
            stepTimesMs.push_back(dtMs);

            double pb = 0.0;
            auto decOut = DecryptRealPhysical(cc, kp.secretKey, ct, s, &gm, pb);
            precBits.push_back(pb);
            preds[st] = decOut;

            double errRef = MaxAbsDiff(decOut, model.rollout_norm[trajIdx][st], s);
            double rmseRef = RmseDiff(decOut, model.rollout_norm[trajIdx][st], s);
            stepMaxErrs.push_back(errRef);
            stepRmses.push_back(rmseRef);
            if (st == 1) {
                step1MaxErr = errRef;
                ComputeDCTModeNoise(decOut, model.rollout_norm[trajIdx][1], s, model.k_res, step1SigmaRms, step1SigmaMax);
            }

            std::cout << "Step " << std::setw(2) << st
                      << " | dt=" << std::fixed << std::setprecision(1) << dtMs << " ms"
                      << " | lvl=" << ct->GetLevel()
                      << " | prec=" << std::setprecision(2) << pb << " b"
                      << " | max_err_vs_pt=" << std::scientific << std::setprecision(3) << errRef
                      << " | rmse=" << rmseRef
                      << " | VmHWM=" << std::fixed << std::setprecision(1) << GetVmHWM_MB() << " MB"
                      << std::endl;
            if (st == 1) {
                std::cout << "  [Step 1 Verify] Layer-1 mid max err = " << std::scientific << midMaxErr
                          << " | Step-1 out max err = " << step1MaxErr
                          << " | sigma_mode_rms = " << step1SigmaRms << std::defaultfloat << std::endl;
            }
        }

        double meanStepMs = std::accumulate(stepTimesMs.begin(), stepTimesMs.end(), 0.0) / stepTimesMs.size();
        double meanPrec = std::accumulate(precBits.begin(), precBits.end(), 0.0) / precBits.size();
        std::cout << "Summary [RSNO]: mean_step_ms=" << std::fixed << std::setprecision(1) << meanStepMs
                  << " | mean_prec_bits=" << std::setprecision(2) << meanPrec
                  << " | VmHWM=" << GetVmHWM_MB() << " MB" << std::endl;

        if (!outPath.empty()) {
            rapidjson::Document d;
            d.SetObject();
            auto& alloc = d.GetAllocator();
            d.AddMember("mode", rapidjson::Value(mode.c_str(), alloc), alloc);
            d.AddMember("path_mode", pathMode, alloc);
            d.AddMember("N", N, alloc);
            d.AddMember("s", s, alloc);
            d.AddMember("total_depth", totalDepth, alloc);
            d.AddMember("boot_depth", bootDepth, alloc);
            d.AddMember("rem_levels", levelsRem, alloc);
            d.AddMember("num_digits", numDigits, alloc);
            d.AddMember("scale_mod", scaleMod, alloc);
            d.AddMember("first_mod", firstMod, alloc);
            d.AddMember("scaling_tech", rapidjson::Value(scalingStr.c_str(), alloc), alloc);
            d.AddMember("key_dist", rapidjson::Value(keyDistStr.c_str(), alloc), alloc);
            d.AddMember("boot_iters", bootIters, alloc);
            d.AddMember("boot_prec_arg", bootPrecArg, alloc);
            d.AddMember("log2_QP", log2QP, alloc);
            d.AddMember("traj_idx", trajIdx, alloc);
            d.AddMember("n_steps", nSteps, alloc);
            d.AddMember("step1_mid_max_err", midMaxErr, alloc);
            d.AddMember("step1_out_max_err", step1MaxErr, alloc);
            d.AddMember("step1_sigma_mode_rms", step1SigmaRms, alloc);
            d.AddMember("step1_sigma_mode_max", step1SigmaMax, alloc);
            d.AddMember("mean_step_ms", meanStepMs, alloc);
            d.AddMember("mean_prec_bits", meanPrec, alloc);
            d.AddMember("vmhwm_mb", GetVmHWM_MB(), alloc);

            rapidjson::Value stArr(rapidjson::kArrayType);
            for (double v : stepTimesMs) stArr.PushBack(v, alloc);
            d.AddMember("step_times_ms", stArr, alloc);

            rapidjson::Value pbArr(rapidjson::kArrayType);
            for (double v : precBits) pbArr.PushBack(v, alloc);
            d.AddMember("prec_bits", pbArr, alloc);

            rapidjson::Value meArr(rapidjson::kArrayType);
            for (double v : stepMaxErrs) meArr.PushBack(v, alloc);
            d.AddMember("step_max_err", meArr, alloc);

            rapidjson::Value rmArr(rapidjson::kArrayType);
            for (double v : stepRmses) rmArr.PushBack(v, alloc);
            d.AddMember("step_rmse", rmArr, alloc);

            rapidjson::Value pArr(rapidjson::kArrayType);
            for (const auto& stepVec : preds) {
                rapidjson::Value row(rapidjson::kArrayType);
                for (double v : stepVec) row.PushBack(v, alloc);
                pArr.PushBack(row, alloc);
            }
            d.AddMember("pred_norm", pArr, alloc);

            rapidjson::StringBuffer sb;
            rapidjson::Writer<rapidjson::StringBuffer> writer(sb);
            d.Accept(writer);
            WriteSummaryJSON(outPath, sb.GetString());
            std::cout << "Saved RSNO output to " << outPath << std::endl;
        }
    } else if (mode == "boot_only") {
        uint32_t bootPrecUse = (bootIters > 1)
            ? CalibrateMetaBTSPrec(cc, kp.secretKey, kp.publicKey, x0, s, totalDepth, bootPrecArg)
            : 0;
        Plaintext pt0 = cc->MakeCKKSPackedPlaintext(x0, 1, totalDepth - 1, nullptr, s);
        Ciphertext<DCRTPoly> ct = cc->Encrypt(kp.publicKey, pt0);

        double bootMs1 = 0.0, bootMs2 = 0.0;
        auto t0 = Clock::now();
        auto ctB1 = NormalizeAfterBoot(cc, cc->EvalBootstrap(ct, bootIters, bootPrecUse));
        auto t1 = Clock::now();
        bootMs1 = std::chrono::duration<double, std::milli>(t1 - t0).count();

        auto prep2 = PrepareForBoot(cc, ct, totalDepth);
        auto t2 = Clock::now();
        auto ctB2 = NormalizeAfterBoot(cc, cc->EvalBootstrap(prep2, bootIters, bootPrecUse));
        auto t3 = Clock::now();
        bootMs2 = std::chrono::duration<double, std::milli>(t3 - t2).count();
        double bootMs = 0.5 * (bootMs1 + bootMs2);

        double dummyImPrec = 0.0;
        auto decBoot = DecryptRealPhysical(cc, kp.secretKey, ctB2, s, nullptr, dummyImPrec);
        double bootMaxErr = MaxAbsDiff(decBoot, x0, s);
        double bootRmse = RmseDiff(decBoot, x0, s);
        double bootPrecBits = -std::log2(std::max(bootMaxErr, 1e-16));
        double sigRms = 0.0, sigMax = 0.0;
        ComputeDCTModeNoise(decBoot, x0, s, model.k_res, sigRms, sigMax);
        uint32_t bootLvl = ctB2->GetLevel();

        std::cout << "[BOOT_ONLY] boot_ms=" << std::fixed << std::setprecision(1) << bootMs
                  << " (run1=" << bootMs1 << ", run2=" << bootMs2 << ")"
                  << " | boot_lvl=" << bootLvl
                  << " | rem_after_boot=" << (totalDepth - bootLvl)
                  << " | prec_bits=" << std::setprecision(2) << bootPrecBits
                  << " | max_err=" << std::scientific << std::setprecision(3) << bootMaxErr
                  << " | rmse=" << bootRmse
                  << " | sigma_mode_rms=" << sigRms
                  << " | VmHWM=" << std::fixed << std::setprecision(1) << GetVmHWM_MB() << " MB" << std::endl;

        if (!outPath.empty()) {
            rapidjson::Document d;
            d.SetObject();
            auto& alloc = d.GetAllocator();
            d.AddMember("mode", "boot_only", alloc);
            d.AddMember("N", N, alloc);
            d.AddMember("s", s, alloc);
            d.AddMember("lb0", levelBudget[0], alloc);
            d.AddMember("lb1", levelBudget[1], alloc);
            d.AddMember("total_depth", totalDepth, alloc);
            d.AddMember("boot_depth", bootDepth, alloc);
            d.AddMember("rem_levels", levelsRem, alloc);
            d.AddMember("num_digits", numDigits, alloc);
            d.AddMember("scale_mod", scaleMod, alloc);
            d.AddMember("first_mod", firstMod, alloc);
            d.AddMember("scaling_tech", rapidjson::Value(scalingStr.c_str(), alloc), alloc);
            d.AddMember("key_dist", rapidjson::Value(keyDistStr.c_str(), alloc), alloc);
            d.AddMember("boot_iters", bootIters, alloc);
            d.AddMember("boot_prec_arg", bootPrecArg, alloc);
            d.AddMember("boot_prec_used", bootPrecUse, alloc);
            d.AddMember("log2_QP", log2QP, alloc);
            d.AddMember("boot_ms", bootMs, alloc);
            d.AddMember("boot_ms_1", bootMs1, alloc);
            d.AddMember("boot_ms_2", bootMs2, alloc);
            d.AddMember("boot_lvl", bootLvl, alloc);
            d.AddMember("rem_after_boot", totalDepth - bootLvl, alloc);
            d.AddMember("boot_max_err", bootMaxErr, alloc);
            d.AddMember("boot_rmse", bootRmse, alloc);
            d.AddMember("boot_prec_bits", bootPrecBits, alloc);
            d.AddMember("boot_sigma_mode_rms", sigRms, alloc);
            d.AddMember("boot_sigma_mode_max", sigMax, alloc);
            d.AddMember("vmhwm_mb", GetVmHWM_MB(), alloc);
            rapidjson::StringBuffer sb;
            rapidjson::Writer<rapidjson::StringBuffer> writer(sb);
            d.Accept(writer);
            WriteSummaryJSON(outPath, sb.GetString());
        }
    } else if (mode == "bsgs_op") {
        uint32_t startLvl = (startLvlArg >= 0) ? static_cast<uint32_t>(startLvlArg) : bootDepth;
        if (totalDepth < startLvl + 10 * periodP) {
            std::cerr << "[FAIL] bsgs_op period P=" << periodP << " requires totalDepth >= startLvl(" << startLvl
                      << ") + " << (10 * periodP) << ", got totalDepth=" << totalDepth << std::endl;
            return 3;
        }
        auto bd1 = BuildComplexBSGSDiagonalsMatched(model.layer1);
        auto bd2 = BuildComplexBSGSDiagonalsMatched(model.layer2);

        Plaintext pt0 = cc->MakeCKKSPackedPlaintext(x0, 1, startLvl, nullptr, s);
        Ciphertext<DCRTPoly> ct = cc->Encrypt(kp.publicKey, pt0);

        double totalComputeMs = 0.0;
        double step1MaxErr = 0.0, step2MaxErr = 0.0;
        std::vector<double> stepEvalMs;
        for (uint32_t st = 1; st <= nSteps; ++st) {
            double encMs1 = 0.0, encMs2 = 0.0;
            auto t0 = Clock::now();
            auto v1 = EvalBSGSLayer(cc, autoKeys, model.layer1, bd1, {ct}, N, encMs1);
            auto v2 = EvalBSGSLayer(cc, autoKeys, model.layer2, bd2, v1, N, encMs2);
            ct = v2[0];
            auto t1 = Clock::now();
            double pureEvalMs = std::chrono::duration<double, std::milli>(t1 - t0).count() - encMs1 - encMs2;
            totalComputeMs += pureEvalMs;
            stepEvalMs.push_back(pureEvalMs);

            double pb = 0.0;
            auto decOut = DecryptRealPhysical(cc, kp.secretKey, ct, s, nullptr, pb);
            double errRef = MaxAbsDiff(decOut, model.rollout_norm[trajIdx][st], s);
            if (st == 1) step1MaxErr = errRef;
            if (st == 2) step2MaxErr = errRef;

            std::cout << "[BSGS_OP Step " << st << "] pure_eval_ms=" << std::fixed << std::setprecision(1) << pureEvalMs
                      << " (encode_ms=" << (encMs1 + encMs2) << ") | lvl=" << ct->GetLevel()
                      << " | max_err=" << std::scientific << std::setprecision(3) << errRef
                      << " | VmHWM=" << std::fixed << std::setprecision(1) << GetVmHWM_MB() << " MB" << std::endl;
        }
        double meanPureMs = totalComputeMs / static_cast<double>(nSteps);
        double towersL1 = static_cast<double>(totalDepth + 1 - startLvl);
        double towersL2 = static_cast<double>(totalDepth + 1 - (startLvl + 5));
        double ptxtBytes = (4.0 * s * towersL1 + 4.0 * s * towersL2) * static_cast<double>(N) * 8.0;
        if (periodP >= 2) {
            double towersL1b = static_cast<double>(totalDepth + 1 - (startLvl + 10));
            double towersL2b = static_cast<double>(totalDepth + 1 - (startLvl + 15));
            ptxtBytes += (4.0 * s * towersL1b + 4.0 * s * towersL2b) * static_cast<double>(N) * 8.0;
        }
        double cachedPtxtMB = ptxtBytes / (1024.0 * 1024.0);
        std::cout << "Summary [BSGS_OP P=" << periodP << "]: pure_eval_step_ms=" << std::fixed << std::setprecision(1)
                  << meanPureMs << " | est_cached_ptxt_MB=" << cachedPtxtMB << " | step1_err="
                  << std::scientific << step1MaxErr << std::defaultfloat << std::endl;

        if (!outPath.empty()) {
            rapidjson::Document d;
            d.SetObject();
            auto& alloc = d.GetAllocator();
            d.AddMember("mode", "bsgs_op", alloc);
            d.AddMember("period_P", periodP, alloc);
            d.AddMember("N", N, alloc);
            d.AddMember("start_lvl", startLvl, alloc);
            d.AddMember("total_depth", totalDepth, alloc);
            d.AddMember("log2_QP", log2QP, alloc);
            d.AddMember("n_steps", nSteps, alloc);
            d.AddMember("pure_eval_step_ms", meanPureMs, alloc);
            d.AddMember("step1_out_max_err", step1MaxErr, alloc);
            d.AddMember("step2_out_max_err", step2MaxErr, alloc);
            d.AddMember("est_cached_ptxt_mb", cachedPtxtMB, alloc);
            d.AddMember("vmhwm_mb", GetVmHWM_MB(), alloc);
            rapidjson::StringBuffer sb;
            rapidjson::Writer<rapidjson::StringBuffer> writer(sb);
            d.Accept(writer);
            WriteSummaryJSON(outPath, sb.GetString());
        }
    } else if (mode == "butterfly_op") {
        uint32_t startLvl = (startLvlArg >= 0) ? static_cast<uint32_t>(startLvlArg) : bootDepth;
        if (totalDepth < startLvl + 15) {
            std::cerr << "[FAIL] butterfly_op needs totalDepth >= startLvl(" << startLvl
                      << ") + 15, got totalDepth=" << totalDepth << std::endl;
            return 3;
        }
        std::vector<std::vector<std::complex<double>>> permMakhoul(
            s, std::vector<std::complex<double>>(s, {0.0, 0.0}));
        std::vector<std::vector<std::complex<double>>> invPermEven(
            s, std::vector<std::complex<double>>(s, {0.0, 0.0}));
        std::vector<std::vector<std::complex<double>>> invPermOdd(
            s, std::vector<std::complex<double>>(s, {0.0, 0.0}));
        for (uint32_t r = 0; r < s / 2; ++r) {
            permMakhoul[r][2 * r] = {1.0, 0.0};
            permMakhoul[s - 1 - r][2 * r + 1] = {1.0, 0.0};
            invPermEven[2 * r][r] = {1.0, 0.0};
            invPermOdd[2 * r + 1][s - 1 - r] = {1.0, 0.0};
        }
        auto fwdStages = BuildRadix4DIFStages(s, false);
        auto invStages = BuildRadix4DIFStages(s, true);

        Plaintext pt0 = cc->MakeCKKSPackedPlaintext(x0, 1, startLvl, nullptr, s);
        Ciphertext<DCRTPoly> ct = cc->Encrypt(kp.publicKey, pt0);

        double enc1 = 0.0, enc2 = 0.0;
        auto t0 = Clock::now();
        auto v1 = EvalButterflyLayer(
            cc, autoKeys, model.layer1, {ct}, permMakhoul, fwdStages, invStages, invPermEven, invPermOdd, N, totalDepth, false, enc1);
        auto t1 = Clock::now();
        double l1PureMs = std::chrono::duration<double, std::milli>(t1 - t0).count() - enc1;

        double midErr = 0.0;
        std::vector<Ciphertext<DCRTPoly>> v1Refreshed(model.c_mid);
        for (uint32_t cm = 0; cm < model.c_mid; ++cm) {
            double pb = 0.0;
            auto dec = DecryptRealPhysical(cc, kp.secretKey, v1[cm], s, nullptr, pb);
            midErr = std::max(midErr, MaxAbsDiff(dec, model.step1_mid_norm[trajIdx][cm], s));
            // Simulate post-bootstrap fresh ciphertext at startLvl before Layer 2
            Plaintext ptMid = cc->MakeCKKSPackedPlaintext(dec, 1, startLvl, nullptr, s);
            v1Refreshed[cm] = cc->Encrypt(kp.publicKey, ptMid);
        }

        auto t2 = Clock::now();
        auto v2 = EvalButterflyLayer(
            cc, autoKeys, model.layer2, v1Refreshed, permMakhoul, fwdStages, invStages, invPermEven, invPermOdd, N, totalDepth, false, enc2);
        auto t3 = Clock::now();
        double l2PureMs = std::chrono::duration<double, std::milli>(t3 - t2).count() - enc2;

        double pbOut = 0.0;
        auto decOut = DecryptRealPhysical(cc, kp.secretKey, v2[0], s, nullptr, pbOut);
        double step1Err = MaxAbsDiff(decOut, model.step1_out_norm[trajIdx], s);
        double pureOpMs = l1PureMs + l2PureMs;

        std::cout << "Summary [BUTTERFLY_OP]: pure_op_step_ms=" << std::fixed << std::setprecision(1) << pureOpMs
                  << " (L1=" << l1PureMs << ", L2=" << l2PureMs << ", enc=" << (enc1 + enc2) << ")"
                  << " | mid_err=" << std::scientific << midErr
                  << " | step1_err=" << step1Err
                  << " | VmHWM=" << std::fixed << std::setprecision(1) << GetVmHWM_MB() << " MB" << std::endl;

        if (!outPath.empty()) {
            rapidjson::Document d;
            d.SetObject();
            auto& alloc = d.GetAllocator();
            d.AddMember("mode", "butterfly_op", alloc);
            d.AddMember("N", N, alloc);
            d.AddMember("start_lvl", startLvl, alloc);
            d.AddMember("total_depth", totalDepth, alloc);
            d.AddMember("log2_QP", log2QP, alloc);
            d.AddMember("l1_pure_ms", l1PureMs, alloc);
            d.AddMember("l2_pure_ms", l2PureMs, alloc);
            d.AddMember("pure_op_step_ms", pureOpMs, alloc);
            d.AddMember("step1_mid_max_err", midErr, alloc);
            d.AddMember("step1_out_max_err", step1Err, alloc);
            d.AddMember("vmhwm_mb", GetVmHWM_MB(), alloc);
            rapidjson::StringBuffer sb;
            rapidjson::Writer<rapidjson::StringBuffer> writer(sb);
            d.Accept(writer);
            WriteSummaryJSON(outPath, sb.GetString());
        }
    } else if (mode == "bsgs") {
        if (levelsRem < 10 * periodP + (bootIters - 1)) {
            std::cerr << "[FAIL] BSGS period P=" << periodP << " with boot_iters=" << bootIters
                      << " requires rem >= " << (10 * periodP + (bootIters - 1))
                      << ", got rem=" << levelsRem << std::endl;
            return 3;
        }
        uint32_t bootPrecUse = (bootIters > 1)
            ? CalibrateMetaBTSPrec(cc, kp.secretKey, kp.publicKey, x0, s, totalDepth, bootPrecArg)
            : 0;
        auto bd1 = BuildComplexBSGSDiagonalsMatched(model.layer1);
        auto bd2 = BuildComplexBSGSDiagonalsMatched(model.layer2);
        double threshEval = (stopThresh > 0.0) ? stopThresh : 0.4;
        bool hasVptNorm = (!model.dm_rms_norm.empty() && !model.hx_rms_norm.empty());

        struct BSGSTrajRes {
            uint32_t traj_idx;
            uint32_t completed_steps;
            int32_t vpt_dm_steps;
            double vpt_dm_phys;
            bool vpt_dm_censored;
            int32_t vpt_hx_steps;
            double vpt_hx_phys;
            bool vpt_hx_censored;
            std::vector<double> step_times_ms;
            std::vector<double> boot_times_ms;
            std::vector<double> prec_bits;
            std::vector<double> err_vs_pt;
            std::vector<double> rmse_vs_pt;
            std::vector<double> dm_nrmse;
            std::vector<double> hx_nrmse;
        };
        std::vector<BSGSTrajRes> trajResults;
        double sumBootMs = 0.0, nBoots = 0.0;
        double sumBootPrec = 0.0, sumBootErr = 0.0;
        uint32_t l1Level = bootDepth + (bootIters > 1 ? 2u : 0u);
        uint32_t lastBootLvl = l1Level;
        double totalComputeMsAll = 0.0, totalEncodeMsAll = 0.0, totalStepsAll = 0.0;
        double step1MaxErrFirst = 0.0;
        std::vector<double> allStepPrec;

        for (size_t ti = 0; ti < trajsList.size(); ++ti) {
            uint32_t tIdx = trajsList[ti];
            const auto& xi = model.x_norm_init.at(tIdx);
            Ciphertext<DCRTPoly> ct;
            double initBootMs = 0.0;
            if (freshStep1) {
                uint32_t initLvl = bootDepth + (bootIters > 1 ? 2u : 0u);
                Plaintext pt0 = cc->MakeCKKSPackedPlaintext(xi, 1, initLvl, nullptr, s);
                ct = cc->Encrypt(kp.publicKey, pt0);
                l1Level = ct->GetLevel();
            } else {
                Plaintext pt0 = cc->MakeCKKSPackedPlaintext(xi, 1, totalDepth - 1, nullptr, s);
                ct = cc->Encrypt(kp.publicKey, pt0);
                auto tBoot0 = Clock::now();
                ct = NormalizeAfterBoot(cc, cc->EvalBootstrap(ct, bootIters, bootPrecUse));
                auto tBoot1 = Clock::now();
                initBootMs = std::chrono::duration<double, std::milli>(tBoot1 - tBoot0).count();
                lastBootLvl = ct->GetLevel();
                l1Level = lastBootLvl;
                double bootPrec = 0.0;
                auto decBoot = DecryptRealPhysical(cc, kp.secretKey, ct, s, nullptr, bootPrec);
                double bootErr = MaxAbsDiff(decBoot, xi, s);
                double bootRealPrec = -std::log2(std::max(bootErr, 1e-16));
                sumBootMs += initBootMs;
                sumBootPrec += bootRealPrec;
                sumBootErr += bootErr;
                nBoots += 1.0;
                std::cout << "[BSGS Boot Check traj=" << tIdx << "] boot_ms=" << std::fixed << std::setprecision(1) << initBootMs
                          << " | boot_lvl=" << lastBootLvl
                          << " | prec_real=" << std::setprecision(2) << bootRealPrec << " b"
                          << " | boot_err=" << std::scientific << bootErr << std::defaultfloat << std::endl;
            }

            BSGSTrajRes tr;
            tr.traj_idx = tIdx;
            tr.completed_steps = 0;
            int32_t vptDmSteps = -1, vptHxSteps = -1;
            if (hasVptNorm) {
                double dm0 = 0.0, hx0 = 0.0;
                ComputeStepVPTErrors(xi, model.true_phys.at(tIdx).at(0), model.u_scale, s, model.L,
                                     model.dm_rms_norm.at(tIdx), model.hx_rms_norm.at(tIdx), dm0, hx0);
                tr.dm_nrmse.push_back(dm0);
                tr.hx_nrmse.push_back(hx0);
            }

            for (uint32_t st = 1; st <= nSteps; ++st) {
                double stBootMs = (st == 1) ? initBootMs : 0.0;
                if (st > 1 && ((st - 1) % periodP == 0)) {
                    auto prep = PrepareForBoot(cc, ct, totalDepth);
                    auto tb0 = Clock::now();
                    ct = NormalizeAfterBoot(cc, cc->EvalBootstrap(prep, bootIters, bootPrecUse));
                    auto tb1 = Clock::now();
                    stBootMs = std::chrono::duration<double, std::milli>(tb1 - tb0).count();
                    lastBootLvl = ct->GetLevel();
                    sumBootMs += stBootMs;
                    nBoots += 1.0;
                }
                double encMs1 = 0.0, encMs2 = 0.0;
                auto t0 = Clock::now();
                auto v1 = EvalBSGSLayer(cc, autoKeys, model.layer1, bd1, {ct}, N, encMs1);
                auto v2 = EvalBSGSLayer(cc, autoKeys, model.layer2, bd2, v1, N, encMs2);
                ct = v2[0];
                auto t1 = Clock::now();
                double wallStepMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
                double pureEvalMs = wallStepMs - encMs1 - encMs2;
                totalComputeMsAll += pureEvalMs;
                totalEncodeMsAll += (encMs1 + encMs2);
                totalStepsAll += 1.0;

                double pb = 0.0;
                auto decOut = DecryptRealPhysical(cc, kp.secretKey, ct, s, nullptr, pb);
                allStepPrec.push_back(pb);
                double errRef = MaxAbsDiff(decOut, model.rollout_norm.at(tIdx).at(st), s);
                double rmseRef = RmseDiff(decOut, model.rollout_norm.at(tIdx).at(st), s);
                if (ti == 0 && st == 1) step1MaxErrFirst = errRef;

                double dmNrmse = 0.0, hxNrmse = 0.0;
                if (hasVptNorm) {
                    ComputeStepVPTErrors(decOut, model.true_phys.at(tIdx).at(st), model.u_scale, s, model.L,
                                         model.dm_rms_norm.at(tIdx), model.hx_rms_norm.at(tIdx), dmNrmse, hxNrmse);
                    tr.dm_nrmse.push_back(dmNrmse);
                    tr.hx_nrmse.push_back(hxNrmse);
                    if (vptDmSteps < 0 && dmNrmse > threshEval) vptDmSteps = static_cast<int32_t>(st);
                    if (vptHxSteps < 0 && hxNrmse > threshEval) vptHxSteps = static_cast<int32_t>(st);
                }
                tr.completed_steps = st;
                tr.step_times_ms.push_back(pureEvalMs);
                tr.boot_times_ms.push_back(stBootMs);
                tr.prec_bits.push_back(pb);
                tr.err_vs_pt.push_back(errRef);
                tr.rmse_vs_pt.push_back(rmseRef);

                std::cout << "[BSGS P=" << periodP << " traj=" << tIdx << " step=" << st
                          << "] pure_eval_ms=" << std::fixed << std::setprecision(1) << pureEvalMs
                          << " (+boot_ms=" << stBootMs << ", enc=" << (encMs1 + encMs2) << ")"
                          << " | lvl=" << ct->GetLevel()
                          << " | prec=" << std::setprecision(2) << pb << " b";
                if (hasVptNorm) {
                    std::cout << " | dm=" << std::setprecision(4) << dmNrmse << " hx=" << hxNrmse;
                }
                std::cout << " | err=" << std::scientific << errRef << std::defaultfloat << std::endl;

                if (hasVptNorm && stopThresh > 0.0 && vptDmSteps >= 0 && vptHxSteps >= 0) {
                    std::cout << "[BSGS] Early stop traj=" << tIdx << " at step " << st << std::endl;
                    break;
                }
            }
            tr.vpt_dm_censored = (vptDmSteps < 0);
            tr.vpt_hx_censored = (vptHxSteps < 0);
            tr.vpt_dm_steps = (vptDmSteps >= 0) ? vptDmSteps : static_cast<int32_t>(tr.completed_steps);
            tr.vpt_hx_steps = (vptHxSteps >= 0) ? vptHxSteps : static_cast<int32_t>(tr.completed_steps);
            tr.vpt_dm_phys = static_cast<double>(tr.vpt_dm_steps) * model.dt_sample;
            tr.vpt_hx_phys = static_cast<double>(tr.vpt_hx_steps) * model.dt_sample;
            trajResults.push_back(std::move(tr));
        }

        double meanBootMs = (nBoots > 0.0) ? (sumBootMs / nBoots) : 0.0;
        double meanPureMs = (totalStepsAll > 0.0) ? (totalComputeMsAll / totalStepsAll) : 0.0;
        double meanEncodeMs = (totalStepsAll > 0.0) ? (totalEncodeMsAll / totalStepsAll) : 0.0;
        double amortizedMs = meanPureMs + (meanBootMs / static_cast<double>(periodP));
        double streamingStepMs = amortizedMs + meanEncodeMs;
        double meanBootPrec = (nBoots > 0.0) ? (sumBootPrec / nBoots) : 0.0;
        double meanBootErr = (nBoots > 0.0) ? (sumBootErr / nBoots) : 0.0;
        double towersL1 = static_cast<double>(totalDepth + 1 - l1Level);
        double towersL2 = static_cast<double>(totalDepth + 1 - (l1Level + 5));
        double ptxtBytes = (4.0 * s * towersL1 + 4.0 * s * towersL2) * static_cast<double>(N) * 8.0;
        if (periodP == 2) {
            double towersL1b = static_cast<double>(totalDepth + 1 - (l1Level + 10));
            double towersL2b = static_cast<double>(totalDepth + 1 - (l1Level + 15));
            ptxtBytes += (4.0 * s * towersL1b + 4.0 * s * towersL2b) * static_cast<double>(N) * 8.0;
        }
        double cachedPtxtMB = ptxtBytes / (1024.0 * 1024.0);
        double meanStepPrec = allStepPrec.empty() ? 0.0 : std::accumulate(allStepPrec.begin(), allStepPrec.end(), 0.0) / allStepPrec.size();
        double meanVptDmPhys = 0.0, meanVptHxPhys = 0.0;
        for (const auto& tr : trajResults) {
            meanVptDmPhys += tr.vpt_dm_phys;
            meanVptHxPhys += tr.vpt_hx_phys;
        }
        meanVptDmPhys /= static_cast<double>(trajResults.size());
        meanVptHxPhys /= static_cast<double>(trajResults.size());

        std::cout << "Summary [BSGS P=" << periodP << "]: n_trajs=" << trajResults.size()
                  << " | amortized_step_ms=" << std::fixed << std::setprecision(1) << amortizedMs
                  << " (pure_eval=" << meanPureMs << " + boot/" << periodP << "=" << (meanBootMs / periodP)
                  << ") | mean_enc_ms=" << meanEncodeMs << " | streaming_step_ms=" << streamingStepMs
                  << " | mean_vpt_dm=" << std::setprecision(2) << meanVptDmPhys
                  << " | mean_vpt_hx=" << meanVptHxPhys
                  << " | step1_err=" << std::scientific << step1MaxErrFirst
                  << " | est_cached_ptxt_MB=" << std::fixed << std::setprecision(1) << cachedPtxtMB
                  << " | VmHWM=" << GetVmHWM_MB() << " MB" << std::endl;

        if (!outPath.empty()) {
            rapidjson::Document d;
            d.SetObject();
            auto& alloc = d.GetAllocator();
            d.AddMember("mode", "bsgs", alloc);
            d.AddMember("period_P", periodP, alloc);
            d.AddMember("N", N, alloc);
            d.AddMember("total_depth", totalDepth, alloc);
            d.AddMember("boot_depth", bootDepth, alloc);
            d.AddMember("boot_lvl", lastBootLvl, alloc);
            d.AddMember("rem_levels", levelsRem, alloc);
            d.AddMember("scaling_tech", rapidjson::Value(scalingStr.c_str(), alloc), alloc);
            d.AddMember("key_dist", rapidjson::Value(keyDistStr.c_str(), alloc), alloc);
            d.AddMember("boot_iters", bootIters, alloc);
            d.AddMember("boot_prec_arg", bootPrecArg, alloc);
            d.AddMember("boot_prec_used", bootPrecUse, alloc);
            d.AddMember("fresh_step1", freshStep1, alloc);
            d.AddMember("stop_thresh", threshEval, alloc);
            d.AddMember("log2_QP", log2QP, alloc);
            d.AddMember("boot_ms", meanBootMs, alloc);
            d.AddMember("boot_prec_bits", meanBootPrec, alloc);
            d.AddMember("mean_prec_bits", meanStepPrec, alloc);
            d.AddMember("boot_err", meanBootErr, alloc);
            d.AddMember("pure_eval_step_ms", meanPureMs, alloc);
            d.AddMember("mean_encode_ms", meanEncodeMs, alloc);
            d.AddMember("amortized_step_ms", amortizedMs, alloc);
            d.AddMember("streaming_step_ms", streamingStepMs, alloc);
            d.AddMember("step1_out_max_err", step1MaxErrFirst, alloc);
            d.AddMember("mean_vpt_dm_phys", meanVptDmPhys, alloc);
            d.AddMember("mean_vpt_hx_phys", meanVptHxPhys, alloc);
            d.AddMember("est_cached_ptxt_mb", cachedPtxtMB, alloc);
            d.AddMember("vmhwm_mb", GetVmHWM_MB(), alloc);
            rapidjson::Value ptArr(rapidjson::kArrayType);
            auto pushDVec = [&](rapidjson::Value& obj, const char* k, const std::vector<double>& vec) {
                rapidjson::Value a(rapidjson::kArrayType);
                for (double v : vec) a.PushBack(v, alloc);
                obj.AddMember(rapidjson::Value(k, alloc), a, alloc);
            };
            for (const auto& tr : trajResults) {
                rapidjson::Value obj(rapidjson::kObjectType);
                obj.AddMember("traj_idx", tr.traj_idx, alloc);
                obj.AddMember("completed_steps", tr.completed_steps, alloc);
                obj.AddMember("vpt_dm_steps", tr.vpt_dm_steps, alloc);
                obj.AddMember("vpt_dm_phys", tr.vpt_dm_phys, alloc);
                obj.AddMember("vpt_dm_censored", tr.vpt_dm_censored, alloc);
                obj.AddMember("vpt_hx_steps", tr.vpt_hx_steps, alloc);
                obj.AddMember("vpt_hx_phys", tr.vpt_hx_phys, alloc);
                obj.AddMember("vpt_hx_censored", tr.vpt_hx_censored, alloc);
                pushDVec(obj, "step_times_ms", tr.step_times_ms);
                pushDVec(obj, "boot_times_ms", tr.boot_times_ms);
                pushDVec(obj, "prec_bits", tr.prec_bits);
                pushDVec(obj, "err_vs_pt", tr.err_vs_pt);
                pushDVec(obj, "rmse_vs_pt", tr.rmse_vs_pt);
                pushDVec(obj, "dm_nrmse", tr.dm_nrmse);
                pushDVec(obj, "hx_nrmse", tr.hx_nrmse);
                ptArr.PushBack(obj, alloc);
            }
            d.AddMember("per_traj", ptArr, alloc);
            rapidjson::StringBuffer sb;
            rapidjson::Writer<rapidjson::StringBuffer> writer(sb);
            d.Accept(writer);
            WriteSummaryJSON(outPath, sb.GetString());
        }
    } else if (mode == "bsgs_p05") {
        if (levelsRem < 5 + (bootIters - 1)) {
            std::cerr << "[FAIL] bsgs_p05 with boot_iters=" << bootIters
                      << " requires rem >= " << (5 + (bootIters - 1))
                      << ", got rem=" << levelsRem << std::endl;
            return 3;
        }
        uint32_t bootPrecUse = (bootIters > 1)
            ? CalibrateMetaBTSPrec(cc, kp.secretKey, kp.publicKey, x0, s, totalDepth, bootPrecArg)
            : 0;
        auto bd1 = BuildComplexBSGSDiagonalsMatched(model.layer1);
        auto bd2 = BuildComplexBSGSDiagonalsMatched(model.layer2);
        double threshEval = (stopThresh > 0.0) ? stopThresh : 0.4;
        bool hasVptNorm = (!model.dm_rms_norm.empty() && !model.hx_rms_norm.empty());

        struct BSGSP05TrajRes {
            uint32_t traj_idx;
            uint32_t completed_steps;
            int32_t vpt_dm_steps;
            double vpt_dm_phys;
            bool vpt_dm_censored;
            int32_t vpt_hx_steps;
            double vpt_hx_phys;
            bool vpt_hx_censored;
            std::vector<double> step_times_ms;
            std::vector<double> boot_times_ms;
            std::vector<double> prec_bits;
            std::vector<double> err_vs_pt;
            std::vector<double> rmse_vs_pt;
            std::vector<double> dm_nrmse;
            std::vector<double> hx_nrmse;
        };
        std::vector<BSGSP05TrajRes> trajResults;
        double sumBootMsAll = 0.0, nBootCallsAll = 0.0;
        double totalComputeMsAll = 0.0, totalBootStepMsAll = 0.0, totalEncodeMsAll = 0.0, totalStepsAll = 0.0;
        uint32_t lastBootLvl = bootDepth + (bootIters > 1 ? 2u : 0u);
        double step1MaxErrFirst = 0.0;
        std::vector<double> allStepPrec;

        for (size_t ti = 0; ti < trajsList.size(); ++ti) {
            uint32_t tIdx = trajsList[ti];
            const auto& xi = model.x_norm_init.at(tIdx);
            Ciphertext<DCRTPoly> ct;
            double initBootMs = 0.0;
            if (freshStep1) {
                Plaintext pt0 = cc->MakeCKKSPackedPlaintext(xi, 1, lastBootLvl, nullptr, s);
                ct = cc->Encrypt(kp.publicKey, pt0);
            } else {
                Plaintext pt0 = cc->MakeCKKSPackedPlaintext(xi, 1, totalDepth - 1, nullptr, s);
                ct = cc->Encrypt(kp.publicKey, pt0);
                auto tb0 = Clock::now();
                ct = NormalizeAfterBoot(cc, cc->EvalBootstrap(ct, bootIters, bootPrecUse));
                auto tb1 = Clock::now();
                initBootMs = std::chrono::duration<double, std::milli>(tb1 - tb0).count();
                lastBootLvl = ct->GetLevel();
                sumBootMsAll += initBootMs;
                nBootCallsAll += 1.0;
            }

            BSGSP05TrajRes tr;
            tr.traj_idx = tIdx;
            tr.completed_steps = 0;
            int32_t vptDmSteps = -1, vptHxSteps = -1;
            if (hasVptNorm) {
                double dm0 = 0.0, hx0 = 0.0;
                ComputeStepVPTErrors(xi, model.true_phys.at(tIdx).at(0), model.u_scale, s, model.L,
                                     model.dm_rms_norm.at(tIdx), model.hx_rms_norm.at(tIdx), dm0, hx0);
                tr.dm_nrmse.push_back(dm0);
                tr.hx_nrmse.push_back(hx0);
            }

            for (uint32_t st = 1; st <= nSteps; ++st) {
                double stBootMs = (st == 1) ? initBootMs : 0.0;
                if (st > 1) {
                    auto prep = PrepareForBoot(cc, ct, totalDepth);
                    auto tb0 = Clock::now();
                    ct = NormalizeAfterBoot(cc, cc->EvalBootstrap(prep, bootIters, bootPrecUse));
                    auto tb1 = Clock::now();
                    double bMs = std::chrono::duration<double, std::milli>(tb1 - tb0).count();
                    stBootMs += bMs;
                    sumBootMsAll += bMs;
                    nBootCallsAll += 1.0;
                    lastBootLvl = ct->GetLevel();
                }

                double encMs1 = 0.0, encMs2 = 0.0;
                auto t1a = Clock::now();
                auto v1 = EvalBSGSLayer(cc, autoKeys, model.layer1, bd1, {ct}, N, encMs1);
                auto t1b = Clock::now();
                double l1PureMs = std::chrono::duration<double, std::milli>(t1b - t1a).count() - encMs1;

                std::vector<Ciphertext<DCRTPoly>> v1Boot(model.c_mid);
                for (uint32_t cm = 0; cm < model.c_mid; ++cm) {
                    auto prepM = PrepareForBoot(cc, v1[cm], totalDepth);
                    auto tbm0 = Clock::now();
                    v1Boot[cm] = NormalizeAfterBoot(cc, cc->EvalBootstrap(prepM, bootIters, bootPrecUse));
                    auto tbm1 = Clock::now();
                    double bMs = std::chrono::duration<double, std::milli>(tbm1 - tbm0).count();
                    stBootMs += bMs;
                    sumBootMsAll += bMs;
                    nBootCallsAll += 1.0;
                }

                auto t2a = Clock::now();
                auto v2 = EvalBSGSLayer(cc, autoKeys, model.layer2, bd2, v1Boot, N, encMs2);
                ct = v2[0];
                auto t2b = Clock::now();
                double l2PureMs = std::chrono::duration<double, std::milli>(t2b - t2a).count() - encMs2;

                double pureEvalMs = l1PureMs + l2PureMs;
                totalComputeMsAll += pureEvalMs;
                totalBootStepMsAll += stBootMs;
                totalEncodeMsAll += (encMs1 + encMs2);
                totalStepsAll += 1.0;

                double pb = 0.0;
                auto decOut = DecryptRealPhysical(cc, kp.secretKey, ct, s, nullptr, pb);
                allStepPrec.push_back(pb);
                double errRef = MaxAbsDiff(decOut, model.rollout_norm.at(tIdx).at(st), s);
                double rmseRef = RmseDiff(decOut, model.rollout_norm.at(tIdx).at(st), s);
                if (ti == 0 && st == 1) step1MaxErrFirst = errRef;

                double dmNrmse = 0.0, hxNrmse = 0.0;
                if (hasVptNorm) {
                    ComputeStepVPTErrors(decOut, model.true_phys.at(tIdx).at(st), model.u_scale, s, model.L,
                                         model.dm_rms_norm.at(tIdx), model.hx_rms_norm.at(tIdx), dmNrmse, hxNrmse);
                    tr.dm_nrmse.push_back(dmNrmse);
                    tr.hx_nrmse.push_back(hxNrmse);
                    if (vptDmSteps < 0 && dmNrmse > threshEval) vptDmSteps = static_cast<int32_t>(st);
                    if (vptHxSteps < 0 && hxNrmse > threshEval) vptHxSteps = static_cast<int32_t>(st);
                }
                tr.completed_steps = st;
                tr.step_times_ms.push_back(pureEvalMs);
                tr.boot_times_ms.push_back(stBootMs);
                tr.prec_bits.push_back(pb);
                tr.err_vs_pt.push_back(errRef);
                tr.rmse_vs_pt.push_back(rmseRef);

                std::cout << "[BSGS_P05 traj=" << tIdx << " step=" << st
                          << "] pure_eval_ms=" << std::fixed << std::setprecision(1) << pureEvalMs
                          << " (+boot_ms=" << stBootMs << ", enc=" << (encMs1 + encMs2) << ")"
                          << " | lvl=" << ct->GetLevel()
                          << " | prec=" << std::setprecision(2) << pb << " b";
                if (hasVptNorm) {
                    std::cout << " | dm=" << std::setprecision(4) << dmNrmse << " hx=" << hxNrmse;
                }
                std::cout << " | err=" << std::scientific << errRef << std::defaultfloat << std::endl;

                if (hasVptNorm && stopThresh > 0.0 && vptDmSteps >= 0 && vptHxSteps >= 0) {
                    std::cout << "[BSGS_P05] Early stop traj=" << tIdx << " at step " << st << std::endl;
                    break;
                }
            }
            tr.vpt_dm_censored = (vptDmSteps < 0);
            tr.vpt_hx_censored = (vptHxSteps < 0);
            tr.vpt_dm_steps = (vptDmSteps >= 0) ? vptDmSteps : static_cast<int32_t>(tr.completed_steps);
            tr.vpt_hx_steps = (vptHxSteps >= 0) ? vptHxSteps : static_cast<int32_t>(tr.completed_steps);
            tr.vpt_dm_phys = static_cast<double>(tr.vpt_dm_steps) * model.dt_sample;
            tr.vpt_hx_phys = static_cast<double>(tr.vpt_hx_steps) * model.dt_sample;
            trajResults.push_back(std::move(tr));
        }

        double meanSingleBootMs = (nBootCallsAll > 0.0) ? (sumBootMsAll / nBootCallsAll) : 0.0;
        double meanPureMs = (totalStepsAll > 0.0) ? (totalComputeMsAll / totalStepsAll) : 0.0;
        double meanBootStepMs = (totalStepsAll > 0.0) ? (totalBootStepMsAll / totalStepsAll) : 0.0;
        double meanTotalStepMs = meanPureMs + meanBootStepMs;
        double towersAtBoot = static_cast<double>(totalDepth + 1 - lastBootLvl);
        double cachedPtxtMB = ((8.0 * s) * towersAtBoot * static_cast<double>(N) * 8.0) / (1024.0 * 1024.0);
        double meanStepPrec = allStepPrec.empty() ? 0.0 : std::accumulate(allStepPrec.begin(), allStepPrec.end(), 0.0) / allStepPrec.size();
        double meanVptDmPhys = 0.0, meanVptHxPhys = 0.0;
        for (const auto& tr : trajResults) {
            meanVptDmPhys += tr.vpt_dm_phys;
            meanVptHxPhys += tr.vpt_hx_phys;
        }
        meanVptDmPhys /= static_cast<double>(trajResults.size());
        meanVptHxPhys /= static_cast<double>(trajResults.size());

        std::cout << "Summary [BSGS_P05]: n_trajs=" << trajResults.size()
                  << " | step_total_ms=" << std::fixed << std::setprecision(1) << meanTotalStepMs
                  << " (pure_eval=" << meanPureMs << " + 5_boots=" << meanBootStepMs << ")"
                  << " | mean_vpt_dm=" << std::setprecision(2) << meanVptDmPhys
                  << " | mean_vpt_hx=" << meanVptHxPhys
                  << " | est_cached_ptxt_MB=" << std::fixed << std::setprecision(1) << cachedPtxtMB
                  << " | VmHWM=" << GetVmHWM_MB() << " MB" << std::endl;

        if (!outPath.empty()) {
            rapidjson::Document d;
            d.SetObject();
            auto& alloc = d.GetAllocator();
            d.AddMember("mode", "bsgs_p05", alloc);
            d.AddMember("period_P", 0.5, alloc);
            d.AddMember("boots_per_step", 5, alloc);
            d.AddMember("N", N, alloc);
            d.AddMember("total_depth", totalDepth, alloc);
            d.AddMember("boot_depth", bootDepth, alloc);
            d.AddMember("boot_lvl", lastBootLvl, alloc);
            d.AddMember("rem_levels", levelsRem, alloc);
            d.AddMember("scaling_tech", rapidjson::Value(scalingStr.c_str(), alloc), alloc);
            d.AddMember("key_dist", rapidjson::Value(keyDistStr.c_str(), alloc), alloc);
            d.AddMember("boot_iters", bootIters, alloc);
            d.AddMember("boot_prec_arg", bootPrecArg, alloc);
            d.AddMember("boot_prec_used", bootPrecUse, alloc);
            d.AddMember("fresh_step1", freshStep1, alloc);
            d.AddMember("stop_thresh", threshEval, alloc);
            d.AddMember("log2_QP", log2QP, alloc);
            d.AddMember("single_boot_ms", meanSingleBootMs, alloc);
            d.AddMember("mean_boot_step_ms", meanBootStepMs, alloc);
            d.AddMember("pure_eval_step_ms", meanPureMs, alloc);
            d.AddMember("mean_step_ms", meanTotalStepMs, alloc);
            d.AddMember("mean_prec_bits", meanStepPrec, alloc);
            d.AddMember("step1_out_max_err", step1MaxErrFirst, alloc);
            d.AddMember("mean_vpt_dm_phys", meanVptDmPhys, alloc);
            d.AddMember("mean_vpt_hx_phys", meanVptHxPhys, alloc);
            d.AddMember("est_cached_ptxt_mb", cachedPtxtMB, alloc);
            d.AddMember("vmhwm_mb", GetVmHWM_MB(), alloc);
            rapidjson::Value ptArr(rapidjson::kArrayType);
            auto pushDVec = [&](rapidjson::Value& obj, const char* k, const std::vector<double>& vec) {
                rapidjson::Value a(rapidjson::kArrayType);
                for (double v : vec) a.PushBack(v, alloc);
                obj.AddMember(rapidjson::Value(k, alloc), a, alloc);
            };
            for (const auto& tr : trajResults) {
                rapidjson::Value obj(rapidjson::kObjectType);
                obj.AddMember("traj_idx", tr.traj_idx, alloc);
                obj.AddMember("completed_steps", tr.completed_steps, alloc);
                obj.AddMember("vpt_dm_steps", tr.vpt_dm_steps, alloc);
                obj.AddMember("vpt_dm_phys", tr.vpt_dm_phys, alloc);
                obj.AddMember("vpt_dm_censored", tr.vpt_dm_censored, alloc);
                obj.AddMember("vpt_hx_steps", tr.vpt_hx_steps, alloc);
                obj.AddMember("vpt_hx_phys", tr.vpt_hx_phys, alloc);
                obj.AddMember("vpt_hx_censored", tr.vpt_hx_censored, alloc);
                pushDVec(obj, "step_times_ms", tr.step_times_ms);
                pushDVec(obj, "boot_times_ms", tr.boot_times_ms);
                pushDVec(obj, "prec_bits", tr.prec_bits);
                pushDVec(obj, "err_vs_pt", tr.err_vs_pt);
                pushDVec(obj, "rmse_vs_pt", tr.rmse_vs_pt);
                pushDVec(obj, "dm_nrmse", tr.dm_nrmse);
                pushDVec(obj, "hx_nrmse", tr.hx_nrmse);
                ptArr.PushBack(obj, alloc);
            }
            d.AddMember("per_traj", ptArr, alloc);
            rapidjson::StringBuffer sb;
            rapidjson::Writer<rapidjson::StringBuffer> writer(sb);
            d.Accept(writer);
            WriteSummaryJSON(outPath, sb.GetString());
        }
    } else if (mode == "butterfly") {
        if (levelsRem < 15) {
            std::cerr << "[FAIL] Butterfly needs rem >= 15 for one RSNO layer, got " << levelsRem << std::endl;
            return 3;
        }
        std::vector<std::vector<std::complex<double>>> permMakhoul(
            s, std::vector<std::complex<double>>(s, {0.0, 0.0}));
        std::vector<std::vector<std::complex<double>>> invPermEven(
            s, std::vector<std::complex<double>>(s, {0.0, 0.0}));
        std::vector<std::vector<std::complex<double>>> invPermOdd(
            s, std::vector<std::complex<double>>(s, {0.0, 0.0}));
        for (uint32_t r = 0; r < s / 2; ++r) {
            permMakhoul[r][2 * r] = {1.0, 0.0};
            permMakhoul[s - 1 - r][2 * r + 1] = {1.0, 0.0};
            invPermEven[2 * r][r] = {1.0, 0.0};
            invPermOdd[2 * r + 1][s - 1 - r] = {1.0, 0.0};
        }
        auto fwdStages = BuildRadix4DIFStages(s, false);
        auto invStages = BuildRadix4DIFStages(s, true);

        Plaintext pt0 = cc->MakeCKKSPackedPlaintext(x0, 1, totalDepth - 1, nullptr, s);
        Ciphertext<DCRTPoly> ct = cc->Encrypt(kp.publicKey, pt0);

        auto tBoot0 = Clock::now();
        auto ctBooted = NormalizeAfterBoot(cc, cc->EvalBootstrap(ct));
        auto tBoot1 = Clock::now();
        double bootMs = std::chrono::duration<double, std::milli>(tBoot1 - tBoot0).count();
        double bootPrec = 0.0;
        DecryptRealPhysical(cc, kp.secretKey, ctBooted, s, nullptr, bootPrec);

        double tmpEnc1 = 0.0, tmpEnc2 = 0.0;
        auto t0 = Clock::now();
        auto v1 = EvalButterflyLayer(
            cc, autoKeys, model.layer1, {ctBooted}, permMakhoul, fwdStages, invStages, invPermEven, invPermOdd, N, totalDepth, true, tmpEnc1);
        auto t1 = Clock::now();
        double l1Plus4BootMs = std::chrono::duration<double, std::milli>(t1 - t0).count();

        double midErr = 0.0;
        for (uint32_t cm = 0; cm < model.c_mid; ++cm) {
            double pb = 0.0;
            auto dec = DecryptRealPhysical(cc, kp.secretKey, v1[cm], s, nullptr, pb);
            midErr = std::max(midErr, MaxAbsDiff(dec, model.step1_mid_norm[trajIdx][cm], s));
        }

        auto t2 = Clock::now();
        auto v2 = EvalButterflyLayer(
            cc, autoKeys, model.layer2, v1, permMakhoul, fwdStages, invStages, invPermEven, invPermOdd, N, totalDepth, false, tmpEnc2);
        auto t3 = Clock::now();
        double l2Ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
        double pbOut = 0.0;
        auto decOut = DecryptRealPhysical(cc, kp.secretKey, v2[0], s, nullptr, pbOut);
        double step1Err = MaxAbsDiff(decOut, model.step1_out_norm[trajIdx], s);
        double stepMs = bootMs + l1Plus4BootMs + l2Ms;

        std::cout << "Summary [Butterfly Radix-4]: step_ms=" << std::fixed << std::setprecision(1) << stepMs
                  << " (state_boot=" << bootMs << ", L1+4mid_boots=" << l1Plus4BootMs << ", L2=" << l2Ms << ")"
                  << " | out_prec=" << std::setprecision(2) << pbOut << " b"
                  << " | mid_err=" << std::scientific << midErr
                  << " | step1_err=" << step1Err
                  << " | VmHWM=" << std::fixed << std::setprecision(1) << GetVmHWM_MB() << " MB" << std::endl;

        if (!outPath.empty()) {
            rapidjson::Document d;
            d.SetObject();
            auto& alloc = d.GetAllocator();
            d.AddMember("mode", "butterfly", alloc);
            d.AddMember("N", N, alloc);
            d.AddMember("total_depth", totalDepth, alloc);
            d.AddMember("boot_depth", bootDepth, alloc);
            d.AddMember("rem_levels", levelsRem, alloc);
            d.AddMember("scaling_tech", rapidjson::Value(scalingStr.c_str(), alloc), alloc);
            d.AddMember("key_dist", rapidjson::Value(keyDistStr.c_str(), alloc), alloc);
            d.AddMember("boot_iters", bootIters, alloc);
            d.AddMember("boot_prec_arg", bootPrecArg, alloc);
            d.AddMember("log2_QP", log2QP, alloc);
            d.AddMember("boot_ms", bootMs, alloc);
            d.AddMember("l1_plus_4boots_ms", l1Plus4BootMs, alloc);
            d.AddMember("l2_ms", l2Ms, alloc);
            d.AddMember("step_ms", stepMs, alloc);
            d.AddMember("out_prec_bits", pbOut, alloc);
            d.AddMember("step1_mid_max_err", midErr, alloc);
            d.AddMember("step1_out_max_err", step1Err, alloc);
            d.AddMember("vmhwm_mb", GetVmHWM_MB(), alloc);
            rapidjson::StringBuffer sb;
            rapidjson::Writer<rapidjson::StringBuffer> writer(sb);
            d.Accept(writer);
            WriteSummaryJSON(outPath, sb.GetString());
        }
    } else if (mode == "bsgs_relay_boot") {
        struct BootRes {
            uint32_t traj_idx;
            double boot_ms;
            double io_ms;
            double boot_prec_bits;
            uint32_t boot_lvl;
        };
        std::vector<BootRes> results;
        for (uint32_t tIdx : trajsList) {
            if (halfLayer == 2) {
                double totBootMs = 0.0, totIoMs = 0.0, minPb = 100.0;
                uint32_t bLvl = 0;
                for (uint32_t cm = 0; cm < model.c_mid; ++cm) {
                    Ciphertext<DCRTPoly> ctIn;
                    std::string inFile = relayDir + "/ct_t" + std::to_string(tIdx) + "_mid" + std::to_string(cm) + ".bin";
                    auto ti0 = Clock::now();
                    if (!Serial::DeserializeFromFile(inFile, ctIn, SerType::BINARY)) {
                        throw std::runtime_error("Failed to deserialize " + inFile);
                    }
                    auto ti1 = Clock::now();

                    auto prep = PrepareForBoot(cc, ctIn, totalDepth);
                    auto tb0 = Clock::now();
                    auto ctBoot = NormalizeAfterBoot(cc, cc->EvalBootstrap(prep));
                    auto tb1 = Clock::now();

                    std::string outFile = relayDir + "/ct_t" + std::to_string(tIdx) + "_midboot" + std::to_string(cm) + ".bin";
                    auto ti2 = Clock::now();
                    if (!Serial::SerializeToFile(outFile, ctBoot, SerType::BINARY)) {
                        throw std::runtime_error("Failed to serialize " + outFile);
                    }
                    auto ti3 = Clock::now();

                    totBootMs += std::chrono::duration<double, std::milli>(tb1 - tb0).count();
                    totIoMs += std::chrono::duration<double, std::milli>(ti1 - ti0).count() +
                               std::chrono::duration<double, std::milli>(ti3 - ti2).count();
                    double pb = 0.0;
                    DecryptRealPhysical(cc, kp.secretKey, ctBoot, s, nullptr, pb);
                    minPb = std::min(minPb, pb);
                    bLvl = ctBoot->GetLevel();
                }
                std::cout << "[BSGS_RELAY_BOOT_MID4 step=" << stepIdx << " traj=" << tIdx
                          << "] boot_ms_4ch=" << std::fixed << std::setprecision(1) << totBootMs
                          << " | io_ms=" << totIoMs << " | lvl=" << bLvl
                          << " | min_prec=" << std::setprecision(2) << minPb << " b"
                          << " | VmHWM=" << std::setprecision(1) << GetVmHWM_MB() << " MB" << std::endl;
                results.push_back({tIdx, totBootMs, totIoMs, minPb, bLvl});
            } else {
                Ciphertext<DCRTPoly> ctIn;
                std::string inFile = relayDir + "/ct_t" + std::to_string(tIdx) + "_state.bin";
                auto ti0 = Clock::now();
                if (!Serial::DeserializeFromFile(inFile, ctIn, SerType::BINARY)) {
                    throw std::runtime_error("Failed to deserialize " + inFile);
                }
                auto ti1 = Clock::now();

                auto prep = PrepareForBoot(cc, ctIn, totalDepth);
                auto tb0 = Clock::now();
                auto ctBoot = NormalizeAfterBoot(cc, cc->EvalBootstrap(prep));
                auto tb1 = Clock::now();

                std::string outFile = relayDir + "/ct_t" + std::to_string(tIdx) + "_boot.bin";
                auto ti2 = Clock::now();
                if (!Serial::SerializeToFile(outFile, ctBoot, SerType::BINARY)) {
                    throw std::runtime_error("Failed to serialize " + outFile);
                }
                auto ti3 = Clock::now();

                double bootMs = std::chrono::duration<double, std::milli>(tb1 - tb0).count();
                double ioMs = std::chrono::duration<double, std::milli>(ti1 - ti0).count() +
                              std::chrono::duration<double, std::milli>(ti3 - ti2).count();
                double pb = 0.0;
                DecryptRealPhysical(cc, kp.secretKey, ctBoot, s, nullptr, pb);
                uint32_t bLvl = ctBoot->GetLevel();

                std::cout << "[BSGS_RELAY_BOOT step=" << stepIdx << " traj=" << tIdx
                          << "] boot_ms=" << std::fixed << std::setprecision(1) << bootMs
                          << " | io_ms=" << ioMs << " | lvl=" << bLvl
                          << " | prec=" << std::setprecision(2) << pb << " b"
                          << " | VmHWM=" << std::setprecision(1) << GetVmHWM_MB() << " MB" << std::endl;
                results.push_back({tIdx, bootMs, ioMs, pb, bLvl});
            }
        }

        if (!outPath.empty()) {
            rapidjson::Document d;
            d.SetObject();
            auto& alloc = d.GetAllocator();
            d.AddMember("mode", "bsgs_relay_boot", alloc);
            d.AddMember("half_layer", halfLayer, alloc);
            d.AddMember("step_idx", stepIdx, alloc);
            d.AddMember("scaling_tech", rapidjson::Value(scalingStr.c_str(), alloc), alloc);
            d.AddMember("key_dist", rapidjson::Value(keyDistStr.c_str(), alloc), alloc);
            d.AddMember("boot_iters", bootIters, alloc);
            d.AddMember("boot_prec_arg", bootPrecArg, alloc);
            d.AddMember("log2_QP", log2QP, alloc);
            d.AddMember("vmhwm_mb", GetVmHWM_MB(), alloc);
            rapidjson::Value rArr(rapidjson::kArrayType);
            for (const auto& r : results) {
                rapidjson::Value obj(rapidjson::kObjectType);
                obj.AddMember("traj_idx", r.traj_idx, alloc);
                obj.AddMember("boot_ms", r.boot_ms, alloc);
                obj.AddMember("io_ms", r.io_ms, alloc);
                obj.AddMember("boot_prec_bits", r.boot_prec_bits, alloc);
                obj.AddMember("boot_lvl", r.boot_lvl, alloc);
                rArr.PushBack(obj, alloc);
            }
            d.AddMember("results", rArr, alloc);
            rapidjson::StringBuffer sb;
            rapidjson::Writer<rapidjson::StringBuffer> writer(sb);
            d.Accept(writer);
            WriteSummaryJSON(outPath, sb.GetString());
        }
    } else if (mode == "bsgs_relay_op") {
        auto bd1 = BuildComplexBSGSDiagonalsMatched(model.layer1);
        auto bd2 = BuildComplexBSGSDiagonalsMatched(model.layer2);
        struct OpRes {
            uint32_t traj_idx;
            double pure_eval_ms;
            double encode_ms;
            double io_ms;
            uint32_t out_lvl;
            double prec_bits;
            double err_vs_pt;
            double rmse_vs_pt;
            double dm_nrmse;
            double hx_nrmse;
            std::vector<double> pred_norm;
        };
        std::vector<OpRes> results;
        for (uint32_t tIdx : trajsList) {
            if (halfLayer == 1) {
                Ciphertext<DCRTPoly> ctBoot;
                std::string inFile = relayDir + "/ct_t" + std::to_string(tIdx) + "_boot.bin";
                auto ti0 = Clock::now();
                if (!Serial::DeserializeFromFile(inFile, ctBoot, SerType::BINARY)) {
                    throw std::runtime_error("Failed to deserialize " + inFile);
                }
                auto ti1 = Clock::now();

                double encMs1 = 0.0;
                auto t0 = Clock::now();
                auto v1 = EvalBSGSLayer(cc, autoKeys, model.layer1, bd1, {ctBoot}, N, encMs1);
                auto t1 = Clock::now();
                double pureEvalMs = std::chrono::duration<double, std::milli>(t1 - t0).count() - encMs1;
                uint32_t outLvl = v1[0]->GetLevel();

                auto ti2 = Clock::now();
                for (uint32_t cm = 0; cm < model.c_mid; ++cm) {
                    auto ctMid = PrepareForBoot(cc, v1[cm], totalDepth);
                    std::string outFile = relayDir + "/ct_t" + std::to_string(tIdx) + "_mid" + std::to_string(cm) + ".bin";
                    if (!Serial::SerializeToFile(outFile, ctMid, SerType::BINARY)) {
                        throw std::runtime_error("Failed to serialize " + outFile);
                    }
                }
                auto ti3 = Clock::now();
                double ioMs = std::chrono::duration<double, std::milli>(ti1 - ti0).count() +
                              std::chrono::duration<double, std::milli>(ti3 - ti2).count();
                std::cout << "[BSGS_RELAY_OP_L1 step=" << stepIdx << " traj=" << tIdx
                          << "] pure_eval_ms=" << std::fixed << std::setprecision(1) << pureEvalMs
                          << " (enc=" << encMs1 << ", io=" << ioMs << ")"
                          << " | out_lvl=" << outLvl
                          << " | VmHWM=" << GetVmHWM_MB() << " MB" << std::endl;
                results.push_back({tIdx, pureEvalMs, encMs1, ioMs, outLvl, 0.0, 0.0, 0.0, 0.0, 0.0, {}});
            } else if (halfLayer == 2) {
                std::vector<Ciphertext<DCRTPoly>> v1Boot(model.c_mid);
                auto ti0 = Clock::now();
                for (uint32_t cm = 0; cm < model.c_mid; ++cm) {
                    std::string inFile = relayDir + "/ct_t" + std::to_string(tIdx) + "_midboot" + std::to_string(cm) + ".bin";
                    if (!Serial::DeserializeFromFile(inFile, v1Boot[cm], SerType::BINARY)) {
                        throw std::runtime_error("Failed to deserialize " + inFile);
                    }
                }
                auto ti1 = Clock::now();

                double encMs2 = 0.0;
                auto t0 = Clock::now();
                auto v2 = EvalBSGSLayer(cc, autoKeys, model.layer2, bd2, v1Boot, N, encMs2);
                auto ctOut = v2[0];
                auto t1 = Clock::now();
                double pureEvalMs = std::chrono::duration<double, std::milli>(t1 - t0).count() - encMs2;

                double pb = 0.0;
                auto decOut = DecryptRealPhysical(cc, kp.secretKey, ctOut, s, nullptr, pb);
                double errPt = MaxAbsDiff(decOut, model.rollout_norm.at(tIdx).at(stepIdx), s);
                double rmsePt = RmseDiff(decOut, model.rollout_norm.at(tIdx).at(stepIdx), s);
                double dmNrmse = 0.0, hxNrmse = 0.0;
                if (!model.dm_rms_norm.empty() && !model.hx_rms_norm.empty()) {
                    ComputeStepVPTErrors(
                        decOut, model.true_phys.at(tIdx).at(stepIdx), model.u_scale, s, model.L,
                        model.dm_rms_norm.at(tIdx), model.hx_rms_norm.at(tIdx), dmNrmse, hxNrmse);
                }

                auto ctNext = PrepareForBoot(cc, ctOut, totalDepth);
                std::string outFile = relayDir + "/ct_t" + std::to_string(tIdx) + "_state.bin";
                auto ti2 = Clock::now();
                if (!Serial::SerializeToFile(outFile, ctNext, SerType::BINARY)) {
                    throw std::runtime_error("Failed to serialize " + outFile);
                }
                auto ti3 = Clock::now();
                double ioMs = std::chrono::duration<double, std::milli>(ti1 - ti0).count() +
                              std::chrono::duration<double, std::milli>(ti3 - ti2).count();
                uint32_t outLvl = ctOut->GetLevel();

                std::cout << "[BSGS_RELAY_OP_L2 step=" << stepIdx << " traj=" << tIdx
                          << "] pure_eval_ms=" << std::fixed << std::setprecision(1) << pureEvalMs
                          << " (enc=" << encMs2 << ", io=" << ioMs << ")"
                          << " | lvl=" << outLvl << " | prec=" << std::setprecision(2) << pb << " b"
                          << " | dm_nrmse=" << std::setprecision(4) << dmNrmse
                          << " | hx_nrmse=" << hxNrmse
                          << " | err_pt=" << std::scientific << std::setprecision(2) << errPt
                          << " | VmHWM=" << std::fixed << std::setprecision(1) << GetVmHWM_MB() << " MB" << std::endl;
                results.push_back({tIdx, pureEvalMs, encMs2, ioMs, outLvl, pb, errPt, rmsePt, dmNrmse, hxNrmse, std::move(decOut)});
            } else {
                Ciphertext<DCRTPoly> ctBoot;
                std::string inFile = relayDir + "/ct_t" + std::to_string(tIdx) + "_boot.bin";
                auto ti0 = Clock::now();
                if (!Serial::DeserializeFromFile(inFile, ctBoot, SerType::BINARY)) {
                    throw std::runtime_error("Failed to deserialize " + inFile);
                }
                auto ti1 = Clock::now();

                double encMs1 = 0.0, encMs2 = 0.0;
                auto t0 = Clock::now();
                auto v1 = EvalBSGSLayer(cc, autoKeys, model.layer1, bd1, {ctBoot}, N, encMs1);
                auto v2 = EvalBSGSLayer(cc, autoKeys, model.layer2, bd2, v1, N, encMs2);
                auto ctOut = v2[0];
                auto t1 = Clock::now();
                double pureEvalMs = std::chrono::duration<double, std::milli>(t1 - t0).count() - encMs1 - encMs2;

                double pb = 0.0;
                auto decOut = DecryptRealPhysical(cc, kp.secretKey, ctOut, s, nullptr, pb);
                double errPt = MaxAbsDiff(decOut, model.rollout_norm.at(tIdx).at(stepIdx), s);
                double rmsePt = RmseDiff(decOut, model.rollout_norm.at(tIdx).at(stepIdx), s);
                double dmNrmse = 0.0, hxNrmse = 0.0;
                if (!model.dm_rms_norm.empty() && !model.hx_rms_norm.empty()) {
                    ComputeStepVPTErrors(
                        decOut, model.true_phys.at(tIdx).at(stepIdx), model.u_scale, s, model.L,
                        model.dm_rms_norm.at(tIdx), model.hx_rms_norm.at(tIdx), dmNrmse, hxNrmse);
                }

                auto ctNext = PrepareForBoot(cc, ctOut, totalDepth);
                std::string outFile = relayDir + "/ct_t" + std::to_string(tIdx) + "_state.bin";
                auto ti2 = Clock::now();
                if (!Serial::SerializeToFile(outFile, ctNext, SerType::BINARY)) {
                    throw std::runtime_error("Failed to serialize " + outFile);
                }
                auto ti3 = Clock::now();
                double ioMs = std::chrono::duration<double, std::milli>(ti1 - ti0).count() +
                              std::chrono::duration<double, std::milli>(ti3 - ti2).count();
                uint32_t outLvl = ctOut->GetLevel();

                std::cout << "[BSGS_RELAY_OP step=" << stepIdx << " traj=" << tIdx
                          << "] pure_eval_ms=" << std::fixed << std::setprecision(1) << pureEvalMs
                          << " (enc=" << (encMs1 + encMs2) << ", io=" << ioMs << ")"
                          << " | lvl=" << outLvl << " | prec=" << std::setprecision(2) << pb << " b"
                          << " | dm_nrmse=" << std::setprecision(4) << dmNrmse
                          << " | hx_nrmse=" << hxNrmse
                          << " | err_pt=" << std::scientific << std::setprecision(2) << errPt
                          << " | VmHWM=" << std::fixed << std::setprecision(1) << GetVmHWM_MB() << " MB" << std::endl;

                results.push_back({tIdx, pureEvalMs, encMs1 + encMs2, ioMs, outLvl, pb, errPt, rmsePt, dmNrmse, hxNrmse, std::move(decOut)});
            }
        }

        if (!outPath.empty()) {
            rapidjson::Document d;
            d.SetObject();
            auto& alloc = d.GetAllocator();
            d.AddMember("mode", "bsgs_relay_op", alloc);
            d.AddMember("half_layer", halfLayer, alloc);
            d.AddMember("step_idx", stepIdx, alloc);
            d.AddMember("scaling_tech", rapidjson::Value(scalingStr.c_str(), alloc), alloc);
            d.AddMember("key_dist", rapidjson::Value(keyDistStr.c_str(), alloc), alloc);
            d.AddMember("boot_iters", bootIters, alloc);
            d.AddMember("boot_prec_arg", bootPrecArg, alloc);
            d.AddMember("log2_QP", log2QP, alloc);
            d.AddMember("vmhwm_mb", GetVmHWM_MB(), alloc);
            rapidjson::Value rArr(rapidjson::kArrayType);
            for (const auto& r : results) {
                rapidjson::Value obj(rapidjson::kObjectType);
                obj.AddMember("traj_idx", r.traj_idx, alloc);
                obj.AddMember("pure_eval_ms", r.pure_eval_ms, alloc);
                obj.AddMember("encode_ms", r.encode_ms, alloc);
                obj.AddMember("io_ms", r.io_ms, alloc);
                obj.AddMember("out_lvl", r.out_lvl, alloc);
                obj.AddMember("prec_bits", r.prec_bits, alloc);
                obj.AddMember("err_vs_pt", r.err_vs_pt, alloc);
                obj.AddMember("rmse_vs_pt", r.rmse_vs_pt, alloc);
                obj.AddMember("dm_nrmse", r.dm_nrmse, alloc);
                obj.AddMember("hx_nrmse", r.hx_nrmse, alloc);
                rapidjson::Value pVec(rapidjson::kArrayType);
                for (double v : r.pred_norm) pVec.PushBack(v, alloc);
                obj.AddMember("pred_norm", pVec, alloc);
                rArr.PushBack(obj, alloc);
            }
            d.AddMember("results", rArr, alloc);
            rapidjson::StringBuffer sb;
            rapidjson::Writer<rapidjson::StringBuffer> writer(sb);
            d.Accept(writer);
            WriteSummaryJSON(outPath, sb.GetString());
        }
    } else if (mode == "rsno_paired") {
        if (model.dm_rms_norm.empty() || model.hx_rms_norm.empty()) {
            throw std::runtime_error("rsno_paired requires weights JSON with dm_rms_norm & hx_rms_norm");
        }
        double threshEval = (stopThresh > 0.0) ? stopThresh : 0.4;
        std::vector<std::complex<double>> x_slots(s);
        for (uint32_t l = 0; l < s; ++l) {
            x_slots[l] = std::complex<double>(x0[gm.j_of_l[l]], 0.0);
        }
        Plaintext pt0 = cc->MakeCKKSPackedPlaintext(x_slots, 1, totalDepth - 1, nullptr, s);
        Ciphertext<DCRTPoly> ct = cc->Encrypt(kp.publicKey, pt0);

        RSNOSpecCache cache1, cache2;
        std::vector<std::vector<double>> preds{x0};
        std::vector<double> stepTimesMs, precBits, stepMaxErrs, stepRmses, dmNrmses{0.0}, hxNrmses{0.0};
        {
            double dm0 = 0.0, hx0 = 0.0;
            ComputeStepVPTErrors(x0, model.true_phys.at(trajIdx).at(0), model.u_scale, s, model.L,
                                 model.dm_rms_norm.at(trajIdx), model.hx_rms_norm.at(trajIdx), dm0, hx0);
            dmNrmses[0] = dm0;
            hxNrmses[0] = hx0;
        }
        int32_t vptDmSteps = -1, vptHxSteps = -1;
        bool stoppedEarly = false;

        auto saveCheckpoint = [&]() {
            if (outPath.empty()) return;
            rapidjson::Document d;
            d.SetObject();
            auto& alloc = d.GetAllocator();
            d.AddMember("mode", "rsno_paired", alloc);
            d.AddMember("path_mode", pathMode, alloc);
            d.AddMember("N", N, alloc);
            d.AddMember("s", s, alloc);
            d.AddMember("total_depth", totalDepth, alloc);
            d.AddMember("rem_levels", levelsRem, alloc);
            d.AddMember("num_digits", numDigits, alloc);
            d.AddMember("scale_mod", scaleMod, alloc);
            d.AddMember("first_mod", firstMod, alloc);
            d.AddMember("scaling_tech", rapidjson::Value(scalingStr.c_str(), alloc), alloc);
            d.AddMember("key_dist", rapidjson::Value(keyDistStr.c_str(), alloc), alloc);
            d.AddMember("boot_iters", bootIters, alloc);
            d.AddMember("boot_prec_arg", bootPrecArg, alloc);
            d.AddMember("log2_QP", log2QP, alloc);
            d.AddMember("traj_idx", trajIdx, alloc);
            d.AddMember("max_steps", nSteps, alloc);
            d.AddMember("completed_steps", static_cast<uint32_t>(stepTimesMs.size()), alloc);
            d.AddMember("stop_thresh", threshEval, alloc);
            d.AddMember("stopped_early", stoppedEarly, alloc);
            d.AddMember("vpt_dm_steps", (vptDmSteps >= 0) ? vptDmSteps : static_cast<int32_t>(stepTimesMs.size()), alloc);
            d.AddMember("vpt_dm_censored", vptDmSteps < 0, alloc);
            d.AddMember("vpt_dm_phys", ((vptDmSteps >= 0) ? vptDmSteps : static_cast<int32_t>(stepTimesMs.size())) * model.dt_sample, alloc);
            d.AddMember("vpt_hx_steps", (vptHxSteps >= 0) ? vptHxSteps : static_cast<int32_t>(stepTimesMs.size()), alloc);
            d.AddMember("vpt_hx_censored", vptHxSteps < 0, alloc);
            d.AddMember("vpt_hx_phys", ((vptHxSteps >= 0) ? vptHxSteps : static_cast<int32_t>(stepTimesMs.size())) * model.dt_sample, alloc);
            double meanStepMs = stepTimesMs.empty() ? 0.0 : std::accumulate(stepTimesMs.begin(), stepTimesMs.end(), 0.0) / stepTimesMs.size();
            d.AddMember("mean_step_ms", meanStepMs, alloc);
            d.AddMember("vmhwm_mb", GetVmHWM_MB(), alloc);

            auto pushVec = [&](const char* key, const std::vector<double>& vec) {
                rapidjson::Value arr(rapidjson::kArrayType);
                for (double v : vec) arr.PushBack(v, alloc);
                d.AddMember(rapidjson::Value(key, alloc), arr, alloc);
            };
            pushVec("step_times_ms", stepTimesMs);
            pushVec("prec_bits", precBits);
            pushVec("step_max_err", stepMaxErrs);
            pushVec("step_rmse", stepRmses);
            pushVec("dm_nrmse", dmNrmses);
            pushVec("hx_nrmse", hxNrmses);

            rapidjson::Value pArr(rapidjson::kArrayType);
            for (const auto& stepVec : preds) {
                rapidjson::Value row(rapidjson::kArrayType);
                for (double v : stepVec) row.PushBack(v, alloc);
                pArr.PushBack(row, alloc);
            }
            d.AddMember("pred_norm", pArr, alloc);
            rapidjson::StringBuffer sb;
            rapidjson::Writer<rapidjson::StringBuffer> writer(sb);
            d.Accept(writer);
            WriteSummaryJSON(outPath, sb.GetString());
        };

        for (uint32_t st = 1; st <= nSteps; ++st) {
            auto t0 = Clock::now();
            auto v1 = EvalRSNOLayer(cc, fhe, autoKeys, model.layer1, {ct}, gm, N, totalDepth, pathMode, cache1);
            auto v2 = EvalRSNOLayer(cc, fhe, autoKeys, model.layer2, v1, gm, N, totalDepth, pathMode, cache2);
            ct = v2[0];
            auto t1 = Clock::now();
            double dtMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
            stepTimesMs.push_back(dtMs);

            double pb = 0.0;
            auto decOut = DecryptRealPhysical(cc, kp.secretKey, ct, s, &gm, pb);
            precBits.push_back(pb);
            preds.push_back(decOut);

            double errRef = MaxAbsDiff(decOut, model.rollout_norm.at(trajIdx).at(st), s);
            double rmseRef = RmseDiff(decOut, model.rollout_norm.at(trajIdx).at(st), s);
            stepMaxErrs.push_back(errRef);
            stepRmses.push_back(rmseRef);

            double dmNrmse = 0.0, hxNrmse = 0.0;
            ComputeStepVPTErrors(decOut, model.true_phys.at(trajIdx).at(st), model.u_scale, s, model.L,
                                 model.dm_rms_norm.at(trajIdx), model.hx_rms_norm.at(trajIdx), dmNrmse, hxNrmse);
            dmNrmses.push_back(dmNrmse);
            hxNrmses.push_back(hxNrmse);
            if (vptDmSteps < 0 && dmNrmse > threshEval) vptDmSteps = static_cast<int32_t>(st);
            if (vptHxSteps < 0 && hxNrmse > threshEval) vptHxSteps = static_cast<int32_t>(st);

            std::cout << "[RSNO_PAIRED traj=" << trajIdx << " step=" << std::setw(3) << st
                      << "] dt=" << std::fixed << std::setprecision(1) << dtMs << " ms"
                      << " | dm_nrmse=" << std::setprecision(4) << dmNrmse
                      << " | hx_nrmse=" << hxNrmse
                      << " | err_pt=" << std::scientific << std::setprecision(2) << errRef
                      << " | prec=" << std::fixed << std::setprecision(2) << pb << " b"
                      << " | VmHWM=" << std::setprecision(1) << GetVmHWM_MB() << " MB" << std::endl;

            if (stopThresh > 0.0 && vptDmSteps >= 0 && vptHxSteps >= 0) {
                stoppedEarly = true;
                saveCheckpoint();
                std::cout << "[RSNO_PAIRED] Early stop at step " << st << " (both dm & hx exceeded " << threshEval << ")" << std::endl;
                break;
            }
            saveCheckpoint();
        }
    } else if (mode == "rsno_3l") {
        if (!model.has_layer3) throw std::runtime_error("rsno_3l requires a 3-layer weight JSON with layer3.");
        std::vector<std::complex<double>> x_slots(s);
        for (uint32_t l = 0; l < s; ++l) x_slots[l] = std::complex<double>(x0[gm.j_of_l[l]], 0.0);
        Plaintext pt0 = cc->MakeCKKSPackedPlaintext(x_slots, 1, totalDepth - 1, nullptr, s);
        Ciphertext<DCRTPoly> ct = cc->Encrypt(kp.publicKey, pt0);

        bool hasVptNorm = (!model.dm_rms_norm.empty() && trajIdx < model.dm_rms_norm.size() && trajIdx < model.true_phys.size());
        double threshEval = (stopThresh > 0.0) ? stopThresh : 0.40;
        int32_t vptDmSteps = -1, vptHxSteps = -1;
        RSNOSpecCache cache1, cache2, cache3;
        std::vector<double> stepTimesMs, precBits, stepMaxErrs, stepRmses, dmNrmses, hxNrmses;
        if (hasVptNorm) {
            double dm0 = 0.0, hx0 = 0.0;
            ComputeStepVPTErrors(x0, model.true_phys.at(trajIdx).at(0), model.u_scale, s, model.L,
                                 model.dm_rms_norm.at(trajIdx), model.hx_rms_norm.at(trajIdx), dm0, hx0);
            dmNrmses.push_back(dm0);
            hxNrmses.push_back(hx0);
        }
        uint32_t completedSteps = 0;
        for (uint32_t st = 1; st <= nSteps; ++st) {
            auto t0 = Clock::now();
            auto v1 = EvalRSNOLayer(cc, fhe, autoKeys, model.layer1, {ct}, gm, N, totalDepth, pathMode, cache1);
            auto v2 = EvalRSNOLayer(cc, fhe, autoKeys, model.layer2, v1, gm, N, totalDepth, pathMode, cache2);
            auto v3 = EvalRSNOLayer(cc, fhe, autoKeys, model.layer3, v2, gm, N, totalDepth, pathMode, cache3);
            ct = v3[0];
            auto t1 = Clock::now();
            double dtMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
            stepTimesMs.push_back(dtMs);

            double pb = 0.0;
            auto decOut = DecryptRealPhysical(cc, kp.secretKey, ct, s, &gm, pb);
            precBits.push_back(pb);
            double errRef = MaxAbsDiff(decOut, model.rollout_norm.at(trajIdx).at(st), s);
            double rmseRef = RmseDiff(decOut, model.rollout_norm.at(trajIdx).at(st), s);
            stepMaxErrs.push_back(errRef);
            stepRmses.push_back(rmseRef);
            completedSteps = st;
            double dmNrmse = 0.0, hxNrmse = 0.0;
            if (hasVptNorm) {
                ComputeStepVPTErrors(decOut, model.true_phys.at(trajIdx).at(st), model.u_scale, s, model.L,
                                     model.dm_rms_norm.at(trajIdx), model.hx_rms_norm.at(trajIdx), dmNrmse, hxNrmse);
                dmNrmses.push_back(dmNrmse);
                hxNrmses.push_back(hxNrmse);
                if (vptDmSteps < 0 && dmNrmse > threshEval) vptDmSteps = static_cast<int32_t>(st);
                if (vptHxSteps < 0 && hxNrmse > threshEval) vptHxSteps = static_cast<int32_t>(st);
            }
            std::cout << "[RSNO_3L Step " << st << "] dt=" << std::fixed << std::setprecision(1) << dtMs << " ms"
                      << " | lvl=" << ct->GetLevel() << " | prec=" << std::setprecision(2) << pb << " b"
                      << " | dm=" << std::setprecision(4) << dmNrmse << " hx=" << hxNrmse
                      << " | max_err=" << std::scientific << std::setprecision(3) << errRef
                      << " | rmse=" << rmseRef << " | VmHWM=" << std::fixed << std::setprecision(1) << GetVmHWM_MB() << " MB" << std::endl;
            if (hasVptNorm && stopThresh > 0.0 && vptDmSteps >= 0 && vptHxSteps >= 0) {
                std::cout << "[RSNO_3L] Early stop traj=" << trajIdx << " at step " << st << std::endl;
                break;
            }
        }
        bool vptDmCens = (vptDmSteps < 0);
        bool vptHxCens = (vptHxSteps < 0);
        int32_t vptDmFinal = vptDmCens ? static_cast<int32_t>(completedSteps) : vptDmSteps;
        int32_t vptHxFinal = vptHxCens ? static_cast<int32_t>(completedSteps) : vptHxSteps;
        double vptDmPhys = static_cast<double>(vptDmFinal) * model.dt_sample;
        double vptHxPhys = static_cast<double>(vptHxFinal) * model.dt_sample;
        double meanStepMs = std::accumulate(stepTimesMs.begin(), stepTimesMs.end(), 0.0) / stepTimesMs.size();
        double towersEnc = static_cast<double>(totalDepth + 1 - cache1.encLevel);
        double cachedPtxtMB = ((model.layer1.c_out * model.layer1.c_in + model.layer2.c_out * model.layer2.c_in + model.layer3.c_out * model.layer3.c_in) * towersEnc * static_cast<double>(N) * 8.0) / (1024.0 * 1024.0);
        if (!outPath.empty()) {
            rapidjson::Document d;
            d.SetObject();
            auto& alloc = d.GetAllocator();
            d.AddMember("mode", "rsno_3l", alloc);
            d.AddMember("n_layers", 3, alloc);
            d.AddMember("N", N, alloc);
            d.AddMember("s", s, alloc);
            d.AddMember("total_depth", totalDepth, alloc);
            d.AddMember("boot_depth", bootDepth, alloc);
            d.AddMember("rem_levels", levelsRem, alloc);
            d.AddMember("num_digits", numDigits, alloc);
            d.AddMember("scale_mod", scaleMod, alloc);
            d.AddMember("first_mod", firstMod, alloc);
            d.AddMember("key_dist", rapidjson::Value(keyDistStr.c_str(), alloc), alloc);
            d.AddMember("log2_Q", log2Q, alloc);
            d.AddMember("log2_P", log2P, alloc);
            d.AddMember("log2_QP", log2QP, alloc);
            d.AddMember("traj_idx", trajIdx, alloc);
            d.AddMember("n_steps", nSteps, alloc);
            d.AddMember("completed_steps", completedSteps, alloc);
            d.AddMember("vpt_dm_steps", vptDmFinal, alloc);
            d.AddMember("vpt_hx_steps", vptHxFinal, alloc);
            d.AddMember("vpt_dm_phys", vptDmPhys, alloc);
            d.AddMember("vpt_hx_phys", vptHxPhys, alloc);
            d.AddMember("vpt_dm_censored", vptDmCens, alloc);
            d.AddMember("vpt_hx_censored", vptHxCens, alloc);
            d.AddMember("mean_step_ms", meanStepMs, alloc);
            d.AddMember("est_cached_ptxt_mb", cachedPtxtMB, alloc);
            d.AddMember("vmhwm_mb", GetVmHWM_MB(), alloc);
            auto pushVec = [&](const char* k, const std::vector<double>& v) {
                rapidjson::Value a(rapidjson::kArrayType);
                for (double x : v) a.PushBack(x, alloc);
                d.AddMember(rapidjson::Value(k, alloc), a, alloc);
            };
            pushVec("step_times_ms", stepTimesMs);
            pushVec("prec_bits", precBits);
            pushVec("step_max_err", stepMaxErrs);
            pushVec("step_rmse", stepRmses);
            pushVec("dm_nrmse", dmNrmses);
            pushVec("hx_nrmse", hxNrmses);
            rapidjson::StringBuffer sb;
            rapidjson::Writer<rapidjson::StringBuffer> writer(sb);
            d.Accept(writer);
            WriteSummaryJSON(outPath, sb.GetString());
        }
    } else if (mode == "bsgs_3l") {
        if (!model.has_layer3) throw std::runtime_error("bsgs_3l requires a 3-layer weight JSON with layer3.");
        if (levelsRem < 16) {
            std::cerr << "[FAIL] bsgs_3l requires rem >= 16, got rem=" << levelsRem << std::endl;
            return 3;
        }
        auto bd1 = BuildComplexBSGSDiagonalsMatched(model.layer1);
        auto bd2 = BuildComplexBSGSDiagonalsMatched(model.layer2);
        auto bd3 = BuildComplexBSGSDiagonalsMatched(model.layer3);

        Plaintext pt0 = cc->MakeCKKSPackedPlaintext(x0, 1, totalDepth - 1, nullptr, s);
        Ciphertext<DCRTPoly> ct = cc->Encrypt(kp.publicKey, pt0);
        bool hasVptNorm = (!model.dm_rms_norm.empty() && trajIdx < model.dm_rms_norm.size() && trajIdx < model.true_phys.size());
        double threshEval = (stopThresh > 0.0) ? stopThresh : 0.40;
        int32_t vptDmSteps = -1, vptHxSteps = -1;
        std::vector<double> stepPureMs, bootTimesMs, encTimesMs, precBits, stepMaxErrs, stepRmses, dmNrmses, hxNrmses;
        if (hasVptNorm) {
            double dm0 = 0.0, hx0 = 0.0;
            ComputeStepVPTErrors(x0, model.true_phys.at(trajIdx).at(0), model.u_scale, s, model.L,
                                 model.dm_rms_norm.at(trajIdx), model.hx_rms_norm.at(trajIdx), dm0, hx0);
            dmNrmses.push_back(dm0);
            hxNrmses.push_back(hx0);
        }
        uint32_t l1Lvl = 0, l2Lvl = 0, l3Lvl = 0, completedSteps = 0;

        for (uint32_t st = 1; st <= nSteps; ++st) {
            auto prep = PrepareForBoot(cc, ct, totalDepth);
            auto tb0 = Clock::now();
            ct = NormalizeAfterBoot(cc, cc->EvalBootstrap(prep));
            auto tb1 = Clock::now();
            double bMs = std::chrono::duration<double, std::milli>(tb1 - tb0).count();
            bootTimesMs.push_back(bMs);

            double enc1 = 0.0, enc2 = 0.0, enc3 = 0.0;
            auto t0 = Clock::now();
            l1Lvl = ct->GetLevel();
            auto v1 = EvalBSGSLayer(cc, autoKeys, model.layer1, bd1, {ct}, N, enc1);
            l2Lvl = v1[0]->GetLevel();
            auto v2 = EvalBSGSLayer(cc, autoKeys, model.layer2, bd2, v1, N, enc2);
            l3Lvl = v2[0]->GetLevel();
            auto v3 = EvalBSGSLayer(cc, autoKeys, model.layer3, bd3, v2, N, enc3);
            ct = v3[0];
            auto t1 = Clock::now();
            double encTot = enc1 + enc2 + enc3;
            double pureMs = bMs + std::chrono::duration<double, std::milli>(t1 - t0).count() - encTot;
            stepPureMs.push_back(pureMs);
            encTimesMs.push_back(encTot);

            double pb = 0.0;
            auto decOut = DecryptRealPhysical(cc, kp.secretKey, ct, s, nullptr, pb);
            precBits.push_back(pb);
            double errRef = MaxAbsDiff(decOut, model.rollout_norm.at(trajIdx).at(st), s);
            double rmseRef = RmseDiff(decOut, model.rollout_norm.at(trajIdx).at(st), s);
            stepMaxErrs.push_back(errRef);
            stepRmses.push_back(rmseRef);
            completedSteps = st;
            double dmNrmse = 0.0, hxNrmse = 0.0;
            if (hasVptNorm) {
                ComputeStepVPTErrors(decOut, model.true_phys.at(trajIdx).at(st), model.u_scale, s, model.L,
                                     model.dm_rms_norm.at(trajIdx), model.hx_rms_norm.at(trajIdx), dmNrmse, hxNrmse);
                dmNrmses.push_back(dmNrmse);
                hxNrmses.push_back(hxNrmse);
                if (vptDmSteps < 0 && dmNrmse > threshEval) vptDmSteps = static_cast<int32_t>(st);
                if (vptHxSteps < 0 && hxNrmse > threshEval) vptHxSteps = static_cast<int32_t>(st);
            }
            std::cout << "[BSGS_3L Step " << st << "] dt_pure=" << std::fixed << std::setprecision(1) << pureMs
                      << " ms (boot=" << bMs << ", enc=" << encTot << ") | lvl=" << ct->GetLevel()
                      << " | prec=" << std::setprecision(2) << pb << " b"
                      << " | dm=" << std::setprecision(4) << dmNrmse << " hx=" << hxNrmse
                      << " | max_err=" << std::scientific << std::setprecision(3) << errRef
                      << " | rmse=" << rmseRef << " | VmHWM=" << std::fixed << std::setprecision(1) << GetVmHWM_MB() << " MB" << std::endl;
            if (hasVptNorm && stopThresh > 0.0 && vptDmSteps >= 0 && vptHxSteps >= 0) {
                std::cout << "[BSGS_3L] Early stop traj=" << trajIdx << " at step " << st << std::endl;
                break;
            }
        }
        bool vptDmCens = (vptDmSteps < 0);
        bool vptHxCens = (vptHxSteps < 0);
        int32_t vptDmFinal = vptDmCens ? static_cast<int32_t>(completedSteps) : vptDmSteps;
        int32_t vptHxFinal = vptHxCens ? static_cast<int32_t>(completedSteps) : vptHxSteps;
        double vptDmPhys = static_cast<double>(vptDmFinal) * model.dt_sample;
        double vptHxPhys = static_cast<double>(vptHxFinal) * model.dt_sample;
        double meanStepMs = std::accumulate(stepPureMs.begin(), stepPureMs.end(), 0.0) / stepPureMs.size();
        double meanEncMs = std::accumulate(encTimesMs.begin(), encTimesMs.end(), 0.0) / encTimesMs.size();
        double t1 = static_cast<double>(totalDepth + 1 - l1Lvl);
        double t2 = static_cast<double>(totalDepth + 1 - l2Lvl);
        double t3 = static_cast<double>(totalDepth + 1 - l3Lvl);
        double cachedPtxtMB = ((model.layer1.c_out * model.layer1.c_in * s * t1
                              + model.layer2.c_out * model.layer2.c_in * s * t2
                              + model.layer3.c_out * model.layer3.c_in * s * t3) * static_cast<double>(N) * 8.0) / (1024.0 * 1024.0);
        if (!outPath.empty()) {
            rapidjson::Document d;
            d.SetObject();
            auto& alloc = d.GetAllocator();
            d.AddMember("mode", "bsgs_3l", alloc);
            d.AddMember("n_layers", 3, alloc);
            d.AddMember("N", N, alloc);
            d.AddMember("s", s, alloc);
            d.AddMember("total_depth", totalDepth, alloc);
            d.AddMember("boot_depth", bootDepth, alloc);
            d.AddMember("rem_levels", levelsRem, alloc);
            d.AddMember("num_digits", numDigits, alloc);
            d.AddMember("scale_mod", scaleMod, alloc);
            d.AddMember("first_mod", firstMod, alloc);
            d.AddMember("key_dist", rapidjson::Value(keyDistStr.c_str(), alloc), alloc);
            d.AddMember("log2_Q", log2Q, alloc);
            d.AddMember("log2_P", log2P, alloc);
            d.AddMember("log2_QP", log2QP, alloc);
            d.AddMember("traj_idx", trajIdx, alloc);
            d.AddMember("n_steps", nSteps, alloc);
            d.AddMember("completed_steps", completedSteps, alloc);
            d.AddMember("vpt_dm_steps", vptDmFinal, alloc);
            d.AddMember("vpt_hx_steps", vptHxFinal, alloc);
            d.AddMember("vpt_dm_phys", vptDmPhys, alloc);
            d.AddMember("vpt_hx_phys", vptHxPhys, alloc);
            d.AddMember("vpt_dm_censored", vptDmCens, alloc);
            d.AddMember("vpt_hx_censored", vptHxCens, alloc);
            d.AddMember("mean_step_ms", meanStepMs, alloc);
            d.AddMember("mean_encode_ms", meanEncMs, alloc);
            d.AddMember("streaming_step_ms", meanStepMs + meanEncMs, alloc);
            d.AddMember("est_cached_ptxt_mb", cachedPtxtMB, alloc);
            d.AddMember("vmhwm_mb", GetVmHWM_MB(), alloc);
            auto pushVec = [&](const char* k, const std::vector<double>& v) {
                rapidjson::Value a(rapidjson::kArrayType);
                for (double x : v) a.PushBack(x, alloc);
                d.AddMember(rapidjson::Value(k, alloc), a, alloc);
            };
            pushVec("step_times_ms", stepPureMs);
            pushVec("boot_times_ms", bootTimesMs);
            pushVec("enc_times_ms", encTimesMs);
            pushVec("prec_bits", precBits);
            pushVec("step_max_err", stepMaxErrs);
            pushVec("step_rmse", stepRmses);
            pushVec("dm_nrmse", dmNrmses);
            pushVec("hx_nrmse", hxNrmses);
            rapidjson::StringBuffer sb;
            rapidjson::Writer<rapidjson::StringBuffer> writer(sb);
            d.Accept(writer);
            WriteSummaryJSON(outPath, sb.GetString());
        }
    } else if (mode == "bsgs_3l_perlayer") {
        if (!model.has_layer3) throw std::runtime_error("bsgs_3l_perlayer requires a 3-layer weight JSON with layer3.");
        if (levelsRem < 6) {
            std::cerr << "[FAIL] bsgs_3l_perlayer requires rem >= 6, got rem=" << levelsRem << std::endl;
            return 3;
        }
        auto bd1 = BuildComplexBSGSDiagonalsMatched(model.layer1);
        auto bd2 = BuildComplexBSGSDiagonalsMatched(model.layer2);
        auto bd3 = BuildComplexBSGSDiagonalsMatched(model.layer3);

        Plaintext pt0 = cc->MakeCKKSPackedPlaintext(x0, 1, totalDepth - 1, nullptr, s);
        Ciphertext<DCRTPoly> ct = cc->Encrypt(kp.publicKey, pt0);
        bool hasVptNorm = (!model.dm_rms_norm.empty() && trajIdx < model.dm_rms_norm.size() && trajIdx < model.true_phys.size());
        double threshEval = (stopThresh > 0.0) ? stopThresh : 0.40;
        int32_t vptDmSteps = -1, vptHxSteps = -1;
        std::vector<double> stepPureMs, bootTimesMs, encTimesMs, precBits, stepMaxErrs, stepRmses, dmNrmses, hxNrmses;
        if (hasVptNorm) {
            double dm0 = 0.0, hx0 = 0.0;
            ComputeStepVPTErrors(x0, model.true_phys.at(trajIdx).at(0), model.u_scale, s, model.L,
                                 model.dm_rms_norm.at(trajIdx), model.hx_rms_norm.at(trajIdx), dm0, hx0);
            dmNrmses.push_back(dm0);
            hxNrmses.push_back(hx0);
        }
        uint32_t l1Lvl = 0, l2Lvl = 0, l3Lvl = 0, completedSteps = 0;

        for (uint32_t st = 1; st <= nSteps; ++st) {
            double bMsTot = 0.0;
            double enc1 = 0.0, enc2 = 0.0, enc3 = 0.0;
            auto tStep0 = Clock::now();

            // Refresh before Layer 1 (1 ciphertext)
            {
                auto tb0 = Clock::now();
                auto prep = PrepareForBoot(cc, ct, totalDepth);
                ct = NormalizeAfterBoot(cc, cc->EvalBootstrap(prep));
                auto tb1 = Clock::now();
                bMsTot += std::chrono::duration<double, std::milli>(tb1 - tb0).count();
            }
            l1Lvl = ct->GetLevel();
            auto v1 = EvalBSGSLayer(cc, autoKeys, model.layer1, bd1, {ct}, N, enc1);

            // Refresh before Layer 2 (4 intermediate ciphertexts)
            for (size_t c = 0; c < v1.size(); ++c) {
                auto tb0 = Clock::now();
                auto prep = PrepareForBoot(cc, v1[c], totalDepth);
                v1[c] = NormalizeAfterBoot(cc, cc->EvalBootstrap(prep));
                auto tb1 = Clock::now();
                bMsTot += std::chrono::duration<double, std::milli>(tb1 - tb0).count();
            }
            l2Lvl = v1[0]->GetLevel();
            auto v2 = EvalBSGSLayer(cc, autoKeys, model.layer2, bd2, v1, N, enc2);

            // Refresh before Layer 3 (4 intermediate ciphertexts)
            for (size_t c = 0; c < v2.size(); ++c) {
                auto tb0 = Clock::now();
                auto prep = PrepareForBoot(cc, v2[c], totalDepth);
                v2[c] = NormalizeAfterBoot(cc, cc->EvalBootstrap(prep));
                auto tb1 = Clock::now();
                bMsTot += std::chrono::duration<double, std::milli>(tb1 - tb0).count();
            }
            l3Lvl = v2[0]->GetLevel();
            auto v3 = EvalBSGSLayer(cc, autoKeys, model.layer3, bd3, v2, N, enc3);
            ct = v3[0];

            auto tStep1 = Clock::now();
            double encTot = enc1 + enc2 + enc3;
            double wallMs = std::chrono::duration<double, std::milli>(tStep1 - tStep0).count();
            double pureMs = wallMs - encTot;
            bootTimesMs.push_back(bMsTot);
            encTimesMs.push_back(encTot);
            stepPureMs.push_back(pureMs);

            double pb = 0.0;
            auto decOut = DecryptRealPhysical(cc, kp.secretKey, ct, s, nullptr, pb);
            precBits.push_back(pb);
            double errRef = MaxAbsDiff(decOut, model.rollout_norm.at(trajIdx).at(st), s);
            double rmseRef = RmseDiff(decOut, model.rollout_norm.at(trajIdx).at(st), s);
            stepMaxErrs.push_back(errRef);
            stepRmses.push_back(rmseRef);
            completedSteps = st;
            double dmNrmse = 0.0, hxNrmse = 0.0;
            if (hasVptNorm) {
                ComputeStepVPTErrors(decOut, model.true_phys.at(trajIdx).at(st), model.u_scale, s, model.L,
                                     model.dm_rms_norm.at(trajIdx), model.hx_rms_norm.at(trajIdx), dmNrmse, hxNrmse);
                dmNrmses.push_back(dmNrmse);
                hxNrmses.push_back(hxNrmse);
                if (vptDmSteps < 0 && dmNrmse > threshEval) vptDmSteps = static_cast<int32_t>(st);
                if (vptHxSteps < 0 && hxNrmse > threshEval) vptHxSteps = static_cast<int32_t>(st);
            }
            std::cout << "[BSGS_3L_PERLAYER Step " << st << "] dt_stream=" << std::fixed << std::setprecision(1) << wallMs
                      << " ms (pure=" << pureMs << ", boot9x=" << bMsTot << ", enc=" << encTot << ") | lvl=" << ct->GetLevel()
                      << " | prec=" << std::setprecision(2) << pb << " b"
                      << " | dm=" << std::setprecision(4) << dmNrmse << " hx=" << hxNrmse
                      << " | max_err=" << std::scientific << std::setprecision(3) << errRef
                      << " | rmse=" << rmseRef << " | VmHWM=" << std::fixed << std::setprecision(1) << GetVmHWM_MB() << " MB" << std::endl;
            if (hasVptNorm && stopThresh > 0.0 && vptDmSteps >= 0 && vptHxSteps >= 0) {
                std::cout << "[BSGS_3L_PERLAYER] Early stop traj=" << trajIdx << " at step " << st << std::endl;
                break;
            }
        }
        bool vptDmCens = (vptDmSteps < 0);
        bool vptHxCens = (vptHxSteps < 0);
        int32_t vptDmFinal = vptDmCens ? static_cast<int32_t>(completedSteps) : vptDmSteps;
        int32_t vptHxFinal = vptHxCens ? static_cast<int32_t>(completedSteps) : vptHxSteps;
        double vptDmPhys = static_cast<double>(vptDmFinal) * model.dt_sample;
        double vptHxPhys = static_cast<double>(vptHxFinal) * model.dt_sample;
        double meanStepMs = std::accumulate(stepPureMs.begin(), stepPureMs.end(), 0.0) / stepPureMs.size();
        double meanBootMs = std::accumulate(bootTimesMs.begin(), bootTimesMs.end(), 0.0) / bootTimesMs.size();
        double meanEncMs = std::accumulate(encTimesMs.begin(), encTimesMs.end(), 0.0) / encTimesMs.size();
        double t1 = static_cast<double>(totalDepth + 1 - l1Lvl);
        double t2 = static_cast<double>(totalDepth + 1 - l2Lvl);
        double t3 = static_cast<double>(totalDepth + 1 - l3Lvl);
        double cachedPtxtMB = ((model.layer1.c_out * model.layer1.c_in * s * t1
                              + model.layer2.c_out * model.layer2.c_in * s * t2
                              + model.layer3.c_out * model.layer3.c_in * s * t3) * static_cast<double>(N) * 8.0) / (1024.0 * 1024.0);
        if (!outPath.empty()) {
            rapidjson::Document d;
            d.SetObject();
            auto& alloc = d.GetAllocator();
            d.AddMember("mode", "bsgs_3l_perlayer", alloc);
            d.AddMember("n_layers", 3, alloc);
            d.AddMember("boots_per_step", 9, alloc);
            d.AddMember("N", N, alloc);
            d.AddMember("s", s, alloc);
            d.AddMember("total_depth", totalDepth, alloc);
            d.AddMember("boot_depth", bootDepth, alloc);
            d.AddMember("rem_levels", levelsRem, alloc);
            d.AddMember("num_digits", numDigits, alloc);
            d.AddMember("scale_mod", scaleMod, alloc);
            d.AddMember("first_mod", firstMod, alloc);
            d.AddMember("key_dist", rapidjson::Value(keyDistStr.c_str(), alloc), alloc);
            d.AddMember("log2_Q", log2Q, alloc);
            d.AddMember("log2_P", log2P, alloc);
            d.AddMember("log2_QP", log2QP, alloc);
            d.AddMember("traj_idx", trajIdx, alloc);
            d.AddMember("n_steps", nSteps, alloc);
            d.AddMember("completed_steps", completedSteps, alloc);
            d.AddMember("vpt_dm_steps", vptDmFinal, alloc);
            d.AddMember("vpt_hx_steps", vptHxFinal, alloc);
            d.AddMember("vpt_dm_phys", vptDmPhys, alloc);
            d.AddMember("vpt_hx_phys", vptHxPhys, alloc);
            d.AddMember("vpt_dm_censored", vptDmCens, alloc);
            d.AddMember("vpt_hx_censored", vptHxCens, alloc);
            d.AddMember("mean_step_ms", meanStepMs, alloc);
            d.AddMember("mean_boot_ms", meanBootMs, alloc);
            d.AddMember("mean_encode_ms", meanEncMs, alloc);
            d.AddMember("streaming_step_ms", meanStepMs + meanEncMs, alloc);
            d.AddMember("est_cached_ptxt_mb", cachedPtxtMB, alloc);
            d.AddMember("vmhwm_mb", GetVmHWM_MB(), alloc);
            auto pushVec = [&](const char* k, const std::vector<double>& v) {
                rapidjson::Value a(rapidjson::kArrayType);
                for (double x : v) a.PushBack(x, alloc);
                d.AddMember(rapidjson::Value(k, alloc), a, alloc);
            };
            pushVec("step_times_ms", stepPureMs);
            pushVec("boot_times_ms", bootTimesMs);
            pushVec("enc_times_ms", encTimesMs);
            pushVec("prec_bits", precBits);
            pushVec("step_max_err", stepMaxErrs);
            pushVec("step_rmse", stepRmses);
            pushVec("dm_nrmse", dmNrmses);
            pushVec("hx_nrmse", hxNrmses);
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
