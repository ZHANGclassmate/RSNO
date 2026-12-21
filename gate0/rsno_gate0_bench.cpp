#include "openfhe.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace lbcrypto;

static constexpr double kPi = 3.14159265358979323846;

void PrintMem(const std::string& tag) {
    std::ifstream ifs("/proc/self/status");
    std::string line, rss = "?", hwm = "?";
    while (std::getline(ifs, line)) {
        if (line.rfind("VmRSS:", 0) == 0) {
            std::istringstream iss(line.substr(6));
            std::string val, unit;
            iss >> val >> unit;
            rss = val + " " + unit;
        } else if (line.rfind("VmHWM:", 0) == 0) {
            std::istringstream iss(line.substr(6));
            std::string val, unit;
            iss >> val >> unit;
            hwm = val + " " + unit;
        }
    }
    std::cout << "[MEM | " << tag << "] VmRSS = " << rss << ", VmHWM = " << hwm << "\n"
              << std::flush;
}

struct Config {
    bool ring15 = false;
    int digits = -1;
    int scale = -1;
    int first = -1;
    int rem = -1;
    uint32_t lb0 = 3;
    uint32_t lb1 = 3;
    uint32_t slots = 256;
    uint32_t kmax = 24;
    uint32_t trials = 8;
    std::string mode = "all";
    int bsgsLevel = -1;
};

Config ParseArgs(int argc, char** argv) {
    Config cfg;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto nextInt = [&](int& target) {
            if (i + 1 < argc) {
                target = std::stoi(argv[++i]);
            } else {
                std::cerr << "Missing value for " << arg << "\n";
                std::exit(1);
            }
        };
        if (arg == "--ring15") {
            cfg.ring15 = true;
        } else if (arg == "--digits") {
            nextInt(cfg.digits);
        } else if (arg == "--scale") {
            nextInt(cfg.scale);
        } else if (arg == "--first") {
            nextInt(cfg.first);
        } else if (arg == "--rem") {
            nextInt(cfg.rem);
        } else if (arg == "--lb") {
            int b0 = 0, b1 = 0;
            nextInt(b0);
            nextInt(b1);
            cfg.lb0 = static_cast<uint32_t>(b0);
            cfg.lb1 = static_cast<uint32_t>(b1);
        } else if (arg == "--slots") {
            int v = 0;
            nextInt(v);
            cfg.slots = static_cast<uint32_t>(v);
        } else if (arg == "--kmax") {
            int v = 0;
            nextInt(v);
            cfg.kmax = static_cast<uint32_t>(v);
        } else if (arg == "--trials") {
            int v = 0;
            nextInt(v);
            cfg.trials = static_cast<uint32_t>(v);
        } else if (arg == "--mode") {
            if (i + 1 < argc) {
                cfg.mode = argv[++i];
            } else {
                std::cerr << "Missing value for --mode\n";
                std::exit(1);
            }
        } else if (arg == "--bsgs-level") {
            nextInt(cfg.bsgsLevel);
        } else {
            std::cerr << "Unknown option: " << arg << "\n";
            std::exit(1);
        }
    }
    if (cfg.digits < 0) cfg.digits = cfg.ring15 ? 5 : 3;
    if (cfg.scale < 0)  cfg.scale  = cfg.ring15 ? 35 : 48;
    if (cfg.first < 0)  cfg.first  = cfg.ring15 ? 48 : 49;
    if (cfg.rem < 0)    cfg.rem    = cfg.ring15 ? 5 : 5;
    return cfg;
}

struct GaloisMap {
    uint32_t s;
    std::vector<uint32_t> p_l;     // 5^l mod 4s
    std::vector<uint32_t> j_of_l;  // physical index j in [0, s-1]
    std::vector<double> sign_of_l; // (-1)^j: +1 if p_l < 2s (even j), -1 if p_l > 2s (odd j)
};

GaloisMap BuildSparseGaloisMap(uint32_t s) {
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

// Reference DCT-II coefficients: m_k = (1/s) * sum_j u_j cos(pi*(2j+1)*k/(2s))
std::vector<double> DirectDCT2(const std::vector<double>& u) {
    const size_t s = u.size();
    std::vector<double> m(s, 0.0);
    for (size_t k = 0; k < s; ++k) {
        double acc = 0.0;
        for (size_t j = 0; j < s; ++j) {
            acc += u[j] * std::cos(kPi * (2.0 * j + 1.0) * k / (2.0 * s));
        }
        m[k] = acc / static_cast<double>(s);
    }
    return m;
}

void PrintSecurityAudit(const CryptoContext<DCRTPoly>& cc, const Config& cfg,
                        uint32_t remLevels, uint32_t postLevel, double bitPrec) {
    const auto cryptoParams =
        std::dynamic_pointer_cast<CryptoParametersCKKSRNS>(cc->GetCryptoParameters());
    const uint32_t N = cc->GetRingDimension();
    const auto elemParams = cryptoParams->GetElementParams();
    const auto paramsP = cryptoParams->GetParamsP();

    double logQ = 0.0, logP = 0.0;
    for (const auto& qi : elemParams->GetParams()) {
        logQ += std::log2(qi->GetModulus().ConvertToDouble());
    }
    if (paramsP) {
        for (const auto& pj : paramsP->GetParams()) {
            logP += std::log2(pj->GetModulus().ConvertToDouble());
        }
    }
    const double logQP = logQ + logP;
    const double refLimit = (N == 32768) ? 868.0 : ((N == 65536) ? 1747.0 : -1.0);

    std::cout << "\n========== 6-Item Security & Precision Audit ==========\n"
              << std::fixed << std::setprecision(2)
              << "  Ring Dimension N          : " << N << " (2^" << static_cast<int>(std::log2(N)) << ")\n"
              << "  Active Sparse Slots s     : " << cfg.slots << "\n"
              << "  levelBudget               : {" << cfg.lb0 << ", " << cfg.lb1 << "}\n"
              << "  Params (digits/scale/1st) : " << cfg.digits << " / " << cfg.scale << " / " << cfg.first << "\n"
              << "  SecretKeyDist             : UNIFORM_TERNARY (sigma=3.19)\n"
              << "  log2(Q)                   : " << logQ << " bits\n"
              << "  log2(P)                   : " << logP << " bits\n"
              << "  log2(QP)                  : " << logQP << " bits"
              << " (128-bit Rev. Table 5.2 Limit: " << refLimit << " bits -> "
              << ((refLimit > 0 && logQP <= refLimit) ? "PASS" : "EXCEEDS_LIMIT!") << ")\n"
              << "  Post-Bootstrap Level      : " << postLevel << "\n"
              << "  Remaining Levels Post-BTS : " << remLevels << "\n"
              << "  Empirical Bit Precision   : " << bitPrec << " bits\n"
              << "=======================================================\n"
              << std::flush;
}

// Precompute cyclic diagonals of an s x s complex matrix M for Halevi-Shoup BSGS
struct BSGSPlaintextMatrix {
    uint32_t s, n1, n2;
    std::vector<Plaintext> diagPtxts;
};

BSGSPlaintextMatrix PrecomputeBSGSComplexMatrix(
    const CryptoContext<DCRTPoly>& cc,
    const std::vector<std::vector<std::complex<double>>>& M,
    uint32_t n1, uint32_t n2, uint32_t level) {
    BSGSPlaintextMatrix mat;
    mat.s = n1 * n2;
    mat.n1 = n1;
    mat.n2 = n2;
    mat.diagPtxts.resize(mat.s);

    for (uint32_t g = 0; g < n2; ++g) {
        const uint32_t shift = g * n1;
        for (uint32_t b = 0; b < n1; ++b) {
            const uint32_t r = shift + b;
            std::vector<std::complex<double>> diag(mat.s);
            for (uint32_t l = 0; l < mat.s; ++l) {
                const uint32_t idx = (l + mat.s - shift) % mat.s;
                const uint32_t col = (idx + r) % mat.s;
                diag[l] = M[idx][col];
            }
            mat.diagPtxts[r] = cc->MakeCKKSPackedPlaintext(diag, 1, level, nullptr, mat.s);
        }
    }
    return mat;
}

Ciphertext<DCRTPoly> EvalHoistedBSGS(const CryptoContext<DCRTPoly>& cc,
                                     const Ciphertext<DCRTPoly>& ct,
                                     const BSGSPlaintextMatrix& mat) {
    const uint32_t M_cycl = 2 * cc->GetRingDimension();
    auto precomp = cc->EvalFastRotationPrecompute(ct);

    std::vector<Ciphertext<DCRTPoly>> baby(mat.n1);
    baby[0] = ct;
    for (uint32_t b = 1; b < mat.n1; ++b) {
        baby[b] = cc->EvalFastRotation(ct, static_cast<int32_t>(b), M_cycl, precomp);
    }

    Ciphertext<DCRTPoly> total;
    for (uint32_t g = 0; g < mat.n2; ++g) {
        Ciphertext<DCRTPoly> inner = cc->EvalMult(baby[0], mat.diagPtxts[g * mat.n1]);
        for (uint32_t b = 1; b < mat.n1; ++b) {
            cc->EvalAddInPlace(inner, cc->EvalMult(baby[b], mat.diagPtxts[g * mat.n1 + b]));
        }
        if (g > 0) {
            inner = cc->EvalRotate(inner, static_cast<int32_t>(g * mat.n1));
        }
        if (g == 0) total = inner;
        else cc->EvalAddInPlace(total, inner);
    }
    cc->RescaleInPlace(total);
    return total;
}

int main(int argc, char** argv) {
    try {
        Config cfg = ParseArgs(argc, argv);
        const uint32_t s = cfg.slots;
        const uint32_t k_max = cfg.kmax;
        const bool doBoot = (cfg.mode == "boot" || cfg.mode == "all");
        const bool doBsgs = (cfg.mode == "bsgs" || cfg.mode == "all");

        CCParams<CryptoContextCKKSRNS> params;
        params.SetSecretKeyDist(UNIFORM_TERNARY);
        params.SetSecurityLevel(HEStd_128_classic);
        params.SetCKKSDataType(COMPLEX);
        params.SetBatchSize(s);
        params.SetScalingTechnique(FLEXIBLEAUTO);

        std::vector<uint32_t> levelBudget = {cfg.lb0, cfg.lb1};
        std::vector<uint32_t> bsgsDim = {0, 0};

        params.SetRingDim(cfg.ring15 ? 32768 : 65536);
        params.SetScalingModSize(static_cast<uint32_t>(cfg.scale));
        params.SetFirstModSize(static_cast<uint32_t>(cfg.first));
        params.SetNumLargeDigits(static_cast<uint32_t>(cfg.digits));

        uint32_t levelsAfterBootstrap = static_cast<uint32_t>(cfg.rem);
        uint32_t bootDepth = FHECKKSRNS::GetBootstrapDepth(levelBudget, UNIFORM_TERNARY);
        uint32_t totalDepth = levelsAfterBootstrap + bootDepth;
        params.SetMultiplicativeDepth(totalDepth);

        std::cout << "[Startup] mode=" << cfg.mode
                  << ", ringDim=" << (cfg.ring15 ? 32768 : 65536)
                  << ", slots=" << s
                  << ", levelBudget={" << cfg.lb0 << "," << cfg.lb1 << "}"
                  << ", bootDepth=" << bootDepth
                  << ", levelsAfterBootstrap=" << levelsAfterBootstrap
                  << ", totalDepth=" << totalDepth
                  << ", digits=" << cfg.digits
                  << ", scale=" << cfg.scale
                  << ", first=" << cfg.first << "\n"
                  << std::flush;

        CryptoContext<DCRTPoly> cc = GenCryptoContext(params);
        cc->Enable(PKE);
        cc->Enable(KEYSWITCH);
        cc->Enable(LEVELEDSHE);
        cc->Enable(ADVANCEDSHE);
        cc->Enable(FHE);
        PrintMem("After GenCryptoContext");

        auto keyPair = cc->KeyGen();
        cc->EvalMultKeyGen(keyPair.secretKey);
        const uint32_t ringDim = cc->GetRingDimension();
        cc->EvalAutomorphismKeyGen(keyPair.secretKey, {2 * ringDim - 1});

        if (doBoot) {
            cc->EvalBootstrapSetup(levelBudget, bsgsDim, s);
            PrintMem("After EvalBootstrapSetup");
            cc->EvalBootstrapKeyGen(keyPair.secretKey, s);
            PrintMem("After EvalBootstrapKeyGen");
        }

        const auto gm = BuildSparseGaloisMap(s);
        const auto& autoKeys = CryptoContextImpl<DCRTPoly>::GetEvalAutomorphismKeyMap(
            keyPair.publicKey->GetKeyTag());

        auto meanVec = [](const std::vector<double>& v) {
            return std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
        };
        auto stdVec = [&](const std::vector<double>& v, double mu) {
            double acc = 0.0;
            for (double x : v) acc += (x - mu) * (x - mu);
            return std::sqrt(acc / static_cast<double>(v.size()));
        };

        std::mt19937_64 rng(2026);
        std::normal_distribution<double> normalDist(0.0, 1.0);

        double meanBootMs = 0.0;
        Ciphertext<DCRTPoly> lastBootCt;
        std::vector<double> lastInputPhys(s, 0.0);

        if (doBoot) {
            // =================================================================
            // TEST 1: Scheme B Real-Ciphertext Check (COMPLEX mode)
            // =================================================================
            std::cout << "\n=== TEST 1: Scheme B Real-Ciphertext Check (COMPLEX mode) ===\n"
                      << std::flush;
            auto run_scheme_b_check = [&](const std::string& name, const std::vector<double>& u_in) {
                auto m = DirectDCT2(u_in);
                std::vector<double> c(s, 0.0);
                for (uint32_t k = 0; k <= k_max; ++k) c[k] = m[k];

                std::vector<std::complex<double>> w_slots(s, {0.0, 0.0});
                for (uint32_t l = 0; l < s; ++l) {
                    std::complex<double> acc(0.5 * c[0], 0.0);
                    for (uint32_t k = 1; k <= k_max; ++k) {
                        double ang = kPi * static_cast<double>((gm.p_l[l] * k) % (4 * s)) / (2.0 * s);
                        acc += c[k] * std::complex<double>(std::cos(ang), std::sin(ang));
                    }
                    w_slots[l] = acc;
                }

                auto ptxtW = cc->MakeCKKSPackedPlaintext(w_slots, 1, 0, nullptr, s);
                auto ctW = cc->Encrypt(keyPair.publicKey, ptxtW);

                auto ctWConj = cc->EvalAutomorphism(ctW, 2 * ringDim - 1, autoKeys);
                auto ctEven = cc->EvalAdd(ctW, ctWConj);

                auto ctOddRaw = cc->EvalSub(ctW, ctWConj);
                std::vector<std::complex<double>> maskVec(s);
                for (uint32_t l = 0; l < s; ++l) {
                    maskVec[l] = std::complex<double>(0.0, -gm.sign_of_l[l]);
                }
                auto ptxtMask = cc->MakeCKKSPackedPlaintext(maskVec, 1, ctOddRaw->GetLevel(), nullptr, s);
                auto ctOdd = cc->EvalMult(ctOddRaw, ptxtMask);
                cc->RescaleInPlace(ctOdd);

                Plaintext decEven, decOdd;
                cc->Decrypt(keyPair.secretKey, ctEven, &decEven);
                cc->Decrypt(keyPair.secretKey, ctOdd, &decOdd);
                decEven->SetLength(s);
                decOdd->SetLength(s);
                auto evSlots = decEven->GetCKKSPackedValue();
                auto odSlots = decOdd->GetCKKSPackedValue();

                double maxEvenErr = 0.0, maxOddErr = 0.0, maxImagLeak = 0.0;
                for (uint32_t l = 0; l < s; ++l) {
                    uint32_t j = gm.j_of_l[l];
                    double refEven = c[0], refOdd = 0.0;
                    for (uint32_t k = 1; k <= k_max; ++k) {
                        double th = kPi * (2.0 * j + 1.0) * k / (2.0 * s);
                        refEven += 2.0 * c[k] * std::cos(th);
                        refOdd  += 2.0 * c[k] * std::sin(th);
                    }
                    maxEvenErr = std::max(maxEvenErr, std::abs(evSlots[l].real() - refEven));
                    maxOddErr  = std::max(maxOddErr,  std::abs(odSlots[l].real() - refOdd));
                    maxImagLeak = std::max({maxImagLeak, std::abs(evSlots[l].imag()), std::abs(odSlots[l].imag())});
                }
                std::cout << "  [" << std::left << std::setw(24) << name << "] "
                          << std::scientific << std::setprecision(3)
                          << "Even err = " << maxEvenErr
                          << ", Odd err = " << maxOddErr
                          << ", Imag leak = " << maxImagLeak << "\n" << std::flush;
            };

            std::vector<double> u_dc(s, 1.0), u_cos(s), u_sin(s), u_rand(s, 0.0);
            for (uint32_t j = 0; j < s; ++j) {
                double th = kPi * (2.0 * j + 1.0) * 5.0 / (2.0 * s);
                u_cos[j] = std::cos(th);
                u_sin[j] = std::sin(th);
            }
            std::vector<double> randModes(k_max + 1, 0.0);
            for (uint32_t k = 0; k <= k_max; ++k) {
                randModes[k] = normalDist(rng) / (1.0 + 0.2 * k);
            }
            for (uint32_t j = 0; j < s; ++j) {
                double val = randModes[0];
                for (uint32_t k = 1; k <= k_max; ++k) {
                    val += randModes[k] * std::cos(kPi * (2.0 * j + 1.0) * k / (2.0 * s));
                }
                u_rand[j] = val;
            }

            run_scheme_b_check("DC (k=0)", u_dc);
            run_scheme_b_check("Pure Cosine (k=5)", u_cos);
            run_scheme_b_check("Pure Sine (k=5)", u_sin);
            run_scheme_b_check("Random Multi-Mode", u_rand);
            PrintMem("After TEST 1");

            // =================================================================
            // TEST 2: Stock Sparse EvalBootstrap Security Audit & Noise PSD
            // =================================================================
            std::cout << "\n=== TEST 2: Stock Sparse EvalBootstrap Noise & PSD (" << cfg.trials << " trials) ===\n"
                      << std::flush;
            std::vector<double> bootTimesMs;
            std::vector<double> allErrMean, allErrRms, allRelRms, allErrMax, allErrQ95, allInputMax;
            std::vector<double> meanSpecPower(s, 0.0);
            uint32_t remLevels = 0, postLevel = 0;

            for (uint32_t tr = 0; tr < cfg.trials; ++tr) {
                std::vector<double> u_tr(s, 0.0);
                std::vector<double> mk(k_max + 1);
                for (uint32_t k = 0; k <= k_max; ++k) mk[k] = normalDist(rng);
                for (uint32_t j = 0; j < s; ++j) {
                    double v = mk[0];
                    for (uint32_t k = 1; k <= k_max; ++k) {
                        v += mk[k] * std::cos(kPi * (2.0 * j + 1.0) * k / (2.0 * s));
                    }
                    u_tr[j] = v;
                }
                double norm2 = 0.0;
                for (double v : u_tr) norm2 += v * v;
                double rms = std::sqrt(norm2 / static_cast<double>(s));
                double maxAbsU = 0.0;
                for (double& v : u_tr) {
                    v /= rms;
                    maxAbsU = std::max(maxAbsU, std::abs(v));
                }
                allInputMax.push_back(maxAbsU);

                std::vector<std::complex<double>> x_slots(s);
                for (uint32_t l = 0; l < s; ++l) {
                    x_slots[l] = std::complex<double>(u_tr[gm.j_of_l[l]], 0.0);
                }

                auto ptxtDep = cc->MakeCKKSPackedPlaintext(x_slots, 1, totalDepth - 1, nullptr, s);
                auto ctDep = cc->Encrypt(keyPair.publicKey, ptxtDep);

                auto t0 = std::chrono::steady_clock::now();
                auto ctRef = cc->EvalBootstrap(ctDep);
                auto t1 = std::chrono::steady_clock::now();
                double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                bootTimesMs.push_back(ms);
                postLevel = ctRef->GetLevel();
                remLevels = totalDepth - postLevel;
                lastBootCt = ctRef;
                lastInputPhys = u_tr;

                Plaintext decBoot;
                cc->Decrypt(keyPair.secretKey, ctRef, &decBoot);
                decBoot->SetLength(s);
                auto bootVals = decBoot->GetCKKSPackedValue();

                std::vector<double> errPhys(s, 0.0), absErr(s, 0.0);
                double sumErr = 0.0, sumSq = 0.0, maxE = 0.0;
                for (uint32_t l = 0; l < s; ++l) {
                    uint32_t j = gm.j_of_l[l];
                    double e = bootVals[l].real() - u_tr[j];
                    errPhys[j] = e;
                    double ae = std::abs(e);
                    absErr[j] = ae;
                    sumErr += e;
                    sumSq += e * e;
                    maxE = std::max(maxE, std::abs(bootVals[l] - x_slots[l]));
                }
                std::sort(absErr.begin(), absErr.end());
                size_t idx95 = static_cast<size_t>(std::floor(0.95 * (s - 1)));

                double rmsErr = std::sqrt(sumSq / static_cast<double>(s));
                allErrMean.push_back(sumErr / static_cast<double>(s));
                allErrRms.push_back(rmsErr);
                allRelRms.push_back(rmsErr / 1.0);
                allErrMax.push_back(maxE);
                allErrQ95.push_back(absErr[idx95]);

                auto errDCT = DirectDCT2(errPhys);
                for (uint32_t k = 0; k < s; ++k) {
                    meanSpecPower[k] += errDCT[k] * errDCT[k];
                }
            }

            meanBootMs = meanVec(bootTimesMs);
            double stdBootMs  = stdVec(bootTimesMs, meanBootMs);
            double meanMaxErr = meanVec(allErrMax);
            double bitPrec    = -std::log2(std::max(meanMaxErr, 1e-16));

            for (uint32_t k = 0; k < s; ++k) meanSpecPower[k] /= static_cast<double>(cfg.trials);

            double dcPow = meanSpecPower[0];
            double lowPow = 0.0, midPow = 0.0, highPow = 0.0;
            for (uint32_t k = 1; k <= k_max; ++k) lowPow += meanSpecPower[k];
            lowPow /= static_cast<double>(k_max);
            for (uint32_t k = k_max + 1; k <= s / 2; ++k) midPow += meanSpecPower[k];
            midPow /= static_cast<double>(s / 2 - k_max);
            for (uint32_t k = s / 2 + 1; k < s; ++k) highPow += meanSpecPower[k];
            highPow /= static_cast<double>(s - 1 - s / 2);

            PrintSecurityAudit(cc, cfg, remLevels, postLevel, bitPrec);

            std::cout << std::fixed << std::setprecision(2)
                      << "  EvalBootstrap Wall-Clock : " << meanBootMs << " +/- " << stdBootMs << " ms\n"
                      << std::scientific << std::setprecision(3)
                      << "  Input Max |u| (mean)     : " << meanVec(allInputMax) << "\n"
                      << "  Spatial Mean Bias        : " << meanVec(allErrMean) << "\n"
                      << "  Spatial RMS Error        : " << meanVec(allErrRms) << "\n"
                      << "  Relative RMS Error       : " << meanVec(allRelRms) << "\n"
                      << "  Spatial L-inf Max Error  : " << meanMaxErr << "\n"
                      << "  Spatial 95% |e_j| Quant. : " << meanVec(allErrQ95) << "\n"
                      << "  DCT-II Error PSD (E[e_k^2]):\n"
                      << "    DC  (k=0)              : " << dcPow << "\n"
                      << "    Low (1..k_max)         : " << lowPow << " (ratio to mid: "
                      << std::fixed << std::setprecision(2) << (lowPow / midPow) << "x)\n"
                      << std::scientific << std::setprecision(3)
                      << "    Mid (k_max+1..s/2)     : " << midPow << "\n"
                      << "    High (s/2+1..s-1)      : " << highPow << " (ratio to mid: "
                      << std::fixed << std::setprecision(2) << (highPow / midPow) << "x)\n"
                      << std::flush;
            PrintMem("After TEST 2");
        }

        if (doBsgs) {
            // =================================================================
            // TEST 3: Strongest Baseline — 1-Way Offline-Fused Complex BSGS
            // =================================================================
            uint32_t log2s = 0;
            while ((1u << log2s) < s) ++log2s;
            const uint32_t n1 = 1u << (log2s / 2);
            const uint32_t n2 = s / n1;

            std::vector<int32_t> bsgsRots;
            for (uint32_t b = 1; b < n1; ++b) bsgsRots.push_back(static_cast<int32_t>(b));
            for (uint32_t g = 1; g < n2; ++g) bsgsRots.push_back(static_cast<int32_t>(g * n1));
            cc->EvalRotateKeyGen(keyPair.secretKey, bsgsRots);
            PrintMem("After BSGS KeyGen");

            if (!doBoot) {
                uint32_t targetLvl = (cfg.bsgsLevel >= 0)
                                         ? static_cast<uint32_t>(cfg.bsgsLevel)
                                         : (totalDepth - (levelsAfterBootstrap + 1));
                std::vector<double> u_tr(s, 0.0);
                std::vector<double> mk(k_max + 1);
                for (uint32_t k = 0; k <= k_max; ++k) mk[k] = normalDist(rng);
                for (uint32_t j = 0; j < s; ++j) {
                    double v = mk[0];
                    for (uint32_t k = 1; k <= k_max; ++k) {
                        v += mk[k] * std::cos(kPi * (2.0 * j + 1.0) * k / (2.0 * s));
                    }
                    u_tr[j] = v;
                }
                double norm2 = 0.0;
                for (double v : u_tr) norm2 += v * v;
                double rms = std::sqrt(norm2 / static_cast<double>(s));
                for (double& v : u_tr) v /= rms;
                lastInputPhys = u_tr;

                std::vector<std::complex<double>> x_slots(s);
                for (uint32_t l = 0; l < s; ++l) {
                    x_slots[l] = std::complex<double>(u_tr[gm.j_of_l[l]], 0.0);
                }
                auto ptxt = cc->MakeCKKSPackedPlaintext(x_slots, 1, targetLvl, nullptr, s);
                lastBootCt = cc->Encrypt(keyPair.publicKey, ptxt);
            }

            std::cout << "\n=== TEST 3: 1-Way Offline-Fused Complex BSGS Baseline (s=" << s
                      << ", n1=" << n1 << ", n2=" << n2
                      << ", level=" << lastBootCt->GetLevel() << ") ===\n"
                      << std::flush;

            std::vector<double> R(k_max + 1);
            for (uint32_t k = 0; k <= k_max; ++k) R[k] = normalDist(rng);

            std::vector<std::vector<std::complex<double>>> M_fused(
                s, std::vector<std::complex<double>>(s, {0.0, 0.0}));
            for (uint32_t l = 0; l < s; ++l) {
                uint32_t j = gm.j_of_l[l];
                for (uint32_t lp = 0; lp < s; ++lp) {
                    uint32_t jp = gm.j_of_l[lp];
                    std::complex<double> val(0.5 * R[0] / static_cast<double>(s), 0.0);
                    for (uint32_t k = 1; k <= k_max; ++k) {
                        double th_out = kPi * (2.0 * j + 1.0) * k / (2.0 * s);
                        double th_in  = kPi * (2.0 * jp + 1.0) * k / (2.0 * s);
                        double cos_in = std::cos(th_in);
                        val += (R[k] * cos_in / static_cast<double>(s)) *
                               std::complex<double>(std::cos(th_out), std::sin(th_out));
                    }
                    M_fused[l][lp] = val;
                }
            }

            auto bsgsFused = PrecomputeBSGSComplexMatrix(cc, M_fused, n1, n2, lastBootCt->GetLevel());
            size_t limbsPerPt = bsgsFused.diagPtxts[0]->GetElement<DCRTPoly>().GetNumOfElements();
            double mbPerPair = static_cast<double>(s) * limbsPerPt * ringDim * sizeof(uint64_t) / (1024.0 * 1024.0);

            std::vector<double> bsgsTimesMs;
            Ciphertext<DCRTPoly> ctEvenBSGS, ctOddRawBSGS;
            for (int r = 0; r < 3; ++r) {
                auto t2 = std::chrono::steady_clock::now();
                auto ctW = EvalHoistedBSGS(cc, lastBootCt, bsgsFused);
                auto ctWConj = cc->EvalAutomorphism(ctW, 2 * ringDim - 1, autoKeys);
                ctEvenBSGS = cc->EvalAdd(ctW, ctWConj);
                ctOddRawBSGS = cc->EvalSub(ctW, ctWConj);
                auto t3 = std::chrono::steady_clock::now();
                bsgsTimesMs.push_back(std::chrono::duration<double, std::milli>(t3 - t2).count());
            }
            double msBSGS1Way = meanVec(bsgsTimesMs);

            auto m_ref = DirectDCT2(lastInputPhys);
            Plaintext decEvBSGS, decOdBSGS;
            cc->Decrypt(keyPair.secretKey, ctEvenBSGS, &decEvBSGS);
            cc->Decrypt(keyPair.secretKey, ctOddRawBSGS, &decOdBSGS);
            decEvBSGS->SetLength(s);
            decOdBSGS->SetLength(s);
            auto evB = decEvBSGS->GetCKKSPackedValue();
            auto odB = decOdBSGS->GetCKKSPackedValue();

            double maxBsgsEvenErr = 0.0, maxBsgsOddErr = 0.0;
            for (uint32_t l = 0; l < s; ++l) {
                uint32_t j = gm.j_of_l[l];
                double refEv = R[0] * m_ref[0], refOd = 0.0;
                for (uint32_t k = 1; k <= k_max; ++k) {
                    double th = kPi * (2.0 * j + 1.0) * k / (2.0 * s);
                    refEv += 2.0 * R[k] * m_ref[k] * std::cos(th);
                    refOd += 2.0 * R[k] * m_ref[k] * std::sin(th);
                }
                maxBsgsEvenErr = std::max(maxBsgsEvenErr, std::abs(evB[l].real() - refEv));
                maxBsgsOddErr  = std::max(maxBsgsOddErr,  std::abs(odB[l].imag() - refOd));
            }

            std::cout << std::scientific << std::setprecision(3)
                      << "  1-Way Fused BSGS Correctness (vs input field): Even err = "
                      << maxBsgsEvenErr << ", Odd err = " << maxBsgsOddErr << "\n"
                      << std::fixed << std::setprecision(2);
            if (doBoot) {
                std::cout << "  Stock Sparse EvalBootstrap (1 ch)     : " << meanBootMs << " ms\n"
                          << "  1-Way Offline-Fused Complex BSGS (1L) : " << msBSGS1Way << " ms (ratio to boot: "
                          << (msBSGS1Way / meanBootMs) << "x)\n";
            } else {
                std::cout << "  1-Way Offline-Fused Complex BSGS (1L) : " << msBSGS1Way << " ms\n";
            }
            std::cout << "  2-Way BSGS Reference (2*1Way, 2L)     : " << (2.0 * msBSGS1Way) << " ms\n"
                      << "  BSGS Plaintext NTT Memory (1 ch pair) : " << mbPerPair << " MB (" << limbsPerPt << " limbs @ level "
                      << lastBootCt->GetLevel() << ")\n"
                      << "  BSGS Plaintext NTT Memory (C_spec=4)  : " << (16.0 * mbPerPair) << " MB\n"
                      << "  BSGS Plaintext NTT Memory (C_spec=8)  : " << (64.0 * mbPerPair) << " MB\n"
                      << "======================================================================\n"
                      << std::flush;
            PrintMem("After TEST 3");
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "\n[EXCEPTION] " << e.what() << "\n" << std::flush;
        return 1;
    }
}
