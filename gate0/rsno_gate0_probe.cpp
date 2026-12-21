#include "openfhe.h"
#include "scheme/ckksrns/ckksrns-fhe.h"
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
    uint32_t lb0 = 3;
    uint32_t lb1 = 3;
    uint32_t digits = 5;
    uint32_t scale = 54;
    uint32_t first = 55;
    uint32_t rem = 4;
    uint32_t slots = 256;
    uint32_t kmax = 24;
    bool skipProbe0 = false;
};

Config ParseArgs(int argc, char** argv) {
    Config cfg;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto nextU32 = [&](uint32_t& target) {
            if (i + 1 < argc) {
                target = static_cast<uint32_t>(std::stoul(argv[++i]));
            } else {
                std::cerr << "Missing value for " << arg << "\n";
                std::exit(1);
            }
        };
        if (arg == "--lb") {
            nextU32(cfg.lb0);
            nextU32(cfg.lb1);
        } else if (arg == "--digits") {
            nextU32(cfg.digits);
        } else if (arg == "--scale") {
            nextU32(cfg.scale);
        } else if (arg == "--first") {
            nextU32(cfg.first);
        } else if (arg == "--rem") {
            nextU32(cfg.rem);
        } else if (arg == "--slots") {
            nextU32(cfg.slots);
        } else if (arg == "--kmax") {
            nextU32(cfg.kmax);
        } else if (arg == "--skip-probe0") {
            cfg.skipProbe0 = true;
        } else {
            std::cerr << "Unknown option: " << arg << "\n";
            std::exit(1);
        }
    }
    return cfg;
}

uint32_t BitReverse(uint32_t x, uint32_t bits) {
    uint32_t r = 0;
    for (uint32_t i = 0; i < bits; ++i) {
        r = (r << 1) | (x & 1u);
        x >>= 1;
    }
    return r;
}

struct GaloisMap {
    uint32_t s;
    std::vector<uint32_t> p_l;
    std::vector<uint32_t> j_of_l;
    std::vector<double> sign_of_l;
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

int main(int argc, char** argv) {
    try {
        Config cfg = ParseArgs(argc, argv);
        const uint32_t s = cfg.slots;
        const uint32_t k_max = cfg.kmax;
        uint32_t log2s = 0;
        while ((1u << log2s) < s) ++log2s;

        CCParams<CryptoContextCKKSRNS> params;
        params.SetSecretKeyDist(UNIFORM_TERNARY);
        params.SetSecurityLevel(HEStd_128_classic);
        params.SetCKKSDataType(COMPLEX);
        params.SetBatchSize(s);
        params.SetScalingTechnique(FLEXIBLEAUTO);
        params.SetRingDim(65536);
        params.SetScalingModSize(cfg.scale);
        params.SetFirstModSize(cfg.first);
        params.SetNumLargeDigits(cfg.digits);

        std::vector<uint32_t> levelBudget = {cfg.lb0, cfg.lb1};
        std::vector<uint32_t> bsgsDim = {0, 0};
        uint32_t bootDepth = FHECKKSRNS::GetBootstrapDepth(levelBudget, UNIFORM_TERNARY);
        uint32_t totalDepth = cfg.rem + bootDepth;
        params.SetMultiplicativeDepth(totalDepth);

        std::cout << "[Probe Startup] ringDim=65536, slots=" << s
                  << ", lb={" << cfg.lb0 << "," << cfg.lb1 << "}"
                  << ", bootDepth=" << bootDepth
                  << ", totalDepth=" << totalDepth
                  << ", digits=" << cfg.digits
                  << ", scale=" << cfg.scale
                  << ", first=" << cfg.first << "\n" << std::flush;

        CryptoContext<DCRTPoly> cc = GenCryptoContext(params);
        cc->Enable(PKE);
        cc->Enable(KEYSWITCH);
        cc->Enable(LEVELEDSHE);
        cc->Enable(ADVANCEDSHE);
        cc->Enable(FHE);

        cc->EvalBootstrapSetup(levelBudget, bsgsDim, s);
        auto fhe = std::dynamic_pointer_cast<FHECKKSRNS>(cc->GetScheme()->GetFHE());
        if (!fhe) {
            std::cerr << "Failed to acquire FHECKKSRNS handle via GetFHE().\n";
            return 1;
        }
        fhe->EvalBootstrapRSNOPrecompute(*cc, s);
        PrintMem("After Setup + RSNO Precompute");

        auto keyPair = cc->KeyGen();
        cc->EvalMultKeyGen(keyPair.secretKey);
        cc->EvalBootstrapKeyGen(keyPair.secretKey, s);
        const uint32_t ringDim = cc->GetRingDimension();
        cc->EvalAutomorphismKeyGen(keyPair.secretKey, {2 * ringDim - 1});
        PrintMem("After KeyGen");

        const auto gm = BuildSparseGaloisMap(s);
        const auto& autoKeys = CryptoContextImpl<DCRTPoly>::GetEvalAutomorphismKeyMap(
            keyPair.publicKey->GetKeyTag());

        auto encryptPhys = [&](const std::vector<double>& u_phys) {
            std::vector<std::complex<double>> x_slots(s);
            for (uint32_t l = 0; l < s; ++l) {
                x_slots[l] = std::complex<double>(u_phys[gm.j_of_l[l]], 0.0);
            }
            auto pt = cc->MakeCKKSPackedPlaintext(x_slots, 1, totalDepth - 1, nullptr, s);
            return cc->Encrypt(keyPair.publicKey, pt);
        };

        // =====================================================================
        // PROBE 0: Empirical Mid-Bootstrap Slot Permutation pi(k) & Scale
        // =====================================================================
        if (!cfg.skipProbe0) {
        std::cout << "\n=== PROBE 0: Mid-Bootstrap Slot Permutation & Scale Discovery ===\n"
                  << std::flush;
        std::vector<uint32_t> testModes = {0, 1, 2, 3, 5, 7, 12, 24};
        bool bitRevMatchesAll = true;
        for (uint32_t k : testModes) {
            std::vector<double> u_mode(s);
            for (uint32_t j = 0; j < s; ++j) {
                u_mode[j] = std::cos(kPi * (2.0 * j + 1.0) * k / (2.0 * s));
            }
            auto m_dct = DirectDCT2(u_mode);
            auto ctIn = encryptPhys(u_mode);
            uint32_t corr = 0;
            auto ctxtEnc = fhe->EvalBootstrapHalfEnc(ctIn, &corr);

            auto ctInspect = ctxtEnc->Clone();
            ctInspect->SetSlots(2 * s);
            Plaintext decEnc;
            cc->Decrypt(keyPair.secretKey, ctInspect, &decEnc);
            decEnc->SetLength(2 * s);
            auto vals = decEnc->GetCKKSPackedValue();

            uint32_t idxLo = 0, idxHi = s;
            double maxLo = -1.0, maxHi = -1.0;
            for (uint32_t idx = 0; idx < s; ++idx) {
                double a = std::abs(vals[idx]);
                if (a > maxLo) { maxLo = a; idxLo = idx; }
            }
            for (uint32_t idx = s; idx < 2 * s; ++idx) {
                double a = std::abs(vals[idx]);
                if (a > maxHi) { maxHi = a; idxHi = idx; }
            }
            uint32_t expectedBitRev = BitReverse(k, log2s);
            if (idxLo != expectedBitRev) bitRevMatchesAll = false;

            std::cout << "  Mode k=" << std::setw(2) << k
                      << " | level=" << ctxtEnc->GetLevel()
                      << " deg=" << ctxtEnc->GetNoiseScaleDeg()
                      << " corr=" << corr
                      << " | peakLo=" << std::setw(3) << idxLo << " (bitrev=" << std::setw(3) << expectedBitRev << ")"
                      << " val=" << std::scientific << std::setprecision(4) << vals[idxLo].real()
                      << " (ratio/DCT=" << (vals[idxLo].real() / m_dct[k]) << ")"
                      << " | peakHi=" << std::setw(3) << idxHi
                      << " val=" << vals[idxHi].real() << "\n" << std::flush;
        }
        std::cout << "  Bit-reversal permutation match across all tested modes: "
                  << (bitRevMatchesAll ? "YES" : "NO") << "\n" << std::flush;
        if (!bitRevMatchesAll) {
            std::cerr << "Unexpected slot permutation (not bit-reverse)!\n";
            return 2;
        }
        }

        // =====================================================================
        // PROBE 1 vs PROBE 2: Path 1 vs Path 2 (1-Layer + 2-Layer Chaining)
        // =====================================================================
        auto buildSpecKernelPlaintext = [&](const std::vector<double>& R, uint32_t level) {
            std::vector<std::complex<double>> vec(2 * s, {0.0, 0.0});
            vec[BitReverse(0, log2s)] = std::complex<double>(0.5 * R[0], 0.0);
            for (uint32_t k = 1; k <= k_max; ++k) {
                vec[BitReverse(k, log2s)] = std::complex<double>(R[k], 0.0);
            }
            // slots s..2s-1 remain strictly 0.0
            return cc->MakeCKKSPackedPlaintext(vec, 1, level, nullptr, 2 * s);
        };

        auto evalComplexRef = [&](const std::vector<double>& c) {
            std::vector<std::complex<double>> w_ref(s, {0.0, 0.0});
            for (uint32_t l = 0; l < s; ++l) {
                std::complex<double> acc(c[0], 0.0);
                for (uint32_t k = 1; k <= k_max; ++k) {
                    double ang = kPi * static_cast<double>((gm.p_l[l] * k) % (4 * s)) / (2.0 * s);
                    acc += c[k] * std::complex<double>(std::cos(ang), std::sin(ang));
                }
                w_ref[l] = acc;
            }
            return w_ref;
        };

        auto measureLayer = [&](const std::string& tag,
                                ConstCiphertext<DCRTPoly>& ctW,
                                ConstCiphertext<DCRTPoly>& ctEven,
                                ConstCiphertext<DCRTPoly>& ctOdd,
                                const std::vector<double>& c_ref) {
            // Inspect ctW across 2*s slots
            auto ctW2s = ctW->Clone();
            ctW2s->SetSlots(2 * s);
            Plaintext decW;
            cc->Decrypt(keyPair.secretKey, ctW2s, &decW);
            decW->SetLength(2 * s);
            auto wVals = decW->GetCKKSPackedValue();

            auto wRef = evalComplexRef(c_ref);
            double halfSlotDiff = 0.0, complexAmpErr = 0.0;
            for (uint32_t l = 0; l < s; ++l) {
                halfSlotDiff = std::max(halfSlotDiff, std::abs(wVals[l] - wVals[l + s]));
                complexAmpErr = std::max(complexAmpErr, std::abs(wVals[l] - wRef[l]));
            }

            Plaintext decEv, decOd;
            cc->Decrypt(keyPair.secretKey, ctEven, &decEv);
            cc->Decrypt(keyPair.secretKey, ctOdd, &decOd);
            decEv->SetLength(s);
            decOd->SetLength(s);
            auto evVals = decEv->GetCKKSPackedValue();
            auto odVals = decOd->GetCKKSPackedValue();

            double evenErr = 0.0, oddErr = 0.0, imagLeak = 0.0;
            for (uint32_t l = 0; l < s; ++l) {
                double refEv = 2.0 * wRef[l].real();
                double refOd = 2.0 * gm.sign_of_l[l] * wRef[l].imag();
                evenErr = std::max(evenErr, std::abs(evVals[l].real() - refEv));
                oddErr  = std::max(oddErr,  std::abs(odVals[l].real() - refOd));
                imagLeak = std::max({imagLeak, std::abs(evVals[l].imag()), std::abs(odVals[l].imag())});
            }

            std::cout << "    [" << tag << "] lvl=" << ctEven->GetLevel()
                      << " rem=" << (totalDepth - ctEven->GetLevel())
                      << std::scientific << std::setprecision(3)
                      << " | HalfSlotDiff=" << halfSlotDiff
                      << " | W_AmpErr=" << complexAmpErr
                      << " | EvenErr=" << evenErr
                      << " | OddErr=" << oddErr
                      << " | ImagLeak=" << imagLeak << "\n" << std::flush;
        };

        auto runFusedStep = [&](ConstCiphertext<DCRTPoly>& ctIn, int pathMode,
                                const std::vector<double>& R,
                                Ciphertext<DCRTPoly>& outW,
                                Ciphertext<DCRTPoly>& outEven,
                                Ciphertext<DCRTPoly>& outOdd) {
            static bool printedDbg = false;
            uint32_t corr = 0;
            auto ctxtEnc = fhe->EvalBootstrapHalfEnc(ctIn, &corr);
            auto ptxtK = buildSpecKernelPlaintext(R, ctxtEnc->GetLevel());
            ctxtEnc->SetSlots(2 * s);
            ctxtEnc = cc->EvalMult(ctxtEnc, ptxtK);
            cc->GetScheme()->ModReduceInternalInPlace(ctxtEnc, 1);
            if (!printedDbg) {
                std::cout << "    [dbg] after SpecMult+ModReduce: lvl=" << ctxtEnc->GetLevel()
                          << " towers=" << ctxtEnc->GetElements()[0].GetNumOfElements()
                          << " deg=" << ctxtEnc->GetNoiseScaleDeg() << "\n" << std::flush;
                printedDbg = true;
            }
            if (pathMode == 2) {
                cc->EvalAddInPlaceNoCheck(ctxtEnc, cc->EvalRotate(ctxtEnc, s));
            }
            ctxtEnc->SetSlots(s);
            outW = fhe->EvalBootstrapHalfDec(ctxtEnc, pathMode, corr);

            auto ctWConj = cc->EvalAutomorphism(outW, 2 * ringDim - 1, autoKeys);
            outEven = cc->EvalAdd(outW, ctWConj);
            auto ctOddRaw = cc->EvalSub(outW, ctWConj);

            std::vector<std::complex<double>> maskVec(s);
            for (uint32_t l = 0; l < s; ++l) {
                maskVec[l] = std::complex<double>(0.0, -gm.sign_of_l[l]);
            }
            auto ptxtMask = cc->MakeCKKSPackedPlaintext(maskVec, 1, ctOddRaw->GetLevel(), nullptr, s);
            outOdd = cc->EvalMult(ctOddRaw, ptxtMask);
            cc->GetScheme()->ModReduceInternalInPlace(outOdd, 1);
        };

        // Build test inputs and random spectral kernels
        std::vector<double> u_dc(s, 0.5), u_cos(s), u_rand(s, 0.0);
        for (uint32_t j = 0; j < s; ++j) {
            u_cos[j] = 0.5 * std::cos(kPi * (2.0 * j + 1.0) * 5.0 / (2.0 * s));
        }
        std::mt19937_64 rng(2026);
        std::normal_distribution<double> normalDist(0.0, 1.0);
        std::uniform_real_distribution<double> kerDist(-0.8, 0.8);

        std::vector<double> mk(k_max + 1);
        for (uint32_t k = 0; k <= k_max; ++k) mk[k] = normalDist(rng);
        for (uint32_t j = 0; j < s; ++j) {
            double v = mk[0];
            for (uint32_t k = 1; k <= k_max; ++k) {
                v += mk[k] * std::cos(kPi * (2.0 * j + 1.0) * k / (2.0 * s));
            }
            u_rand[j] = v;
        }
        double norm2 = 0.0;
        for (double v : u_rand) norm2 += v * v;
        double rms = std::sqrt(norm2 / static_cast<double>(s));
        for (double& v : u_rand) v /= rms;

        std::vector<double> R_id(k_max + 1, 1.0), R1_rand(k_max + 1), R2_rand(k_max + 1);
        for (uint32_t k = 0; k <= k_max; ++k) {
            R1_rand[k] = kerDist(rng);
            R2_rand[k] = kerDist(rng);
        }

        struct TestCase {
            std::string name;
            std::vector<double> u;
            std::vector<double> R1;
            std::vector<double> R2;
        };
        std::vector<TestCase> cases = {
            {"DC (k=0)", u_dc, R_id, R_id},
            {"Single Cosine (k=5)", u_cos, R_id, R_id},
            {"Random Multi-Mode (k<=24)", u_rand, R1_rand, R2_rand},
        };

        for (int pathMode : {1, 2}) {
            std::cout << "\n=== PROBE " << pathMode << ": Path " << pathMode
                      << (pathMode == 1 ? " (c,0 + [U0|iU0] + trail rot)" : " (c,c + [U0|U0], no trail rot)")
                      << " — 1-Layer & 2-Layer Chained ===\n" << std::flush;
            for (const auto& tc : cases) {
                std::cout << "  Test Case: " << tc.name << "\n";
                auto m0 = DirectDCT2(tc.u);
                std::vector<double> c1(k_max + 1, 0.0), c2(k_max + 1, 0.0);
                c1[0] = 0.5 * tc.R1[0] * m0[0];
                c2[0] = 0.5 * tc.R2[0] * tc.R1[0] * m0[0];
                for (uint32_t k = 1; k <= k_max; ++k) {
                    c1[k] = tc.R1[k] * m0[k];
                    c2[k] = tc.R2[k] * tc.R1[k] * m0[k];
                }

                // Layer 1
                auto ctIn1 = encryptPhys(tc.u);
                Ciphertext<DCRTPoly> ctW1, ctEv1, ctOd1;
                runFusedStep(ctIn1, pathMode, tc.R1, ctW1, ctEv1, ctOd1);
                measureLayer("Layer 1", ctW1, ctEv1, ctOd1, c1);

                // Layer 2 (normalize deg=1, deplete ctEv1 to totalDepth - 1, then feed into Layer 2)
                Ciphertext<DCRTPoly> ctIn2 = ctEv1->Clone();
                if (ctIn2->GetNoiseScaleDeg() > 1) {
                    cc->GetScheme()->ModReduceInternalInPlace(ctIn2, ctIn2->GetNoiseScaleDeg() - 1);
                }
                uint32_t lvl1 = ctIn2->GetLevel();
                if (lvl1 < totalDepth - 1) {
                    ctIn2 = cc->LevelReduce(ctIn2, nullptr, (totalDepth - 1) - lvl1);
                }
                Ciphertext<DCRTPoly> ctW2, ctEv2, ctOd2;
                runFusedStep(ctIn2, pathMode, tc.R2, ctW2, ctEv2, ctOd2);
                measureLayer("Layer 2", ctW2, ctEv2, ctOd2, c2);
            }
        }

        // =====================================================================
        // TIMING COMPARISON: Stock vs Fused Path 1 vs Fused Path 2 (2 runs each)
        // =====================================================================
        std::cout << "\n=== TIMING: Stock vs Fused Path 1 vs Fused Path 2 (2 runs each) ===\n"
                  << std::flush;
        double sumStockMs = 0.0, sumPath1Ms = 0.0, sumPath2Ms = 0.0;
        for (int r = 0; r < 2; ++r) {
            auto ctA = encryptPhys(u_rand);
            auto t0 = std::chrono::steady_clock::now();
            auto ctBoot = cc->EvalBootstrap(ctA);
            auto t1 = std::chrono::steady_clock::now();
            sumStockMs += std::chrono::duration<double, std::milli>(t1 - t0).count();

            auto ctB = encryptPhys(u_rand);
            Ciphertext<DCRTPoly> ctW1, ctEv1, ctOd1;
            auto t2 = std::chrono::steady_clock::now();
            runFusedStep(ctB, 1, R1_rand, ctW1, ctEv1, ctOd1);
            auto t3 = std::chrono::steady_clock::now();
            sumPath1Ms += std::chrono::duration<double, std::milli>(t3 - t2).count();

            auto ctC = encryptPhys(u_rand);
            Ciphertext<DCRTPoly> ctW2, ctEv2, ctOd2;
            auto t4 = std::chrono::steady_clock::now();
            runFusedStep(ctC, 2, R1_rand, ctW2, ctEv2, ctOd2);
            auto t5 = std::chrono::steady_clock::now();
            sumPath2Ms += std::chrono::duration<double, std::milli>(t5 - t4).count();
        }
        std::cout << std::fixed << std::setprecision(2)
                  << "  Stock Sparse EvalBootstrap (1 ch)     : " << (sumStockMs / 2.0) << " ms\n"
                  << "  Fused RSNO Path 1 Full Step (1 ch)    : " << (sumPath1Ms / 2.0) << " ms\n"
                  << "  Fused RSNO Path 2 Full Step (1 ch)    : " << (sumPath2Ms / 2.0) << " ms\n"
                  << std::flush;
        PrintMem("End Probe");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "\n[EXCEPTION] " << e.what() << "\n" << std::flush;
        return 1;
    }
}
