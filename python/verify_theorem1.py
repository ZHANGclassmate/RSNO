#!/usr/bin/env python3
"""Verify the cyclotomic-to-DCT/DST algebraic identities of Theorem 1."""

import numpy as np


def bitrev(k: int, log2m: int) -> int:
    out = 0
    for _ in range(log2m):
        out = (out << 1) | (k & 1)
        k >>= 1
    return out


def verify_for_M(M: int, seed: int = 42):
    rng = np.random.default_rng(seed + M)
    u = rng.standard_normal(M)
    R = rng.standard_normal(M)

    # Galois orbit p_l = 5^l mod 4M
    p_l = np.array([pow(5, ell, 4 * M) for ell in range(M)], dtype=np.int64)
    j_of_l = np.where(p_l < 2 * M, (p_l - 1) // 2, (4 * M - p_l - 1) // 2)
    sigma_l = np.where(p_l < 2 * M, 1.0, -1.0)
    assert len(set(j_of_l.tolist())) == M, "Bijection failed"

    # Canonical roots zeta_{4M}^{p_l k}
    k = np.arange(2 * M, dtype=np.float64)[None, :]
    z_pos = np.exp(1j * np.pi * p_l[:, None] * k / (2.0 * M))
    z_neg = np.conj(z_pos)
    V = np.vstack([z_pos, z_neg])  # (2M, 2M) Vandermonde matrix

    # Pack u(x_{j(l)}) into real slots x_l; unitary inverse a = (1/(2M)) V^H rhs
    x_l = u[j_of_l]
    rhs = np.concatenate([x_l, x_l])
    a = np.real((V.conj().T @ rhs) / (2.0 * M))

    # Exact DCT-II lower coefficients (0 <= k < M) & upper alternating-sine coefficients (1 <= k < M)
    j = np.arange(M, dtype=np.float64)
    k_lo = np.arange(M, dtype=np.float64)[:, None]
    dct_ref = (1.0 / M) * np.cos(np.pi * (2.0 * j[None, :] + 1.0) * k_lo / (2.0 * M)) @ u
    k_hi = np.arange(1, M, dtype=np.float64)[:, None]
    sin_ref = -(1.0 / M) * (np.sin(np.pi * (2.0 * j[None, :] + 1.0) * k_hi / (2.0 * M)) * ((-1.0) ** j[None, :])) @ u

    err_lo = float(np.max(np.abs(a[:M] - dct_ref)))
    err_hi = float(np.max(np.abs(a[M + 1:] - sin_ref)))

    # Folded-slot [U0 | U0] synthesis -> w_l = sum_{k=0}^{M-1} uhat_k zeta_{4M}^{p_l k}
    uhat = R * a[:M]
    w_l = z_pos[:, :M] @ uhat
    u_even = np.real(w_l + np.conj(w_l))
    u_odd = np.real((-1j * sigma_l) * (w_l - np.conj(w_l)))

    # Compare against direct DCT-II / DST-III at physical grid points x_{j(l)}
    jj = j_of_l[:, None].astype(np.float64)
    kk = np.arange(M, dtype=np.float64)[None, :]
    even_ref = 2.0 * (np.cos(np.pi * (2.0 * jj + 1.0) * kk / (2.0 * M)) @ uhat)
    odd_ref = 2.0 * (np.sin(np.pi * (2.0 * jj + 1.0) * kk / (2.0 * M)) @ uhat)

    err_even = float(np.max(np.abs(u_even - even_ref)))
    err_odd = float(np.max(np.abs(u_odd - odd_ref)))
    return err_lo, err_hi, err_even, err_odd


def verify_unit_modes(M: int = 256):
    """Verify DC mode, single cosine modes, standard basis impulse, and OpenFHE bit-reversed slot order."""
    p_l = np.array([pow(5, ell, 4 * M) for ell in range(M)], dtype=np.int64)
    j_of_l = np.where(p_l < 2 * M, (p_l - 1) // 2, (4 * M - p_l - 1) // 2)
    sigma_l = np.where(p_l < 2 * M, 1.0, -1.0)
    k = np.arange(2 * M, dtype=np.float64)[None, :]
    z_pos = np.exp(1j * np.pi * p_l[:, None] * k / (2.0 * M))
    V = np.vstack([z_pos, np.conj(z_pos)])
    j = np.arange(M, dtype=np.float64)
    log2m = int(np.log2(M))
    br = np.array([bitrev(idx, log2m) for idx in range(M)], dtype=np.int64)

    # 1. DC mode u_j = 1
    u_dc = np.ones(M)
    x_l = u_dc[j_of_l]
    a_dc = np.real((V.conj().T @ np.concatenate([x_l, x_l])) / (2.0 * M))
    err_dc = max(abs(a_dc[0] - 1.0), float(np.max(np.abs(a_dc[1:M]))))

    # 2. Single cosine mode k0 = 7 with bit-reversed OpenFHE coefficient slot mapping
    k0 = 7
    u_k0 = np.cos(np.pi * (2.0 * j + 1.0) * k0 / (2.0 * M))
    x_k0 = u_k0[j_of_l]
    a_k0 = np.real((V.conj().T @ np.concatenate([x_k0, x_k0])) / (2.0 * M))
    a_br = a_k0[:M][br]  # OpenFHE HalfEnc bit-reversed slot order
    slot_k0 = bitrev(k0, log2m)
    err_mode = abs(a_br[slot_k0] - 0.5) + float(np.max(np.abs(np.delete(a_br, slot_k0))))

    # 3. Basis impulse e_{j0} -> folded [U0 | U0] synthesis with R_k = 1
    u_imp = np.zeros(M)
    u_imp[13] = 1.0
    x_imp = u_imp[j_of_l]
    a_imp = np.real((V.conj().T @ np.concatenate([x_imp, x_imp])) / (2.0 * M))
    w_imp = z_pos[:, :M] @ a_imp[:M]
    even_imp = np.real(w_imp + np.conj(w_imp))
    # Even synthesis recovers 2 * (1/2) * u_imp + (1/M)*u_imp_dc -> exact DCT-II inverse with 2*a_0
    even_ref = 2.0 * (np.cos(np.pi * (2.0 * j_of_l[:, None] + 1.0) * np.arange(M)[None, :] / (2.0 * M)) @ a_imp[:M])
    err_imp = float(np.max(np.abs(even_imp - even_ref)))
    return err_dc, err_mode, err_imp


def main():
    print("Theorem 1 Algebraic Identity Audit (Supplementary Table 1):")
    print(f"{'M':>5s} | {'Lower DCT-II':>14s} | {'Upper sine':>14s} | {'Folded even':>14s} | {'Folded odd':>14s}")
    print("-" * 72)
    for M in (4, 8, 16, 64, 256):
        e_lo, e_hi, e_ev, e_od = verify_for_M(M)
        print(f"{M:5d} | {e_lo:14.3e} | {e_hi:14.3e} | {e_ev:14.3e} | {e_od:14.3e}")
        assert max(e_lo, e_hi, e_ev, e_od) < 5e-13
    e_dc, e_mode, e_imp = verify_unit_modes(256)
    print(f"Unit checks (M=256, OpenFHE bitrev): DC={e_dc:.3e} | mode-7={e_mode:.3e} | basis-impulse={e_imp:.3e}")
    assert max(e_dc, e_mode, e_imp) < 5e-13
    print("PASS: All cyclotomic-DCT/DST operator & bit-reversed slot identities verified to <5e-13.")


if __name__ == "__main__":
    main()
