#!/usr/bin/env python3
"""
High-precision 1D Potential Kuramoto-Sivashinsky (KS) solver on [0, L]
with exact 4th-order homogeneous Neumann BCs:
    h_t + 0.5 * (h_x^2 - mean(h_x^2)) + h_xx + h_xxxx = 0
    h_x(0, t) = h_x(L, t) = 0,  h_xxx(0, t) = h_xxx(L, t) = 0

Includes:
  1. Exact DCT-II / DST-III spectral discretization with 2x zero-padding dealiasing
  2. Kassam-Trefethen ETDRK4 time integrator (contour-integral phi functions)
  3. Maximal Lyapunov Exponent (Benettin method), VPT (demeaned & slope fields + mean drift),
     and long-term energy spectrum
  4. Exact floating-point verifier for OpenFHE Galois slot ordering + Scheme B (w +/- w_bar)
"""

import numpy as np
from scipy.fft import dct, idct, dst


class PotentialKSSolverDCT:
    def __init__(self, s: int = 256, L: float = 50.0, dt: float = 0.05):
        """
        Args:
            s: Number of cell-centered spatial grid points (power of 2, e.g. 256, 512)
            L: Domain length. Unstable modes satisfy (pi*k/L) < 1; L=50 gives ~15 unstable modes.
            dt: Time step for ETDRK4.
        """
        assert (s & (s - 1)) == 0, "s must be a power of 2 to match CKKS sparse slots."
        self.s = s
        self.s_pad = 2 * s  # Exact 2x dealiasing for quadratic nonlinearity (h_x)^2
        self.L = L
        self.dt = dt

        # Cell-centered DCT-II grid: x_j = (L / s) * (j + 0.5)
        self.x = (L / s) * (np.arange(s) + 0.5)
        self.k = np.arange(s)
        self.omega = np.pi * self.k / L

        # Linear operator in DCT-II space: -h_xx - h_xxxx -> (omega^2 - omega^4)
        self.lin = self.omega**2 - self.omega**4
        self.lin[0] = 0.0  # Co-moving mean-zero frame

        # Precompute Kassam-Trefethen ETDRK4 coefficients via contour integration
        self.E = np.exp(dt * self.lin)
        self.E2 = np.exp(0.5 * dt * self.lin)
        M = 64
        r = np.exp(1j * np.pi * (np.arange(1, M + 1) - 0.5) / M)
        LR = dt * self.lin[:, None] + r[None, :]
        self.Q = dt * np.real(np.mean((np.exp(LR / 2.0) - 1.0) / LR, axis=1))
        self.f1 = dt * np.real(
            np.mean((-4.0 - LR + np.exp(LR) * (4.0 - 3.0 * LR + LR**2)) / (LR**3), axis=1)
        )
        self.f2 = dt * np.real(
            np.mean((2.0 + LR + np.exp(LR) * (-2.0 + LR)) / (LR**3), axis=1)
        )
        self.f3 = dt * np.real(
            np.mean((-4.0 - 3.0 * LR - LR**2 + np.exp(LR) * (4.0 - LR)) / (LR**3), axis=1)
        )

    def phys_to_dct(self, h: np.ndarray) -> np.ndarray:
        """Maps physical h(x_j) to cosine series coefficients c_k:
        h(x_j) = c_0 + sum_{k=1}^{s-1} c_k cos(pi * k * (2j+1) / (2s))
        """
        y = dct(h, type=2, norm=None)
        c = y / self.s
        c[0] *= 0.5
        return c

    def dct_to_phys(self, c: np.ndarray) -> np.ndarray:
        """Inverse of phys_to_dct."""
        y = c * self.s
        y[0] *= 2.0
        return idct(y, type=2, norm=None)

    def derivative_hx(self, c: np.ndarray, padded: bool = False) -> np.ndarray:
        """Exact spectral derivative h_x via DST-III:
        h_x(x_j) = -sum_{k=1}^{s-1} omega_k * c_k * sin(pi * k * (2j+1) / (2 * n))
        """
        n = self.s_pad if padded else self.s
        d = np.zeros(n, dtype=np.float64)
        # SciPy DST-III: z_j = (-1)^j d_{n-1} + 2 * sum_{m=0}^{n-2} d_m sin(pi*(m+1)*(2j+1)/(2n))
        d[: self.s - 1] = -0.5 * self.omega[1:] * c[1:]
        return dst(d, type=3, norm=None)

    def nonlinear_rhs(self, c: np.ndarray) -> np.ndarray:
        """Computes DCT-II coefficients of -0.5 * (h_x^2 - mean(h_x^2)) with exact 2x dealiasing."""
        hx_pad = self.derivative_hx(c, padded=True)
        nl_phys = -0.5 * (hx_pad**2)
        y_nl = dct(nl_phys, type=2, norm=None)
        c_nl = y_nl[: self.s] / self.s_pad
        c_nl[0] = 0.0  # Enforce zero spatial mean (co-moving frame)
        return c_nl

    def step_dct(self, c: np.ndarray) -> np.ndarray:
        """One ETDRK4 step in DCT-II coefficient space."""
        Nv = self.nonlinear_rhs(c)
        a = self.E2 * c + self.Q * Nv
        Na = self.nonlinear_rhs(a)
        b = self.E2 * c + self.Q * Na
        Nb = self.nonlinear_rhs(b)
        cc = self.E2 * a + self.Q * (2.0 * Nb - Nv)
        Nc = self.nonlinear_rhs(cc)
        c_next = self.E * c + self.f1 * Nv + 2.0 * self.f2 * (Na + Nb) + self.f3 * Nc
        c_next[0] = 0.0
        return c_next

    def rollout(self, h0: np.ndarray, n_steps: int, save_every: int = 1) -> np.ndarray:
        """Generates trajectory of shape (n_saved, s) in physical space."""
        c = self.phys_to_dct(h0 - np.mean(h0))
        traj = [self.dct_to_phys(c)]
        for step in range(1, n_steps + 1):
            c = self.step_dct(c)
            if step % save_every == 0:
                traj.append(self.dct_to_phys(c))
        return np.asarray(traj)

    def estimate_lyapunov(
        self,
        h0: np.ndarray,
        warmup_steps: int = 4000,
        eval_steps: int = 20000,
        renorm_every: int = 20,
        eps: float = 1e-7,
    ) -> float:
        """Benettin's algorithm for Maximal Lyapunov Exponent Lambda_1."""
        c = self.phys_to_dct(h0 - np.mean(h0))
        for _ in range(warmup_steps):
            c = self.step_dct(c)

        rng = np.random.default_rng(42)
        delta = rng.standard_normal(self.s)
        delta[0] = 0.0
        delta *= eps / np.linalg.norm(delta)
        c_pert = c + delta

        log_sum = 0.0
        n_blocks = eval_steps // renorm_every
        for _ in range(n_blocks):
            for _ in range(renorm_every):
                c = self.step_dct(c)
                c_pert = self.step_dct(c_pert)
            diff = c_pert - c
            dist = np.linalg.norm(diff)
            log_sum += np.log(dist / eps)
            c_pert = c + diff * (eps / dist)
        return log_sum / (n_blocks * renorm_every * self.dt)


def _compute_vpt_from_traj(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    dt_sample: float,
    lambda1: float,
    threshold: float,
):
    rms_norm = np.sqrt(np.mean(np.sum(y_true**2, axis=1)))
    nrmse = np.linalg.norm(y_pred - y_true, axis=1) / max(rms_norm, 1e-16)
    exceed = np.where(nrmse > threshold)[0]
    vpt_idx = int(exceed[0]) if len(exceed) > 0 else len(nrmse) - 1
    vpt_phys = vpt_idx * dt_sample
    vpt_lyap = vpt_phys * lambda1
    return nrmse, vpt_phys, vpt_lyap


def compute_vpt_and_spectrum(
    solver: PotentialKSSolverDCT,
    h_true: np.ndarray,
    h_pred: np.ndarray,
    dt_sample: float,
    lambda1: float,
    threshold: float = 0.4,
):
    """
    RSNO v6.1 upgraded evaluator:
      1. Spatial mean drift error |mean(h_pred) - mean(h_true)| (verifying mean ~ 0)
      2. Demeaned field (h - mean(h)) NRMSE and VPT (physical & Lyapunov times)
      3. Slope field (u = h_x via exact derivative_hx) NRMSE and VPT (physical & Lyapunov times)
      4. Long-term time-averaged DCT-II energy spectrum E(k) = <|c_k(t)|^2>_t
    """
    mean_true = np.mean(h_true, axis=1, keepdims=True)
    mean_pred = np.mean(h_pred, axis=1, keepdims=True)
    mean_drift_err = np.abs(mean_pred[:, 0] - mean_true[:, 0])

    h_true_dm = h_true - mean_true
    h_pred_dm = h_pred - mean_pred
    nrmse_dm, vpt_dm_phys, vpt_dm_lyap = _compute_vpt_from_traj(
        h_true_dm, h_pred_dm, dt_sample, lambda1, threshold
    )

    u_true = np.asarray([solver.derivative_hx(solver.phys_to_dct(row), padded=False) for row in h_true_dm])
    u_pred = np.asarray([solver.derivative_hx(solver.phys_to_dct(row), padded=False) for row in h_pred_dm])
    nrmse_slope, vpt_slope_phys, vpt_slope_lyap = _compute_vpt_from_traj(
        u_true, u_pred, dt_sample, lambda1, threshold
    )

    s = h_true.shape[1]
    c_true = dct(h_true_dm, type=2, norm=None, axis=1) / s
    c_true[:, 0] *= 0.5
    c_pred = dct(h_pred_dm, type=2, norm=None, axis=1) / s
    c_pred[:, 0] *= 0.5
    spec_true = np.mean(c_true**2, axis=0)
    spec_pred = np.mean(c_pred**2, axis=0)

    return {
        "mean_true_max": float(np.max(np.abs(mean_true))),
        "mean_pred_max": float(np.max(np.abs(mean_pred))),
        "mean_drift_err_max": float(np.max(mean_drift_err)),
        "mean_drift_err_rms": float(np.sqrt(np.mean(mean_drift_err**2))),
        "nrmse_demeaned": nrmse_dm,
        "vpt_demeaned_phys": vpt_dm_phys,
        "vpt_demeaned_lyap": vpt_dm_lyap,
        "nrmse_slope": nrmse_slope,
        "vpt_slope_phys": vpt_slope_phys,
        "vpt_slope_lyap": vpt_slope_lyap,
        "spec_true": spec_true,
        "spec_pred": spec_pred,
    }


def verify_openfhe_galois_scheme_b(s: int = 256, k_max: int = 24):
    """
    Exact NumPy mirror of OpenFHE sparse subring Galois mapping (p_l = 5^l mod 4s)
    and Scheme B analytic signal reuse (w +/- w_bar with offline mask (-i)*(-1)^j).
    Use this to verify C++ Gate 0 outputs bit-for-bit.
    """
    M_sub = 4 * s
    j_of_l = np.zeros(s, dtype=int)
    sign_of_l = np.zeros(s, dtype=np.float64)
    p_l = np.zeros(s, dtype=int)
    p = 1
    for l in range(s):
        p_l[l] = p
        if p < 2 * s:
            j = (p - 1) // 2  # always even
            sign_of_l[l] = 1.0
        else:
            j = (M_sub - p - 1) // 2  # always odd
            sign_of_l[l] = -1.0
        j_of_l[l] = j
        p = (p * 5) % M_sub

    rng = np.random.default_rng(2026)
    u = rng.standard_normal(s)
    zeta = np.exp(1j * np.pi / (2 * s))
    u_slots = u[j_of_l]

    k_idx = np.arange(s)
    U0 = zeta ** (np.outer(p_l, k_idx) % M_sub)

    m_ring = np.real(U0.conj().T @ u_slots) / s
    m_dct = dct(u, type=2, norm=None) / (2.0 * s)
    dct_err = np.max(np.abs(m_ring - m_dct))

    c_spec = np.zeros(s, dtype=np.float64)
    c_spec[: k_max + 1] = rng.standard_normal(k_max + 1) * m_ring[: k_max + 1]
    c_in = c_spec.copy()
    c_in[0] *= 0.5  # Offline half-DC absorption

    w = U0 @ c_in
    w_conj = np.conj(w)

    even_slots = np.real(w + w_conj)
    mask = -1j * sign_of_l
    odd_slots = np.real((w - w_conj) * mask)

    even_phys = np.zeros(s)
    odd_phys = np.zeros(s)
    even_phys[j_of_l] = even_slots
    odd_phys[j_of_l] = odd_slots

    j_grid = np.arange(s)
    angles = np.pi * np.outer(2 * j_grid + 1, np.arange(1, k_max + 1)) / (2 * s)
    even_ref = c_spec[0] + 2.0 * (np.cos(angles) @ c_spec[1 : k_max + 1])
    odd_ref = 2.0 * (np.sin(angles) @ c_spec[1 : k_max + 1])

    print(f"[Gate 0 Python Check | s={s}, k_max={k_max}]")
    print(f"  Max |m_ring - DCT-II|   = {dct_err:.3e}")
    print(f"  Max |Scheme B Even err| = {np.max(np.abs(even_phys - even_ref)):.3e}")
    print(f"  Max |Scheme B Odd  err| = {np.max(np.abs(odd_phys - odd_ref)):.3e}")


if __name__ == "__main__":
    verify_openfhe_galois_scheme_b(s=256, k_max=24)

    solver256 = PotentialKSSolverDCT(s=256, L=50.0, dt=0.05)
    k0 = 7
    h_mode = np.cos(solver256.omega[k0] * solver256.x)
    hx_num = solver256.derivative_hx(solver256.phys_to_dct(h_mode), padded=False)
    hx_exact = -solver256.omega[k0] * np.sin(solver256.omega[k0] * solver256.x)
    print(f"\n[Solver Check] Derivative max err (k={k0}): {np.max(np.abs(hx_num - hx_exact)):.3e}")

    h0_256 = np.cos(solver256.omega[2] * solver256.x) + 0.5 * np.cos(solver256.omega[5] * solver256.x)
    solver512 = PotentialKSSolverDCT(s=512, L=50.0, dt=0.05)
    h0_512 = np.cos(solver512.omega[2] * solver512.x) + 0.5 * np.cos(solver512.omega[5] * solver512.x)

    c256_T = solver256.phys_to_dct(solver256.rollout(h0_256, n_steps=400)[-1])
    c512_T = solver512.phys_to_dct(solver512.rollout(h0_512, n_steps=400)[-1])
    print(f"[Grid Check t=20.0] Max |c256 - c512[:256]|: {np.max(np.abs(c256_T - c512_T[:256])):.3e}")

    lam1 = solver256.estimate_lyapunov(h0_256, warmup_steps=3000, eval_steps=10000)
    print(f"[Chaos Check L=50.0] Estimated Lambda_1 = {lam1:.4f} (T_Lyap = {1.0/lam1:.2f})")

    traj = solver256.rollout(h0_256, n_steps=3500, save_every=5)  # dt_sample = 0.25
    h_true = traj[600:]
    h_pert_init = h_true[0] + 1e-3 * np.cos(solver256.omega[3] * solver256.x)
    h_pred = solver256.rollout(h_pert_init, n_steps=(len(h_true) - 1) * 5, save_every=5)
    metrics = compute_vpt_and_spectrum(solver256, h_true, h_pred, dt_sample=0.25, lambda1=lam1)
    print(f"[VPT Demo eps=1e-3]")
    print(f"  Spatial mean max (true/pred) : {metrics['mean_true_max']:.3e} / {metrics['mean_pred_max']:.3e}")
    print(f"  Spatial mean drift err (max) : {metrics['mean_drift_err_max']:.3e}")
    print(f"  Demeaned field VPT           : {metrics['vpt_demeaned_phys']:.2f} s ({metrics['vpt_demeaned_lyap']:.2f} Lyapunov times)")
    print(f"  Slope field (h_x) VPT        : {metrics['vpt_slope_phys']:.2f} s ({metrics['vpt_slope_lyap']:.2f} Lyapunov times)")
    print(f"  Spectrum L2 rel err (k<=24)  : {np.linalg.norm(metrics['spec_pred'][:25] - metrics['spec_true'][:25]) / np.linalg.norm(metrics['spec_true'][:25]):.3e}")
