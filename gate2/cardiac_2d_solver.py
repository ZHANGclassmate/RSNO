#!/usr/bin/env python3
"""
2D Anisotropic Aliev-Panfilov Cardiac Monodomain Solver (64x64 Tissue Sheet)
Conservative 2nd-order finite-volume discretization with exact 4-wall zero-flux BC:
    n^T D grad(V) = 0 on all 4 walls.

Supports both orthotropic fibers (theta = 0 deg, D_xy = 0) and oblique fibers
(theta = 30 deg, D_xy != 0) for Gate 2 boundary-flux auditing.
"""

import os
import time
import numpy as np


class AnisotropicCardiacAP2D:
    def __init__(
        self,
        H: int = 64,
        W: int = 64,
        Lx: float = 40.0,
        Ly: float = 40.0,
        D_parallel: float = 1.0,
        D_perp: float = 0.25,
        theta_deg: float = 0.0,
        dt: float = 0.02,
    ):
        self.H = int(H)
        self.W = int(W)
        self.Lx = float(Lx)
        self.Ly = float(Ly)
        self.dx = self.Lx / self.W
        self.dy = self.Ly / self.H
        self.dt = float(dt)
        self.theta_deg = float(theta_deg)

        th = np.deg2rad(theta_deg)
        c, s = np.cos(th), np.sin(th)
        self.D_xx = float(D_parallel * c * c + D_perp * s * s)
        self.D_yy = float(D_parallel * s * s + D_perp * c * c)
        self.D_xy = float((D_parallel - D_perp) * s * c)

        # Aliev-Panfilov parameters
        self.k = 8.0
        self.a = 0.15
        self.eps0 = 0.002
        self.mu1 = 0.2
        self.mu2 = 0.3

        self.x = (np.arange(self.W, dtype=np.float64) + 0.5) * self.dx
        self.y = (np.arange(self.H, dtype=np.float64) + 0.5) * self.dy

    def diffusion_rhs(self, V: np.ndarray) -> np.ndarray:
        """
        Conservative Finite Volume divergence div(D grad V) with exact n^T D grad V = 0 on all 4 walls.
        V shape: (H, W) or (B, H, W).
        """
        squeeze = False
        if V.ndim == 2:
            V = V[None, :, :]
            squeeze = True
        B, H, W = V.shape

        # Cell-centered tangential derivatives (for cross-term D_xy when D_xy != 0)
        Fx = np.zeros((B, H, W + 1), dtype=np.float64)
        Fy = np.zeros((B, H + 1, W), dtype=np.float64)

        # Interior vertical faces j+1/2 (j = 0..W-2): Fx = D_xx * dV/dx + D_xy * dV/dy_face
        dVdx_int = (V[:, :, 1:] - V[:, :, :-1]) / self.dx
        if abs(self.D_xy) > 1e-14:
            # Cell-centered dV/dy with no-flux extrapolated ghost at y walls
            dVdy_cell = np.zeros_like(V)
            dVdy_cell[:, 1:-1, :] = (V[:, 2:, :] - V[:, :-2, :]) / (2.0 * self.dy)
            dVdx_cell = np.zeros_like(V)
            dVdx_cell[:, :, 1:-1] = (V[:, :, 2:] - V[:, :, :-2]) / (2.0 * self.dx)
            dVdx_cell[:, :, 0] = (V[:, :, 1] - V[:, :, 0]) / self.dx
            dVdx_cell[:, :, -1] = (V[:, :, -1] - V[:, :, -2]) / self.dx
            # Top/bottom wall tangential derivative relation: D_yy * dV/dy + D_xy * dV/dx = 0
            dVdy_cell[:, 0, :] = -(self.D_xy / self.D_yy) * dVdx_cell[:, 0, :]
            dVdy_cell[:, -1, :] = -(self.D_xy / self.D_yy) * dVdx_cell[:, -1, :]
            dVdy_vface = 0.5 * (dVdy_cell[:, :, :-1] + dVdy_cell[:, :, 1:])
            Fx[:, :, 1:-1] = self.D_xx * dVdx_int + self.D_xy * dVdy_vface

            dVdy_int = (V[:, 1:, :] - V[:, :-1, :]) / self.dy
            # Left/right wall no-flux relation: D_xx * dV/dx + D_xy * dV/dy = 0
            dVdy_cell2 = np.zeros_like(V)
            dVdy_cell2[:, 1:-1, :] = (V[:, 2:, :] - V[:, :-2, :]) / (2.0 * self.dy)
            dVdy_cell2[:, 0, :] = (V[:, 1, :] - V[:, 0, :]) / self.dy
            dVdy_cell2[:, -1, :] = (V[:, -1, :] - V[:, -2, :]) / self.dy
            dVdx_cell[:, :, 0] = -(self.D_xy / self.D_xx) * dVdy_cell2[:, :, 0]
            dVdx_cell[:, :, -1] = -(self.D_xy / self.D_xx) * dVdy_cell2[:, :, -1]
            dVdx_hface = 0.5 * (dVdx_cell[:, :-1, :] + dVdx_cell[:, 1:, :])
            Fy[:, 1:-1, :] = self.D_yy * dVdy_int + self.D_xy * dVdx_hface
        else:
            Fx[:, :, 1:-1] = self.D_xx * dVdx_int
            Fy[:, 1:-1, :] = self.D_yy * ((V[:, 1:, :] - V[:, :-1, :]) / self.dy)

        # Wall faces Fx[:,:,0], Fx[:,:,-1], Fy[:,0,:], Fy[:,-1,:] remain strictly 0.0 (exact zero flux)
        div = (Fx[:, :, 1:] - Fx[:, :, :-1]) / self.dx + (Fy[:, 1:, :] - Fy[:, :-1, :]) / self.dy
        return div[0] if squeeze else div

    def rhs(self, V: np.ndarray, r: np.ndarray):
        diff = self.diffusion_rhs(V)
        dV = diff - self.k * V * (V - self.a) * (V - 1.0) - V * r
        eps = self.eps0 + (self.mu1 * r) / (V + self.mu2)
        dr = eps * (-r - self.k * V * (V - self.a - 1.0))
        return dV, dr

    def simulate(self, V0: np.ndarray, r0: np.ndarray, T: float = 20.0, dt_sample: float = 1.0):
        steps_per_sample = int(round(dt_sample / self.dt))
        assert abs(steps_per_sample * self.dt - dt_sample) < 1e-12
        n_snap = int(round(T / dt_sample)) + 1

        V = V0.astype(np.float64).copy()
        r = r0.astype(np.float64).copy()
        out = np.zeros((V.shape[0] if V.ndim == 3 else 1, n_snap, 2, self.H, self.W), dtype=np.float64)
        squeezed = (V.ndim == 2)
        if squeezed:
            V = V[None, :, :]
            r = r[None, :, :]

        out[:, 0, 0] = V
        out[:, 0, 1] = r
        dt = self.dt
        for s_idx in range(1, n_snap):
            for _ in range(steps_per_sample):
                k1V, k1r = self.rhs(V, r)
                k2V, k2r = self.rhs(V + 0.5 * dt * k1V, r + 0.5 * dt * k1r)
                k3V, k3r = self.rhs(V + 0.5 * dt * k2V, r + 0.5 * dt * k2r)
                k4V, k4r = self.rhs(V + dt * k3V, r + dt * k3r)
                V = np.clip(V + (dt / 6.0) * (k1V + 2.0 * k2V + 2.0 * k3V + k4V), -0.2, 1.5)
                r = np.clip(r + (dt / 6.0) * (k1r + 2.0 * k2r + 2.0 * k3r + k4r), -0.1, 5.0)
            out[:, s_idx, 0] = V
            out[:, s_idx, 1] = r

        return out[0] if squeezed else out


def compute_activation_time(V_seq: np.ndarray, dt_sample: float, threshold: float = 0.5) -> np.ndarray:
    """
    V_seq: (T_steps, H, W). Returns T_act (H, W) with linear interpolation on first crossing >= threshold.
    Unactivated points are NaN.
    """
    T_len, H, W = V_seq.shape
    t_act = np.full((H, W), np.nan, dtype=np.float64)
    active = V_seq >= threshold
    for i in range(H):
        for j in range(W):
            hits = np.where(active[:, i, j])[0]
            if hits.size > 0:
                idx = int(hits[0])
                if idx == 0:
                    t_act[i, j] = 0.0
                else:
                    v0 = V_seq[idx - 1, i, j]
                    v1 = V_seq[idx, i, j]
                    frac = (threshold - v0) / max(v1 - v0, 1e-12)
                    t_act[i, j] = (idx - 1 + np.clip(frac, 0.0, 1.0)) * dt_sample
    return t_act


def compute_boundary_audit(solver: AnisotropicCardiacAP2D, V: np.ndarray):
    """
    Evaluate 2nd-order consistent wall normal derivative d_n V and full anisotropic flux n^T D grad(V)
    on all 4 walls for cell-centered field V of shape (..., H, W).
    Note on 2nd-order wall slope from cell centers (0.5h, 1.5h, 2.5h):
        dV/dn(wall) = (-2*V_0 + 3*V_1 - V_2) / h  (exact on linear/quadratic/cosine near wall).
    """
    dx, dy = solver.dx, solver.dy
    Dxx, Dyy, Dxy = solver.D_xx, solver.D_yy, solver.D_xy

    # Normal derivatives pointing outward or inward magnitude (use magnitude, signed outward)
    dVdx_left = (-2.0 * V[..., :, 0] + 3.0 * V[..., :, 1] - V[..., :, 2]) / dx
    dVdx_right = (2.0 * V[..., :, -1] - 3.0 * V[..., :, -2] + V[..., :, -3]) / dx
    dVdy_bot = (-2.0 * V[..., 0, :] + 3.0 * V[..., 1, :] - V[..., 2, :]) / dy
    dVdy_top = (2.0 * V[..., -1, :] - 3.0 * V[..., -2, :] + V[..., -3, :]) / dy

    # Tangential derivatives along walls (central interior)
    dVdy_left = np.gradient(V[..., :, 0], dy, axis=-1)
    dVdy_right = np.gradient(V[..., :, -1], dy, axis=-1)
    dVdx_bot = np.gradient(V[..., 0, :], dx, axis=-1)
    dVdx_top = np.gradient(V[..., -1, :], dx, axis=-1)

    dnV = np.concatenate(
        [np.abs(dVdx_left), np.abs(dVdx_right), np.abs(dVdy_bot), np.abs(dVdy_top)], axis=-1
    )
    flux_left = -(Dxx * dVdx_left + Dxy * dVdy_left)
    flux_right = Dxx * dVdx_right + Dxy * dVdy_right
    flux_bot = -(Dxy * dVdx_bot + Dyy * dVdy_bot)
    flux_top = Dxy * dVdx_top + Dyy * dVdy_top
    flux = np.concatenate(
        [np.abs(flux_left), np.abs(flux_right), np.abs(flux_bot), np.abs(flux_top)], axis=-1
    )
    return {
        "dnV_rms": float(np.sqrt(np.mean(dnV ** 2))),
        "dnV_max": float(np.max(dnV)),
        "flux_rms": float(np.sqrt(np.mean(flux ** 2))),
        "flux_max": float(np.max(flux)),
    }


def make_pacing_ic(rng: np.random.Generator, H: int, W: int, Lx: float, Ly: float):
    x = (np.arange(W) + 0.5) * (Lx / W)
    y = (np.arange(H) + 0.5) * (Ly / H)
    X, Y = np.meshgrid(x, y)
    V0 = np.zeros((H, W), dtype=np.float64)
    r0 = np.zeros((H, W), dtype=np.float64)

    n_stim = int(rng.choice([1, 2], p=[0.55, 0.45]))
    for _ in range(n_stim):
        cx = rng.uniform(5.0, Lx - 5.0)
        cy = rng.uniform(5.0, Ly - 5.0)
        rad = rng.uniform(2.8, 4.5)
        dist2 = (X - cx) ** 2 + (Y - cy) ** 2
        V0 += 0.92 * np.exp(-dist2 / (rad ** 2))
    V0 = np.clip(V0, 0.0, 0.98)
    # Add small smooth recovery background on fraction of samples for diverse repolarization tails
    if rng.random() < 0.35:
        rx = rng.uniform(8.0, Lx - 8.0)
        ry = rng.uniform(8.0, Ly - 8.0)
        r0 = 0.45 * np.exp(-((X - rx) ** 2 + (Y - ry) ** 2) / 40.0)
    return V0, r0


def main():
    ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    os.makedirs(os.path.join(ROOT, "gate2", "data"), exist_ok=True)
    t0 = time.time()

    solver0 = AnisotropicCardiacAP2D(H=64, W=64, Lx=40.0, Ly=40.0, D_parallel=1.0, D_perp=0.25, theta_deg=0.0, dt=0.02)
    solver30 = AnisotropicCardiacAP2D(H=64, W=64, Lx=40.0, Ly=40.0, D_parallel=1.0, D_perp=0.25, theta_deg=30.0, dt=0.02)

    # 1. Sanity check: center point stimulus on theta=0 -> measure x vs y propagation speed ratio & wall flux
    X, Y = np.meshgrid(solver0.x, solver0.y)
    V_chk = 0.95 * np.exp(-((X - 20.0) ** 2 + (Y - 20.0) ** 2) / 9.0)
    r_chk = np.zeros_like(V_chk)
    seq_chk = solver0.simulate(V_chk, r_chk, T=20.0, dt_sample=1.0)
    assert np.all(np.isfinite(seq_chk)), "NaN detected in cardiac solver sanity check!"
    tact_chk = compute_activation_time(seq_chk[:, 0], dt_sample=1.0)
    mean_v0 = float(np.mean(seq_chk[:, 0]))
    # Compare x-front reach vs y-front reach at t=8
    x_act = np.where(seq_chk[8, 0, 32, 32:] >= 0.5)[0]
    y_act = np.where(seq_chk[8, 0, 32:, 32] >= 0.5)[0]
    audit0 = compute_boundary_audit(solver0, seq_chk[-1, 0])
    print(f"[Sanity theta=0] maxV={seq_chk[:,0].max():.3f}, act_frac={np.mean(np.isfinite(tact_chk)):.3f}, "
          f"front_reach_dx={len(x_act)*solver0.dx:.2f} vs dy={len(y_act)*solver0.dy:.2f}, "
          f"wall dnV_rms={audit0['dnV_rms']:.3e}, flux_rms={audit0['flux_rms']:.3e}")

    # Check theta=30 solver boundary flux vs dnV
    seq30_chk = solver30.simulate(V_chk, r_chk, T=20.0, dt_sample=1.0)
    audit30 = compute_boundary_audit(solver30, seq30_chk[-1, 0])
    print(f"[Sanity theta=30] maxV={seq30_chk[:,0].max():.3f}, wall dnV_rms={audit30['dnV_rms']:.3e}, "
          f"oblique flux_rms={audit30['flux_rms']:.3e}")

    # 2. Generate Orthotropic (theta = 0) dataset: 32 train / 4 val / 8 test
    rng = np.random.default_rng(202602)
    def gen_split(solver, n_traj):
        V0s = np.zeros((n_traj, 64, 64), dtype=np.float64)
        r0s = np.zeros((n_traj, 64, 64), dtype=np.float64)
        for i in range(n_traj):
            V0s[i], r0s[i] = make_pacing_ic(rng, 64, 64, solver.Lx, solver.Ly)
        return solver.simulate(V0s, r0s, T=20.0, dt_sample=1.0).astype(np.float32)

    train0 = gen_split(solver0, 32)
    val0 = gen_split(solver0, 4)
    test0 = gen_split(solver0, 8)

    # 3. Generate Rotated-fiber (theta = 30) audit dataset: 16 train / 4 val / 4 test
    train30 = gen_split(solver30, 16)
    val30 = gen_split(solver30, 4)
    test30 = gen_split(solver30, 4)

    out_path = os.path.join(ROOT, "gate2", "data", "cardiac_ap_64x64.npz")
    np.savez_compressed(
        out_path,
        train0=train0,
        val0=val0,
        test0=test0,
        train30=train30,
        val30=val30,
        test30=test30,
        H=64,
        W=64,
        Lx=40.0,
        Ly=40.0,
        dt_sample=1.0,
        D_parallel=1.0,
        D_perp=0.25,
    )
    print(f"Saved {out_path} ({os.path.getsize(out_path)/1e6:.2f} MB) in {time.time()-t0:.1f}s")
    print(f"  train0={train0.shape}, val0={val0.shape}, test0={test0.shape}, test30={test30.shape}")


if __name__ == "__main__":
    main()
