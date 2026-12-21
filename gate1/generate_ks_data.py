#!/usr/bin/env python3
"""
Generate chaotic 1D Potential Kuramoto-Sivashinsky (KS) trajectories
with exact 4th-order homogeneous Neumann BCs on [0, L] via PotentialKSSolverDCT.

Outputs gate1/data/ks_s256_L50_dt05.npz
"""

import os
import sys
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "python"))
from ks_neumann_solver import PotentialKSSolverDCT


def sample_initial_condition(solver: PotentialKSSolverDCT, rng: np.random.Generator) -> np.ndarray:
    """Neumann-compatible smooth random initial condition warmed up onto the attractor."""
    h0 = np.zeros(solver.s, dtype=np.float64)
    for k in range(1, 13):
        amp = rng.standard_normal() / (1.0 + 0.3 * k)
        h0 += amp * np.cos(solver.omega[k] * solver.x)
    h0 -= np.mean(h0)
    h0 /= np.sqrt(np.mean(h0**2))
    # Warm up 3000 ETDRK4 steps (t = 150 s) to land cleanly on the chaotic attractor
    c = solver.phys_to_dct(h0)
    for _ in range(3000):
        c = solver.step_dct(c)
    return solver.dct_to_phys(c)


def generate_split(solver: PotentialKSSolverDCT, n_traj: int, n_steps: int,
                   save_every: int, rng: np.random.Generator, tag: str) -> np.ndarray:
    trajs = []
    for i in range(n_traj):
        h_init = sample_initial_condition(solver, rng)
        traj = solver.rollout(h_init, n_steps=n_steps, save_every=save_every)
        trajs.append(traj)
        if (i + 1) % 16 == 0 or (i + 1) == n_traj:
            print(f"  [{tag}] generated {i + 1}/{n_traj} trajectories, shape={traj.shape}", flush=True)
    return np.asarray(trajs, dtype=np.float64)


def main():
    s = 256
    L = 50.0
    dt = 0.05
    save_every = 10
    dt_sample = dt * save_every  # 0.50 s

    solver = PotentialKSSolverDCT(s=s, L=L, dt=dt)
    rng = np.random.default_rng(2026)

    print("Generating Potential KS dataset (s=256, L=50.0, dt=0.05, dt_sample=0.50s)...", flush=True)
    train = generate_split(solver, n_traj=64, n_steps=1200, save_every=save_every, rng=rng, tag="train")
    val = generate_split(solver, n_traj=8, n_steps=1200, save_every=save_every, rng=rng, tag="val")
    test = generate_split(solver, n_traj=16, n_steps=2000, save_every=save_every, rng=rng, tag="test")

    # Compute attractor RMS of h and h_x from training split
    rms_h = float(np.sqrt(np.mean(train**2)))
    u_scale = 2.0 * rms_h

    hx_list = []
    for traj in train[:16]:
        for row in traj[::4]:
            hx_list.append(solver.derivative_hx(solver.phys_to_dct(row), padded=False))
    rms_hx = float(np.sqrt(np.mean(np.asarray(hx_list)**2)))

    # Estimate Maximal Lyapunov Exponent averaged over 3 trajectories
    lam_vals = []
    for i in range(3):
        h_ic = np.cos(solver.omega[2 + i] * solver.x) + 0.5 * np.cos(solver.omega[5 + i] * solver.x)
        lam_vals.append(solver.estimate_lyapunov(h_ic, warmup_steps=3000, eval_steps=12000))
    lambda1 = float(np.mean(lam_vals))

    max_mean_train = float(np.max(np.abs(np.mean(train, axis=2))))
    max_mean_test = float(np.max(np.abs(np.mean(test, axis=2))))

    out_dir = os.path.join(ROOT, "gate1", "data")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "ks_s256_L50_dt05.npz")
    np.savez(
        out_path,
        train=train,
        val=val,
        test=test,
        rms_h=rms_h,
        rms_hx=rms_hx,
        u_scale=u_scale,
        lambda1=lambda1,
        s=s,
        L=L,
        dt_sample=dt_sample,
    )

    print("\n=== Dataset Summary ===")
    print(f"  Saved to       : {out_path}")
    print(f"  Shapes         : train={train.shape}, val={val.shape}, test={test.shape}")
    print(f"  max |mean(h)|  : train={max_mean_train:.3e}, test={max_mean_test:.3e}")
    print(f"  rms_h          : {rms_h:.6f}")
    print(f"  u_scale (2*rms): {u_scale:.6f} (normalized RMS=0.5, max|h/u_scale|~{np.max(np.abs(train))/u_scale:.3f})")
    print(f"  rms_hx         : {rms_hx:.6f}")
    print(f"  Lambda_1       : {lambda1:.6f} (T_Lyap = {1.0/lambda1:.2f} s)")


if __name__ == "__main__":
    main()
