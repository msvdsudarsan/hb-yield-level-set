# Article: "Dissipation Bounds for Yield-Surface Relaxation in a Herschel–Bulkley Layer with Plate Feedback"
# Journal: Nonlinear Analysis: Real World Applications
# Authors: Sri Venkata Durga Sudarsan Madhyannapu, Lakshmi Appidi, Kankipati Subbarao, A. Savitha Mary, G. Arunagiri and V. Sravana Kumar
# Corresponding author: Sri Venkata Durga Sudarsan Madhyannapu, Department of Mathematics - School of Sciences, Humanities and Management,
# Dr. RVR NRI Institute of Technology (Deemed to be University), Pothavarapadu Village, Agiripalli Mandal, Eluru District, Andhra Pradesh - 521212, India; msvdsudarsan@gmail.com
# Supplementary material
"""
Numerical validation: certified Newton solves, k = 0 included, identical v0 profiles for all gains,
barrier constants computed from v0 = beta(s0) (not from the raw stress extension).
Usage:  python -I run_validation.py [outdir]
"""
import sys, csv, os
import numpy as np
from multiprocessing import Pool
from scipy.optimize import brentq
from scipy.linalg import eigh
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hb_solver import *   # noqa

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
os.makedirs(OUT, exist_ok=True)
T_MAT, N_MAT, DT_MAT = 2.0, 100, 4e-3
KMAX_REF = 8.0
PROFILES = ['1_above_C0.15', '2_below_delta0.3', '3_crossing_amp0.10',
            '4_near_threshold_delta0.55', '5_near_C=a*/8', '6_v0_zero']


def profile(M, name):          # k-independent: identical v0 for every gain
    y = M.y[:M.N]; S = M.Sstar
    return {
        '1_above_C0.15': S + 0.15 * np.sin(np.pi * y / H),
        '2_below_delta0.3': 0.7 * S,
        '3_crossing_amp0.10': S + 0.10 * np.sin(3 * np.pi * y) * (1 - y),
        '4_near_threshold_delta0.55': 0.45 * S,
        '5_near_C=a*/8': S + 0.99 * ASTAR / KMAX_REF + 0 * y,
        '6_v0_zero': np.zeros_like(y),
    }[name]


def barrier_constants_from_v0(M, s0):
    """Smallest (delta, C) with beta((1-delta)S*) <= v0 <= beta(S*+C), v0 = beta(s0), at the nodes.
    Where v0 = 0 the lower bracket still forces (1-delta)S* <= tauY (this is what makes delta >= Y*/H for v0 = 0)."""
    S = M.Sstar; v0 = M.beta(s0); pos = v0 > 0
    d = 0.0
    m = pos & (S > 1e-12); d = max(d, np.max((S[m] - s0[m]) / S[m]) if m.any() else 0.0)
    m = (~pos) & (S > TAU); d = max(d, np.max(1 - TAU / S[m]) if m.any() else 0.0)
    C = max(0.0, np.max(s0[pos] - S[pos]) if pos.any() else 0.0)
    return d, C


def lam1_discrete(M):
    A = np.diag(M.diag) + np.diag(M.off, 1) + np.diag(M.off, -1)
    Wm = 1 / np.sqrt(M.w)
    return eigh(Wm[:, None] * A * Wm[None, :], eigvals_only=True, subset_by_index=[0, 0])[0]


def bound_sequence(E0, g_inv, dt, steps):
    B = [E0]
    for _ in range(steps):
        b0 = B[-1]
        if b0 <= 0: B.append(0.0); continue
        lo, hi = 0.0, b0
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if mid + dt * g_inv(mid) > b0: hi = mid
            else: lo = mid
        B.append(lo)
    return np.array(B)


def run_case(args):
    n, k, pname, N, dt, T, eps, cid = args[:8]
    bug = args[8] if len(args) > 8 else False       # failure control only: wrong forcing term
    M = Model(n, k, N=N, dt=dt, eps=eps, forcing_bug=bug)
    s0 = profile(M, pname)
    d_v, C_v = barrier_constants_from_v0(M, s0)
    wall_yield_ok = d_v < YSTAR / H - 1e-9
    acc_ok = (C_v <= ASTAR / k) if k > 0 else True
    rec = M.run(s0, T)                         # raises NewtonError on any non-converged step
    nl = M.newton_log
    t = np.array([r[0] for r in rec]); S = np.array([r[1] for r in rec])
    E = np.array([r[2] for r in rec]); D = np.array([r[3] for r in rec])
    Sstar = M.Sstar
    lower = (1 - d_v) * Sstar; upper = Sstar + C_v
    res_low = np.min(S[1:] - lower[None, :]); res_up = np.min(upper[None, :] - S[1:])
    acc = ASTAR - k * (S[:, 0] - S0W)
    acc_lo = ASTAR - k * C_v; acc_hi = ASTAR + k * d_v * S0W
    dE = E[:-1] - E[1:] - dt * D[1:]
    Dmono = np.max(D[2:] - D[1:-1]); tD = np.max(t[1:] * D[1:] - E[0])
    idx = np.arange(2, len(t)); Dhalf = np.max(D[idx] - 2 * E[idx // 2] / t[idx])
    band_viol = 0.0; Yfirst = []; ygap = np.nan
    Ydelta = (H - (H - YSTAR) / (1 - d_v)) if wall_yield_ok else None
    for m in range(len(t)):
        sf = np.append(S[m], 0.0)
        Ym, Yp = level_points(M.y, sf); Yfirst.append(Ym)
        if m > 0 and not np.isnan(Yp) and sf[0] > TAU:
            eta = np.sqrt(H * D[m]) / (RHO * ASTAR)
            band_viol = max(band_viol, (YSTAR - eta) - Ym, Yp - (YSTAR + eta))
            if Ydelta is not None:
                ygap = Ym - Ydelta if np.isnan(ygap) else min(ygap, Ym - Ydelta)
    Yfirst = np.array(Yfirst)
    lam = lam1_discrete(M)
    eps_s = M.ainv_inf() * M.TOL           # per-step a-posteriori bound on ||s - s_exact||_inf
    nmin = min(res_low, res_up)
    smax = S[1:].max()
    if n <= 1:
        Smax = max(smax, Sstar.max(), S[0].max())
        Lam = K ** (-1 / n) / n * (Smax - TAU) ** (1 / n - 1)
        c1 = RHO * Lam / (2 * lam)
        Bseq = bound_sequence(E[0], lambda b: b / c1, dt, len(t) - 1)
    else:
        q = (n + 1) / n
        Cn = RHO * n / (n + 1) * K ** (-1 / n) * H ** (1 - q / 2) * (1 / lam) ** (q / 2)
        Bseq = bound_sequence(E[0], lambda b: (b / Cn) ** (2 / q), dt, len(t) - 1)
    i06 = int(round(0.6 / dt)) if T >= 0.6 else len(t) - 1
    row = dict(case_id=cid, n=n, k=k, profile=pname, N=N, dt=dt, T=T, eps=eps,
               delta_v0=d_v, C_v0=C_v, wall_yield_condition_delta_lt_Ystar_over_H=wall_yield_ok,
               acc_sufficient_condition_C_le_astar_over_k=acc_ok,
               s_min_interior_nodes=S[1:].min(), s_max=smax, s_H_prescribed=0.0,
               lower_barrier_residual_min=res_low, upper_barrier_residual_min=res_up,
               acc_min=acc[1:].min(), acc_max=acc[1:].max(), acc_pred_lo=acc_lo, acc_pred_hi=acc_hi,
               acc_bound_violation=max(acc_lo - acc[1:].min(), acc[1:].max() - acc_hi, 0.0),
               E0=E[0], E_t0p6=E[i06], E_T=E[-1], D_T=D[-1],
               energy_ineq_violation_max=-np.min(dE), D_increase_max=Dmono,
               tD_minus_E0_max=tD, D_vs_2Ehalf_max=Dhalf, band_violation_max=band_viol,
               Yminus_T=Yfirst[-1], Yminus_t0p6=Yfirst[i06], Yminus_minus_Ydelta_min=ygap,
               decay_bound_violation_max=np.max(E[1:] - Bseq[1:]), lam1_discrete=lam,
               ainv_inf=M.ainv_inf(), per_step_solution_error_bound=eps_s,
               barrier_margin_min=nmin, barrier_margin_exceeds_per_step_bound=bool(nmin > eps_s),
               newton_steps=len(nl), newton_max_iter=max(x[1] for x in nl),
               newton_max_residual=max(x[2] for x in nl), newton_nonconverged_steps=sum(1 for x in nl if not x[3]))
    steplog = [(cid, m, it, res, int(cv)) for (m, it, res, cv) in nl]
    return row, steplog


# Pass/fail gate for the numerical checks of the theorems (Table 2). Each entry: column, largest admissible value.
# The tolerances are at the level of the solver certificate (max-norm residual 1e-10) or of double rounding.
GATE = (('lower_barrier_residual_min', None, -1e-10), ('upper_barrier_residual_min', None, -1e-10),
        ('acc_bound_violation', 1e-10, None), ('energy_ineq_violation_max', 1e-12, None),
        ('D_increase_max', 1e-12, None), ('tD_minus_E0_max', 1e-12, None), ('D_vs_2Ehalf_max', 1e-12, None),
        ('band_violation_max', 1e-12, None), ('decay_bound_violation_max', 'E0', None))


def theorem_violations(row):
    """Names of the checks that fail for one run; an empty list means every check passes."""
    bad = []
    for col, hi, lo in GATE:
        v = row[col]
        if hi == 'E0': hi = 1e-12 * row['E0']
        if hi is not None and not v <= hi: bad.append(col)
        if lo is not None and not v >= lo: bad.append(col)
    return bad


def main():
    cases = []; cid = 0
    for n in (0.5, 1.0, 2.0):
        for k in (0.0, 0.5, 2.0, 8.0):
            for p in PROFILES:
                cases.append((n, k, p, N_MAT, DT_MAT, T_MAT, 0.0, cid)); cid += 1
    for N in (50, 100, 200, 400):
        cases.append((1.0, 2.0, '3_crossing_amp0.10', N, 4e-3, 0.4, 0.0, cid)); cid += 1
    for dt in (8e-3, 4e-3, 2e-3, 1e-3):
        cases.append((1.0, 2.0, '3_crossing_amp0.10', 100, dt, 0.4, 0.0, cid)); cid += 1
    for eps in (1e-4, 1e-6, 1e-8, 1e-10, 0.0):
        for n in (2.0, 0.5):
            cases.append((n, 2.0, '3_crossing_amp0.10', 100, 4e-3, 1.0, eps, cid)); cid += 1
    with Pool() as pool:
        res = pool.map(run_case, cases, chunksize=1)
    rows = [r for r, _ in res]
    with open(os.path.join(OUT, 'all_runs.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    with open(os.path.join(OUT, 'newton_step_log.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['case_id', 'step', 'newton_iterations', 'final_residual', 'converged'])
        for _, sl in res: w.writerows(sl)
    bad = [(r['case_id'], theorem_violations(r)) for r in rows if theorem_violations(r)]
    if bad:
        sys.exit('theorem check violated in %d run(s): %s' % (len(bad), bad[:5]))
    print('theorem checks: all %d runs pass' % len(rows))
    print('runs:', len(rows), ' newton steps logged:', sum(len(sl) for _, sl in res),
          ' non-converged:', sum(r['newton_nonconverged_steps'] for r in rows),
          ' max residual: %.2e' % max(r['newton_max_residual'] for r in rows))


if __name__ == '__main__':
    main()
