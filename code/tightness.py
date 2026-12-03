# Article: "Dissipation Bounds for Yield-Surface Relaxation in a Herschel–Bulkley Layer with Plate Feedback"
# Journal: Nonlinear Analysis: Real World Applications
# Authors: Sri Venkata Durga Sudarsan Madhyannapu, Lakshmi Appidi, Kankipati Subbarao, A. Savitha Mary, G. Arunagiri and V. Sravana Kumar
# Corresponding author: Sri Venkata Durga Sudarsan Madhyannapu, Department of Mathematics - School of Sciences, Humanities and Management,
# Dr. RVR NRI Institute of Technology (Deemed to be University), Pothavarapadu Village, Agiripalli Mandal, Eluru District, Andhra Pradesh - 521212, India; msvdsudarsan@gmail.com
# Supplementary material
"""
(a) Tightness of the level-set band: ratio of the actual half-width of the yield level set about Y* to the
    guaranteed half-width eta(t) = sqrt(H D(t)) / (rho a*), over the runs of Section 7.3 that have a crossing.
(b) Benchmark of the solver against an exact solution: Newtonian limit (tauY = 0, n = 1), where the stress
    deviation is r = exp(-w^2 t / rho) sin(w (H - y)) with w cot(w H) = -rho k.
(c) Late-time energy against the implicit-Euler analogue of the proved bound (19) (n > 1); T = 40 (T = 10 for n = 1.5).
Usage:  python -I tightness.py [outdir]
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.optimize import brentq
import hb_solver as hs
from hb_solver import *
import run_validation as rv

out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')


def level_points_local(y, sf):
    return rv.level_points(y, sf)


# ---------- (a) tightness
rows = []
for n in (0.5, 1.0, 2.0):
    for k in (0.0, 0.5, 2.0, 8.0):
        for p in rv.PROFILES:
            M = Model(n, k, N=rv.N_MAT, dt=rv.DT_MAT)
            s0 = rv.profile(M, p); rec = M.run(s0, rv.T_MAT)
            t = np.array([r[0] for r in rec]); S = np.array([r[1] for r in rec]); D = np.array([r[3] for r in rec])
            ratios = []; t_inf = np.nan; first = True
            for m in range(1, len(t)):
                sf = np.append(S[m], 0.0)
                Ym, Yp = rv.level_points(M.y, sf)
                if np.isnan(Yp) or not sf[0] > TAU: continue
                eta = np.sqrt(H * D[m]) / (RHO * ASTAR)
                act = max(YSTAR - Ym, Yp - YSTAR, 0.0)
                if eta < YSTAR:
                    if first: t_inf = t[m]; first = False
                    ratios.append(act / eta)
            if ratios:
                rows.append((n, k, p, t_inf, min(ratios), float(np.median(ratios)), max(ratios)))
lines = ['n,k,profile,first_time_eta_below_Ystar,min_ratio,median_ratio,max_ratio']
lines += ['%g,%g,%s,%.4g,%.4g,%.4g,%.4g' % r for r in rows]
open(os.path.join(out, 'tightness.csv'), 'w').write('\n'.join(lines) + '\n')
mx = max(r[6] for r in rows)
print('(a) runs with usable times: %d; largest ratio over all: %.3f; largest median: %.3f' % (len(rows), mx, max(r[5] for r in rows)))
assert mx <= 1 + 1e-9, 'band guarantee violated'

# ---------- (b) benchmark, Newtonian limit
hs.TAU = 0.0
bl = ['N,dt,k,max_error_vs_exact_at_T']
for k in (0.0, 2.0):
    rk = RHO * k
    if k == 0.0:
        w = np.pi / (2 * H)
    else:
        w = brentq(lambda x: x / np.tan(x * H) + rk, np.pi / (2 * H) + 1e-9, np.pi / H - 1e-9)
    for N, dt in ((50, 4e-3), (100, 2e-3), (200, 1e-3), (400, 5e-4)):
        M = Model(1.0, k, N=N, dt=dt)
        yy = M.y[:N]; amp = 0.01
        s0 = M.Sstar + amp * np.sin(w * (H - yy))
        T = 0.5; rec = M.run(s0, T)
        sT = rec[-1][1]
        exact = M.Sstar + amp * np.exp(-w * w * T / RHO) * np.sin(w * (H - yy))
        bl.append('%d,%g,%g,%.3e' % (N, dt, k, np.max(np.abs(sT - exact))))
hs.TAU = 0.5
open(os.path.join(out, 'benchmark_newtonian.csv'), 'w').write('\n'.join(bl) + '\n')
print('(b)\n' + '\n'.join(bl))

# ---------- (c) late-time comparison with bound (19)
cl = ['n,t,E,bound_19_sequence,E_over_bound']
for n, T in ((1.5, 10.0), (2.0, 40.0), (3.0, 40.0)):
    M = Model(n, 2.0, N=100, dt=0.02)
    yy = M.y[:100]
    s0 = M.Sstar + 0.04 * np.sin(np.pi * yy / H) * (1 - yy) * 4
    rec = M.run(s0, T)
    t = np.array([r[0] for r in rec]); E = np.array([r[2] for r in rec])
    lam = rv.lam1_discrete(M); q = (n + 1) / n
    Cn = RHO * n / (n + 1) * K ** (-1 / n) * H ** (1 - q / 2) * (1 / lam) ** (q / 2)
    B = rv.bound_sequence(E[0], lambda b: (b / Cn) ** (2 / q), M.dt, len(t) - 1)
    worst = np.max(E[1:] / B[1:])
    for tt in [x for x in (1, 5, 10, 20, 40) if x <= T]:
        i = int(tt / M.dt); cl.append('%g,%g,%.3e,%.3e,%.3e' % (n, tt, E[i], B[i], E[i] / B[i]))
    assert worst <= 1 + 1e-9, 'late-time bound violated'
open(os.path.join(out, 'late_time_bound.csv'), 'w').write('\n'.join(cl) + '\n')
print('(c)\n' + '\n'.join(cl))
