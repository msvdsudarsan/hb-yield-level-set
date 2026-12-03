# Article: "Dissipation Bounds for Yield-Surface Relaxation in a Herschel–Bulkley Layer with Plate Feedback"
# Journal: Nonlinear Analysis: Real World Applications
# Authors: Sri Venkata Durga Sudarsan Madhyannapu, Lakshmi Appidi, Kankipati Subbarao, A. Savitha Mary, G. Arunagiri and V. Sravana Kumar
# Corresponding author: Sri Venkata Durga Sudarsan Madhyannapu, Department of Mathematics - School of Sciences, Humanities and Management,
# Dr. RVR NRI Institute of Technology (Deemed to be University), Pothavarapadu Village, Agiripalli Mandal, Eluru District, Andhra Pradesh - 521212, India; msvdsudarsan@gmail.com
# Supplementary material
"""
Refinement of the case with the largest ratio in tightness.csv: n = 2, k = 0, initial stress zero (profile 6_v0_zero).
The run of Section 7.3 (N = 100, dt = 4e-3) is repeated with N = 200, 400, 800 and dt = 2e-3, 1e-3, 5e-4, started from
the same initial stress. For each run the table gives the ratio of the actual half-width of the yield level set to the
guaranteed half-width eta at fixed physical times and at the first time step, and the largest ratio over all steps
with a crossing and eta < Y*. Every ratio must be at most one (Theorem 4).
Usage:  python -I refinement_max_case.py [outdir]
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from hb_solver import *
import run_validation as rv

out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
PROFILE = '6_v0_zero'
TIMES = (0.004, 0.008, 0.02, 0.1, 0.5, 1.0)
RUNS = ((100, 4e-3), (200, 2e-3), (400, 1e-3), (800, 5e-4))
lines = ['n,k,N,dt,quantity,t,ratio_halfwidth_over_eta']
worst = 0.0
for N, dt in RUNS:
    M = Model(2.0, 0.0, N=N, dt=dt)
    rec = M.run(rv.profile(M, PROFILE), rv.T_MAT)
    ratios = []
    for r in rec[1:]:
        sf = np.append(r[1], 0.0)
        Ym, Yp = rv.level_points(M.y, sf)
        if np.isnan(Ym) or np.isnan(Yp) or not sf[0] > TAU: continue
        eta = np.sqrt(H * r[3]) / (RHO * ASTAR)
        if eta < YSTAR:
            ratios.append((r[0], max(YSTAR - Ym, Yp - YSTAR, 0.0) / eta))
    worst = max(worst, max(q for _, q in ratios))
    lines.append('2,0,%d,%g,first_step,%g,%.4f' % (N, dt, ratios[0][0], ratios[0][1]))
    for tt in TIMES:
        c = [q for t, q in ratios if abs(t - tt) < dt / 2 + 1e-12]
        lines.append('2,0,%d,%g,fixed_time,%g,%.4f' % (N, dt, tt, c[0]))
    tmax, qmax = max(ratios, key=lambda x: x[1])
    lines.append('2,0,%d,%g,largest_over_steps,%g,%.4f' % (N, dt, tmax, qmax))
open(os.path.join(out, 'refinement_max_case.csv'), 'w').write('\n'.join(lines) + '\n')
print('\n'.join(lines))
print('largest ratio over all runs: %.4f' % worst)
assert worst <= 1 + 1e-9, 'band guarantee violated'
