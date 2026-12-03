# Article: "Dissipation Bounds for Yield-Surface Relaxation in a Herschel–Bulkley Layer with Plate Feedback"
# Journal: Nonlinear Analysis: Real World Applications
# Authors: Sri Venkata Durga Sudarsan Madhyannapu, Lakshmi Appidi, Kankipati Subbarao, A. Savitha Mary, G. Arunagiri and V. Sravana Kumar
# Corresponding author: Sri Venkata Durga Sudarsan Madhyannapu, Department of Mathematics - School of Sciences, Humanities and Management,
# Dr. RVR NRI Institute of Technology (Deemed to be University), Pothavarapadu Village, Agiripalli Mandal, Eluru District, Andhra Pradesh - 521212, India; msvdsudarsan@gmail.com
# Supplementary material
"""
Comparison with a refined reference. For n = 0.5 and n = 2 (gain k = 2, the initial profile with a crossing),
the run of Section 7.3 (N = 100, dt = 4e-3) is compared with a finer run (N = 400, dt = 5e-4) started from the
same initial stress sampled on the finer grid. The table gives the energy E, the lowest and highest crossing of the
yield level and the ratio of the actual half-width to eta at four times, and the refined run is also tested against
the band inequality of Theorem 4 at every step.
Usage:  python -I reference_check.py [outdir]
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from hb_solver import *
import run_validation as rv

out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
PROFILE = '3_crossing_amp0.10'
TIMES = (0.1, 0.5, 1.0, 2.0)
RUNS = (('coarse', 100, 4e-3), ("fine", 400, 5e-4))
lines = ['n,k,run,N,dt,t,E,Y_minus,Y_plus,halfwidth_over_eta']
worst_band = 0.0
for n in (0.5, 2.0):
    res = {}
    for name, N, dt in RUNS:
        M = Model(n, 2.0, N=N, dt=dt)
        s0 = rv.profile(M, PROFILE)
        rec = M.run(s0, 2.0)
        t = np.array([r[0] for r in rec]); E = np.array([r[2] for r in rec]); D = np.array([r[3] for r in rec])
        res[name] = (M, t, E, D, rec)
        for tt in TIMES:
            m = int(round(tt / dt))
            sf = np.append(rec[m][1], 0.0)
            Ym, Yp = rv.level_points(M.y, sf)
            eta = np.sqrt(H * D[m]) / (RHO * ASTAR)
            ratio = max(YSTAR - Ym, Yp - YSTAR, 0.0) / eta if not (np.isnan(Ym) or np.isnan(Yp)) else float('nan')
            lines.append('%g,%g,%s,%d,%g,%g,%.6e,%.6f,%.6f,%.4f' % (n, 2.0, name, N, dt, tt, E[m], Ym, Yp, ratio))
        if name == 'fine':
            for m in range(1, len(t)):
                sf = np.append(rec[m][1], 0.0)
                Ym, Yp = rv.level_points(M.y, sf)
                if np.isnan(Yp) or not sf[0] > TAU: continue
                eta = np.sqrt(H * D[m]) / (RHO * ASTAR)
                if eta < YSTAR:
                    worst_band = max(worst_band, max(YSTAR - Ym, Yp - YSTAR, 0.0) / eta)
open(os.path.join(out, 'reference_check.csv'), 'w').write('\n'.join(lines) + '\n')
print('\n'.join(lines))
print('refined run: largest ratio of actual half-width to eta over all steps with eta < Y*: %.3f' % worst_band)
assert worst_band <= 1 + 1e-9, 'band guarantee violated in the refined run'
