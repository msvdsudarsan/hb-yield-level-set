# Article: "Dissipation Bounds for Yield-Surface Relaxation in a Herschel–Bulkley Layer with Plate Feedback"
# Journal: Nonlinear Analysis: Real World Applications
# Authors: Sri Venkata Durga Sudarsan Madhyannapu, Lakshmi Appidi, Kankipati Subbarao, A. Savitha Mary, G. Arunagiri and V. Sravana Kumar
# Corresponding author: Sri Venkata Durga Sudarsan Madhyannapu, Department of Mathematics - School of Sciences, Humanities and Management,
# Dr. RVR NRI Institute of Technology (Deemed to be University), Pothavarapadu Village, Agiripalli Mandal, Eluru District, Andhra Pradesh - 521212, India; msvdsudarsan@gmail.com
# Supplementary material
"""Front-existence flags and onset times for the main matrix (same cases as run_validation.py)."""
import sys, os, csv
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hb_solver import *
import run_validation as R
OUT = sys.argv[1] if len(sys.argv) > 1 else '../results'

def one(a):
    n, k, p, cid = a
    M = Model(n, k, N=R.N_MAT, dt=R.DT_MAT); s0 = R.profile(M, p)
    rec = M.run(s0, R.T_MAT)
    t = np.array([r[0] for r in rec]); D = np.array([r[3] for r in rec])
    exist = []; appl = []; viol = 0
    for m in range(1, len(t)):
        sf = np.append(rec[m][1], 0.0)
        Ym, Yp = level_points(M.y, sf)
        e = bool(rec[m][1][0] > TAU and not np.isnan(Ym))
        eta = np.sqrt(H * D[m]) / (RHO * ASTAR)
        ap = bool(eta < YSTAR)          # theorem: eta<Y* forces a yield-level crossing
        exist.append(e); appl.append(ap)
        if ap and not e: viol += 1
    exist = np.array(exist); appl = np.array(appl); tt = t[1:]
    on = lambda x: (tt[x.argmax()] if x.any() else float('nan'))
    return dict(case_id=cid, n=n, k=k, profile=p, front_exists_fraction=exist.mean(),
                front_exists_at_T=bool(exist[-1]), first_front_time=on(exist),
                bound_applicable_fraction=appl.mean(), first_bound_applicable_time=on(appl),
                steps_bound_applicable_but_no_front=viol)

if __name__ == '__main__':
    cases = []; cid = 0
    for n in (0.5, 1.0, 2.0):
        for k in (0.0, 0.5, 2.0, 8.0):
            for p in R.PROFILES:
                cases.append((n, k, p, cid)); cid += 1
    with Pool() as pool: rows = pool.map(one, cases)
    with open(os.path.join(OUT, 'front_flags.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print('rows', len(rows), 'total violations (bound applicable, no front):', sum(r['steps_bound_applicable_but_no_front'] for r in rows))
    print('runs with front never existing:', sum(r['front_exists_fraction'] == 0 for r in rows))
