# Article: "Dissipation Bounds for Yield-Surface Relaxation in a Herschel–Bulkley Layer with Plate Feedback"
# Journal: Nonlinear Analysis: Real World Applications
# Authors: Sri Venkata Durga Sudarsan Madhyannapu, Lakshmi Appidi, Kankipati Subbarao, A. Savitha Mary, G. Arunagiri and V. Sravana Kumar
# Corresponding author: Sri Venkata Durga Sudarsan Madhyannapu, Department of Mathematics - School of Sciences, Humanities and Management,
# Dr. RVR NRI Institute of Technology (Deemed to be University), Pothavarapadu Village, Agiripalli Mandal, Eluru District, Andhra Pradesh - 521212, India; msvdsudarsan@gmail.com
# Supplementary material
"""Failure control + convergence / regularization tables (reads ../results/all_runs.csv)."""
import sys, os, csv
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from hb_solver import *
OUT = sys.argv[1] if len(sys.argv) > 1 else '../results'
rows = list(csv.DictReader(open(os.path.join(OUT, 'all_runs.csv'))))
# --- control 1: reference state must be stationary; wrong forcing must break it
res = {}
for bug in (False, True):
    M = Model(1.0, 2.0, N=100, dt=4e-3, forcing_bug=bug)
    rec = M.run(M.Sstar.copy(), 0.4)
    drift = max(np.max(np.abs(r[1] - M.Sstar)) for r in rec)
    res[bug] = drift
print('reference drift  correct forcing: %.3e   wrong forcing (control): %.3e' % (res[False], res[True]))
assert res[False] < 1e-9 and res[True] > 1e-2, 'control failed'
# --- control 2: the D-monotonicity / band checks must reject a corrupted D series
M = Model(1.0, 2.0, N=100, dt=4e-3)
s0 = M.Sstar + 0.2 * np.sin(np.pi * M.y[:100])
rec = M.run(s0, 0.4); D = np.array([r[3] for r in rec])
D_bad = D.copy(); D_bad[50] *= 1.5
print('D increase (true run): %.2e ; (corrupted control): %.2e' % (np.max(D[2:] - D[1:-1]), np.max(D_bad[2:] - D_bad[1:-1])))
assert np.max(D[2:] - D[1:-1]) < 1e-12 and np.max(D_bad[2:] - D_bad[1:-1]) > 1e-3
# --- tables
def sel(**kw):
    return [r for r in rows if all(float(r[k]) == v for k, v in kw.items() if k not in ('profile',))
            and ('profile' not in kw or r['profile'] == kw['profile'])]
with open(os.path.join(OUT, 'convergence.csv'), 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['test', 'value', 'Yfront_T', 'E_T', 'D_T'])
    for r in rows:
        if float(r['T']) == 0.4 and r['n'] == '1.0':
            tag = 'N' if r['dt'] == '0.004' and r['N'] != '100' else None
    for r in rows:
        if float(r['T']) == 0.4:
            w.writerow(['N=%s dt=%s' % (r['N'], r['dt']), '', r['Yminus_T'], r['E_T'], r['D_T']])
    for r in rows:
        if float(r['T']) == 1.0:
            w.writerow(['n=%s eps=%s' % (r['n'], r['eps']), '', r['Yminus_T'], r['E_T'], r['D_T']])
print(open(os.path.join(OUT, 'convergence.csv')).read())
print('CONTROLS PASSED')
