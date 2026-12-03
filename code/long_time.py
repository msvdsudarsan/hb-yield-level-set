# Article: "Dissipation Bounds for Yield-Surface Relaxation in a Herschel–Bulkley Layer with Plate Feedback"
# Journal: Nonlinear Analysis: Real World Applications
# Authors: Sri Venkata Durga Sudarsan Madhyannapu, Lakshmi Appidi, Kankipati Subbarao, A. Savitha Mary, G. Arunagiri and V. Sravana Kumar
# Corresponding author: Sri Venkata Durga Sudarsan Madhyannapu, Department of Mathematics - School of Sciences, Humanities and Management,
# Dr. RVR NRI Institute of Technology (Deemed to be University), Pothavarapadu Village, Agiripalli Mandal, Eluru District, Andhra Pradesh - 521212, India; msvdsudarsan@gmail.com
# Supplementary material
"""Long-time energy decay, exact graph: local log-log slope vs the proved upper-bound exponent."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from hb_solver import *
out = sys.argv[1] if len(sys.argv) > 1 else '../results'
lines = ['n,k,t_lo,t_hi,local_loglog_slope,proved_bound_exponent -(n+1)/(n-1),E(t_lo),E(t_hi)']
for n, T in ((1.5, 40.0), (2.0, 40.0), (3.0, 40.0)):
    M = Model(n, 2.0, N=100, dt=0.02)
    amp = 0.04
    s0 = M.Sstar + amp * np.sin(np.pi * M.y[:100] / H) * (1 - M.y[:100]) * 4
    rec = M.run(s0, T)
    t = np.array([r[0] for r in rec]); E = np.array([r[2] for r in rec])
    for lo, hi in ((0.5, 1), (1, 2), (2, 5), (5, 10), (10, 20), (20, 40)):
        i, j = int(lo / M.dt), int(hi / M.dt)
        if E[j] > 1e-300 and E[i] > 0:
            sl = (np.log(E[j]) - np.log(E[i])) / (np.log(t[j]) - np.log(t[i]))
            lines.append('%g,%g,%g,%g,%.3f,%.3f,%.3e,%.3e' % (n, 2.0, lo, hi, sl, -(n + 1) / (n - 1), E[i], E[j]))
open(os.path.join(out, 'long_time.csv'), 'w').write('\n'.join(lines) + '\n')
print('\n'.join(lines))
