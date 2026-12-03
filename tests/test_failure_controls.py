# Article: "Dissipation Bounds for Yield-Surface Relaxation in a Herschel–Bulkley Layer with Plate Feedback"
# Journal: Nonlinear Analysis: Real World Applications
# Authors: Sri Venkata Durga Sudarsan Madhyannapu, Lakshmi Appidi, Kankipati Subbarao, A. Savitha Mary, G. Arunagiri and V. Sravana Kumar
# Corresponding author: Sri Venkata Durga Sudarsan Madhyannapu, Department of Mathematics - School of Sciences, Humanities and Management,
# Dr. RVR NRI Institute of Technology (Deemed to be University), Pothavarapadu Village, Agiripalli Mandal, Eluru District, Andhra Pradesh - 521212, India; msvdsudarsan@gmail.com
# Supplementary material
"""Automated failure controls. Exit code 0 only if every control FAILS the way it must (and the clean case passes).
Run:  python -I tests/test_failure_controls.py   (from the repository root)"""
import sys, os
if __name__ != "__main__":
    import pytest
    pytest.skip("directed script: run  python -I tests/test_failure_controls.py", allow_module_level=True)
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'code'))
from hb_solver import *   # noqa
ok = True
def check(name, cond):
    global ok; print(('PASS  ' if cond else 'FAIL  ') + name); ok &= bool(cond)

# C1: Newton iteration cap too small must RAISE NewtonError (never a silent non-converged step)
M = Model(2.0, 2.0, N=100, dt=4e-3); M.MAXIT = 2
try:
    M.run(0.3 * M.Sstar, 0.2); raised = False
except NewtonError:
    raised = True
check('C1 Newton cap of 2 iterations raises NewtonError', raised)
# C1b: the same case with the default cap must converge with residual <= TOL (clean case passes)
M = Model(2.0, 2.0, N=100, dt=4e-3); M.run(0.3 * M.Sstar, 0.2)
check('C1b default cap converges, all residuals <= TOL', all(x[3] and x[2] <= M.TOL for x in M.newton_log))
# C2: tolerance too tight to reach in floating point must raise, not return
M = Model(2.0, 8.0, N=100, dt=4e-3); M.TOL = 1e-17
try:
    M.run(0 * M.Sstar, 0.1); raised = False
except NewtonError:
    raised = True
check('C2 unreachable TOL=1e-17 raises NewtonError', raised)
# C3: wrong forcing must destroy the stationary reference state; correct forcing preserves it
d = {}
for bug in (False, True):
    M = Model(1.0, 2.0, N=100, dt=4e-3, forcing_bug=bug); rec = M.run(M.Sstar.copy(), 0.4)
    d[bug] = max(np.max(np.abs(r[1] - M.Sstar)) for r in rec)
check('C3 reference drift: correct < 1e-9 and wrong-forcing > 1e-2 (%.1e, %.1e)' % (d[False], d[True]), d[False] < 1e-9 and d[True] > 1e-2)
# C4: a corrupted dissipation series must violate the monotonicity check
M = Model(1.0, 2.0, N=100, dt=4e-3); rec = M.run(M.Sstar + 0.2 * np.sin(np.pi * M.y[:100]), 0.4)
D = np.array([r[3] for r in rec]); Db = D.copy(); Db[50] *= 1.5
check('C4 D-monotonicity accepts true run and rejects corrupted run',
      np.max(D[2:] - D[1:-1]) < 1e-12 and np.max(Db[2:] - Db[1:-1]) > 1e-3)
# C5: the pass/fail gate of the Table 2 theorem checks (run_validation.py) must accept a clean run and reject
# (a) a run with the wrong forcing term and (b) each admissible-value check pushed past its limit
import tempfile, importlib
sys.argv = [sys.argv[0], tempfile.mkdtemp()]
rv = importlib.import_module('run_validation')
clean, _ = rv.run_case((1.0, 2.0, '3_crossing_amp0.10', 100, 4e-3, 0.4, 0.0, 0))
wrong, _ = rv.run_case((1.0, 2.0, '3_crossing_amp0.10', 100, 4e-3, 0.4, 0.0, 0, True))
check('C5a clean run passes the gate, wrong-forcing run is rejected (%d checks fail)' % len(rv.theorem_violations(wrong)),
      rv.theorem_violations(clean) == [] and len(rv.theorem_violations(wrong)) >= 3)
for col, hi, lo in rv.GATE:
    row = dict(clean); row[col] = (1.0 if hi is not None else -1.0)
    check('C5b %s pushed past its limit is the only check that fails' % col, rv.theorem_violations(row) == [col])
# C6: run_validation.main must stop with a non-zero exit when a check fails
rv.theorem_violations = lambda r: ['planted']
try:
    rv.main(); stopped = False
except SystemExit as e:
    stopped = bool(e.code)
check('C6 main() exits non-zero when a theorem check fails', stopped)
# P1 (consistency, not a failure control): positivity without any upper barrier. Large v0 well above beta(S_*+C) for moderate C.
M = Model(1.0, 2.0, N=100, dt=4e-3); y = M.y[:100]
s0 = M.Sstar + 40.0 * np.exp(-((y - 0.3) / 0.05) ** 2)          # tall spike, no useful upper barrier
rec = M.run(s0, 0.3); smin = min(r[1].min() for r in rec)
check('P1 positivity from large v0 with no upper barrier (min s = %.2e >= -1e-10)' % smin, smin >= -1e-10)
print('ALL CONTROLS BEHAVED AS REQUIRED' if ok else 'CONTROL FAILURE'); sys.exit(0 if ok else 1)
