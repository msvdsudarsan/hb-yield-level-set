# Article: "Dissipation Bounds for Yield-Surface Relaxation in a Herschel–Bulkley Layer with Plate Feedback"
# Journal: Nonlinear Analysis: Real World Applications
# Authors: Sri Venkata Durga Sudarsan Madhyannapu, Lakshmi Appidi, Kankipati Subbarao, A. Savitha Mary, G. Arunagiri and V. Sravana Kumar
# Corresponding author: Sri Venkata Durga Sudarsan Madhyannapu, Department of Mathematics - School of Sciences, Humanities and Management,
# Dr. RVR NRI Institute of Technology (Deemed to be University), Pothavarapadu Village, Agiripalli Mandal, Eluru District, Andhra Pradesh - 521212, India; msvdsudarsan@gmail.com
# Supplementary material
"""Sensitivity of the guaranteed quantities of Sections 7.6 and 7.7 to the material data.

Each of tau_Y, K, rho (and n for the kaolin slurry) is changed one at a time by -20, -10, +10 and +20 %,
with the target acceleration a_* and the dimensionless gain rho*k*H held fixed (so that the dimensional gain
k = rho*k*H/(rho*H) changes together with rho). For the density a second set of rows, "rho (k fixed)", keeps
the dimensional gain k at its baseline value, so that rho*k*H changes in proportion to rho. The two
conventions are reported separately and are not mixed. Table 5 of the paper (cement paste, gain study) is
recomputed at the end and written to ../results/table5.csv. For each case the script
reports the steady yield height Y_*, the guaranteed decay constant lambda (Theorem 2(a), n <= 1) and the
guaranteed time for the half-width eta(t) of Corollary 2(a) to fall below 1 mm.
The baseline values must reproduce worked_example.py; otherwise the script stops with an error.
"""
import csv, sys, os
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq


def omega(H, rk):
    if rk == 0:
        return np.pi / (2 * H)
    return brentq(lambda w: w * np.cos(w * H) / np.sin(w * H) + rk, np.pi / (2 * H) + 1e-9, np.pi / H - 1e-9)


def guaranteed(H, rho, tauY, a, K, n, rhokH, target=1e-3):
    Ys = H - tauY / (rho * a)
    Smax = rho * a * H
    Lam = K ** (-1.0 / n) / n * (Smax - tauY) ** (1.0 / n - 1.0)
    lam = 2 * omega(H, rhokH / H) ** 2 / (rho * Lam)
    Phis = lambda S: n / (n + 1) * K ** (-1.0 / n) * max(S - tauY, 0.0) ** ((n + 1) / n)
    E0 = rho * quad(lambda y: Phis(rho * a * (H - y)), 0, H, points=[Ys])[0]
    eta = lambda t: np.sqrt(2 * H * E0 / (rho**2 * a**2 * t) * np.exp(-lam * t / 2))
    t1 = brentq(lambda t: eta(t) - target, 1e-4, 1e5)
    return Ys, lam, t1


CASES = {
    "cement paste": dict(H=0.05, rho=1900.0, tauY=47.0, a=1.25, K=0.73, n=1.0, rhokH=2.0, params=("tauY", "K", "rho")),
    "kaolin slurry": dict(H=0.022, rho=1400.0, tauY=16.0, a=1.30, K=15.5, n=0.32, rhokH=2.0, params=("tauY", "K", "rho", "n")),
}
LEVELS = (-0.20, -0.10, 0.10, 0.20)
BASE_CHECK = {"cement paste": (1.610, 6.48), "kaolin slurry": (30.184, 0.14)}

rows = []
for name, c in CASES.items():
    base = {k: c[k] for k in ("H", "rho", "tauY", "a", "K", "n", "rhokH")}
    Ys, lam, t1 = guaranteed(**base)
    lam_ref, t_ref = BASE_CHECK[name]
    if abs(lam - lam_ref) > 1e-3 * max(1, lam_ref) or abs(t1 - t_ref) > 0.006:
        sys.exit(f"baseline of {name} does not reproduce worked_example.py: lambda={lam:.3f}, t={t1:.3f}")
    rows.append((name, "baseline", 0.0, Ys, lam, t1))
    for p in c["params"]:
        for d in LEVELS:
            q = dict(base); q[p] = base[p] * (1 + d)
            Ys, lam, t1 = guaranteed(**q)
            rows.append((name, p, d, Ys, lam, t1))
    for d in LEVELS:  # density with the dimensional gain k held fixed: rho*k*H scales with rho
        q = dict(base); q["rho"] = base["rho"] * (1 + d); q["rhokH"] = base["rhokH"] * (1 + d)
        Ys, lam, t1 = guaranteed(**q)
        rows.append((name, "rho (k fixed)", d, Ys, lam, t1))

os.makedirs("../results", exist_ok=True)
with open("../results/sensitivity.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["case", "parameter", "relative_change", "Y_star_m", "lambda_1_per_s", "t_eta_1mm_s"])
    for r in rows:
        w.writerow([r[0], r[1], f"{r[2]:+.2f}", f"{r[3]:.6f}", f"{r[4]:.4f}", f"{r[5]:.3f}"])
print("case, parameter, change, Y*(mm), lambda(1/s), t(eta<=1mm)(s)")
for r in rows:
    print(f"{r[0]:14s} {r[1]:13s} {r[2]:+.2f}  {1e3*r[3]:7.2f}  {r[4]:8.3f}  {r[5]:8.2f}")

# Table 5: gain study for the cement paste; bound on the plate acceleration from Corollary 1(b), a_*(1 + rho*k*H*Y_*/H)
c = CASES["cement paste"]
t5 = []
for g in (0.0, 0.5, 2.0, 8.0, 50.0):
    q = {k: c[k] for k in ("H", "rho", "tauY", "a", "K", "n")}
    Ys, lam, t1 = guaranteed(rhokH=g, **q)
    w = omega(c["H"], g / c["H"])
    t5.append((g, w * c["H"], lam, t1, c["a"] * (1 + g * Ys / c["H"])))
lam0 = t5[0][2]
with open("../results/table5.csv", "w", newline="") as f:
    w_ = csv.writer(f)
    w_.writerow(["rho_k_H", "omega_k_H", "lambda_1_per_s", "lambda_over_lambda0", "t_eta_1mm_s", "Up_prime_bound_m_per_s2"])
    for g, wH, lam, t1, ub in t5:
        w_.writerow([f"{g:g}", f"{wH:.3f}", f"{lam:.3f}", f"{lam/lam0:.2f}", f"{t1:.1f}", f"{ub:.2f}"])
print("Table 5: rho*k*H, omega_k*H, lambda, ratio, t(1mm), bound on Up'")
for g, wH, lam, t1, ub in t5:
    print(f"{g:6g} {wH:6.3f} {lam:7.3f} {lam/lam0:5.2f} {t1:6.1f} {ub:7.2f}")
