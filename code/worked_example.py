# Article: "Dissipation Bounds for Yield-Surface Relaxation in a Herschel–Bulkley Layer with Plate Feedback"
# Journal: Nonlinear Analysis: Real World Applications
# Authors: Sri Venkata Durga Sudarsan Madhyannapu, Lakshmi Appidi, Kankipati Subbarao, A. Savitha Mary, G. Arunagiri and V. Sravana Kumar
# Corresponding author: Sri Venkata Durga Sudarsan Madhyannapu, Department of Mathematics - School of Sciences, Humanities and Management,
# Dr. RVR NRI Institute of Technology (Deemed to be University), Pothavarapadu Village, Agiripalli Mandal, Eluru District, Andhra Pradesh - 521212, India; msvdsudarsan@gmail.com
# Supplementary material
"""Worked examples in physical units (Sections 7.6 and 7.7 of the article).

Case 1: cement paste (w/c = 0.45), treated as a Bingham fluid (n = 1).
Case 2: kaolin slurry (run 1 of the laboratory study cited in Section 7.7), a Herschel-Bulkley fluid with n < 1.
Both start from rest (v0 = 0). The script prints the steady yield height, the initial energy,
the guaranteed decay constants with and without feedback (Theorem 2, n <= 1), the guaranteed half-width
eta(t) of the yield band (Corollary 2(a)) and, for case 1, the effect of the gain.
"""
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq


def omega(H, rk):
    """Smallest positive root of  w*cot(w*H) = -rho*k  in [pi/(2H), pi/H)  (rk = rho*k)."""
    if rk == 0:
        return np.pi / (2 * H)
    return brentq(lambda w: w * np.cos(w * H) / np.sin(w * H) + rk,
                  np.pi / (2 * H) + 1e-9, np.pi / H - 1e-9)


def case(name, H, rho, tauY, a, K, n, rhokH, times, gains=None):
    Ys = H - tauY / (rho * a)
    Smax = rho * a * H
    Lam = K ** (-1.0 / n) / n * (Smax - tauY) ** (1.0 / n - 1.0)          # equation (16)
    lam_of = lambda w: 2 * w**2 / (rho * Lam)
    wk, w0 = omega(H, rhokH / H), omega(H, 0.0)
    lam_k, lam_0 = lam_of(wk), lam_of(w0)
    # E(0) = rho * int Phi*(S*) dy,  Phi*(S) = n/(n+1) K^(-1/n) (S - tauY)_+^((n+1)/n)
    Phis = lambda S: n / (n + 1) * K ** (-1.0 / n) * max(S - tauY, 0.0) ** ((n + 1) / n)
    E0 = rho * quad(lambda y: Phis(rho * a * (H - y)), 0, H, points=[Ys])[0]
    if n == 1:
        assert abs(E0 - rho**3 * a**2 * Ys**3 / (6 * K)) < 1e-6 * E0
    eta = lambda t, lam: np.sqrt(2 * H * E0 / (rho**2 * a**2 * t) * np.exp(-lam * t / 2))
    print(f"=== {name} ===")
    print(f"n = {n}, H = {H} m, rho = {rho}, tauY = {tauY} Pa, K = {K}, a* = {a} m/s^2, rho*k*H = {rhokH}")
    print(f"S*(0) = {Smax:.2f} Pa, tauY/(rho a H) = {tauY / Smax:.3f}, Y* = {Ys:.4f} m")
    print(f"Lambda = {Lam:.4g}, E(0) = {E0:.4e} Pa^2 s/m")
    print(f"omega_k = {wk:.3f} 1/m, lambda_k = {lam_k:.3f} 1/s;  omega_0 = {w0:.3f} 1/m, lambda_0 = {lam_0:.3f} 1/s;  ratio = {lam_k / lam_0:.3f}")
    print(f"plate acceleration bounds: {a} to {a * (1 + rhokH * Ys / H):.3f} m/s^2")
    print("  t (s)   eta, feedback (mm)   eta, no feedback (mm)   interval (feedback, mm)")
    for t in times:
        e = 1e3 * eta(t, lam_k)
        print(f"  {t:5.2f}   {e:14.4f}   {1e3 * eta(t, lam_0):18.4f}   [{1e3 * Ys - e:.2f}, {1e3 * Ys + e:.2f}]")
    for t in (None,):
        pass
    for tgt in (1e-3, 5e-4):
        tk = brentq(lambda t: eta(t, lam_k) - tgt, 1e-3, 1e4)
        t0 = brentq(lambda t: eta(t, lam_0) - tgt, 1e-3, 1e4)
        print(f"eta <= {1e3 * tgt:.1f} mm after {tk:.2f} s (feedback), {t0:.2f} s (none)")
    print(f"eta = 1 mm corresponds to D = {(rho * a * 1e-3) ** 2 / H:.4g} Pa^2/m")
    print(f"half-life of the guaranteed energy: {np.log(2) / lam_k:.3f} s (feedback), {np.log(2) / lam_0:.3f} s (none)")
    print(f"eta < Y* from t = {brentq(lambda t: eta(t, lam_k) - Ys, 1e-6, 1e3):.4f} s (feedback), {brentq(lambda t: eta(t, lam_0) - Ys, 1e-6, 1e3):.4f} s (none)")
    if gains:
        print(" rho*k*H   omega_k*H   lambda (1/s)   lambda/lambda_0   time to eta <= 1 mm (s)")
        for g in gains:
            w = omega(H, g / H); lam = lam_of(w)
            t1 = brentq(lambda t: eta(t, lam) - 1e-3, 1e-3, 1e4)
            print(f"{g:8.1f}   {w * H:9.4f}   {lam:12.3f}   {lam / lam_0:15.3f}   {t1:10.2f}")
    print()


# Case 1: Teixeira et al. (2014), w/c = 0.45, 20 min, K = (1.2*100 - 47)/100
case("cement paste", 0.05, 1900.0, 47.0, 1.25, 0.73, 1.0, 2.0, (1, 2, 4, 6, 8, 10), gains=(0.0, 0.5, 2.0, 8.0, 50.0))
# Case 2: Balmforth, Forterre and Pouliquen (2009), run 1: 48 % kaolin, h = 2.2 cm
case("kaolin slurry", 0.022, 1400.0, 16.0, 1.30, 15.5, 0.32, 2.0, (0.1, 0.2, 0.3, 0.5, 1.0), gains=(0.0, 0.5, 2.0, 8.0))
