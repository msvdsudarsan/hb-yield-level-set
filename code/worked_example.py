"""Worked example in physical units (Section 7.6 of the article).

Bingham paste (n = 1) started from rest. Prints the steady yield height, the
initial energy, the guaranteed decay constants with and without feedback, and
the guaranteed half-width eta(t) of the yield band (Corollary 2(a)).
"""
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

H, rho, tauY, a, K = 0.05, 1500.0, 60.0, 2.0, 1.0   # m, kg/m^3, Pa, m/s^2, Pa s
rhokH = 2.0                                          # rho * k * H
Ys = H - tauY / (rho * a)

# smallest positive root of  w*cot(w*H) = -rho*k  in [pi/(2H), pi/H)
rk = rhokH / H
wk = brentq(lambda w: w * np.cos(w * H) / np.sin(w * H) + rk,
            np.pi / (2 * H) + 1e-9, np.pi / H - 1e-9)
w0 = np.pi / (2 * H)
lam_k, lam_0 = 2 * wk**2 * K / rho, 2 * w0**2 * K / rho   # Theorem 2, Lambda = 1/K

# E(0) = rho * int Phi*(S*) dy with Phi*(S) = (S - tauY)_+^2 / (2K)
Sstar = lambda y: rho * a * (H - y)
E0 = rho * quad(lambda y: max(Sstar(y) - tauY, 0.0) ** 2 / (2 * K), 0, H, points=[Ys])[0]
assert abs(E0 - rho**3 * a**2 * Ys**3 / (6 * K)) < 1e-6 * E0

def eta(t, lam):
    return np.sqrt(2 * H * E0 / (rho**2 * a**2 * t) * np.exp(-lam * t / 2))

print(f"Y* = {Ys:.4f} m,  E(0) = {E0:.4e} Pa^2 s/m")
print(f"omega_k = {wk:.3f} 1/m, lambda_k = {lam_k:.3f} 1/s;  omega_0 = {w0:.3f} 1/m, lambda_0 = {lam_0:.3f} 1/s;  ratio = {lam_k / lam_0:.3f}")
print("  t (s)   eta, feedback (mm)   eta, no feedback (mm)")
for t in (1, 2, 4, 6, 10):
    print(f"  {t:5.1f}   {1e3 * eta(t, lam_k):14.4f}   {1e3 * eta(t, lam_0):18.4f}")
for target in (1e-3, 5e-4):
    t_k = brentq(lambda t: eta(t, lam_k) - target, 0.05, 200)
    t_0 = brentq(lambda t: eta(t, lam_0) - target, 0.05, 200)
    print(f"eta <= {1e3 * target:.1f} mm after {t_k:.2f} s (feedback), {t_0:.2f} s (none)")
