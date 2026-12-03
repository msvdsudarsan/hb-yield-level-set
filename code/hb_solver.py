# Article: "Dissipation Bounds for Yield-Surface Relaxation in a Herschel–Bulkley Layer with Plate Feedback"
# Journal: Nonlinear Analysis: Real World Applications
# Authors: Sri Venkata Durga Sudarsan Madhyannapu, Lakshmi Appidi, Kankipati Subbarao, A. Savitha Mary, G. Arunagiri and V. Sravana Kumar
# Corresponding author: Sri Venkata Durga Sudarsan Madhyannapu, Department of Mathematics - School of Sciences, Humanities and Management,
# Dr. RVR NRI Institute of Technology (Deemed to be University), Pothavarapadu Village, Agiripalli Mandal, Eluru District, Andhra Pradesh - 521212, India; msvdsudarsan@gmail.com
# Supplementary material
"""
Solver: implicit Euler for the EXACT (unregularized) Herschel-Bulkley
enthalpy graph, P1 finite elements with mass lumping.

    rho*beta(s)_t = s_yy,  s(H)=0,
    s_y(0) = rho*k*(s(0)-S0) - rho*a_*          (acceleration feedback)
    beta(s) = K^(-1/n) (s-tauY)_+^(1/n)

Each time step is the convex problem
    min_s  1/2 s^T A s - F^T s + (rho/dt) sum_i w_i [ Phi*(s_i) - v_prev_i s_i ]
whose Euler-Lagrange equation is the implicit step.  Phi* is C^1 with
Phi*' = beta, so no regularization of the graph is needed.  An optional
eps-regularization of the constitutive graph is available only for the sensitivity test.

This is a numerical experiment on a discrete problem; it is not a proof.
"""
import numpy as np
from scipy.linalg import solve_banded

H, RHO, TAU, K = 1.0, 1.0, 0.5, 1.0
YSTAR = 0.6
ASTAR = TAU / (RHO * (H - YSTAR))          # 1.25
S0W = RHO * ASTAR * H                       # S_*(0)


class NewtonError(RuntimeError):
    pass


class Model:
    def __init__(self, n, k, N=200, dt=2e-3, eps=0.0, forcing_bug=False):
        self.n, self.k, self.N, self.dt, self.eps = n, k, N, dt, eps
        self.h = H / N
        self.y = np.linspace(0, H, N + 1)
        w = np.full(N, self.h); w[0] = self.h / 2          # unknown nodes 0..N-1
        self.w = w
        h = self.h
        diag = np.full(N, 2.0 / h); diag[0] = 1.0 / h + RHO * k
        off = np.full(N - 1, -1.0 / h)
        self.diag, self.off = diag, off
        F = np.zeros(N)
        F[0] = RHO * ASTAR * (1 + RHO * k * H) if not forcing_bug else RHO * ASTAR * RHO * k * H
        self.F = F
        self.Sstar = RHO * ASTAR * (H - self.y[:N])
        self.vstar = self.beta(self.Sstar)

    # ---- constitutive functions (exact graph, or eps-regularization)
    def beta(self, s):
        p = np.maximum(s - TAU, 0.0); n, e = self.n, self.eps
        if e == 0:
            return K ** (-1 / n) * p ** (1 / n)
        return K ** (-1 / n) * ((p + e) ** (1 / n) - e ** (1 / n))

    def dbeta(self, s):
        """Jacobian-only derivative of beta (NOT used in the residual): zero at s==tau_Y, yielded side capped at 1e12."""
        p = s - TAU; n, e = self.n, self.eps
        out = np.zeros_like(p); m = p > 0
        out[m] = K ** (-1 / n) / n * (p[m] + e) ** (1 / n - 1) if e > 0 else \
            K ** (-1 / n) / n * np.maximum(p[m], 1e-14) ** (1 / n - 1)
        return np.minimum(out, 1e12)

    def phistar(self, s):
        p = np.maximum(s - TAU, 0.0); n, e = self.n, self.eps; q = (n + 1) / n
        if e == 0:
            return n / (n + 1) * K ** (-1 / n) * p ** q
        return K ** (-1 / n) * (n / (n + 1) * ((p + e) ** q - e ** q) - e ** (1 / n) * p)

    # ---- operators
    def Amul(self, s):
        out = self.diag * s
        out[:-1] += self.off * s[1:]
        out[1:] += self.off * s[:-1]
        return out

    def energy(self, s):
        """E = rho * sum w [Phi*(S*) - Phi*(s) - beta(s)(S* - s)]  (dual Bregman form)."""
        d = self.phistar(self.Sstar) - self.phistar(s) - self.beta(s) * (self.Sstar - s)
        return RHO * np.sum(self.w * d)

    def dissipation(self, s):
        r = np.append(s - self.Sstar, 0.0)
        return np.sum(np.diff(r) ** 2) / self.h + RHO * self.k * r[0] ** 2

    # ---- one implicit step (damped Newton on a strictly convex functional)
    # Method: DAMPED MODIFIED NEWTON with
    #   (i)  Jacobian derivative dbeta: set to ZERO at the exact kink s == tau_Y (mask p > 0, a branch choice);
    #        on the yielded side p > 0 it is K^(-1/n)/n * max(p,1e-14)^(1/n-1), CAPPED at 1e12 (relevant for n > 1,
    #        where beta' is unbounded as s -> tau_Y+);
    #   (ii) acceptance of an iterate ONLY if the EXACT, unregularized discrete residual (true graph beta, no cap,
    #        no branch choice) satisfies max|g| <= TOL. The exact residual is the certificate; otherwise NewtonError.
    # Scale of terms: |F|_inf = rho a*(1+rho k H) (11.25 for k=8); stiffness diagonal about 2N/H + rho k
    # (grows with N; not bounded by 200 for N=400).
    TOL = 1e-10          # absolute max-norm of the exact discrete Euler-Lagrange residual
    MAXIT = 100

    def step(self, s_guess, vprev):
        """Returns (s, info) with info = dict(iters, residual, converged).
        Raises NewtonError if the residual tolerance is not met."""
        c = RHO / self.dt
        def J(s):
            return (0.5 * s @ self.Amul(s) - self.F @ s
                    + c * np.sum(self.w * (self.phistar(s) - vprev * s)))
        def grad(s):
            return self.Amul(s) - self.F + c * self.w * (self.beta(s) - vprev)
        s = s_guess.copy(); g = grad(s); it = 0
        while np.max(np.abs(g)) > self.TOL and it < self.MAXIT:
            ab = np.zeros((3, self.N))
            ab[0, 1:] = self.off
            ab[1] = self.diag + c * self.w * self.dbeta(s)
            ab[2, :-1] = self.off
            d = -solve_banded((1, 1), ab, g)
            J0, slope, gn0 = J(s), g @ d, np.max(np.abs(g))
            a, ok = 1.0, False
            while a > 1e-12:
                sn = s + a * d; Jn = J(sn)
                # Armijo on J, with a round-off slack; fall back to residual decrease
                # when J differences are below double-precision resolution.
                if Jn <= J0 + 1e-4 * a * slope + 1e-14 * (1 + abs(J0)):
                    gn = grad(sn)
                    if np.max(np.abs(gn)) < gn0 or Jn < J0:
                        ok = True; break
                a *= 0.5
            if not ok:      # fallback: residual-decrease line search (J is below round-off resolution)
                a = 1.0
                while a > 1e-12:
                    sn = s + a * d; gn = grad(sn)
                    if np.max(np.abs(gn)) < gn0:
                        ok = True; break
                    a *= 0.5
            if not ok:
                break
            s, g = sn, gn; it += 1
        res = float(np.max(np.abs(g)))      # residual recomputed at the returned iterate
        info = dict(iters=it, residual=res, converged=bool(res <= self.TOL))
        if not info['converged']:
            raise NewtonError('Newton did not reach TOL: residual %.3e after %d iterations' % (res, it))
        return s, info

    def ainv_inf(self):
        """||A^{-1}||_inf of the (M-matrix) stiffness matrix A. For one step, with exact solution s*, the
        mean-value form  g(s)-g(s*) = Jt (s-s*)  with Jt = A + diag(c w beta'_mean) >= A (M-matrix), so
        0 <= Jt^{-1} <= A^{-1} and  ||s-s*||_inf <= ||A^{-1}||_inf * max|g(s)|.  Per-step only (see test report)."""
        A = np.diag(self.diag) + np.diag(self.off, 1) + np.diag(self.off, -1)
        return float(np.max(np.linalg.solve(A, np.ones(self.N))))

    def run(self, s0, T, record_every=1):
        """s0: initial stress profile on nodes 0..N-1 (only v0=beta(s0) is used)."""
        N = self.N; steps = int(round(T / self.dt))
        s = s0.copy(); v = self.beta(s)
        rec = []; self.newton_log = []
        def log(m, s):
            rec.append((m * self.dt, s.copy(), self.energy(s), self.dissipation(s)))
        log(0, s)
        for m in range(1, steps + 1):
            s, info = self.step(s, v)
            self.newton_log.append((m, info['iters'], info['residual'], info['converged']))
            v = self.beta(s)
            if m % record_every == 0:
                log(m, s)
        return rec


# ---------------- front / level-set diagnostics
def level_points(y, s):
    """Return (first crossing Y_minus, last point Y_plus) of {s = tauY} on the P1 interpolant
    (y has N+1 nodes, s has N+1 values with s[N]=0)."""
    pts = []
    for i in range(len(s) - 1):
        a, b = s[i] - TAU, s[i + 1] - TAU
        if a == 0: pts.append(y[i])
        if a * b < 0:
            pts.append(y[i] + (y[i + 1] - y[i]) * a / (a - b))
    if s[-1] == TAU: pts.append(y[-1])
    first = next((y[i] + (y[i+1]-y[i]) * (s[i]-TAU) / (s[i]-s[i+1])
                  for i in range(len(s) - 1) if s[i] > TAU >= s[i + 1]), np.nan)
    return first, (max(pts) if pts else np.nan)


def minimal_delta_C(model, s0):
    S = model.Sstar; m = S > 1e-9
    delta = max(0.0, np.max((S[m] - s0[m]) / S[m]))
    C = max(0.0, np.max(s0 - S))
    return delta, C
