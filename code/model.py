"""Task-automation model with optimal saving (Korinek-Suh production side).

Production with a share gamma_t of unautomated tasks and Phi_t = 1 - gamma_t:
  region 1 (gamma K > Phi L): Y = A (Phi^{1/s} K^q + gamma^{1/s} L^q)^{1/q}, q = (s-1)/s
  region 2 (gamma K <= Phi L): Y = A (K + L), R = w = A.
Optimal saving: max int e^{-rho t} C^{1-eta}/(1-eta) s.t. dK = Y - delta K - C.
Euler: dC/C = (R - rho - delta)/eta.

The saddle path is computed in two ways:
  * solve_paths_bvp: boundary-value problem on [0, T_end] with C/K at T_end set to its limit;
  * shoot: bisection on initial consumption (accurate for a few decades only).
Standard library, numpy and scipy only.
"""
import math
import numpy as np
from scipy.integrate import solve_bvp, solve_ivp


class Params:
    def __init__(self, A=0.5, rho=0.04, delta=0.1, eta=2.0, sigma=0.5, L=1.0,
                 gamma0=0.392, K0=4.6):
        self.A, self.rho, self.delta, self.eta = A, rho, delta, eta
        self.sigma, self.L, self.gamma0, self.K0 = sigma, L, gamma0, K0

    @property
    def G(self):
        return (self.A - self.rho - self.delta) / self.eta

    @property
    def astar(self):
        return (1 - self.sigma) * self.G

    @property
    def cbar(self):
        return self.A - self.delta - self.G


def prices(K, gamma, P):
    """Return Y, R, w for arrays K, gamma (L fixed)."""
    K = np.asarray(K, dtype=float)
    gamma = np.asarray(gamma, dtype=float)
    A, s, L = P.A, P.sigma, P.L
    Phi = 1.0 - gamma
    q = (s - 1.0) / s
    reg1 = gamma * K > Phi * L
    # region-1 formulas, computed safely in logs
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        tk = (1.0 / s) * np.log(Phi) + q * np.log(K)
        tl = (1.0 / s) * np.log(gamma) + q * math.log(L)
        m = np.maximum(tk, tl)
        lnS = m + np.log(np.exp(tk - m) + np.exp(tl - m))
        lnY1 = math.log(A) + lnS / q
        Y1 = np.exp(lnY1)
        # R = A^q Y^{1-q} Phi^{1/s} K^{q-1}; w likewise
        R1 = np.exp(q * math.log(A) + (1 - q) * lnY1 + tk - np.log(K))
        w1 = np.exp(q * math.log(A) + (1 - q) * lnY1 + tl - math.log(L))
    Y = np.where(reg1, Y1, A * (K + L))
    R = np.where(reg1, R1, A)
    w = np.where(reg1, w1, A)
    return Y, R, w


def c_limit(abar, P):
    """Limit of C/K on the optimal path for a hazard with limit abar."""
    g = abar / (1 - P.sigma)
    if g < P.G:
        Rs = P.rho + P.delta + P.eta * g
        return P.A * (Rs / P.A) ** P.sigma - P.delta - g
    return P.cbar


class Hazard:
    """-log(gamma_t / gamma_0) = S(t); a(t) = S'(t)."""
    def __init__(self, S, a_inf, name):
        self.S, self.a_inf, self.name = S, a_inf, name

    @staticmethod
    def constant(a):
        return Hazard(lambda t: a * np.asarray(t, dtype=float), a, 'constant %.5f' % a)

    @staticmethod
    def decaying(P, p, t0=1.0):
        """a_t = a* + sigma p/(t0+t)."""
        a0 = P.astar
        return Hazard(lambda t: a0 * np.asarray(t, dtype=float)
                      + P.sigma * p * np.log1p(np.asarray(t, dtype=float) / t0),
                      a0, 'a*+sigma*%g/(%g+t)' % (p, t0))

    @staticmethod
    def piecewise(rates, step=1.0):
        """Rate rates[j] on [j*step,(j+1)*step); last rate thereafter."""
        rates = list(rates)
        cum = np.concatenate([[0.0], np.cumsum(np.array(rates) * step)])
        def S(t):
            t = np.asarray(t, dtype=float)
            j = np.minimum((t // step).astype(int), len(rates) - 1)
            return cum[j] + np.array(rates)[j] * (t - j * step)
        return Hazard(S, rates[-1], 'piecewise')


def gamma_of(t, hz, P):
    return P.gamma0 * np.exp(-hz.S(t))


def rhs(t, y, hz, P):
    lnK, lnC = y
    K, C = np.exp(lnK), np.exp(lnC)
    g = gamma_of(t, hz, P)
    Y, R, w = prices(K, g, P)
    return np.vstack([Y / K - P.delta - C / K, (R - P.rho - P.delta) / P.eta])


def solve_paths_bvp(hz, P, T_end=400.0, n=4001, tol=1e-9, max_nodes=400000):
    t = np.linspace(0.0, T_end, n)
    cl = c_limit(hz.a_inf, P)
    if hz.a_inf == 0.0:
        # automation stops: gamma settles at gamma_inf > 0 and R -> rho + delta, so
        # C/K -> (A/Phi_inf)((rho+delta)/A)^sigma - delta
        Phi_inf = 1.0 - float(gamma_of(np.array([T_end]), hz, P)[0])
        cl = (P.A / Phi_inf) * ((P.rho + P.delta) / P.A) ** P.sigma - P.delta
    g0 = min(hz.a_inf / (1 - P.sigma), P.G)
    lnK = math.log(P.K0) + g0 * t
    lnC = lnK + math.log(cl)
    y0 = np.vstack([lnK, lnC])

    def bc(ya, yb):
        return np.array([ya[0] - math.log(P.K0), yb[1] - yb[0] - math.log(cl)])

    sol = solve_bvp(lambda tt, yy: rhs(tt, yy, hz, P), bc, t, y0, tol=tol,
                    max_nodes=max_nodes)
    if not sol.success:
        raise RuntimeError('BVP failed: ' + sol.message + ' ' + hz.name)
    return sol


def path_from_C0(lnC0, hz, P, T, t_eval):
    sol = solve_ivp(lambda tt, yy: rhs(tt, yy.reshape(2, 1), hz, P).ravel(),
                    (0.0, T), [math.log(P.K0), lnC0], method='DOP853',
                    rtol=1e-12, atol=1e-12, t_eval=t_eval, dense_output=False)
    return sol


def shoot(hz, P, T_probe=150.0, lo=None, hi=None, iters=200):
    """Bisection on ln C0: too high -> C/K explodes or K collapses; too low -> C/K -> 0."""
    if lo is None:
        lo = math.log(1e-6)
    if hi is None:
        Y0, _, _ = prices(np.array([P.K0]), np.array([P.gamma0]), P)
        hi = math.log(P.K0 + float(Y0[0]) * 5)
    cl = c_limit(hz.a_inf, P)

    def classify(lnC0):
        def ev_hi(t, y):
            return (y[1] - y[0]) - math.log(20.0 * (P.A + 1.0))
        ev_hi.terminal = True
        def ev_lo(t, y):
            return (y[1] - y[0]) - math.log(1e-3 * cl)
        ev_lo.terminal = True
        sol = solve_ivp(lambda tt, yy: rhs(tt, yy.reshape(2, 1), hz, P).ravel(),
                        (0.0, T_probe), [math.log(P.K0), lnC0], method='DOP853',
                        rtol=1e-11, atol=1e-12, events=[ev_hi, ev_lo])
        if sol.t_events[0].size:
            return +1
        if sol.t_events[1].size:
            return -1
        c_end = math.exp(sol.y[1, -1] - sol.y[0, -1])
        return +1 if c_end > cl else -1

    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if mid == lo or mid == hi:
            break
        if classify(mid) > 0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def outcomes(sol, hz, P, t):
    y = sol.sol(t)
    K, C = np.exp(y[0]), np.exp(y[1])
    g = gamma_of(t, hz, P)
    Y, R, w = prices(K, g, P)
    return dict(t=t, K=K, C=C, Y=Y, R=R, w=w, gamma=g, LS=w * P.L / Y)


def trapz(y, x):
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))
