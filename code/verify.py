"""Numerical checks of Theorems 1 and 3 and Proposition 2 of the paper.

A. Theorem 1 (limits under optimal saving): for 3 parameter sets and 5 constant rates each, the saddle path is
   solved as a boundary-value problem on [0, T_end] for two values of T_end; reported: labor share, return on
   capital, C/K and growth rates late in the sample against the limits of Theorem 1; and, for eta <= 1, the
   smallest value of C/(c_bar Z) on the path (Theorem 1(c) says it is >= 1).
B. Theorem 3 (wage caps, ceiling and integral bound): on the same paths, the largest ratio of the wage to the
   cap A max{1, min[gamma^{-1/(1-sigma)}, (gamma (K+L)/L)^{1/sigma}]}, of K+L to Z0 e^{Gt} (eta <= 1), and the
   value of int e^{-Gt} w dt against its bound eta (A+beta)(K0+L)/(cbar L) + A/G (eta <= 1).
C. Proposition 2 (finite-horizon ceiling, any saving and adoption cost): 2000 random feasible paths with random
   piecewise-constant hazards, consumption rules and adoption costs, integrated by Euler steps that keep the
   resource constraint as an inequality; reported: the largest value of log(w/A) minus the ceiling (must be <= 0).
D. Shooting against boundary-value solutions: initial consumption from bisection and from the BVP.
Usage: python3 -I verify.py   -> writes ../results/verify.out
"""
import os
import sys
import math
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import (Params, Hazard, solve_paths_bvp, outcomes, prices, shoot, trapz,  # noqa: E402
                   c_limit)


def limits(a, P):
    g = a / (1 - P.sigma)
    if g < P.G:
        Rs = P.rho + P.delta + P.eta * g
        return dict(LS=1 - (Rs / P.A) ** (1 - P.sigma), R=Rs, c=c_limit(a, P), gK=g, gw=g)
    gw = (P.G - a) / P.sigma if a < P.G else 0.0
    return dict(LS=0.0, R=P.A, c=P.cbar, gK=P.G, gw=gw)


def part_AB(pr):
    sets = [Params(A=0.15, rho=0.02, delta=0.05, eta=1.0, sigma=0.5, gamma0=0.3, K0=2 * 0.7 / 0.3),
            Params(A=0.15, rho=0.06, delta=0.05, eta=0.5, sigma=0.3, gamma0=0.3, K0=2 * 0.7 / 0.3),
            Params()]
    for P in sets:
        pr('parameters A=%g rho=%g delta=%g eta=%g sigma=%g gamma0=%g K0=%.4f: G=%.5f a*=%.5f' %
           (P.A, P.rho, P.delta, P.eta, P.sigma, P.gamma0, P.K0, P.G, P.astar))
        beta = (P.rho + P.delta) / P.eta
        for frac in [0.5, 0.8, 1.3, 1.8, 2.5]:
            a = frac * P.astar
            hz = Hazard.constant(a)
            lim = limits(a, P)
            Tl = min(60.0 / P.G, 1500.0)
            res = []
            for T_end in [Tl, 1.5 * Tl]:
                try:
                    sol = solve_paths_bvp(hz, P, T_end=T_end, n=6001)
                except RuntimeError:
                    sol = solve_paths_bvp(hz, P, T_end=T_end / 3, n=12001)
                res.append(sol)
            t1, t2 = 0.4 * Tl, 0.5 * Tl
            t = np.linspace(0.0, t2, int(t2 / 0.05) + 1)
            o = outcomes(res[0], hz, P, t)
            o2 = outcomes(res[1], hz, P, t)
            j1 = int(round(t1 / 0.05))
            gK = math.log(o['K'][-1] / o['K'][j1]) / (t2 - t1)
            gw = math.log(o['w'][-1] / o['w'][j1]) / (t2 - t1)
            pr('  a=%.3fa*: t=%.0f LS=%.5f (limit %.5f) R=%.5f (%.5f) C/K=%.5f (%.5f) gK=%.5f (%.5f) '
               'gw=%.5f (%.5f) | change with T_end: %.1e' %
               (frac, t2, o['LS'][-1], lim['LS'], o['R'][-1], lim['R'], o['C'][-1] / o['K'][-1], lim['c'],
                gK, lim['gK'], gw, lim['gw'], np.max(np.abs(o2['w'] / o['w'] - 1))))
            # Theorem 3 caps
            K, g, w = o['K'], o['gamma'], o['w']
            cap = P.A * np.maximum(1.0, np.minimum(g ** (-1 / (1 - P.sigma)), (g * (K + P.L) / P.L) ** (1 / P.sigma)))
            line = '     max w/cap=%.8f' % np.max(w / cap)
            if P.eta <= 1:
                Z = K + P.A * P.L / (P.A - P.delta)
                line += ' min C/(cbar Z)=%.8f' % np.min(o['C'] / (P.cbar * Z))
                Z0 = P.K0 + P.A * P.L / (P.A - P.delta)
                line += ' max (K+L)/(Z0 e^{Gt})=%.6f' % np.max((K + P.L) / (Z0 * np.exp(P.G * t)))
                tf = np.linspace(0.0, 1.5 * Tl * 0.95, 200001)
                wf = outcomes(res[1], hz, P, tf)['w']
                I = trapz(np.exp(-P.G * tf) * wf, tf)
                bound = P.eta * (P.A + beta) * (P.K0 + P.L) / (P.cbar * P.L) + P.A / P.G
                line += ' int e^{-Gt}w=%.4f (truncated) bound %.4f' % (I, bound)
            pr(line)


def part_C(pr, n_paths=2000, seed=12345):
    rng = np.random.default_rng(seed)
    worst = -1e9
    for k in range(n_paths):
        A = rng.uniform(0.1, 0.6)
        delta = rng.uniform(0.0, 0.9 * A)
        sigma = rng.uniform(0.1, 0.9)
        P = Params(A=A, delta=delta, sigma=sigma, L=rng.uniform(0.5, 2.0), gamma0=rng.uniform(0.05, 0.95),
                   K0=rng.uniform(0.1, 20.0))
        T, dt = 50.0, 0.01
        n = int(T / dt)
        rates = rng.uniform(0.0, 0.6, size=10)
        cons = rng.uniform(0.0, 1.0, size=10)        # share of output consumed
        kappa = rng.uniform(0.0, 5.0)
        K, s = P.K0, -math.log(P.gamma0)
        r = A - delta
        Z0 = P.K0 + A * P.L / r
        for i in range(n + 1):
            t = i * dt
            gam = math.exp(-s)
            Y, R, w = prices(np.array([K]), np.array([gam]), P)
            Y, w = float(Y[0]), float(w[0])
            Bt = math.log(Z0 / P.L) + r * t
            d = max(0.0, ((1 - sigma) * Bt - s) / (1 - sigma), (s - (1 - sigma) * Bt) / sigma)
            ceiling = Bt - min(Bt, d)
            worst = max(worst, math.log(w / A) - ceiling)
            j = min(int(t / 5.0), 9)
            a = rates[j]
            cost = 0.5 * kappa * a * a * min(1.0, Y)  # adoption cost, nonnegative
            C = cons[j] * max(Y - cost, 0.0)
            Kdot = Y - delta * K - C - cost
            K = max(K + dt * Kdot, 1e-9)
            s += dt * a
    pr('random feasible paths: %d; largest log(w/A) - ceiling = %.3e (must be <= 0 up to rounding, about 1e-14)' % (n_paths, worst))


def part_D(pr):
    P = Params()
    for a in [0.03, 0.09, 0.15, 0.25]:
        hz = Hazard.constant(a)
        sol = solve_paths_bvp(hz, P, T_end=300.0, n=2001)
        C_bvp = float(np.exp(sol.sol(0.0)[1]))
        C_sh = math.exp(shoot(hz, P))
        pr('a=%.2f C0 (BVP) = %.12f  C0 (shooting) = %.12f  relative difference %.1e' %
           (a, C_bvp, C_sh, abs(C_bvp / C_sh - 1)))


def main():
    out = []
    pr = out.append
    pr('A and B. Theorems 1 and 3 on computed saddle paths')
    part_AB(pr)
    pr('')
    pr('C. Proposition 2 on random feasible paths')
    part_C(pr)
    pr('')
    pr('D. shooting against boundary-value solutions (Korinek-Suh Table 2 parameters)')
    part_D(pr)
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'verify.out'),
              'w', newline='\n') as fh:
        fh.write('\n'.join(out) + '\n')
    print('\n'.join(out))


if __name__ == '__main__':
    main()
