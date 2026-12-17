"""Finite-horizon wage outcomes of constant automation rates (Section 5 of the paper).

For each constant hazard a on a grid, the optimal-saving path is solved as a boundary-value problem
(model.solve_paths_bvp) and the following are computed for horizons T = 10, 25, 50, 100 years:
  W_T  = int_0^T w_t dt                       (cumulative wage of one worker, L = 1)
  U_T  = int_0^T e^{-rho_w t} log w_t dt       (welfare of a hand-to-mouth worker, rho_w = 0.04)
  g_T  = log(w_T / w_0) / T                     (average wage growth over the horizon)
The maximizers over the grid are refined by golden-section search.  Usage:
  python3 -I finite_horizon.py [base|alt]   -> writes ../results/finite_horizon_<case>.out
"""
import os
import sys
import math
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import Params, Hazard, solve_paths_bvp, outcomes, trapz  # noqa: E402

HORIZONS = [10, 25, 50, 100]
RHO_W = 0.04


def cases():
    return {
        # Korinek and Suh (2024), Table 2
        'base': Params(A=0.5, rho=0.04, delta=0.1, eta=2.0, sigma=0.5, L=1.0, gamma0=0.392, K0=4.6),
        # a slower-growth example (gamma0 = 0.3, initial z = gamma K/(Phi L) = 2)
        'alt': Params(A=0.15, rho=0.02, delta=0.05, eta=1.0, sigma=0.5, L=1.0, gamma0=0.3, K0=2.0 * 0.7 / 0.3),
    }


def measures(a, P, tgrid):
    hz = Hazard.constant(a)
    try:
        sol = solve_paths_bvp(hz, P, T_end=max(300.0, 60.0 / P.G), n=2001)
    except RuntimeError:  # fast automation: the path settles in region 2 quickly
        sol = solve_paths_bvp(hz, P, T_end=200.0, n=8001)
    o = outcomes(sol, hz, P, tgrid)
    w = o['w']
    res = {}
    for T in HORIZONS:
        m = tgrid <= T + 1e-12
        tt, ww = tgrid[m], w[m]
        res[T] = dict(W=trapz(ww, tt), U=trapz(np.exp(-RHO_W * tt) * np.log(ww), tt),
                      g=math.log(ww[-1] / ww[0]) / T, wT=ww[-1], LS=o['LS'][m][-1])
    return res


def golden(f, lo, hi, tol=1e-6):
    gr = (math.sqrt(5) - 1) / 2
    c, d = hi - gr * (hi - lo), lo + gr * (hi - lo)
    fc, fd = f(c), f(d)
    while hi - lo > tol:
        if fc > fd:
            hi, d, fd = d, c, fc
            c = hi - gr * (hi - lo)
            fc = f(c)
        else:
            lo, c, fc = c, d, fd
            d = lo + gr * (hi - lo)
            fd = f(d)
    return 0.5 * (lo + hi)


def main():
    case = sys.argv[1] if len(sys.argv) > 1 else 'base'
    P = cases()[case]
    tgrid = np.linspace(0.0, max(HORIZONS), int(max(HORIZONS) / 0.02) + 1)
    out = []
    pr = out.append
    pr('case %s: A=%g rho=%g delta=%g eta=%g sigma=%g L=%g gamma0=%g K0=%g' %
       (case, P.A, P.rho, P.delta, P.eta, P.sigma, P.L, P.gamma0, P.K0))
    pr('G=%.6f a*=(1-sigma)G=%.6f' % (P.G, P.astar))
    agrid = np.round(np.arange(0.0, 1.5 * P.G + 1e-12, P.G / 40.0), 10)
    table = {}
    for a in agrid:
        table[a] = measures(a, P, tgrid)
    pr('grid of constant rates: %d values from 0 to 1.5G' % len(agrid))
    pr('a, then for T in %s: W_T U_T g_T w_T LS_T' % HORIZONS)
    for a in agrid:
        pr('%.6f ' % a + ' | '.join('%.6g %.6g %.6g %.6g %.4f' % (r['W'], r['U'], r['g'], r['wT'], r['LS'])
                                    for r in (table[a][T] for T in HORIZONS)))
    pr('')
    pr('maximizers (grid, then refined by golden-section search on the bracketing cell)')
    cache = {}

    def get(a):
        if a not in cache:
            cache[a] = measures(a, P, tgrid)
        return cache[a]
    for key, name in [('W', 'cumulative wage'), ('U', 'discounted log wage'), ('g', 'average wage growth')]:
        for T in HORIZONS:
            vals = [table[a][T][key] for a in agrid]
            j = int(np.argmax(vals))
            lo = agrid[max(j - 1, 0)]
            hi = agrid[min(j + 1, len(agrid) - 1)]
            ab = golden(lambda a: get(a)[T][key], lo, hi, tol=1e-6)
            best = get(ab)[T][key]
            atar = get(P.astar)[T][key]
            pr('%-20s T=%3d  argmax a=%.6f (a/a*=%.4f)  value %.8g ; at a*: %.8g' %
               (name, T, ab, ab / P.astar, best, atar))
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results',
                           'finite_horizon_%s.out' % case), 'w', newline='\n') as fh:
        fh.write('\n'.join(out) + '\n')
    print('\n'.join(out[-14:]))


if __name__ == '__main__':
    main()
