"""Time-varying automation schedules against constant rates (Section 5 of the paper).

1. Finite horizons: for T = 10, 25, 50 and the two worker criteria (cumulative wage W_T, discounted log
   wage U_T with rho_w = 0.04), the rates of a five-piece schedule (pieces of length T/5; the last rate
   continues after T; rates in [0, 0.2]) are chosen by Nelder-Mead and compared with the best constant rate,
   found by golden-section search on [0, 0.18].
2. Long run: the schedule a_t = a* + sigma p/(t0 + t) with p = 1.2, t0 = 1 against constant a*:
   the wage ratio over 0..1500 years and the last date at which the constant-a* wage is higher.
3. The representative household's value V(a) on a grid of constant rates (it is nondecreasing, Theorem 2(iii)).
Usage: python3 -I schedules.py   -> writes ../results/schedules_base.out
"""
import os
import sys
import math
import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import Params, Hazard, solve_paths_bvp, outcomes, trapz  # noqa: E402
from finite_horizon import golden  # noqa: E402

RHO_W = 0.04


def worker_measures(hz, P, T, n_t=None):
    try:
        sol = solve_paths_bvp(hz, P, T_end=300.0, n=601, max_nodes=30000)
    except RuntimeError:  # fast automation: the path settles in region 2 quickly
        sol = solve_paths_bvp(hz, P, T_end=150.0, n=3001, max_nodes=30000)
    t = np.linspace(0.0, T, int(T / 0.02) + 1)
    w = outcomes(sol, hz, P, t)['w']
    return trapz(w, t), trapz(np.exp(-RHO_W * t) * np.log(w), t)


def main():
    P = Params()
    out = []
    pr = out.append
    pr('Korinek-Suh Table 2 parameters: A=0.5 rho=0.04 delta=0.1 eta=2 sigma=0.5 gamma0=0.392 K0=4.6; '
       'a*=%.4f' % P.astar)
    pr('')
    pr('1. five-piece schedules against the best constant rate')
    for T in [10, 25, 50]:
        for k, name in [(0, 'W'), (1, 'U')]:
            def fc(a):
                return worker_measures(Hazard.constant(a), P, T)[k]
            a_c = golden(fc, 0.0, 0.18, tol=1e-5)
            v_c = fc(a_c)

            def f(r):
                f.n += 1
                if f.n % 50 == 0:
                    print('  T=%d %s evaluation %d' % (T, name, f.n), flush=True)
                r = np.clip(r, 0.0, 0.2)
                try:
                    return -worker_measures(Hazard.piecewise(r, step=T / 5.0), P, T)[k]
                except RuntimeError:  # no solution found for this trial schedule: reject it
                    return 1e9
            f.n = 0
            res = minimize(f, np.full(5, a_c), method='Nelder-Mead',
                           options=dict(xatol=1e-5, fatol=1e-10, maxiter=300))
            r = np.clip(res.x, 0.0, 0.2)
            v_s = -res.fun
            if k == 0:
                gain = 'relative gain %.4f%%' % (100 * (v_s / v_c - 1))
            else:
                ann = (1 - math.exp(-RHO_W * T)) / RHO_W
                gain = 'consumption-equivalent gain %.4f%%' % (100 * (math.exp((v_s - v_c) / ann) - 1))
            print('T=%d %s done' % (T, name), flush=True)
            pr('T=%2d %s: best constant a=%.5f value %.8g | schedule %s value %.8g | %s' %
               (T, name, a_c, v_c, ' '.join('%.4f' % x for x in r), v_s, gain))
    pr('')
    pr('2. a_t = a* + sigma*1.2/(1+t) against constant a* (wage ratio)')
    T_end = 2500.0
    hz0, hz1 = Hazard.constant(P.astar), Hazard.decaying(P, 1.2, 1.0)
    s0 = solve_paths_bvp(hz0, P, T_end=T_end, n=20001)
    s1 = solve_paths_bvp(hz1, P, T_end=T_end, n=20001)
    t = np.linspace(0.0, 1500.0, 150001)
    w0, w1 = outcomes(s0, hz0, P, t)['w'], outcomes(s1, hz1, P, t)['w']
    ratio = w1 / w0
    below = np.where(ratio < 1)[0]
    pr('last date with schedule wage below constant-a* wage: %.2f years' % t[below[-1]] if below.size
       else 'schedule wage never below')
    for d in [10, 25, 50, 100, 200, 500, 1000, 1500]:
        j = int(round(d / 0.01))
        pr('t=%5d  w(schedule)/w(a*) = %.6f ; t^{1/(1-sigma)-p} scale (t/100)^%.1f = %.4f' %
           (d, ratio[j], 1 / (1 - P.sigma) - 1.2, (d / 100.0) ** (1 / (1 - P.sigma) - 1.2)))
    pr('')
    pr('3. representative household value V(a) (utility C^{1-eta}/(1-eta), truncated at 400 years)')
    for a in np.linspace(0.0, 0.27, 10):
        hz = Hazard.constant(a)
        try:
            sol = solve_paths_bvp(hz, P, T_end=400.0, n=2001)
        except RuntimeError:
            sol = solve_paths_bvp(hz, P, T_end=200.0, n=8001)
        Tm = sol.x[-1]
        tt = np.linspace(0.0, Tm, int(Tm / 0.02) + 1)
        C = outcomes(sol, hz, P, tt)['C']
        V = trapz(np.exp(-P.rho * tt) * C ** (1 - P.eta) / (1 - P.eta), tt)
        pr('a=%.3f  V=%.8f  C0=%.8f' % (a, V, C[0]))
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'schedules_base.out'),
              'w', newline='\n') as fh:
        fh.write('\n'.join(out) + '\n')
    print('\n'.join(out))


if __name__ == '__main__':
    main()
