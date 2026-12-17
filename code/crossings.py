"""How long it takes for the long-run ranking of constant rates to appear (Section 5 of the paper).

For constant rates a = f a* (f in 0.5, 0.75, 0.9, 1.1, 1.25, 1.5) and both parameter sets of
finite_horizon.py, report the last date in [0, 3000] years at which the wage under a exceeds the wage under
a*, and the last horizon T at which the cumulative wage int_0^T w dt under a exceeds that under a*.
Usage: python3 -I crossings.py   -> writes ../results/crossings.out
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import Hazard, solve_paths_bvp, outcomes  # noqa: E402
from finite_horizon import cases  # noqa: E402

T_MAX = 3000.0
DT = 0.05


def wage(a, P, t):
    hz = Hazard.constant(a)
    try:
        sol = solve_paths_bvp(hz, P, T_end=T_MAX + 1500.0, n=30001)
    except RuntimeError:
        sol = solve_paths_bvp(hz, P, T_end=T_MAX + 500.0, n=60001)
    return outcomes(sol, hz, P, t)['w']


def last_true(mask, t):
    idx = np.where(mask)[0]
    return 'never' if idx.size == 0 else ('%.1f' % t[idx[-1]] if idx[-1] < len(t) - 1 else '> %.0f' % T_MAX)


def main():
    out = []
    pr = out.append
    t = np.linspace(0.0, T_MAX, int(T_MAX / DT) + 1)
    for name, P in cases().items():
        pr('case %s: a* = %.5f, G = %.5f' % (name, P.astar, P.G))
        w0 = wage(P.astar, P, t)
        cw0 = np.concatenate([[0.0], np.cumsum(0.5 * (w0[1:] + w0[:-1]) * DT)])
        for f in [0.5, 0.75, 0.9, 1.1, 1.25, 1.5]:
            w = wage(f * P.astar, P, t)
            cw = np.concatenate([[0.0], np.cumsum(0.5 * (w[1:] + w[:-1]) * DT)])
            pr('  a = %.2f a*: last date with w(a) > w(a*): %s ; last horizon with cumulative wage under a '
               'larger: %s' % (f, last_true(w > w0 * (1 + 1e-9), t), last_true(cw[1:] > cw0[1:] * (1 + 1e-9), t[1:])))
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'crossings.out'),
              'w', newline='\n') as fh:
        fh.write('\n'.join(out) + '\n')
    print('\n'.join(out))


if __name__ == '__main__':
    main()
