"""Finite-horizon ceilings on worker welfare (Proposition 2 and Theorem 3(ii) of the paper).

For both parameter sets of finite_horizon.py and T = 10, 25, 50, compare
  U_T(best constant) = max_a int_0^T e^{-rho_w t} log w_t(a) dt   (from ../results/finite_horizon_<case>.out)
with two ceilings valid for every automation path:
  resource ceiling (any saving rule and any nonnegative adoption cost):
      int_0^T e^{-rho_w t} [log A + log(Z0/L) + (A - delta) t] dt,   Z0 = K0 + A L/(A - delta);
  optimal-saving ceiling (eta <= 1 only): the same with G in place of A - delta.
The difference is an upper bound on what any automation path, constant or not, can add to the welfare of a
hand-to-mouth worker over the best constant rate.  Usage: python3 -I bounds.py -> ../results/bounds.out
"""
import os
import re
import math

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from finite_horizon import cases, RHO_W  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def ceiling(P, T, r):
    Z0 = P.K0 + P.A * P.L / (P.A - P.delta)
    c0 = math.log(P.A) + math.log(Z0 / P.L)
    # int_0^T e^{-k t}(c0 + r t) dt
    k = RHO_W
    I0 = (1 - math.exp(-k * T)) / k
    I1 = (1 - math.exp(-k * T) * (1 + k * T)) / k ** 2
    return c0 * I0 + r * I1


def main():
    out = []
    for name, P in cases().items():
        txt = open(os.path.join(HERE, '..', 'results', 'finite_horizon_%s.out' % name)).read()
        out.append('case %s (eta = %g)' % (name, P.eta))
        for T in [10, 25, 50]:
            m = re.search(r'discounted log wage  T=\s*%d\s+argmax a=([0-9.]+).*value ([-0-9.eE+]+)' % T, txt)
            best = float(m.group(2))
            ann = (1 - math.exp(-RHO_W * T)) / RHO_W
            line = '  T=%2d best constant U=%.5f | resource ceiling %.5f (gap %.3f, CE %.1f%%)' % (
                T, best, ceiling(P, T, P.A - P.delta), ceiling(P, T, P.A - P.delta) - best,
                100 * (math.exp((ceiling(P, T, P.A - P.delta) - best) / ann) - 1))
            if P.eta <= 1:
                cg = ceiling(P, T, P.G)
                line += ' | optimal-saving ceiling %.5f (gap %.3f, CE %.1f%%)' % (
                    cg, cg - best, 100 * (math.exp((cg - best) / ann) - 1))
            out.append(line)
    with open(os.path.join(HERE, '..', 'results', 'bounds.out'), 'w', newline='\n') as fh:
        fh.write('\n'.join(out) + '\n')
    print('\n'.join(out))


if __name__ == '__main__':
    main()
