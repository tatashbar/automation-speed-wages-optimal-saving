# Programs for "How fast should tasks be automated? Wages in the long run and over finite horizons with optimal saving"

Python 3.11 with NumPy and SciPy (see `requirements.txt`). Each program runs from any folder in isolated mode
(`python3 -I code/<name>.py`, or the full path to the program) and writes its printed output to `results/`.
No data are read. Run times are wall times of one run on a desktop computer. Theorems, propositions and tables
are those of the paper.

| Program | Time | Output | What it gives |
|---|---|---|---|
| `model.py` | - | - | module imported by the others: production in the two regions, factor prices, hazards (constant, a* + sigma p/(t0+t), piecewise constant), the optimal-saving path as a boundary-value problem (`solve_paths_bvp`, with C/K at a distant date set to its limit from Theorem 1) and by bisection on initial consumption (`shoot`) |
| `finite_horizon.py base` | 3 min | `results/finite_horizon_base.out` | Example 1 (Korinek-Suh Table 2 parameters): for 61 constant rates from 0 to 1.5G, the cumulative wage, discounted log wage, average wage growth, terminal wage and labor share at T = 10, 25, 50, 100; the maximizing rates (Table 1, Table 2) |
| `finite_horizon.py alt` | 2 min | `results/finite_horizon_alt.out` | the same for Example 2 (Table 1) |
| `bounds.py` | 1 s | `results/bounds.out` | the ceilings of Proposition 2 and Theorem 3(ii) on the discounted log wage against the best constant rate (Table 5); reads the two outputs above |
| `crossings.py` | 2 min | `results/crossings.out` | last date at which a constant rate near a* gives a higher wage, or a higher cumulative wage, than a* (Table 3) |
| `schedules.py` | 40 min | `results/schedules_base.out` | five-piece schedules (rates in [0, 0.2]) against the best constant rate (Table 4); the schedule a* + sigma 1.2/(1+t) against constant a* over 1,500 years (Theorem 4(i)); the household value V(a) on a grid (Theorem 2(iii)) |
| `verify.py` | 40 min | `results/verify.out` | checks of Theorem 1 (limits of the labor share, return, C/K and growth rates on 15 computed paths; C >= cbar Z for eta <= 1), Theorem 3 (wage caps, ceiling, integral bound), Proposition 2 (2,000 random feasible paths with adoption costs) and agreement of the two solution methods |

## Notes

- The boundary-value problem fixes C/K at a distant date (150 to 4,500 years) to its limit (for a schedule that
  stops automating, the limit with the final share of unautomated tasks). `verify.py` reports
  the change in the computed wage when that date is moved by half; it is below 1e-8 in relative terms except
  where noted in the output. Initial consumption from the boundary-value problem and from bisection agree to
  about 1e-12.
- The maximizers over constant rates are found on a grid and refined by golden-section search on the bracketing
  cell; the schedules of `schedules.py` are local optima from the Nelder-Mead method. These are computed values,
  not proved ones.
- `verify.py` uses a fixed random seed, so every run gives the same output.
