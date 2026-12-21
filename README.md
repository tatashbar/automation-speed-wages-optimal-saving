# How Fast Should Tasks Be Automated? Wages in the Long Run and over Finite Horizons with Optimal Saving

Tohid Atashbar. Version 1.0, 17 December 2026. Not yet peer reviewed.
DOI: https://doi.org/10.5281/zenodo.25310780 (all versions). Version 1.0: https://doi.org/10.5281/zenodo.25310781

## What this is

A paper (`paper/automation_speed_wages.pdf`, with its LaTeX source), the programs behind its computed results and
checks (`code/`), and their saved outputs (`results/`).

## Summary

In the task-based growth model of Korinek and Suh (2024), a constant fraction a of the remaining tasks is
automated each year and tasks are combined with an elasticity of substitution sigma < 1. With a fixed saving rate,
Korinek and Suh show that long-run wage growth is highest at a* = (1 - sigma)(A - rho - delta)/eta. This paper
studies the model when households save optimally and asks whether a* is the right speed of automation for workers.

- **Long run.** Every optimal path converges to the regime that the thresholds predict, so the long-run ranking
  survives optimal saving; at a* the labor share falls like 1/t and the wage is of order t^(-1/(1-sigma)) e^(Gt),
  G = (A - rho - delta)/eta. The representative household never loses from faster automation, and gains strictly from it below G.
- **A ceiling.** For eta <= 1 no automation path, constant or not, raises the wage above a ceiling of order
  e^(Gt), and the integral of e^(-Gt) w_t is bounded; the ceiling explains the peak at a*.
- **Schedules.** Constant a* is not the best long-run schedule: rates that approach a* from above
  at a suitable speed give wages larger by a growing power of t, and no such schedule is best.
- **Finite horizons.** In two computed examples (one with Korinek and Suh's own parameters), the constant rate
  that maximizes a worker's cumulative wage is 16 to 59 percent of a* over 10 years and 6 to 10 percent above a*
  over 50 years; higher wage growth can come with a smaller cumulative wage, and a rate 10 percent above a* gives a
  larger wage than a* for 78 and 258 years in the two examples. In the first example timing matters more than the
  constant rate: locally optimal five-piece schedules that automate at the largest allowed rate at first and then stop raise the cumulative wage
  by 9 percent over 10 years and almost twofold over 25 years relative to the best constant rate, but leave wages
  bounded in the long run. A finite-horizon ceiling that allows any saving rule and any adoption cost is proved but
  is far from tight in the examples.

Limits. The model is Korinek and Suh's reduced form: constant labor and productivity, an exogenous automation
hazard, no new tasks, a representative household that owns the capital, and a worker who earns the wage. The
long-run results are limits and convergence is slow; the upper bounds need eta <= 1. The finite-horizon results
are computed for two examples, not proved; the best constant rates are found on a grid refined by golden-section
search, and the schedules are local optima in a coarse class (rates between 0 and 0.2; the upper bound binds). The tent shape of long-run wage growth is Korinek and Suh's
Proposition 12 (with a fixed saving rate); Bond and Kremens (2026, draft) give the threshold and labor share of the
slow regime for eta = 1, in a model with elastic labor supply, as existence results. The paper has a section on its limits, and its last
section lists which statements are proved and which are only computed.

## How to run

Python 3.11.0 with NumPy and SciPy (`requirements.txt`). From any folder:

    python3 -I code/finite_horizon.py base
    python3 -I code/finite_horizon.py alt
    python3 -I code/bounds.py
    python3 -I code/crossings.py
    python3 -I code/schedules.py
    python3 -I code/verify.py

(On Windows, `py -3 -I` in place of `python3 -I`; give the path to the program.) `code/README.md` gives the
output files, the run times and the statements of the paper that each program supports. To rebuild the paper:
`pdflatex automation_speed_wages.tex`, three times, in `paper/`; the reference list is written out in the source,
so no bibliography program is needed.

## How this work was carried out

The modeling work in this paper was carried out by the author with the use of two AI systems, Astra 6.3 (OpenAI)
and Claude Fable 5.2 (Anthropic), under the author's direction and step-by-step guidance. The author chose the
problem, directed the work at each stage, decided which results to pursue and set the standards of verification.
Under that direction the AI systems were used to derive and check the proofs, to write the programs, to run the
computations and to draft the text. The author has read the statements of the results and followed the overall
structure of the proofs, but has not checked every argument line by line. The line-by-line verification was
delegated to a second AI system, Claude Fable 5.2, which checked the arguments separately and corrected them where
needed. The author is responsible for the content and for any errors. The results have not yet been peer reviewed.

The views expressed are those of the author and do not necessarily represent the views of the IMF, its Executive
Board, or IMF management.

## Licence

Paper, saved outputs and text: CC BY 4.0. Programs: MIT License. See `LICENSE`.

## How to cite

Atashbar, T. (2026). *How Fast Should Tasks Be Automated? Wages in the Long Run and over Finite Horizons with Optimal Saving.* Version 1.0, 17 December 2026. https://doi.org/10.5281/zenodo.25310780 (all versions); https://github.com/tatashbar/automation-speed-wages-optimal-saving.

> This repository is part of the **experiments** I run in [my AI Studio](https://github.com/tatashbar/Economic-Modeling-Studio) using different AI models. I choose each problem, propose an approach, and guide the work step by step. I follow the main reasoning and decide whether to accept it, reject it, or suggest an alternative. I generally review the text and code at a high level, looking more closely when needed. So if you ask me about a specific detail later, I'll probably need to revisit it to refresh my memory. Any errors are mine. The results have not yet been peer reviewed.
