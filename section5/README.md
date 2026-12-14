# Code for Section 5 (numerical experiments)

Python 3 with NumPy, SciPy, Matplotlib and mpmath. Run every script from this
folder. Outputs go to `output/` (logs, data) and `output/figures/` (PDF and PNG).
The `output/` folder is not under version control.

## Modules

| file | content |
|---|---|
| `media.py` | the media: smooth asymmetric medium, two-layer medium, the Abdulle–Pouchon benchmark, and two media used only in tests |
| `homogenized.py` | coefficients of Theorem `thm:homogenized` (explicit formula, nested cell integrals), the normal form P, Q (Proposition `prop:normalform`), r_n, F_N (Lemma `lem:spectralfactor`), T_N (Proposition `prop:reconstruction`), plane waves of the truncated systems |
| `bloch.py` | the exact Bloch problem, independent of `homogenized.py`: Galerkin truncation (double and mpmath precision) for smooth media, transfer matrices for layered media |
| `reference.py` | high-precision Chebyshev interpolants of the exact acoustic branch, R_ex(s) and P_ex(ik), for k = eps*xi <= 1 |
| `longtime.py` | exact plane-wave solutions of the heterogeneous problem (prepared data) and of the stable systems |
| `common.py` | output folders, plot style, logging |
| `tests.py` | checks of all of the above |

## Run order

1. `python build_branches.py smooth`, `... layers`, `... ap` writes `output/branch_*.json`
   (about 2 min each for smooth and ap; under a second for layers).
2. `python tests.py` (about 30 s).
3. Experiments:

| script | experiment | output | time |
|---|---|---|---|
| `exp_coefficients.py` | E1: r_1..r_4, explicit formula vs. Bloch | `E1_coefficients.log`, `E1_table.tex` | seconds |
| `exp_dispersion.py smooth` (and `layers`) | E2: phase speed and error of the stable systems | `fig_dispersion_<medium>` | seconds |
| `exp_growth.py` | E2b: growth rates of the truncated homogenized equations, smooth and two-layer media | `fig_growth` | seconds |
| `exp_longtime.py` | E3: error vs. eps^(N+2) t for four eps (prepared data); E6: unprepared data; E4: snapshot | `fig_longtime`, `fig_unprepared`, `fig_snapshot` | about 30 s |
| `exp_stress.py` | E5: recovering the average stress with T_N | `fig_stress` | seconds |
| `exp_ap.py` | E7: the benchmark of Abdulle & Pouchon in their setting and error measure | `fig_ap` | about a minute |

## Conventions

* Scaled variables: k = eps*xi is the Bloch wavenumber, W = eps*omega the frequency.
* The cell average of the heterogeneous solution is the component n = 0 of its
  Bloch decomposition u^eps(x,t) = sum_n e^{2 pi i n x/eps} U_n(x,t), in which each U_n
  contains only wavenumbers in the first Brillouin zone |xi| < pi/eps.
* Prepared data: the heterogeneous solution contains only acoustic Bloch modes,
  with cell averages (sigma_bar, u_bar)(0) = (0, g). Unprepared data: the
  heterogeneous solution starts from sigma = 0, u = g exactly.
