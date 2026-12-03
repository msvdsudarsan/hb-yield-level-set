# Supplementary material: numerical validation for the Herschel–Bulkley layer with plate feedback

Article: "Dissipation Bounds for Yield-Surface Relaxation in a Herschel–Bulkley Layer with Plate Feedback"
Journal: Nonlinear Analysis: Real World Applications
Authors: Sri Venkata Durga Sudarsan Madhyannapu (ORCID 0009-0001-2126-6428), Lakshmi Appidi (ORCID 0000-0001-7685-9119), Kankipati Subbarao (ORCID 0009-0000-3953-2950), A. Savitha Mary (ORCID 0000-0002-6627-1335), G. Arunagiri (ORCID 0009-0002-3657-8819) and V. Sravana Kumar (ORCID 0009-0005-8268-3873)
Affiliations: Madhyannapu and Subbarao: Department of Mathematics - School of Sciences, Humanities and Management, Dr. RVR NRI Institute of Technology (Deemed to be University), Pothavarapadu Village, Agiripalli Mandal, Eluru District, Andhra Pradesh - 521212, India; Appidi: Department of Mathematics, CMR Technical Campus, Kandlakoya, Medchal Road, Hyderabad, Telangana - 501401, India; Savitha Mary: Department of Mathematics, SRM Institute of Science and Technology, Ramapuram, Chennai - 600089, India; Arunagiri: Department of Mathematics, Sri Indu Institute of Engineering and Technology, Sheriguda, Hyderabad - 501510, India; Sravana Kumar: Department of Mathematics, Sree Rama Engineering College (Autonomous), Karakambaadi Road, Tirupati - 517501, India
Corresponding author: Sri Venkata Durga Sudarsan Madhyannapu, msvdsudarsan@gmail.com
Repository: https://github.com/msvdsudarsan/hb-yield-level-set
Archived version (Zenodo): https://doi.org/10.5281/zenodo.24784595

Python scripts, data and results for the computations reported in Section 7 of the article.

## Contents
- `code/hb_solver.py`: implicit Euler / P1 finite-element solver for the unregularised Herschel–Bulkley layer (damped modified Newton, acceptance by the exact residual, max-norm at most 1e-10).
- `code/run_validation.py`: the 90 runs (72 main-matrix runs, 18 refinement and regularisation runs); writes `all_runs.csv` and `newton_step_log.csv`.
- `code/front_tables.py`, `code/convergence_tables.py`, `code/long_time.py`: derived tables.
- `code/worked_example.py`: the arithmetic of the worked example in physical units (Sections 7.6 and 7.7, cement paste and kaolin slurry): yield height, initial energy, decay constants, the effect of the gain and the guaranteed width of the yield band.
- `code/sensitivity.py`: one-at-a-time deterministic sensitivity of the guaranteed quantities of Sections 7.6 and 7.7 to assumed changes of $\tau_Y$, $K$, $\rho$ and $n$ by 10 and 20 % (Section 7.8), and the gain study of Table 5. In the rows for $\rho$ the dimensionless gain $\rho kH=2$ is held fixed, so the dimensional gain $k$ changes with $\rho$; the rows `rho (k fixed)` keep $k$ at its baseline value. The two conventions are reported separately. The script first checks that the baseline reproduces `worked_example.py` and stops with an error otherwise; the output is `results/sensitivity.csv` and `results/table5.csv`.
- `code/tightness.py`: (a) ratio of the actual half-width of the yield level set to the guaranteed half-width over the 72 main-matrix runs (Section 7.3), stopping with an error if the band bound is violated; (b) benchmark of the solver against the exact Newtonian solution (Section 7.1); (c) late-time energy against the implicit Euler analogue of the bound (19) (Section 7.5). In `tightness.csv` the ratio is the actual half-width divided by the guaranteed half-width $\eta$, taken over the steps with a crossing and $\eta<Y_*$; `first_time_eta_below_Ystar` is the first such time. Output: `results/tightness.csv`, `results/benchmark_newtonian.csv`, `results/late_time_bound.csv`.
- `code/reference_check.py`: compares the run of Section 7.3 with a refined run (N = 400, dt = 5e-4) for n = 0.5 and n = 2 and tests the refined run against the band inequality; output `results/reference_check.csv`.
- `code/refinement_max_case.py`: repeats the case with the largest ratio in `tightness.csv` (n = 2, k = 0, zero initial stress) with N = 100, 200, 400, 800 and dt = 4e-3, 2e-3, 1e-3, 5e-4; tabulates the ratio of the actual half-width to eta at fixed times and at the first step and asserts that it never exceeds one; output `results/refinement_max_case.csv`.
- `tests/test_failure_controls.py`: failure controls; exit code 0 means every control behaves as required.
- `results/`: CSV output of the runs reported in the article.

## Reproduction
Python 3.13 (see `RUNTIME.txt`), `pip install -r requirements.txt`. From the repository root, under a minute:

    cd code
    python -I run_validation.py ../results
    python -I front_tables.py ../results
    python -I convergence_tables.py ../results
    python -I long_time.py ../results
    python -I tightness.py ../results
    python -I reference_check.py ../results
    python -I refinement_max_case.py ../results
    python -I worked_example.py
    python -I sensitivity.py
    cd ..
    python -I tests/test_failure_controls.py

The test file is a directed script and is run with the command above; `pytest` skips it.
Expected: 90 runs, 39,650 time steps, no non-converged step, largest accepted residual below 1e-10.

## Licence
MIT (see `LICENSE`).
