# Self-consistent DFT++ for the Fibonacci quasicrystal: approximant DOS convergence

This is a compact, self-contained implementation that produces
`fig_dft_dos_routes_high.pdf/.png` — the three-panel figure comparing two routes to the
density of states of a self-consistent Kohn–Sham Fibonacci quasicrystal against DFT
performed directly at the irrational slope:

- **(a)** integrated DOS (IDS, devil's staircase) of the *physical supercell* (rational
  approximant, "Route 1") ladder 3/5 → 34/55 at a generic fixed phason offset,
  computed at exactly ε = 0;
- **(b)** the same ladder as *phason rings*, computed at the HS route's small
  regularizer ε = 0.025 (at ε = 0 the full-count chains at different offsets are
  exact translates, so a ring would degenerate to at most two distinct spectra) and
  averaged over 16 uniformly spaced cut offsets;
- **(c)** L1 convergence of each family's IDS to two independent references: the
  irrational higher-space (HS) DFT calculation, and the finest approximant (34/55, ε = 0).

## Layout

| Path | Role |
| --- | --- |
| `fibonacci_dftpp.py` | The physics library (original code, ~250 SLOC): model definition, approximant/HS geometry, both self-consistent solvers, shared numerics (DIIS, smearing), caching. |
| `config.py` | All figure-specific parameters (model regime, ladder, k meshes, cache path). |
| `compute_irrational.py` | Caches the irrational-slope HS-DFT reference (~minutes). |
| `compute_supercells.py` | Caches the Route-1 ladder (seconds per rung in this regime). |
| `compute_phason_rings.py` | Caches the phason rings (~1 min; interruptible/resumable, cached per offset). |
| `make_figure.py` | Renders the figure from the cache (seconds). |
| `validate.py` | Cross-validation harness against the development tree. **Historical**: it validated the pre-segment (pure-Gaussian-window) model against the development cache; under the current segment-window potential its dev-cache comparisons no longer apply. |
| `cache/` | Created at runtime; `*.npz` spectra keyed on a parameter fingerprint, each carrying its compute `walltime`. |

### The occupation-domain window (important model note)

The perpendicular window of the potential is the **atomic segment** of the classic
cut-and-project construction — an indicator of width `w0 = a(1+s)/√(1+s²)` (≈ 5.51
bohr at a = 4, admitting exactly p+q atoms per generic-offset approximant cell) — **convolved with a Gaussian
of width ε**. ε is a purely *formal* regularizer that removes the segment's endpoint
discontinuities from the higher-space field description (Gibbs); the physics is defined
at ε = 0. The rational-approximant route evaluates any ε ≥ 0 **exactly** via a
real-space erf-window structure factor (verified against the reciprocal image sum to
machine precision by Poisson summation), so the double limit — approximant order
→ ∞ and ε → 0 — can be taken explicitly. The direct higher-space route
requires ε > 0 (the Gaussian tail is what truncates the segment's 1/g⊥ sinc decay
inside the perpendicular cutoff). An earlier revision of this repository used a pure
Gaussian window with no segment — there ε acted as a *physical* domain width, not a
regularizer; the segment window supersedes it.

Run order (each script is idempotent — cached results are never recomputed):

```sh
python compute_irrational.py
python compute_supercells.py
python compute_phason_rings.py
python make_figure.py
```

Dependencies: numpy, scipy, matplotlib, threadpoolctl, and eminus, which itself
needs nothing beyond numpy/scipy. All of these dependencies should have been setup
initially following the outer 'SETUP_README_FIRST.txt' instructions.
Run from this directory so the local modules resolve.

### Performance

The dense problems here are small–medium (matrix sizes 97–934), and a many-core BLAS
pool *thrashes* on them (measured on a 24-core machine: `eigh(97)` 90 ms with the
default pool vs 1.6 ms single-threaded; `eigh(934)` 839 ms at 24 threads vs 122 ms at
8). The compute scripts therefore parallelize across the independent (rung, offset)
tasks with **single-threaded BLAS per worker** (`threadpoolctl`), and cap the
single-task irrational solve at 8 BLAS threads. In the production dense-chain regime
(a = 4 bohr) every calculation is small: the supercell ladder and the phason rings
complete in seconds to ~1 minute wall, and the irrational reference (basis ~1000 at
q_perp = 160) in ~3 minutes. Every cache file records its own compute `walltime`.

## What is novel and what is eminus

**All solver and geometry code in this repository is original research code.** The only
piece of pre-existing physics code used is the LDA exchange–correlation functional
(Slater exchange + Chachiyo correlation), called directly from the unmodified eminus
package (`eminus.xc.lda_x`, `eminus.xc.lda_c_chachiyo`).

Nothing else in eminus is usable here, deliberately: eminus's SCF stack (`Atoms`, `SCF`,
GTH pseudopotentials, Ewald sums, 3-D Coulomb kernel) is hard-wired to 3-D periodic
cells with the bare Coulomb interaction, whereas this model is a 1-D cut of a 2-D
higher-space lattice with an analytic external potential and a screened model Hartree
kernel. The original quantities implemented in `fibonacci_dftpp.py` are:

- the higher-space segment-window atomic potential and its exact collapse onto a
  rational approximant's 1-D Fourier coefficients (closed-form modular arithmetic for
  the perpendicular residue classes; erf-window structure factor valid for every
  ε ≥ 0, `approximant_potential`);
- the Fermi-smeared, DIIS-accelerated 1-D periodic Kohn–Sham solver
  (`solve_supercell`), with an automatic smearing-anneal fallback;
- DFT directly at the irrational slope (`solve_irrational`): a 2-D reciprocal-module
  basis with interior counting, the density evaluated as an **exact 2-D lattice
  autocorrelation** of the orbital coefficients (no real-space segment approximation),
  and XC evaluated **pointwise on the HS torus** (ergodicity: the 1-D quasiperiodic
  average equals the 2-D torus integral);
- the shared numerics (Pulay/DIIS class, Fermi-level root find, IDS evaluation, caching).

## Numerical choices that matter (read before reviewing)

1. **Fermi smearing (kT = 4·10⁻³ Ha) keeps the Kohn–Sham map smooth.** The filling is
   fixed at the τ⁻¹ gap label, nocc = round((p+q)/τ) — an intrinsic Fibonacci count,
   robust against the ±1 atom-count fluctuations of a sharp window (gap auto-detection
   on a single reference cell is not). kT is set well below the ~20 mHa label gaps.
   With smeared occupations, cold-start Pulay/DIIS converges every calculation here to
   max|dV| ≤ 10⁻⁹ (a stalled solve is annealed automatically: converge at 5×kT,
   restart at kT). All routes use the same kT, so their occupation treatments are
   consistent.
2. **The IDS is the convergent representation of a fractal spectrum.** Approximant
   sequences converge in IDS-L1, while σ-broadened DOS *shape* metrics saturate: the
   Cantor-like fine structure keeps rearranging at scales larger than any small σ
   between rungs. All convergence panels are therefore measured in IDS-L1, over the
   occupied cluster up to just above E_F (the free continuum above the wells is
   excluded: there the supercell route counts every state while the HS route's
   interior-weight normalization is only approximate).
3. **The screened Hartree kernel 4π/(g² + κ²)** is a model regulator: the bare 1-D
   inverse Laplacian diverges at long wavelength (a dimensional artifact of the 1-D
   toy, not of the method; κ = 0 is correct in 3-D). The G = 0 component is excluded
   (neutralizing background). XC is the 3-D-form LDA applied to the 1-D density — a
   model functional to exercise the SCF machinery, not a calibrated 1-D functional.
4. **Accuracy floors.** All supercell/ring spectra converge to max|dV| ≤ 10⁻⁹. The
   irrational reference (SCF tol 10⁻³) was scanned in q_perp against the exact
   ladder: its IDS error carries a Diophantine window-fluctuation wobble; the
   production q_perp = 160 is the scan optimum (~10⁻³ floor): the ladder decays
   from 2.9·10⁻³ at 3/5 to ~1.0·10⁻³ and then sits at the reference's own
   resolution for the last three rungs, while its internal distances to the finest
   rung (34/55) decay monotonically over five rungs, 2.9·10⁻³ → 1.5·10⁻⁴ — the
   visible rung-to-rung refinement of the staircases in panels (a)/(b) is the same
   convergence seen metrically.  Reducing q_perp is not an option: see the note in
   `config.py` (the interior-weighted state count in the first band cluster drifts
   to 0.58 of its converged value by q_perp = 32).

## Relation to the development tree

This directory condenses the pipeline developed in the repository root
(`test3_dft_irrational_v2.py`, `dos_routes_high_common.py`, `calc_dos_routes_high_*.py`,
`figure_dft_dos_routes_high.py`) into a reviewable form: identical physics and
tolerances, the brute-force residue search replaced by the closed-form congruence
(verified bit-for-bit), the duplicated DIIS/occupation code factored into one
implementation, the reimplemented LDA replaced by direct eminus calls, and the
descent-minimizer fallback replaced by smearing annealing. Spectra agree with the
development cache to ≤10⁻⁶ Ha (see above for the source of the residual difference).
