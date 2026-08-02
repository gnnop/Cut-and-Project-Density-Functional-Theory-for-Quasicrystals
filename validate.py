#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Cross-validate this implementation against the development-tree results.

HISTORICAL: this harness validated the pre-segment (pure-Gaussian-window) model against
the development cache (../fig_high_cache).  The current model includes the atomic
segment in the perpendicular window (see README), so the dev-cache comparisons below no
longer describe the same Hamiltonian and will report large differences by design.  Kept
for the record of the original cross-validation.

For every spectrum of the figure pipeline this script reports BOTH the accuracy against
the development cache (../fig_high_cache, produced by the original scripts) and the
compute wall time, so accuracy can be judged as a function of cost (e.g. a small
supercell vs the irrational-slope HS solve).  Wall times are read back from the cache
files (``walltime`` field), so completed entries keep their timing on reruns.

Expected agreement: max|d evs| ~ 1e-7 Ha for the supercell family (this version uses
eminus's full-precision Chachiyo correlation constant, the development code carried one
digit fewer).  For the irrational reference (SCF converged only to 1e-3; the two codes
stop the fixed-point iteration at different points inside that tolerance) individual
NEAR-DEGENERATE levels at the pseudogap reshuffle by up to ~1e-2, while the integrated
DOS -- the quantity the figure is built from -- agrees to IDS-L1 ~ 2e-4, far below the
smallest plotted distance (1.05e-2).  Both metrics are reported per row.  A
stalled-and-annealed phason offset may likewise differ at the ~1e-4 level (the
development fallback solver left one 34/55 offset at residual 1.3e-4).

Running this script also fills ./cache, so it doubles as the full compute pipeline.
Interrupt and rerun at will.  Usage:  python validate.py [--skip-rings]
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

import compute_irrational
import compute_phason_rings
import compute_supercells
from config import CACHE, MODEL, N_OFFSETS, P_REF, Q_REF, RUNGS
from fibonacci_dftpp import cached_walltime, detect_gap

DEV_CACHE = Path(__file__).resolve().parent.parent / "fig_high_cache"


def ids_l1_diff(spec, dev):
    """IDS-L1 distance between a Spectrum and a dev-cache record on the figure window."""
    egrid = np.linspace(dev["evs"].min() - 0.2, float(dev["ef"]) + 2.5, 2800)

    def ids(evs, wts, den):
        o = np.argsort(evs)
        return np.interp(egrid, evs[o], np.cumsum(wts[o]), left=0.0) / den

    a = ids(spec.evs, spec.wts, spec.den)
    b = ids(dev["evs"], dev["wts"], float(dev["den"]))
    return float(np.trapezoid(np.abs(a - b), egrid))


def compare(name, spec, dev_file, walltime):
    """Print one comparison row: wall time + accuracy vs the development cache.

    Two accuracy numbers: the raw max|d evs| (sensitive to near-degenerate level
    reshuffling at the pseudogap) and the IDS-L1 distance (the figure-relevant metric).
    """
    twall = "  (cached)" if walltime is None else f"{walltime:8.1f}s"
    dev = DEV_CACHE / dev_file
    if not dev.exists():
        print(f"  {name:24s} {twall}  res {spec.res:.1e}  [no dev reference]")
        return None
    d = np.load(dev)
    dev_evs, dev_ef = d["evs"], float(d["ef"])
    if spec.evs.shape != dev_evs.shape:
        print(f"  {name:24s} {twall}  res {spec.res:.1e}  SHAPE MISMATCH "
              f"{spec.evs.shape} vs {dev_evs.shape}")
        return np.inf
    derr = float(np.max(np.abs(spec.evs - dev_evs)))
    print(f"  {name:24s} {twall}  res {spec.res:.1e}  max|d evs| {derr:.2e}  "
          f"IDS-L1 {ids_l1_diff(spec, d):.2e}  |d EF| {abs(spec.ef - dev_ef):.2e}")
    return derr


def main():
    skip_rings = "--skip-rings" in sys.argv[1:]
    t0 = time.time()
    nocc_ref, width, lo, hi = detect_gap(MODEL, P_REF, Q_REF)
    ok_gap = (nocc_ref, round(width, 3)) == (14, 1.976)
    print(f"detect_gap ({time.time()-t0:.1f}s): nocc={nocc_ref} width={width:.3f} "
          f"({lo:+.3f}..{hi:+.3f})  -> {'OK' if ok_gap else 'MISMATCH'}")

    print("\nirrational HS-DFT reference (dev tolerance 1e-3 -> expect ~1e-4):")
    spec = compute_irrational.compute(verbose=True)
    compare("irrational qperp=36", spec, "irr.npz",
            cached_walltime(CACHE / "irrational.npz"))

    print("\nphysical supercells, Route 1 (expect ~1e-7):")
    sup = compute_supercells.compute(verbose=True)
    for (p, q), s in sup.items():
        compare(f"supercell {p}/{q}", s, f"a_{p}_{q}.npz",
                cached_walltime(CACHE / f"supercell_{p}_{q}.npz"))

    if skip_rings:
        print("\nphason rings skipped (--skip-rings)")
        return
    print("\nphason rings (offset 0 = the supercell entry above; expect ~1e-7, "
          "~1e-4 for the annealed hard offsets):")
    rings = compute_phason_rings.compute(verbose=True)
    for (p, q), ring in rings.items():
        for i, s in enumerate(ring[1:], start=1):  # offset 0 already compared
            compare(f"ring {p}/{q} offset {i}", s, f"bx_{p}_{q}_off{i}.npz",
                    cached_walltime(CACHE / f"ring_{p}_{q}_off{i}.npz"))


if __name__ == "__main__":
    main()
