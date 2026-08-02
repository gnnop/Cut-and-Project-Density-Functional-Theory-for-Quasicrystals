#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compute (and cache) the physical-supercell (Route-1) approximant ladder.

One exact smeared-DIIS Kohn-Sham solve per rung at phason offset c = 0, converged to
max|dV| < 1e-9.  The rungs are independent, so they run in parallel worker processes,
each with a SINGLE-threaded BLAS: the dense problems here are small (basis <= 659), and
many-core BLAS thrashes on them (eigh(97) is ~50x slower with a 24-thread pool than
single-threaded), so process-level parallelism over tasks is the efficient axis.
All results are cached; rerunning is free.
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor

from threadpoolctl import threadpool_limits

from config import (C_PHASON, CACHE, FINGERPRINT, MODEL, NK_SCF_1D, NK_SPECTRUM_1D,
                    P_REF, Q_REF, RUNGS, filling)
from fibonacci_dftpp import cached, cached_walltime, solve_supercell


def _solve_one(task):
    """Worker: one (p, q, nocc, c) supercell solve into its cache file."""
    p, q, nocc, c, path, verbose = task
    with threadpool_limits(limits=1):
        return cached(path, FINGERPRINT,
                      lambda: solve_supercell(MODEL, p, q, nocc, c=c, nk=NK_SCF_1D,
                                              nk_spectrum=NK_SPECTRUM_1D,
                                              verbose=verbose))


def compute(verbose=False):
    """Return {(p, q): Spectrum} for the exact Route-1 ladder."""
    tasks = [(p, q, filling(p, q), C_PHASON,
              CACHE / f"supercell_{p}_{q}.npz", verbose) for p, q in RUNGS]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=min(len(tasks), os.cpu_count())) as pool:
        specs = list(pool.map(_solve_one, tasks))
    out = dict(zip(RUNGS, specs))
    if verbose:
        for (p, q, nocc, *_), s in zip(tasks, specs):
            wall = cached_walltime(CACHE / f"supercell_{p}_{q}.npz")
            tstr = f"{wall:.0f}s" if wall is not None else "n/a"
            print(f"supercell {p}/{q} nocc={nocc}: SCF res {s.res:.1e} "
                  f"(compute {tstr})")
        print(f"ladder total wall time {time.time()-t0:.0f}s")
    return out


if __name__ == "__main__":
    compute(verbose=True)
