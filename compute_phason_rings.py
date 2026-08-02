#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compute (and cache) the higher-space phason rings.

The rings run at the HS route's regularizer eps = HS_EPS (only the fixed-offset
supercells of panel (a) are exact eps = 0), so every ring member is its own
calculation -- including offset 0, which is NOT the Route-1 supercell.

Each rung is solved at N_OFFSETS uniformly spaced phason (cut) offsets across the offset
period; averaging the resulting spectra restores the ergodic (phason) average that any
single finite supercell breaks.  The offset-0 member is the identical calculation to the
Route-1 rung, so it shares that cache file.

All (rung, offset) tasks are independent and run in parallel worker processes with
single-threaded BLAS (see compute_supercells.py for why).  This remains the expensive
part of the pipeline -- the wall time is set by the slowest 34/55 offset (tens of
minutes; longer if it needs the smearing anneal).  Everything is cached per offset, so
the script can be interrupted and rerun.
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from threadpoolctl import threadpool_limits

from dataclasses import replace

from config import (C_PHASON, CACHE, HS_EPS, MODEL, N_OFFSETS, NK_SCF_1D,
                    NK_SPECTRUM_1D, P_REF, Q_REF, RUNGS, filling, fingerprint)
from fibonacci_dftpp import (cached, cached_walltime, phason_period,
                             solve_supercell)

MODEL_RING = replace(MODEL, eps=HS_EPS)   # rings share the HS regularizer


def _ring_tasks(verbose):
    """One task tuple per (rung, offset): (p, q, nocc, c, cache_path, verbose)."""
    tasks = []
    for p, q in RUNGS:
        nocc = filling(p, q)
        period = phason_period(MODEL, p, q)
        for i, c in enumerate(C_PHASON + np.arange(N_OFFSETS) * period / N_OFFSETS):
            tasks.append((p, q, nocc, c,
                          CACHE / f"ring_{p}_{q}_off{i}.npz", verbose))
    return tasks


def _solve_one(task):
    """Worker: one (p, q, nocc, c) supercell solve into its cache file."""
    p, q, nocc, c, path, verbose = task
    with threadpool_limits(limits=1):
        # the member's own offset joins the fingerprint: ring tags are positional,
        # so a change of N_OFFSETS re-maps tags to different offsets
        return cached(path, np.append(fingerprint(MODEL_RING), c),
                      lambda: solve_supercell(MODEL_RING, p, q, nocc, c=c, nk=NK_SCF_1D,
                                              nk_spectrum=NK_SPECTRUM_1D,
                                              verbose=verbose))


def compute(verbose=False):
    """Return {(p, q): [Spectrum, ...]} over each rung's N_OFFSETS phason ring."""
    tasks = _ring_tasks(verbose)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=min(len(tasks), os.cpu_count())) as pool:
        specs = list(pool.map(_solve_one, tasks))
    out = {pq: [] for pq in RUNGS}
    for (p, q, _, _, path, _), s in zip(tasks, specs):
        out[(p, q)].append(s)
        if verbose:
            wall = cached_walltime(path)
            tstr = f"{wall:.0f}s" if wall is not None else "n/a"
            print(f"ring {p}/{q} offset {len(out[(p, q)]) - 1}/{N_OFFSETS}: "
                  f"SCF res {s.res:.1e} (compute {tstr})")
    if verbose:
        print(f"rings total wall time {time.time()-t0:.0f}s")
    return out


if __name__ == "__main__":
    compute(verbose=True)
