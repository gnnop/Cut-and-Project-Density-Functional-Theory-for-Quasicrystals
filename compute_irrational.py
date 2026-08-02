#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compute (and cache) the irrational-slope HS-DFT reference spectrum.

The electron density per unit length is fixed by the reference approximant's gap
filling: n = 2 * nocc_ref / ell_ref, with ell_ref = a * sqrt(p_ref^2 + q_ref^2) the
reference supercell length.

This is a single task (no process parallelism); its dense problems (basis ~934) are
large enough that a few BLAS threads help, but a full many-core pool thrashes --
measured on a 24-core machine: eigh(934) takes 121 ms at 8 threads vs 839 ms at 24 --
so the BLAS pool is limited explicitly.  Runtime a few minutes; cached afterwards.
"""

from __future__ import annotations

import time

import numpy as np
from threadpoolctl import threadpool_limits

from dataclasses import replace

from config import (CACHE, HS_EPS, MODEL, NK_SCF_HS, NK_SPECTRUM_HS, P_REF, Q_REF,
                    QPERP, filling, fingerprint)
from fibonacci_dftpp import cached, solve_irrational

BLAS_THREADS = 8


def compute(verbose=False):
    """Return the cached irrational-slope reference :class:`Spectrum`.

    The electron density is fixed by the same tau^-1 gap label as the approximant
    ladder (config.filling) -- NOT by gap auto-detection, which under this model finds
    the trivial shell gap and would fill the reference to a different density than the
    ladders it is compared against.
    """
    n_target = 2.0 * filling(P_REF, Q_REF) / (MODEL.a * np.hypot(P_REF, Q_REF))
    model_hs = replace(MODEL, eps=HS_EPS)  # the HS route needs eps > 0 (see config)
    with threadpool_limits(limits=BLAS_THREADS):
        return cached(CACHE / "irrational.npz", fingerprint(model_hs),
                      lambda: solve_irrational(model_hs, QPERP, n_target,
                                               nk=NK_SCF_HS,
                                               nk_spectrum=NK_SPECTRUM_HS,
                                               verbose=verbose))


if __name__ == "__main__":
    print(f"filling: nocc({P_REF}/{Q_REF}) = {filling(P_REF, Q_REF)} (tau^-1 label)")
    t0 = time.time()
    spec = compute(verbose=True)
    print(f"irrational qperp={QPERP:.0f}: SCF res {spec.res:.1e}, EF {spec.ef:+.4f} "
          f"({time.time()-t0:.0f}s)")
