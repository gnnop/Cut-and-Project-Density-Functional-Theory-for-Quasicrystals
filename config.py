# SPDX-License-Identifier: Apache-2.0
"""Configuration of the published figure (fig_dft_dos_routes_high).

Everything figure-specific lives here: the model regime, the approximant ladder, the
k meshes, and the cache location.  The physics library (fibonacci_dftpp) is fully
general; these are just the values used for the paper.
"""

from pathlib import Path

import numpy as np

from fibonacci_dftpp import Model

# Model regime for the segment-window (paper-faithful) potential: a DENSE chain in the
# tunneling-dominated regime, chosen (by a scan over a, v0, sigma) so that the
# approximant ladder is VISIBLY distinct rung to rung while converging monotonically.
# At a = 4 bohr the chain spacings are 2.10/3.40 bohr and the occupation domain w0 =
# a(1+s)/sqrt(1+s^2) ~ 5.51 bohr admits exactly p+q atoms per cell; v0 = 1.5 gives
# ~2.2 Ha wells whose first band cluster is ~0.32 Ha wide with hierarchy gaps that
# lock in progressively over the ladder (sup-norm rung differences 0.29 -> 0.23 ->
# 0.13 of the staircase height).  Weaker coupling (the old a=8, v0=0.3) converges
# essentially by the first rung -- visually indistinguishable staircases; deeper wells
# collapse into near-degenerate atomic clusters.  kt sits well below the gap scales.
#
# The APPROXIMANT families run at eps = 0: with the segment window, eps is a purely
# formal regularizer and the real-space structure-factor route is exact at the sharp
# limit (see fibonacci_dftpp).  Only the direct HS route needs eps > 0 (HS_EPS below).
MODEL = Model(a=4.0, v0=1.5, sigma=0.8, eps=0.0, kappa=2.0, kt=0.004, gmax=4.0)

# Base phason (cut) offset.  A generic offset is REQUIRED at eps = 0: at c = 0 several
# rungs have a lattice site grazing the window edge (e.g. the 13/21 cell loses an
# atom), which rigidly shifts that rung's self-consistent spectrum.  This value was
# chosen to maximize the minimum site-to-edge distance over the first five rungs
# (>= 0.041 bohr).  Every rung of the ladder below, 34/55 included, holds exactly p+q
# atoms per cell -- but on 34/55 the closest site sits only 3.9e-3 bohr inside the edge,
# a 10x tighter margin than the other rungs (still far above double precision, and the
# sharp eps = 0 window weights it exactly 1, so the spectrum is well defined).  Re-tuning
# this offset over six rungs would invalidate every cached spectrum: it is fingerprinted.
C_PHASON = 0.5917

# Continued-fraction convergents p/q -> 1/tau; both DOS families use the same ladder.
RUNGS = [(3, 5), (5, 8), (8, 13), (13, 21), (21, 34), (34, 55)]
P_REF, Q_REF = 13, 21   # reference approximant (defines the filling label scale)
# Phason offsets per ring.  The rings run at the SAME regularizer as the direct HS
# route (HS_EPS below) -- only the fixed-offset supercells of panel (a) are exact
# eps = 0.  At this small eps the chain is still nearly piecewise constant in the
# offset (selection changes are smoothed over ~eps of offset), so the ring is
# sampled densely to weight the distinct configurations by their measure.
N_OFFSETS = 16

# Regularizer of the direct HS route only (the route requires eps > 0: the Gaussian
# truncates the segment's 1/g_perp sinc tail inside the perpendicular cutoff; the
# small value keeps the eps-blur systematic of the HS reference below the ladder's
# truncation error).  QPERP scanned at 96..256 against the exact ladder: the
# reference error carries the usual Diophantine window-fluctuation wobble with a
# ~1e-3 floor; 160 is the scan optimum (ladder agreement decaying 2.9e-3 at 3/5 to
# ~1.0e-3 from 13/21 on) at a ~3-minute solve.
HS_EPS = 0.025
QPERP = 160.0

NK_SCF_1D, NK_SPECTRUM_1D = 16, 128   # supercell k meshes (SCF / final spectrum)
NK_SCF_HS, NK_SPECTRUM_HS = 6, 64     # irrational-slope k meshes
# The HS SCF k mesh is the only cheap axis of the reference: 12 -> 6 cuts the solve from
# ~200 s to ~115 s at an unchanged E_F, an unchanged state count in the first band
# cluster, and panel-(c) distances within 0.6% (4 -> 84 s and 3 -> 72 s also hold the
# staircase but drift panel (c) by 2-3%).  The perpendicular cutoff and the parallel
# basis are NOT reducible: at QPERP = 96/64/48/32 the interior-weighted state count in
# the first cluster comes out at 1.04/0.91/0.87/0.58 of the QPERP = 160 value (with
# spurious weight below the physical band bottom appearing at 64 and 48), which rescales
# the staircase and destroys the monotone decay of panel (c); cutting gmax for the HS
# route alone (3.5 / 3.0, basis 907 / 777) buys ~15 s for a 7-10% staircase error and
# breaks the shared parallel cutoff the two routes are compared at.  Loosening the HS
# SCF tol to 3e-3 shifts the whole staircase by ~5 mHa and is likewise unusable.

# Energy window for IDS metrics and display: from EPLOT_PAD_LO below the lowest
# eigenvalue to EPLOT_PAD_HI above E_F.  PAD_HI must stay below the free continuum
# above the wells: there the supercell route counts every state while the HS route's
# interior-weight normalization is only approximate, so including the continuum adds
# a spurious constant offset between the routes.  (Occupied cluster ~0.32 Ha wide in
# this regime; the window covers it plus the first empty states above E_F.)
EPLOT_PAD_LO, EPLOT_PAD_HI = 0.02, 0.08

# Display-only zoom for the IDS staircase panels.  None = auto: the staircase itself,
# i.e. the first band cluster of the finest rung, from its lowest eigenvalue up to the
# onset of the principal (1/tau^2) gap -- the range over which the rungs visibly differ.
# DISPLAY_PAD pads both ends by that fraction of the cluster width.  The panel-(c)
# metrics are always integrated over the full window above, not this zoom.
DISPLAY_EMIN = None
DISPLAY_EMAX = None
DISPLAY_PAD = 0.08

CACHE = Path(__file__).resolve().parent / "cache"


def fingerprint(model):
    """Fingerprint stored with every cached spectrum; any parameter change (including a
    per-task eps override) invalidates the corresponding cache entries."""
    return np.array([model.a, model.v0, model.sigma, model.eps, model.kappa,
                     model.kt, model.gmax, model.slope, model.window_width(), QPERP,
                     NK_SCF_1D, NK_SPECTRUM_1D, NK_SCF_HS, NK_SPECTRUM_HS,
                     P_REF, Q_REF, C_PHASON])


FINGERPRINT = fingerprint(MODEL)


def filling(p, q, nocc_ref=None):
    """Electron pairs per (p, q) cell: the tau^-1 gap label of the Fibonacci chain.

    nocc = round((p+q)/tau) gives the Fibonacci counts 8, 13, 21, 34, 55 on the five
    rungs -- an intrinsic label of the quasicrystal, independent of the +-1 atom-count
    fluctuations the sharp window shows at special phason offsets (which would poison
    gap auto-detection on a single reference cell: at c = 0 the 13/21 cell has 33
    atoms, one lattice site sitting 9e-4 bohr outside the window edge).  ``nocc_ref``
    is accepted for backward compatibility and ignored.
    """
    return int(round((p + q) * 2.0 / (1.0 + np.sqrt(5.0))))
