#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Render fig_dft_dos_routes_full: the same three panels as make_figure.py, but
stacked (a) over (b) over (c) and drawn over the FULL energy window.

Difference from make_figure.py:
  * panels (a) and (b) are full-width and vertically stacked above (c), so the figure
    reads (a) -> (b) -> (c) top to bottom;
  * no display-only zoom -- the staircase panels span the whole window used for the
    panel-(c) metrics, from EPLOT_PAD_LO below the lowest eigenvalue of the finest rung
    up to EPLOT_PAD_HI above E_F, so the dotted E_F line is inside the axes.

Run the compute scripts first (or let this script trigger them; everything is cached):
    python compute_irrational.py
    python compute_supercells.py
    python compute_phason_rings.py
    python full_make_figure.py
"""

from __future__ import annotations

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

import compute_irrational
import compute_phason_rings
import compute_supercells
from config import (EPLOT_PAD_HI, EPLOT_PAD_LO, MODEL, P_REF, Q_REF, RUNGS)
from fibonacci_dftpp import detect_gap, ids_on_grid

STEM = "fig_dft_dos_routes_full"


def main():
    nocc_ref, width, gap_lo, gap_hi = detect_gap(MODEL, P_REF, Q_REF)
    print(f"external gap: nocc={nocc_ref}, width={width:.3f} "
          f"({gap_lo:+.3f}..{gap_hi:+.3f})")
    irr = compute_irrational.compute()
    sup = compute_supercells.compute(verbose=True)
    rings = compute_phason_rings.compute(verbose=True)
    print(f"irrational SCF res {irr.res:.1e}; "
          f"max rung res (a) {max(s.res for s in sup.values()):.1e}, "
          f"(b) {max(o.res for r in rings.values() for o in r):.1e}")

    # energy window: occupied manifold up to just above E_F (see config note -- must
    # exclude the free continuum above the wells, where the routes count differently).
    # Anchored on the finest supercell rung: the HS basis can hold spurious
    # perpendicular-boundary states below the physical band bottom.
    lad = sup[RUNGS[-1]]
    egrid = np.linspace(lad.evs.min() - EPLOT_PAD_LO, lad.ef + EPLOT_PAD_HI, 4000)
    ids_irr = ids_on_grid(egrid, irr)
    ids_a = {pq: ids_on_grid(egrid, s) for pq, s in sup.items()}
    ids_b = {pq: np.mean([ids_on_grid(egrid, o) for o in ring], axis=0)
             for pq, ring in rings.items()}
    l1 = lambda x, y: float(np.trapezoid(np.abs(x - y), egrid))
    fine = ids_a[RUNGS[-1]]                 # the finest approximant as second reference
    da = [l1(ids_a[pq], ids_irr) for pq in RUNGS]
    db = [l1(ids_b[pq], ids_irr) for pq in RUNGS]
    # the finest rung is excluded from the supercell dashed series (it IS the
    # reference); the rings run at eps = HS_EPS, so every ring rung is distinct
    da0 = [l1(ids_a[pq], fine) for pq in RUNGS[:-1]]
    db0 = [l1(ids_b[pq], fine) for pq in RUNGS]

    # ---------------- figure (single column: (a), (b), (c) stacked) ------------------
    plt.rcParams.update({
        "font.family": "serif", "mathtext.fontset": "cm", "font.size": 8,
        "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True,
    })
    fig = plt.figure(figsize=(3.4, 7.2))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.45, 1.45, 1.0], hspace=0.38)
    axa = fig.add_subplot(gs[0, 0])
    axb = fig.add_subplot(gs[1, 0], sharex=axa)
    axc = fig.add_subplot(gs[2, 0])

    colors = plt.cm.viridis(np.linspace(0.18, 0.82, len(RUNGS)))
    # full window: the staircases are shown over exactly the range the panel-(c)
    # metrics are integrated over.  Each curve is re-zeroed at the window edge (the
    # waterfall offsets are arbitrary anyway).
    xtxt = egrid[0] + 0.04 * (egrid[-1] - egrid[0])         # in-panel label column
    zero = (lambda y: y - y[0])
    off = 1.10 * zero(ids_irr).max()        # vertical offset between staircases

    for ax, fam, title in ((axa, ids_a, "(a) Supercells"),
                           (axb, ids_b, "(b) HS crystals")):
        for i, ((p, q), col) in enumerate(zip(RUNGS, colors)):
            ax.plot(egrid, zero(fam[(p, q)]) + off * i, color=col, lw=0.7)
            ax.text(xtxt, off * (i + 0.42), rf"${p}/{q}$",
                    fontsize=6.5, color=col)
        hs_col = "k"
        ax.plot(egrid, zero(ids_irr) + off * len(RUNGS), color=hs_col, lw=0.9)
        ax.text(xtxt, off * (len(RUNGS) + 0.42), r"HS, $1/\tau$",
                fontsize=6.5, color=hs_col)
        ax.axvline(irr.ef, color="0.5", lw=0.5, ls=":")     # E_F, inside this window
        ax.set_title(title, fontsize=7.5)
        ax.xaxis.set_major_locator(mticker.MaxNLocator(5))
        ax.set_xlim(egrid[0], egrid[-1])
        ax.set_ylim(-0.04 * off, off * (len(RUNGS) + 1.08))
        ax.set_yticks([])
        ax.set_ylabel("IDS per unit length (offset)")
        ax.set_xlabel(r"$E$ (Ha)")

    xs = np.arange(len(RUNGS))
    axc.semilogy(xs, da, "o-", color="#1a3da9", lw=0.9, ms=3.5,
                 label=r"supercell $\rightarrow$ HS")
    axc.semilogy(xs, db, "s-", color="#9b1d64", lw=0.9, ms=3.5,
                 label=r"ring $\rightarrow$ HS")
    axc.semilogy(xs[:-1], da0, "o--", color="#1a3da9", lw=0.9, ms=3.5, mfc="w",
                 label=rf"supercell $\rightarrow {RUNGS[-1][0]}/{RUNGS[-1][1]}$")
    axc.semilogy(xs, db0, "s--", color="#9b1d64", lw=0.9, ms=3.5, mfc="w",
                 label=rf"ring $\rightarrow {RUNGS[-1][0]}/{RUNGS[-1][1]}$")
    axc.set_xticks(xs)
    axc.set_xticklabels([rf"${p}/{q}$" for p, q in RUNGS])
    axc.set_xlabel(r"approximant slope $\rightarrow 1/\tau$")
    # y axis: only the top and bottom tick labels are shown, so the integral label can
    # run along the axis itself (Fig3-reference style)
    allv = da + db + da0 + db0
    lo, hi = min(allv), max(allv)
    axc.set_ylim(lo / 1.25, hi * 1.25)
    axc.set_yticks([lo, hi])
    axc.yaxis.set_minor_locator(mticker.NullLocator())

    def _sci(v):
        e = int(np.floor(np.log10(v)))
        return rf"${v / 10**e:.1f}\times10^{{{e}}}$"

    axc.yaxis.set_major_formatter(mticker.FixedFormatter([_sci(lo), _sci(hi)]))
    axc.set_ylabel(r"$\int\ |\Delta N|\,\mathrm{d}E$", labelpad=-26)
    axc.set_title("(c) IDS convergence", fontsize=8)
    axc.legend(fontsize=5.5, frameon=False, ncol=2)

    for ext in ("pdf", "png"):
        fig.savefig(f"{STEM}.{ext}", dpi=300, bbox_inches="tight")
    print("IDS-L1 to irrational (a):", [f"{x:.2e}" for x in da])
    print("IDS-L1 to irrational (b):", [f"{x:.2e}" for x in db])
    print(f"IDS-L1 to finest {RUNGS[-1][0]}/{RUNGS[-1][1]} (a):",
          [f"{x:.2e}" for x in da0])
    print(f"IDS-L1 to finest {RUNGS[-1][0]}/{RUNGS[-1][1]} (b):",
          [f"{x:.2e}" for x in db0])
    print(f"Saved: {STEM}.pdf / .png")


if __name__ == "__main__":
    main()
