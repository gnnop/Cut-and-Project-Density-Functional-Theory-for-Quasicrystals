#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Render fig_dft_dos_routes_high (single-column, three panels) from cached spectra.

Run the compute scripts first (or let this script trigger them; everything is cached):
    python compute_irrational.py
    python compute_supercells.py
    python compute_phason_rings.py
    python make_figure.py

Panels:
  (a) Integrated DOS (IDS, devil's staircase) of the physical-supercell (Route-1)
      approximant ladder, offset vertically, with the irrational HS-DFT staircase on top.
      Gaps appear as plateaus; the staircases visibly converge up the ladder.
  (b) The same for the phason-ring family (per-rung average over N_OFFSETS cut offsets).
  (c) L1 distance of each family's IDS to the irrational reference, per rung.

Panels (a) and (b) are half-width and side by side, zoomed to the staircase itself --
the first band cluster, from its lowest eigenvalue to the onset of the principal
(1/tau^2) gap (config.DISPLAY_*), which is the range over which the routes and rungs
visibly differ.  Panel (c) spans the full width; its metrics are always integrated over
the full occupied window.

The IDS is the right representation for a fractal spectrum: approximant sequences
converge in it (geometrically, ratio ~ 1/tau per rung), whereas a sigma-broadened DOS
keeps rearranging fine structure between rungs and its shape metrics saturate.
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
from config import (DISPLAY_EMAX, DISPLAY_EMIN, DISPLAY_PAD, EPLOT_PAD_HI,
                    EPLOT_PAD_LO, MODEL, P_REF, Q_REF, RUNGS)
from fibonacci_dftpp import detect_gap, ids_on_grid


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

    # ------- figure (single column: (a), (b) half-width side by side, (c) below) ------
    plt.rcParams.update({
        "font.family": "serif", "mathtext.fontset": "cm", "font.size": 8,
        "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True,
    })
    fig = plt.figure(figsize=(3.4, 4.9))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.55, 1.0], hspace=0.40, wspace=0.28)
    axa = fig.add_subplot(gs[0, 0])
    axb = fig.add_subplot(gs[0, 1], sharex=axa)
    axc = fig.add_subplot(gs[1, :])

    colors = plt.cm.viridis(np.linspace(0.18, 0.82, len(RUNGS)))
    # display-only zoom: show just the staircase -- the first band cluster, from the
    # lowest eigenvalue to the onset of the principal (1/tau^2) gap, which is where the
    # rung-to-rung differences are visible.  Each curve is re-zeroed at the window edge
    # (the waterfall offsets are arbitrary anyway); the convergence metrics above are
    # always taken over the full occupied window.
    ev = np.sort(lad.evs[lad.evs <= egrid[-1]])
    jgap = int(np.argmax(np.diff(ev)))          # principal gap of the finest rung
    dpad = DISPLAY_PAD * (ev[jgap] - ev[0])
    demin = ev[0] - dpad if DISPLAY_EMIN is None else DISPLAY_EMIN
    demax = ev[jgap] + dpad if DISPLAY_EMAX is None else DISPLAY_EMAX
    i0 = int(np.searchsorted(egrid, demin))
    i1 = int(np.searchsorted(egrid, demax))
    xtxt = egrid[i0] + 0.04 * (egrid[i1 - 1] - egrid[i0])   # in-panel label column
    zero = (lambda y: y - y[i0])
    off = 1.10 * zero(ids_irr)[:i1].max()  # vertical offset between staircases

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
        # E_F lies outside the staircase zoom window, so this line is drawn but not
        # visible at the current DISPLAY range; kept for wider windows
        ax.axvline(irr.ef, color="0.5", lw=0.5, ls=":")
        ax.set_title(title, fontsize=7.5)
        ax.xaxis.set_major_locator(mticker.MaxNLocator(3))
        ax.set_xlim(egrid[i0], egrid[i1 - 1])
        ax.set_ylim(-0.04 * off, off * (len(RUNGS) + 1.08))
        ax.set_yticks([])
        ax.set_ylabel("IDS per unit length (offset)")
    axa.set_xlabel(r"$E$ (Ha)")
    axb.set_xlabel(r"$E$ (Ha)")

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
    axc.set_title("(c) IDS convergence",
                  fontsize=8)
    axc.legend(fontsize=5.5, frameon=False, ncol=2)

    for ext in ("pdf", "png"):
        fig.savefig(f"fig_dft_dos_routes_high.{ext}", dpi=300, bbox_inches="tight")
    print("IDS-L1 to irrational (a):", [f"{x:.2e}" for x in da])
    print("IDS-L1 to irrational (b):", [f"{x:.2e}" for x in db])
    print(f"IDS-L1 to finest {RUNGS[-1][0]}/{RUNGS[-1][1]} (a):",
          [f"{x:.2e}" for x in da0])
    print(f"IDS-L1 to finest {RUNGS[-1][0]}/{RUNGS[-1][1]} (b):",
          [f"{x:.2e}" for x in db0])
    print("Saved: fig_dft_dos_routes_high.pdf / .png")


if __name__ == "__main__":
    main()
