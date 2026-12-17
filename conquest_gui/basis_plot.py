"""Drawing of the contents of an ion file on a plain matplotlib Figure.

Shared by the basis viewer and by ``conquest-basis --save``, which works on a
machine without a display: nothing here imports Qt.
"""

import numpy as np
from matplotlib.figure import Figure

SHELLS = {0: 's', 1: 'p', 2: 'd', 3: 'f'}


def draw_paos(figure, paos, raw=False):
    """Draw the PAOs on a matplotlib figure."""
    figure.clear()
    ax = figure.add_subplot(111)

    for pao in paos:
        label = f"{pao['n']}{SHELLS.get(pao['l'], '?')} (zeta={pao['z']})"
        if pao.get('is_pol'):
            label += " [pol]"
        linestyle = '--' if pao.get('is_pol') else '-'

        # .ion files store the PAO table with r**l divided out (CONQUEST
        # rebuilds the angular part by multiplying with x/y/z polynomials,
        # see pao_format.f90). By default multiply it back in so the curve
        # is the true radial function R_l(r) = r**l * f(r), which vanishes
        # at the origin for l > 0. raw=True keeps f(r) as stored - the form
        # used for Gaussian fitting in the CONQUEST tutorials.
        l = pao['l']
        r = np.asarray(pao['r'], dtype=float)
        f = np.asarray(pao['f'], dtype=float)
        curve = f if (raw or l == 0) else r ** l * f
        ax.plot(r, curve, label=label, linewidth=2, linestyle=linestyle)

    ax.axhline(0, color='black', linestyle='-', linewidth=0.8, alpha=0.7)
    ax.set_xlabel("Radius (Bohr)")
    ax.set_ylabel("Stored PAO table $f(r)$" if raw else "Radial Function $R(r)$")
    ax.set_title("Pseudo-Atomic Orbitals (PAOs)")
    if paos:
        ax.legend()
    ax.grid(True, alpha=0.3)
    figure.tight_layout()


def draw_kbs(figure, kbs):
    """Draw the Kleinman-Bylander projectors on a matplotlib figure."""
    figure.clear()
    ax = figure.add_subplot(111)

    for kb in kbs:
        label = f"{kb['n']}{SHELLS.get(kb['l'], '?')} (E={kb['energy']:.2f} Ry)"
        ax.plot(kb['r'], kb['f'], label=label, linewidth=2)

    ax.axhline(0, color='black', linestyle='-', linewidth=0.8, alpha=0.7)
    ax.set_xlabel("Radius (Bohr)")
    ax.set_ylabel("Projector Function")
    ax.set_title("Kleinman-Bylander Projectors (KBs)")
    if kbs:
        ax.legend()
    ax.grid(True, alpha=0.3)
    figure.tight_layout()


def draw_potentials(figure, vna, vlocal, core):
    """Draw the potentials and core charge on a matplotlib figure."""
    figure.clear()

    has_pots = vna or vlocal
    has_core = core

    if has_pots and has_core:
        axs = figure.subplots(2, 1, sharex=True)
        ax_pot, ax_core = axs[0], axs[1]
    elif has_pots:
        ax_pot = figure.add_subplot(111)
        ax_core = None
    elif has_core:
        ax_pot = None
        ax_core = figure.add_subplot(111)
    else:
        ax = figure.add_subplot(111)
        ax.set_title("No Potentials or Core Charge Data")
        return

    if ax_pot:
        if vna:
            ax_pot.plot(vna['r'], vna['f'], label="Neutral Atom Potential (Vna)", linewidth=2, color='C0')
        if vlocal:
            ax_pot.plot(vlocal['r'], vlocal['f'], label="Local Potential (Vlocal)", linewidth=2, color='C1')
        ax_pot.axhline(0, color='black', linestyle='-', linewidth=0.8, alpha=0.7)
        ax_pot.set_ylabel("Potential")
        ax_pot.set_title("Potentials and Core Charge")
        ax_pot.legend()
        ax_pot.grid(True, alpha=0.3)
        if not ax_core:
            ax_pot.set_xlabel("Radius (Bohr)")

    if ax_core:
        ax_core.plot(core['r'], core['f'], label="Core Charge", linewidth=2, color='C2', linestyle='--')
        ax_core.axhline(0, color='black', linestyle='-', linewidth=0.8, alpha=0.7)
        ax_core.set_ylabel("Charge")
        ax_core.legend()
        ax_core.grid(True, alpha=0.3)
        ax_core.set_xlabel("Radius (Bohr)")
        if not ax_pot:
            ax_core.set_title("Core Charge")

    figure.tight_layout()


def save_figure(draw, path, *args, **kwargs):
    """Draw one plot with ``draw`` and write it to ``path``."""
    figure = Figure(figsize=(8, 6))
    draw(figure, *args, **kwargs)
    figure.savefig(path, dpi=300)
