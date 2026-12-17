"""``conquest-ldos``: the LDOS profile of a calculation along a direction.

With ``--save`` or ``--data`` it writes the figure or the map and exits
without creating any Qt object, so it runs on a machine without a display.
Otherwise it opens the PDOS viewer on its LDOS tab with the given settings.
"""

import argparse
import os
import sys

from conquest_tools.ldos import CHANNELS


def build_parser():
    parser = argparse.ArgumentParser(
        prog="conquest-ldos",
        description="Local density of states along a direction of the cell, "
                    "from the atom-projected DOS of a CONQUEST calculation "
                    "(Atom*DOS*.dat from PostProcessCQ, or Process*WF.dat "
                    "written with IO.outputWF T and IO.write_proj_DOS T).")
    parser.add_argument("directory", nargs="?", default=None,
                        help="Calculation directory (default: open the viewer empty)")
    direction = parser.add_mutually_exclusive_group()
    direction.add_argument("--axis", default="c", choices=["a", "b", "c", "x", "y", "z"],
                           help="Profile along the normal of the planes spanned by "
                                "the other two cell vectors (default: c)")
    direction.add_argument("--hkl", nargs=3, type=int, metavar=("H", "K", "L"),
                           help="Profile along the normal of the (hkl) planes instead")
    parser.add_argument("--sigma-z", type=float, default=1.0,
                        help="Spatial Gaussian width in Angstrom (default: 1.0)")
    parser.add_argument("--sigma-e", type=float, default=None,
                        help="Energy broadening in eV, added to any the files have "
                             "(default: 0.1 for histograms of states, 0 for "
                             "PostProcessCQ curves)")
    parser.add_argument("--emin", type=float, default=-6.0, help="Lowest energy, eV from E_F")
    parser.add_argument("--emax", type=float, default=6.0, help="Highest energy, eV from E_F")
    parser.add_argument("--spin", default="sum", choices=["sum", "1", "2"],
                        help="Spin channel (default: sum of both)")
    parser.add_argument("--orbital", default="total", choices=list(CHANNELS),
                        help="Orbital channel (default: total)")
    parser.add_argument("--species", nargs="+", default=None,
                        help="Species in the map (default: all)")
    parser.add_argument("--shift", type=float, default=0.0,
                        help="Origin shift as a fraction of the period")
    parser.add_argument("--window", nargs=2, type=float, metavar=("FROM", "TO"),
                        help="Slice of the cell (Angstrom) whose DOS the right "
                             "panel shows (default: whole cell)")
    parser.add_argument("--edges", action="store_true",
                        help="Draw the local band edges")
    parser.add_argument("--threshold", type=float, default=0.05,
                        help="Band-edge threshold, as a share of the largest "
                             "cell-averaged LDOS (default: 0.05)")
    parser.add_argument("--log", action="store_true", help="Logarithmic colour scale")
    parser.add_argument("--cmap", default=None,
                        help="Colour map: any Matplotlib name, or rainbow_white, "
                             "turbo_white, jet_white (rainbows with a white zero). "
                             "Default: Blues")
    parser.add_argument("--saturation", type=float, default=1.0,
                        help="Top of the colour scale as a share of the map's "
                             "maximum (default: 1.0)")
    parser.add_argument("--no-structure", action="store_true",
                        help="Leave out the structure panel (and the 3D cell)")
    parser.add_argument("--no-cell", action="store_true",
                        help="Leave out the 3D view of the cell and its planes; "
                             "the species legend takes its place")
    parser.add_argument("--save", metavar="FIGURE",
                        help="Write the figure (PNG, PDF, SVG...) and exit")
    parser.add_argument("--data", metavar="FILE",
                        help="Write the map (.npz, or text in gnuplot pm3d blocks) and exit")
    parser.add_argument("--dpi", type=int, default=200, help="Resolution of --save")
    return parser


def run_headless(args):
    from matplotlib.figure import Figure

    from conquest_tools.ldos import load_atomic_pdos, compute_ldos, flat_profile_warning
    from .ldos_plot import DEFAULT_COLORMAP, draw_ldos

    try:
        data = load_atomic_pdos(args.directory)
        profile = compute_ldos(
            data, direction=tuple(args.hkl) if args.hkl else args.axis,
            sigma_z=args.sigma_z, sigma_e=args.sigma_e,
            energy_window=(min(args.emin, args.emax), max(args.emin, args.emax)),
            spin="sum" if args.spin == "sum" else int(args.spin),
            channel=args.orbital, species=args.species, shift=args.shift)
    except (OSError, ValueError) as error:
        sys.exit("conquest-ldos: %s" % error)

    if data.directory != args.directory:
        print("DOS from %s" % data.directory)
    warning = flat_profile_warning(profile.period, args.sigma_z)
    if warning:
        print("conquest-ldos: warning: %s" % warning, file=sys.stderr)
    if args.data:
        profile.save(args.data)
        print("Wrote %s" % args.data)
    if args.save:
        figure = Figure(figsize=(10, 7.5))
        draw_ldos(figure, profile, data=data,
                  window=tuple(args.window) if args.window else None,
                  show_edges=args.edges, threshold=args.threshold,
                  colormap=args.cmap or DEFAULT_COLORMAP, log_scale=args.log,
                  saturation=args.saturation, show_structure=not args.no_structure,
                  show_cell=not args.no_cell)
        figure.savefig(args.save, dpi=args.dpi)
        print("Wrote %s" % args.save)
    return 0


def apply_to_panel(panel, args):
    """Set the LDOS tab's controls from the command line."""
    from .ldos_gui import CUSTOM_DIRECTION

    if args.hkl:
        panel.direction_combo.setCurrentText(CUSTOM_DIRECTION)
        for box, value in zip(panel.miller_boxes, args.hkl):
            box.setValue(value)
    else:
        panel.direction_combo.setCurrentText({"x": "a", "y": "b", "z": "c"}.get(args.axis, args.axis))
    panel.sigma_z_spin.setValue(args.sigma_z)
    panel.emin_spin.setValue(args.emin)
    panel.emax_spin.setValue(args.emax)
    panel.shift_spin.setValue(args.shift)
    panel.log_check.setChecked(args.log)
    if args.cmap:
        # A Matplotlib map that is not in the list is added to it.
        if panel.colormap_combo.findText(args.cmap) < 0:
            panel.colormap_combo.addItem(args.cmap)
        panel.colormap_combo.setCurrentText(args.cmap)
    panel.saturation_spin.setValue(int(round(100 * min(max(args.saturation, 0.01), 1.0))))
    panel.edges_check.setChecked(args.edges)
    panel.threshold_spin.setValue(args.threshold)
    panel.structure_check.setChecked(not args.no_structure)
    panel.cell_check.setChecked(not args.no_cell)
    if args.window:
        panel.whole_cell_check.setChecked(False)
        panel.window_low_spin.setMaximum(max(args.window))
        panel.window_high_spin.setMaximum(max(args.window))
        panel.window_low_spin.setValue(args.window[0])
        panel.window_high_spin.setValue(args.window[1])


def open_viewer(parser, args, unknown):
    """The PDOS viewer on its LDOS tab, set up from ``args``."""
    from ._app import application
    from .pdos_gui import PDOSGUI

    app = application(parser, unknown)
    window = PDOSGUI()
    window.show()
    apply_to_panel(window.ldos_panel, args)
    window.show_ldos_tab()
    if args.directory:
        window.load_directory_path(args.directory)
        if args.sigma_e is not None:
            window.ldos_panel.sigma_e_spin.setValue(args.sigma_e)
        panel = window.ldos_panel
        # The spin and orbital lists are filled from the data, so they are
        # set once it is loaded.
        spin = "sum" if args.spin == "sum" else int(args.spin)
        for combo, choice in ((panel.spin_combo, spin), (panel.channel_combo, args.orbital)):
            index = combo.findData(choice)
            if index >= 0:
                combo.setCurrentIndex(index)
        if args.species:
            for label, box in panel._species_boxes.items():
                box.setChecked(label in args.species)
    return app, window


def main(argv=None):
    parser = build_parser()
    args, unknown = parser.parse_known_args(argv)
    if args.cmap:
        from .ldos_plot import get_colormap
        try:
            get_colormap(args.cmap)
        except ValueError as error:
            parser.error(str(error))

    if args.window and abs(args.window[1] - args.window[0]) < 1e-9:
        parser.error("--window needs two different positions (FROM > TO wraps "
                     "around the cell); leave it out for the whole cell")
    if args.directory and not os.path.isdir(args.directory):
        parser.error("not a directory: %s" % args.directory)
    if args.save or args.data:
        if not args.directory:
            parser.error("--save and --data need a calculation directory")
        if unknown:
            parser.error("unrecognized arguments: %s" % " ".join(unknown))
        return run_headless(args)

    app, _ = open_viewer(parser, args, unknown)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
