"""Plots of the Simulation Monitoring panel.

:func:`monitor_plots` turns the metrics of
:func:`conquest_tools.io.parse_conquest_out_metrics` into plot widgets.
"""

import numpy as np
import pyqtgraph as pg

from conquest_tools.io.out import RELAXATION_RUNS

pg.setConfigOption('background', 'w')
pg.setConfigOption('foreground', 'k')


def monitor_plots(run_type, metrics):
    """The plots of a run; an empty list when it has no history to plot yet."""
    if run_type == 'static':
        return _scf_plots(metrics)
    if run_type in RELAXATION_RUNS:
        return _geometry_plots(metrics)
    if run_type == 'md':
        return _md_plots(metrics.get('md', {}))
    return []


def _plot(title, x_label, y_label, color='k', log_y=False):
    plot = pg.PlotWidget(title=title)
    # pyqtgraph would scale the ticks by a power of 1000 and say so in the
    # label: on a logarithmic axis a tick marked 1e-4 then meant 1e-7.
    for side in ('left', 'bottom', 'right'):
        plot.getAxis(side).enableAutoSIPrefix(False)
    plot.setLabel('left', y_label, color=color)
    plot.setLabel('bottom', x_label)
    if log_y:
        plot.setLogMode(y=True)
    plot.setMinimumHeight(200)
    return plot


def _markers(color, symbol='o'):
    return {'pen': pg.mkPen(color, width=2), 'symbol': symbol, 'symbolSize': 5,
            'symbolBrush': color}


def _add_right_axis(plot, label, color, curve, log_y=False):
    """Draw ``curve`` against a vertical axis of its own, on the right.

    The values of a curve on a logarithmic right axis are logarithms already:
    ``setLogMode`` of the plot does not reach the second view.
    """
    view = pg.ViewBox()
    main_view = plot.getPlotItem().vb
    axis = plot.getAxis('right')
    plot.showAxis('right')
    plot.scene().addItem(view)
    axis.linkToView(view)
    axis.setLabel(label, color=color)
    if log_y:
        axis.setLogMode(True)
    view.setXLink(main_view)

    def follow():
        view.setGeometry(main_view.sceneBoundingRect())
        view.linkedViewChanged(main_view, view.XAxis)

    follow()
    main_view.sigResized.connect(follow)
    view.addItem(curve)
    # The scene does not keep the view alive by itself.
    plot.right_view = view


def _scf_plots(metrics):
    if not metrics.get('scf_iterations'):
        return []
    plot = _plot('SCF Convergence', 'Iteration', metrics['scf_residual_label'], log_y=True)
    plot.plot(metrics['scf_iterations'], metrics['scf_residuals'], **_markers('b'))
    return [plot]


def _geometry_plots(metrics):
    if not metrics.get('geometry_iterations'):
        return []
    step = 'Optimization Step'
    energy = _plot('Energy/Enthalpy Convergence', step, 'Energy/Enthalpy (Ha)')
    energy.plot(metrics['geometry_iterations'], metrics['geometry_energies'], **_markers('b'))
    plots = [energy]

    force_label, stress_label = 'Max Force (Ha/a0)', 'Max Stress (GPa)'
    forces = metrics['geometry_forces_x'], metrics['geometry_forces_y']
    stresses = metrics['geometry_stresses_x'], metrics['geometry_stresses_y']
    if forces[0] and stresses[0]:
        plot = _plot('Force & Stress Convergence', step, force_label, color='b', log_y=True)
        plot.plot(*forces, **_markers('b'))
        logarithms = np.log10(np.abs(stresses[1]) + 1e-15)
        _add_right_axis(plot, stress_label, 'g', pg.PlotDataItem(
            stresses[0], logarithms, **_markers('g', 't')), log_y=True)
        plots.append(plot)
    elif forces[0]:
        plots.append(_plot('Force Convergence', step, force_label, log_y=True))
        plots[-1].plot(*forces, **_markers('b'))
    elif stresses[0]:
        plots.append(_plot('Stress Convergence', step, stress_label, log_y=True))
        plots[-1].plot(*stresses, **_markers('b'))
    return plots


def _md_plots(md):
    if not md.get('steps'):
        return []
    steps = md['steps']
    potential, kinetic = md['potential_energy'], md['kinetic_energy']

    energy = _plot('Energy', 'MD Step', 'Energy (Ha)')
    legend = energy.addLegend(brush=pg.mkBrush(255, 255, 255, 210))
    energy.plot(steps, potential, pen=pg.mkPen(100, 150, 255, width=2), name='Potential')
    energy.plot(steps, np.add(potential, kinetic), pen=pg.mkPen('b', width=2),
                name='Total (potential + kinetic)')
    if md.get('conserved_energy'):
        # The total energy fluctuates when a thermostat or a barostat
        # exchanges energy with the atoms; this is what stays constant.
        energy.plot(steps, md['conserved_energy'], name="Constant of motion H'",
                    pen=pg.mkPen('k', width=2, style=pg.QtCore.Qt.PenStyle.DashLine))
    # The kinetic energy is smaller than the others by orders of magnitude,
    # so it has its own axis.
    kinetic_curve = pg.PlotDataItem(steps, kinetic, pen=pg.mkPen(0, 200, 200, width=2))
    _add_right_axis(energy, 'Kinetic Energy (Ha)', 'c', kinetic_curve)
    legend.addItem(kinetic_curve, 'Kinetic (right axis)')
    plots = [energy]

    if md.get('temperature'):
        pressure = md.get('pressure')
        title = 'Temperature & Pressure' if pressure else 'Temperature'
        plot = _plot(title, 'MD Step', 'Temperature (K)', color='r')
        plot.plot(steps, md['temperature'], pen=pg.mkPen('r', width=2))
        if pressure:
            _add_right_axis(plot, 'Pressure (GPa)', 'g', pg.PlotDataItem(
                steps, pressure, pen=pg.mkPen('g', width=2)))
        plots.append(plot)
    return plots
