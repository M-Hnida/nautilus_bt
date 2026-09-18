"""Visualization utilities for trading strategies."""

from .plotters import (
    create_visualizations,
    render_figures,
    plot_comprehensive_analysis,
    plot_path_mc_results,
    plot_heatmap,
    plot_survival_calibration,
    plot_prop_firm_dashboard,
)

from .indicators import add_indicator, add_trade_signals

from .validation_plots import (
    plot_validation_suite,
    plot_walk_forward_selection,
)

__all__ = [
    # Plotters
    "create_visualizations",
    "render_figures",
    "plot_comprehensive_analysis",
    "plot_path_mc_results",
    "plot_heatmap",
    "plot_survival_calibration",
    "plot_prop_firm_dashboard",
    # Validation suite plots (oos_suite result shapes)
    "plot_validation_suite",
    "plot_walk_forward_selection",
    # Indicators
    "add_indicator",
    "add_trade_signals",
]

