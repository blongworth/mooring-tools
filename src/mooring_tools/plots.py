"""Plotting helpers for the burst statistics and gap-filling figures."""

import matplotlib.pyplot as plt
import pandas as pd
import xarray as xr
from matplotlib.axes import Axes
from matplotlib.figure import Figure, SubFigure


def _plot_burst_var(
    ax: Axes,
    raw: xr.Dataset,
    stats: pd.DataFrame,
    var: str,
    t1: str,
    t2: str,
    color: str,
    label: str,
    n_mad: float,
) -> None:
    """Plot raw burst points, the burst median, and a +/- n_mad * MAD band."""
    median = stats[var]["median"].loc[slice(t1, t2)]
    mad = stats[var]["mad"].loc[slice(t1, t2)]

    ax.plot(
        raw["time"].sel(time=slice(t1, t2)),
        raw[var].sel(time=slice(t1, t2)),
        color=color,
        linestyle="",
        marker=".",
        label=label,
    )
    ax.plot(median.index, median, color=color, label=label)
    ax.fill_between(
        median.index,
        median - n_mad * mad,
        median + n_mad * mad,
        color=color,
        alpha=0.5,
        linewidth=0,
        label=f"±{n_mad:g} MAD",
    )
    ax.set_ylabel(label, color=color)


def plot_burst_stats(
    raw: xr.Dataset,
    stats: pd.DataFrame,
    t1: str,
    t2: str,
    n_mad: float = 2,
) -> Figure:
    """Plot raw CTD temperature and salinity with burst median +/- n_mad * MAD.

    Temperature is on the left axis and salinity on a twinned right axis.
    `stats` is the output of `stats.resample_burst_stats` for `raw`.
    """
    fig, ax = plt.subplots(1, 1, figsize=(14, 6))

    _plot_burst_var(
        ax,
        raw,
        stats,
        "sea_water_temperature",
        t1,
        t2,
        color="tab:red",
        label="Temperature (°C)",
        n_mad=n_mad,
    )
    ax.set_title(
        f"Irminger Sea Temperature and Salinity (median ± {n_mad:g} MAD) at 12m Depth"
    )

    ax2 = ax.twinx()
    _plot_burst_var(
        ax2,
        raw,
        stats,
        "sea_water_practical_salinity",
        t1,
        t2,
        color="tab:blue",
        label="Salinity (PSU)",
        n_mad=n_mad,
    )

    ax.grid()
    fig.autofmt_xdate()
    return fig


def plot_gap_fill(
    medians: pd.DataFrame,
    filled: pd.DataFrame,
    was_filled: pd.DataFrame,
    var: str,
    ylabel: str,
    title: str,
    color: str = "tab:red",
    ylim: tuple[float, float] | None = None,
    ax: Axes | None = None,
) -> Figure | SubFigure:
    """Plot observed burst medians, the gap-filled series, and the filled points.

    `medians` holds the observed burst medians (NaN at gaps), `filled` the
    gap-filled medians, and `was_filled` is True where a value was filled.

    Draws on `ax` if given (e.g. one panel of a multi-panel figure); otherwise
    creates a new figure. Returns the figure containing the plot.
    """
    created = ax is None
    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(14, 6))
    else:
        fig = ax.figure

    filled_mask = was_filled[var]

    ax.plot(
        medians.index,
        medians[var],
        color=color,
        linestyle="",
        marker=".",
        label="Observed",
    )
    ax.plot(
        filled.index,
        filled[var],
        color="tab:gray",
        alpha=0.6,
        label="Harmonic + trend fit",
    )
    ax.plot(
        filled.index[filled_mask],
        filled[var][filled_mask],
        color="tab:orange",
        linestyle="",
        marker="o",
        label="Gap-filled",
    )

    ax.set_ylabel(ylabel)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_title(title)
    ax.legend()
    ax.grid()
    if created:
        fig.autofmt_xdate()
    return fig
