"""Burst statistics (median, MAD) and harmonic gap filling for mooring time series."""

from collections.abc import Hashable

import numpy as np
import pandas as pd
import xarray as xr


def get_scalar_vars(ds: xr.Dataset) -> list[Hashable]:
    """Return names of numeric data variables whose only dimension is `time`."""
    return [
        v
        for v in ds.data_vars
        if ds[v].dims == ("time",) and np.issubdtype(ds[v].dtype, np.number)
    ]


def resample_burst_stats(
    ds: xr.Dataset, resample_period="900s", offset="3150s"
) -> pd.DataFrame:
    """Compute the median and median absolute deviation (MAD) of each burst.

    Bins are `resample_period` long, aligned to the start of the day plus
    `offset`. Only the variables returned by `get_scalar_vars` are used.
    Returns a DataFrame with (variable, stat) MultiIndex columns, where stat is
    "median" or "mad". The index is the center of each bin.
    """

    # select only scalar vars
    scalar_vars = get_scalar_vars(ds)
    # Next, convert the scalar variables to a data frame (this is done bc the built in xarray groupby function is a loop that fallsback to pandas but is much slower on the roundtripping data sets)
    ds_df = ds[scalar_vars].to_dataframe()
    resampler = ds_df.resample(resample_period, origin="start_day", offset=offset)
    ds_median = resampler.median()

    # Now calculate the median absolute deviation
    ds_group_median = resampler.transform("median")
    deviations = (ds_df - ds_group_median).abs()
    ds_mad = deviations.resample(
        resample_period, origin="start_day", offset=offset
    ).median()

    ds_stats = (
        pd.concat([ds_median, ds_mad], axis=1, keys=["median", "mad"])
        .swaplevel(axis=1)
        .sort_index(axis=1)
    )
    # Shift labels from the bin start to the bin center
    ds_stats.index = ds_stats.index + pd.Timedelta(resample_period) / 2
    return ds_stats


def fill_harmonic_gaps(series, periods=("365.25D", "182.625D")):
    """Fill gaps in a time-indexed Series with a trend + harmonic fit.

    Model: y(t) = a0 + a1*t + A1*cos(w1*t) + B1*sin(w1*t) + A2*cos(w2*t) + B2*sin(w2*t)
    This is linear in its coefficients, so it is fit with ordinary least
    squares on the non-gap points, then evaluated everywhere to fill the gaps.

    Parameters
    ----------
    series : pandas.Series
        Time-indexed values, with NaNs marking gaps to fill.
    periods : tuple[str, ...], default ("365.25D", "182.625D")
        Harmonic periods to fit. Defaults are annual and semiannual cycles.

    Returns
    -------
    filled : pandas.Series
        The input series with the gaps replaced by the fitted values.
    fitted : pandas.Series
        The fitted model evaluated at every time in the input.
    """
    t = (series.index - series.index[0]) / pd.Timedelta("1s")
    omegas = [2 * np.pi / pd.Timedelta(p).total_seconds() for p in periods]

    X = np.column_stack(
        [
            np.ones_like(t),
            t,
            *[f(omega * t) for omega in omegas for f in (np.cos, np.sin)],
        ]
    )

    valid = series.notna().values
    coeffs, *_ = np.linalg.lstsq(X[valid], series.values[valid], rcond=None)

    fitted = pd.Series(X @ coeffs, index=series.index)
    filled = series.where(valid, fitted)
    return filled, fitted
