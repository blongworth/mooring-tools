"""calculate the median and median absolute deviation for the burst data"""

from collections.abc import Hashable

import numpy as np
import pandas as pd
import xarray as xr


def get_scalar_vars(ds: xr.Dataset) -> list[Hashable]:
    """Get the scalar variables from a dataset."""
    return [
        v
        for v in ds.data_vars
        if ds[v].dims == ("time",) and np.issubdtype(ds[v].dtype, np.number)
    ]


def resample_burst_stats(
    ds: xr.Dataset, resample_period="900s", offset="3150s"
) -> pd.DataFrame:
    """Resample the burst data to get median and median absolute deviation."""

    # select only scalar vars
    scalar_vars = get_scalar_vars(ds)
    # Next, convert the scalar variables to a data frame (this is done bc the built in xarray groupby function is a loop that fallsback to pandas but is much slower on the roundtripping data sets)
    ds_df = ds[scalar_vars].to_dataframe()
    resampler = ds_df.resample("900s", origin="start_day", offset="3150s")
    ds_median = resampler.median()

    # Now calculate the median absolute deviation
    ds_group_median = resampler.transform("median")
    deviations = (ds_df - ds_group_median).abs()
    ds_mad = deviations.resample("900s", origin="start_day", offset="3150s").median()

    ds_stats = (
        pd.concat([ds_median, ds_mad], axis=1, keys=["median", "mad"])
        .swaplevel(axis=1)
        .sort_index(axis=1)
    )
    # Adjust back to the start of the sample period
    ds_stats.index = ds_stats.index + pd.Timedelta("450s")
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
