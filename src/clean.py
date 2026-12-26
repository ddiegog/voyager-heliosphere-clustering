"""Clean the raw Voyager 2 hourly files into one daily dataset.

The rules come from the evidence in ``notebooks/01_raw_inspection.ipynb``.
Raw files are only read; the result goes to
``data/processed/voyager2_daily.parquet``.

Usage (from the project root)::

    python -m src.clean                 # at least 6 valid hours per day
    python -m src.clean --min-hours 12
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "voyager2_daily.parquet"

LECP_COLS = [f"lecp_{i}" for i in range(1, 4)]
CRS_COLS = [f"crs_{i}" for i in range(1, 19)]
COLUMNS = [
    "year", "doy", "hour", "dist_au", "hg_lat", "hg_lon",
    "b_avg", "b_mag_of_avg", "br", "bt", "bn",
    "v_flow", "theta", "phi", "n_p", "t_p",
    *LECP_COLS, *CRS_COLS,
]

# Exact "missing" code of each column. Other all-9s values are real data.
FILL_VALUES = {
    "dist_au": 999.99,
    "n_p": 99.99999,
    "t_p": 9999999.0,
    **dict.fromkeys(["v_flow", "theta", "phi", "hg_lat", "hg_lon"], 9999.9),
    **dict.fromkeys(["b_avg", "b_mag_of_avg", "br", "bt", "bn"], 999.999),
    **dict.fromkeys(LECP_COLS + CRS_COLS, 999900.0),
}

# Instrument groups: (column used to count valid hours, columns it controls).
GROUPS = {
    "plasma": ("v_flow", ["v_flow", "theta", "phi", "n_p", "t_p"]),
    "field": ("b_avg", ["b_avg", "b_mag_of_avg", "br", "bt", "bn", "b_fluct_rel"]),
    "particles": ("crs_17", LECP_COLS + CRS_COLS),
}
DEFAULT_MIN_HOURS = 6

LOG_COLS = ["n_p", "t_p", "b_avg", *LECP_COLS, *CRS_COLS]  # not v_flow

ENCOUNTERS = {
    "Jupiter": "1979-07-09",
    "Saturn": "1981-08-26",
    "Uranus": "1986-01-24",
    "Neptune": "1989-08-25",
}
ENCOUNTER_HALF_WIDTH = pd.Timedelta(days=30)

TERMINATION_SHOCK = pd.Timestamp("2007-08-30", tz="UTC")
HELIOPAUSE = pd.Timestamp("2018-11-05", tz="UTC")


def load_raw(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Step 1: read every yearly file and stack them into one hourly table."""
    files = sorted(raw_dir.glob("vy2_*.asc"))
    if not files:
        raise FileNotFoundError(
            f"No vy2_*.asc files in {raw_dir}. Run `python src/download.py` first."
        )
    frames = [pd.read_csv(f, sep=r"\s+", header=None, names=COLUMNS) for f in files]
    return pd.concat(frames, ignore_index=True)


def replace_fill_values(df: pd.DataFrame) -> pd.DataFrame:
    """Step 2: turn each column's fill code into NaN and print the counts."""
    df = df.copy()
    print("Fill values replaced per column:")
    for col, fill in FILL_VALUES.items():
        # Exact comparison is safe: the file text and the constant above are
        # parsed to the same floating-point number.
        is_fill = df[col] == fill
        df[col] = df[col].mask(is_fill)
        print(f"  {col:<13} {int(is_fill.sum()):>8,}")
    return df


def add_time_index(df: pd.DataFrame) -> pd.DataFrame:
    """Step 3: replace year/doy/hour with a UTC datetime index."""
    time = (
        pd.to_datetime(df["year"].astype(str), format="%Y", utc=True)
        + pd.to_timedelta(df["doy"] - 1, unit="D")  # doy 1 = January 1
        + pd.to_timedelta(df["hour"], unit="h")
    )
    df = df.drop(columns=["year", "doy", "hour"])
    df.index = pd.DatetimeIndex(time, name="time")
    return df.sort_index()


def add_hourly_columns(hourly: pd.DataFrame) -> pd.DataFrame:
    """Columns that must be computed before averaging.

    ``b_fluct_rel`` is the field fluctuation as a fraction of |B|, so weak-field
    and strong-field times can be compared. It is a ratio, so the mean of hourly
    ratios differs from the ratio of daily means. Like ``b_fluct``, it can be
    negative where the two raw columns disagree.
    """
    hourly = hourly.copy()
    b_avg = hourly["b_avg"].where(hourly["b_avg"] > 0)
    hourly["b_fluct_rel"] = 1 - hourly["b_mag_of_avg"] / b_avg
    return hourly


def resample_daily(hourly: pd.DataFrame, min_hours: int = DEFAULT_MIN_HOURS) -> pd.DataFrame:
    """Step 4: daily means in linear units, dropping poorly covered days.

    Each instrument group is judged separately, so a day can keep its magnetic
    field while losing its plasma values. The rows themselves are never removed.
    """
    # mean() and count() both ignore NaN.
    daily = hourly.resample("D").mean()
    for group, (reference, columns) in GROUPS.items():
        n_valid = hourly[reference].resample("D").count()
        daily.loc[n_valid < min_hours, columns] = np.nan
        daily[f"n_valid_{group}"] = n_valid
    return daily


def add_log_columns(daily: pd.DataFrame) -> pd.DataFrame:
    """Step 5: add log10 versions of the strongly skewed variables.

    Done after averaging, so this is the log of the daily mean. Zero or
    negative values have no logarithm and become NaN.
    """
    logs = {f"log10_{col}": np.log10(daily[col].where(daily[col] > 0)) for col in LOG_COLS}
    return pd.concat([daily, pd.DataFrame(logs)], axis=1)


def add_derived_columns(daily: pd.DataFrame) -> pd.DataFrame:
    """Steps 6-8: field fluctuation, encounter flag and region label."""
    daily = daily.copy()

    # Step 6: mean of |B| minus |mean B|. It grows when the field changes
    # direction *within* an hour, because those vectors partly cancel.
    # A few values are negative, which is physically impossible: the two raw
    # columns disagree in some hours (mostly before 1986). They are kept as is.
    daily["b_fluct"] = daily["b_avg"] - daily["b_mag_of_avg"]

    # Step 7: flag days near a planet (magnetospheres disturb the solar wind).
    near_planet = np.zeros(len(daily), dtype=bool)
    for date in ENCOUNTERS.values():
        closest = pd.Timestamp(date, tz="UTC")
        near_planet |= (abs(daily.index - closest) <= ENCOUNTER_HALF_WIDTH)
    daily["planet_encounter"] = near_planet

    # Step 8: region from the known crossing dates. FOR VALIDATION ONLY:
    # never use `region` (or anything derived from it) as a model feature.
    daily["region"] = np.select(
        [daily.index < TERMINATION_SHOCK, daily.index < HELIOPAUSE],
        ["solar_wind", "heliosheath"],
        default="interstellar",
    )
    return daily


def clean(min_hours: int = DEFAULT_MIN_HOURS, raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Run steps 1-8 and return the daily dataset."""
    hourly = add_time_index(replace_fill_values(load_raw(raw_dir)))
    daily = resample_daily(add_hourly_columns(hourly), min_hours)
    return add_derived_columns(add_log_columns(daily))


def main(argv: list[str] | None = None) -> None:
    """Step 9: build the dataset and save it as Parquet."""
    parser = argparse.ArgumentParser(description="Clean the raw Voyager 2 data.")
    parser.add_argument("--min-hours", type=int, default=DEFAULT_MIN_HOURS,
                        help=f"valid hours needed per day and group (default {DEFAULT_MIN_HOURS})")
    args = parser.parse_args(argv)
    if not 1 <= args.min_hours <= 24:
        parser.error("--min-hours must be between 1 and 24")

    daily = clean(args.min_hours)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    daily.to_parquet(OUTPUT_PATH)
    print(f"\nSaved {daily.shape[0]:,} days x {daily.shape[1]} columns "
          f"to {OUTPUT_PATH.relative_to(PROJECT_ROOT)} (min_hours={args.min_hours})")


if __name__ == "__main__":
    main()
