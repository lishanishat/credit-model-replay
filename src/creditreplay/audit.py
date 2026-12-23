"""M1 label-maturity audit: run the SQL, summarise it, draw it.

The queries live in src/creditreplay/sql/. This module registers the loans with DuckDB, runs
them, turns the answers into plain dictionaries for results.json, and plots the figures.
"""

from pathlib import Path

import duckdb
import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import PowerNorm
from matplotlib.ticker import MultipleLocator, PercentFormatter

SQL_DIR = Path(__file__).parent / "sql"
MIN_RESOLVED = 0.99  # share resolved for a month to count as "outcome known"
LOW_MISSING = 0.01  # "essentially complete" feature
STRUCTURAL = 0.5  # more than this missing in a month means the field was not collected
PLOT_MAX_MOB = 48
BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#6b6a66"


def connect(loans: pd.DataFrame, features: list[str]) -> duckdb.DuckDBPyConnection:
    """An in-memory database with the views `loans` and `loan_features`."""
    con = duckdb.connect()
    con.register("loans_frame", loans)
    con.execute(
        "CREATE VIEW loans AS SELECT * REPLACE ("
        "issue_d::DATE AS issue_d, last_pymnt_d::DATE AS last_pymnt_d) FROM loans_frame"
    )
    columns = ", ".join(f'"{name}"' for name in features)
    con.execute(f"CREATE VIEW loan_features AS SELECT issue_d, {columns} FROM loans")
    return con


def query(con: duckdb.DuckDBPyConnection, name: str, **params) -> pd.DataFrame:
    """Run src/creditreplay/sql/<name>.sql with named parameters."""
    sql = (SQL_DIR / f"{name}.sql").read_text()
    return con.execute(sql, params or None).df()


def _month(value) -> str:
    return pd.Timestamp(value).strftime("%Y-%m")


def _number(value, digits: int = 6) -> float | None:
    """A rounded float, or None for SQL NULL (results.json refuses NaN)."""
    return None if pd.isna(value) else round(float(value), digits)


def _spread(shares: pd.Series) -> dict | None:
    if shares.empty:
        return None
    return {"min": _number(shares.min()), "max": _number(shares.max())}


def summarise_missingness(table: pd.DataFrame, train: tuple[str, str]) -> dict:
    """Per ever-missing feature: how much is missing before and after the training start."""
    start, end = (pd.Timestamp(month) for month in train)
    features, never_missing = {}, []
    for feature, rows in table.groupby("feature", sort=True):
        if rows["n_missing"].sum() == 0:
            never_missing.append(feature)
            continue
        month = pd.to_datetime(rows["issue_month"])
        shares = rows["share_missing"]
        # first month after the last one that was at or above the "low" threshold
        high = month[shares >= LOW_MISSING]
        later = month if high.empty else month[month > high.max()]
        yearly = rows.groupby(month.dt.year)[["n_missing", "n_loans"]].sum()
        mostly = month[shares > STRUCTURAL]
        features[feature] = {
            "last_month_mostly_missing": None if mostly.empty else _month(mostly.max()),
            "share_missing_overall": _number(rows["n_missing"].sum() / rows["n_loans"].sum()),
            "monthly_before_train_start": _spread(shares[month < start]),
            "monthly_from_train_start": _spread(shares[month >= start]),
            "monthly_in_train_window": _spread(shares[(month >= start) & (month <= end)]),
            "low_in_every_month_since": None if later.empty else _month(later.min()),
            "share_missing_by_issue_year": {
                str(year): _number(row["n_missing"] / row["n_loans"])
                for year, row in yearly.iterrows()
            },
        }
    month = pd.to_datetime(table["issue_month"])
    structural = table[table["share_missing"] > STRUCTURAL]
    return {
        "train_start": _month(start),
        "train_end": _month(end),
        "low_threshold": LOW_MISSING,
        "structural_threshold": STRUCTURAL,
        "features_over_structural_threshold_before_train_start": sorted(
            structural.loc[month[structural.index] < start, "feature"].unique()
        ),
        "features_over_structural_threshold_from_train_start": sorted(
            structural.loc[month[structural.index] >= start, "feature"].unique()
        ),
        "features_reaching_low_threshold_from_train_start": sorted(
            table.loc[
                (month >= start) & (table["share_missing"] >= LOW_MISSING), "feature"
            ].unique()
        ),
        "never_missing": never_missing,
        "features": features,
    }


def summarise_vintage(curves: pd.DataFrame, recent: pd.DataFrame, lag: int) -> dict:
    cohorts = {}
    for cohort, rows in curves.groupby("cohort"):
        rate = dict(zip(rows["mob"], rows["cumulative_default_rate"], strict=True))
        last = int(rows["mob"].max())
        cohorts[str(cohort)] = {
            "n_loans": int(rows["n_loans"].iloc[0]),
            "observable_months_on_book": int(rows["observable_mob"].iloc[0]),
            "last_month_plotted": last,
            "rate_at_last_month_plotted": _number(rate[last]),
            "rate_by_month_on_book": {
                str(m): _number(rate[m]) for m in (6, 12, 24, 36) if m in rate
            },
            "curve": [_number(value) for value in rows["cumulative_default_rate"]],
        }
    return {
        "definition": "default month = last_pymnt_d (issue_d if missing); curve[i] is the "
        "cumulative default rate at i months on book, over all loans issued that year",
        "chargeoff_lag_months": lag,
        "cohorts": cohorts,
        "defaults_by_last_payment_month": {
            _month(row.last_payment_month): int(row.n_defaults) for row in recent.itertuples()
        },
    }


def summarise_resolution(monthly: pd.DataFrame) -> dict:
    known = monthly[monthly["is_known"]]
    return {
        "min_resolved_share_for_known": MIN_RESOLVED,
        "last_known_issue_month": None if known.empty else _month(known["issue_month"].max()),
        "by_issue_month": {
            _month(row.issue_month): {
                "n_loans": int(row.n_loans),
                "n_resolved": int(row.n_resolved),
                "share_resolved": _number(row.share_resolved),
            }
            for row in monthly.itertuples()
        },
    }


def summarise_default_rate(monthly: pd.DataFrame, windows: dict, timing: pd.DataFrame) -> dict:
    return {
        "by_issue_month": {
            _month(row.issue_month): {
                "resolved_only": _number(row.resolved_default_rate),
                "eventual": _number(row.resolved_default_rate) if row.is_known else None,
                "lower_bound": _number(row.rate_lower),
                "upper_bound": _number(row.rate_upper),
            }
            for row in monthly.itertuples()
        },
        "windows": windows,
        "last_payment_by_month_on_book_known_cohorts": {
            str(row.mob): {
                "share_of_defaults": _number(row.share_of_defaults),
                "share_of_payoffs": _number(row.share_of_payoffs),
            }
            for row in timing.itertuples()
        },
    }


def _window(con, first: str, last: str) -> dict:
    row = query(con, "window", first_month=f"{first}-01", last_month=f"{last}-01").iloc[0]
    counts = ("n_loans", "n_unresolved")
    return {"first_month": first, "last_month": last} | {
        key: int(value) if key in counts else _number(value) for key, value in row.items()
    }


def run_audit(
    loans: pd.DataFrame, features: list[str], snapshot: str, lag: int, splits: dict
) -> tuple[dict, dict]:
    """Return (sections for results.json, query tables for the figures).

    snapshot is "YYYY-MM"; splits maps a window name to [first_month, last_month].
    """
    con = connect(loans, features)
    day = f"{snapshot}-01"
    missing = query(con, "missingness")
    curves = query(con, "vintage", snapshot=day, lag=lag, max_mob=PLOT_MAX_MOB)
    recent = query(con, "recent_defaults", snapshot=day)
    monthly = query(con, "resolution", min_resolved=MIN_RESOLVED)
    last_known = summarise_resolution(monthly)["last_known_issue_month"]
    timing = query(
        con, "payment_timing", last_known_month=f"{last_known or '1900-01'}-01"
    )  # no known cohort gives an empty table
    windows = {name: _window(con, *months) for name, months in splits.items()}
    sections = {
        "audit_missingness": summarise_missingness(missing, tuple(splits["train"])),
        "audit_vintage": summarise_vintage(curves, recent, lag),
        "audit_resolution": summarise_resolution(monthly),
        "audit_default_rate": summarise_default_rate(monthly, windows, timing),
    }
    con.close()
    return sections, {"missingness": missing, "vintage": curves, "monthly": monthly}


def _save(figure: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def _clean_axes(axes: plt.Axes) -> None:
    axes.spines[["top", "right"]].set_visible(False)
    axes.grid(axis="y", color="#e6e5e0", linewidth=0.8)
    axes.set_axisbelow(True)


def plot_missingness(table: pd.DataFrame, train_start: str, path: Path) -> None:
    wide = table.pivot_table(index="feature", columns="issue_month", values="share_missing")
    wide = wide[wide.max(axis=1) > 0]
    # most-missing features on top
    wide = wide.loc[wide.mean(axis=1).sort_values(ascending=False).index]
    months = pd.to_datetime(wide.columns)
    figure, axes = plt.subplots(figsize=(11, 0.34 * len(wide) + 2))
    image = axes.imshow(
        wide.to_numpy(),
        aspect="auto",
        cmap="Blues",
        norm=PowerNorm(gamma=0.4, vmin=0, vmax=1),
        interpolation="nearest",
    )
    axes.set_yticks(range(len(wide)), wide.index)
    januaries = [i for i, month in enumerate(months) if month.month == 1]
    axes.set_xticks(januaries, [months[i].year for i in januaries])
    start = pd.Timestamp(train_start)
    if (months >= start).any():
        axes.axvline(int((months < start).sum()) - 0.5, color=ORANGE, linewidth=2)
    axes.set_xlabel(f"Issue month (orange line: training starts {train_start})")
    axes.set_title("Share of loans with the feature missing, by issue month", loc="left")
    bar = figure.colorbar(image, ax=axes, pad=0.01, ticks=[0, 0.01, 0.05, 0.1, 0.25, 0.5, 1])
    bar.ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    bar.set_label("share missing (colour scale stretched at the low end)")
    _save(figure, path)


def plot_vintage(curves: pd.DataFrame, lag: int, snapshot: str, path: Path) -> None:
    figure, axes = plt.subplots(figsize=(10, 6.5))
    cohorts = sorted(curves["cohort"].unique())
    # years are ordered, so use one ordered colour scale (stop before its pale yellow end)
    colours = plt.get_cmap("viridis")(np.linspace(0, 0.85, len(cohorts)))
    ends = curves.groupby("cohort").tail(1)
    for index, (cohort, colour) in enumerate(zip(cohorts, colours, strict=True)):
        rows = curves[curves["cohort"] == cohort]
        style = "-" if index % 2 == 0 else "--"  # second cue besides colour
        axes.plot(
            rows["mob"],
            rows["cumulative_default_rate"],
            color=colour,
            linestyle=style,
            linewidth=1.8,
            label=str(cohort),
        )
        end = rows.iloc[-1]
        axes.plot(end["mob"], end["cumulative_default_rate"], "o", color=colour, markersize=4)
        # push a label down if an earlier cohort ends at almost the same point
        crowded = ends[
            (ends["cohort"] < cohort)
            & (ends["mob"] == end["mob"])
            & ((ends["cumulative_default_rate"] - end["cumulative_default_rate"]).abs() < 0.004)
        ]
        axes.annotate(
            str(cohort),
            (end["mob"], end["cumulative_default_rate"]),
            xytext=(4, -8 * len(crowded)),
            textcoords="offset points",
            fontsize=8,
            va="center",
        )
    _clean_axes(axes)
    axes.set_xlim(0, PLOT_MAX_MOB + 3)
    axes.set_ylim(0)
    axes.set_xticks(range(0, PLOT_MAX_MOB + 1, 6))
    axes.yaxis.set_major_locator(MultipleLocator(0.02))
    axes.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    axes.set_xlabel("Months on book (default month - issue month)")
    axes.set_ylabel("Cumulative default rate (share of all loans issued)")
    axes.set_title("Vintage curves by issue year, 36-month loans", loc="left")
    axes.legend(title="Issue year", frameon=False, ncols=2, fontsize=8, loc="upper left")
    figure.text(
        0.01,
        -0.04,
        "Default month = month of last payment (issue month if none). Each line stops where its "
        f"youngest loan could still be seen:\nmonths on book + {lag}-month charge-off lag must fit "
        f"before the {snapshot} snapshot. Cohorts with no such month are not drawn. "
        f"Axis ends at month {PLOT_MAX_MOB}.",
        fontsize=8.5,
        color=GREY,
    )
    _save(figure, path)


def _month_axis(axes: plt.Axes) -> None:
    axes.xaxis.set_major_locator(mdates.YearLocator())
    axes.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes.set_xlabel("Issue month")


def plot_resolved_share(monthly: pd.DataFrame, snapshot: str, path: Path) -> None:
    figure, axes = plt.subplots(figsize=(10, 4.5))
    axes.plot(monthly["issue_month"], monthly["share_resolved"], color=BLUE, linewidth=2)
    _clean_axes(axes)
    _month_axis(axes)
    axes.set_ylim(0, 1.03)
    axes.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    axes.set_ylabel("Share with a known outcome")
    axes.set_title(f"Loans resolved (paid off or defaulted) by the {snapshot} snapshot", loc="left")
    _save(figure, path)


def plot_default_rate(monthly: pd.DataFrame, path: Path) -> None:
    month = pd.to_datetime(monthly["issue_month"])
    figure, axes = plt.subplots(figsize=(10, 5.5))
    axes.fill_between(
        month,
        monthly["rate_lower"],
        monthly["rate_upper"],
        color="#d9d8d3",
        label="possible range for the eventual rate (none to all unfinished loans default)",
    )
    axes.plot(
        month,
        monthly["resolved_default_rate"],
        color=ORANGE,
        linewidth=1.8,
        label="resolved loans only",
    )
    axes.plot(
        month,
        monthly["resolved_default_rate"].where(monthly["is_known"]),
        color=BLUE,
        linewidth=2.6,
        label=f"eventual rate, months at least {MIN_RESOLVED:.0%} resolved",
    )
    _clean_axes(axes)
    _month_axis(axes)
    axes.set_ylim(0, 0.5)
    axes.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    axes.set_ylabel("Default rate")
    axes.set_title("Default rate by issue month: what resolved loans alone say", loc="left")
    axes.legend(frameon=False, fontsize=8.5, loc="upper left")
    figure.text(
        0.01,
        -0.03,
        "Range is cut off at 50%. Months before 2010 hold few loans, so their rates jump around.",
        fontsize=8.5,
        color=GREY,
    )
    _save(figure, path)


def plot_all(tables: dict, train_start: str, snapshot: str, lag: int, folder: Path) -> None:
    plot_missingness(tables["missingness"], train_start, folder / "audit_missingness.png")
    plot_vintage(tables["vintage"], lag, snapshot, folder / "audit_vintage.png")
    plot_resolved_share(tables["monthly"], snapshot, folder / "audit_resolved_share.png")
    plot_default_rate(tables["monthly"], folder / "audit_default_rate.png")
