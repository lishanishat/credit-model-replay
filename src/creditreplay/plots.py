"""Figures for M2-M4, drawn from results.json only."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

BLUE, ORANGE, GREEN, GREY = "#2a78d6", "#eb6834", "#1b8a5a", "#6b6a66"
NAMES = {
    "approve_all": "Approve everyone",
    "sub_grade": "LendingClub sub_grade",
    "with_lendingclub": "Model with LendingClub features",
    "without_lendingclub": "Model without them",
}


def _finish(figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def _clean(axes) -> None:
    axes.spines[["top", "right"]].set_visible(False)
    axes.grid(color="#e6e5e0", linewidth=0.8)
    axes.set_axisbelow(True)


def headline(results: dict, path: Path) -> None:
    """Test AUC with 95% intervals: the split comparison and champion vs challenger."""
    split, champion = results["m2_split"], results["m3_champion"]["models"]
    rows = [
        ("Random split (flattering)", split["random_split"]["auc"], ORANGE),
        ("Out-of-time: model with LendingClub features", champion["with_lendingclub"]["auc"], BLUE),
        ("Out-of-time: LendingClub sub_grade alone", champion["sub_grade"]["auc"], GREY),
        ("Out-of-time: model without them", champion["without_lendingclub"]["auc"], GREEN),
    ]
    figure, axes = plt.subplots(figsize=(9, 3.6))
    for y, (_, auc, colour) in enumerate(rows):
        error = [[auc["value"] - auc["low"]], [auc["high"] - auc["value"]]]
        axes.errorbar(auc["value"], y, xerr=error, fmt="o", color=colour, capsize=4, markersize=7)
        axes.annotate(
            f"{auc['value']:.4f}",
            (auc["value"], y),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            fontsize=9,
        )
    axes.set_yticks(range(len(rows)), [r[0] for r in rows])
    axes.set_ylim(len(rows) - 0.5, -0.7)
    _clean(axes)
    axes.set_xlabel("AUC with 95% bootstrap interval (axis does not start at 0.5)")
    axes.set_title("Ranking quality, loans issued July to December 2015", loc="left")
    _finish(figure, path)


def approval(results: dict, path: Path) -> None:
    table = results["m3_champion"]["approval"]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    everyone = table[0]
    for name, colour in (("sub_grade", GREY), ("with_lendingclub", BLUE),
                         ("without_lendingclub", GREEN)):  # fmt: skip
        rows = [r for r in table if r["policy"] == name]
        shares = [r["share_of_loans"] for r in rows]
        for ax, key in zip(axes, ("default_rate", "net_return"), strict=True):
            ax.plot(shares, [r[key] for r in rows], "o-", color=colour, label=NAMES[name])
    titles = ("Default rate of approved loans", "Net return per dollar (not annualised)")
    for ax, key, title in zip(axes, ("default_rate", "net_return"), titles, strict=True):
        ax.axhline(everyone[key], color=ORANGE, linestyle="--", label=NAMES["approve_all"])
        _clean(ax)
        ax.set_title(title, loc="left", fontsize=10.5)
        ax.set_xlabel("Share of loans approved")
        ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=1))
    axes[0].legend(frameon=False, fontsize=8.5)
    _finish(figure, path)


def reliability(results: dict, path: Path) -> None:
    curves = results["m4_calibration"]["reliability"]
    styles = {
        "weighted_uncalibrated": ("Class-weighted, uncalibrated (team approach)", ORANGE),
        "chosen": ("Calibrated", BLUE),
    }
    figure, axes = plt.subplots(figsize=(6.5, 6))
    axes.plot([0, 1], [0, 1], color=GREY, linestyle=":", label="Perfect calibration")
    for name, (label, colour) in styles.items():
        axes.plot(
            [r["mean_predicted"] for r in curves[name]],
            [r["observed_rate"] for r in curves[name]],
            "o-",
            color=colour,
            label=label,
        )
    _clean(axes)
    axes.set_xlabel("Predicted probability of default")
    axes.set_ylabel("Share that actually defaulted")
    for axis in (axes.xaxis, axes.yaxis):
        axis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    axes.legend(frameon=False, fontsize=8.5)
    axes.set_title("Reliability on the test window (small bins are noisy)", loc="left")
    _finish(figure, path)


def plot_all(results: dict, folder: Path) -> None:
    headline(results, folder / "headline_auc.png")
    approval(results, folder / "approval_rates.png")
    reliability(results, folder / "reliability.png")
