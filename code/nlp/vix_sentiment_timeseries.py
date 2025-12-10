"""
Time series analysis of VIX vs. NLP subreddit sentiment.

Default usage (from project root):
    uv run python code/nlp/vix_sentiment_timeseries.py

It will:
- load daily VIX data from
    data/csv/milestone2-nlp/external_data/vix_daily.csv
- load weekly subreddit sentiment from
    data/csv/milestone2-nlp/sentiment_subreddit/nlp_sentiment_subreddit.csv
- align both to weekly frequency,
- compute Pearson correlation,
- identify peak VIX weeks,
- generate plots under
    data/plots/milestone2-nlp/plots
"""

from __future__ import annotations

import argparse
import os
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ============================================================
# Data loading helpers
# ============================================================

def load_vix(vix_path: str) -> pd.DataFrame:
    """Load daily VIX data and parse 'date' as datetime."""
    vix = pd.read_csv(vix_path)
    required_cols = {"date", "close"}
    if not required_cols.issubset(vix.columns):
        raise ValueError(
            f"VIX CSV at {vix_path} must contain columns {sorted(required_cols)}"
        )
    vix["date"] = pd.to_datetime(vix["date"])
    return vix[["date", "close"]]


def load_sentiment(sentiment_path: str) -> pd.DataFrame:
    """Load weekly subreddit sentiment data."""
    sent = pd.read_csv(sentiment_path)
    required_cols = {"subreddit", "week", "mean_sentiment", "n_docs"}
    if not required_cols.issubset(sent.columns):
        raise ValueError(
            f"Sentiment CSV at {sentiment_path} must contain columns {sorted(required_cols)}"
        )
    sent["week"] = pd.to_datetime(sent["week"])
    # remove timezone for easier merge
    if sent["week"].dt.tz is not None:
        sent["week"] = sent["week"].dt.tz_convert(None)
    return sent


# ============================================================
# Alignment and aggregation
# ============================================================

def align_and_aggregate(
    vix: pd.DataFrame,
    sent: pd.DataFrame,
) -> Tuple[pd.DataFrame, float, pd.DataFrame]:
    """
    Align VIX and sentiment to weekly frequency and aggregate.

    Returns:
        agg : DataFrame with columns [week, mean_sentiment, vix_close_mean, total_docs]
        corr: Pearson correlation between weekly VIX and sentiment
        top_vix: top weeks by VIX (highest volatility)
    """
    # restrict VIX to sentiment time window
    sent_min = sent["week"].min()
    sent_max = sent["week"].max()
    vix_window = vix[(vix["date"] >= sent_min) & (vix["date"] <= sent_max)].copy()

    # weekly mean close, aligned to Monday (W-MON)
    vix_weekly = (
        vix_window.set_index("date")["close"]
        .resample("W-MON")
        .mean()
        .reset_index()
        .rename(columns={"date": "week", "close": "vix_close_mean"})
    )

    # merge by week
    merged = pd.merge(sent, vix_weekly, on="week", how="inner")

    # aggregate over all subreddits per week
    agg = (
        merged.groupby("week")
        .agg(
            mean_sentiment=("mean_sentiment", "mean"),
            vix_close_mean=("vix_close_mean", "mean"),
            total_docs=("n_docs", "sum"),
        )
        .reset_index()
    )

    # Pearson correlation
    corr = agg["vix_close_mean"].corr(agg["mean_sentiment"])

    # top VIX weeks (highest volatility)
    top_vix = agg.sort_values("vix_close_mean", ascending=False).head(3)

    return agg, corr, top_vix


# ============================================================
# Plot helpers
# ============================================================

def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def plot_time_series(
    agg: pd.DataFrame,
    top_vix: pd.DataFrame,
    out_path: str,
) -> None:
    """Plot weekly VIX vs sentiment on a shared time axis, highlight peak VIX."""
    ensure_dir(os.path.dirname(out_path))

    plt.style.use("seaborn-v0_8")
    fig, ax1 = plt.subplots(figsize=(10, 5))

    # left axis: VIX
    line1 = ax1.plot(
        agg["week"],
        agg["vix_close_mean"],
        color="#1f77b4",
        marker="o",
        linewidth=2.0,
        label="Weekly VIX (mean close)",
    )
    ax1.set_xlabel("Week")
    ax1.set_ylabel("VIX (weekly mean close)", color="#1f77b4")
    ax1.tick_params(axis="y", labelcolor="#1f77b4")
    ax1.grid(alpha=0.3)

    # highlight peak VIX week
    peak = top_vix.iloc[0]
    peak_week = peak["week"]
    peak_val = peak["vix_close_mean"]
    ax1.axvline(peak_week, color="#1f77b4", linestyle="--", alpha=0.7)
    ax1.annotate(
        f"Peak VIX\n{peak_week.date()}",
        xy=(peak_week, peak_val),
        xytext=(0, 20),
        textcoords="offset points",
        ha="center",
        fontsize=9,
        arrowprops=dict(
            arrowstyle="-|>", color="#1f77b4", shrinkA=0, shrinkB=0
        ),
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#1f77b4", alpha=0.8),
    )

    # right axis: sentiment
    ax2 = ax1.twinx()
    line2 = ax2.plot(
        agg["week"],
        agg["mean_sentiment"],
        color="#ff7f0e",
        marker="s",
        linestyle="--",
        linewidth=2.0,
        label="Weekly mean sentiment",
    )
    ax2.set_ylabel("Mean sentiment", color="#ff7f0e")
    ax2.tick_params(axis="y", labelcolor="#ff7f0e")

    # combine legends
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="upper right")

    fig.autofmt_xdate()
    fig.suptitle("Weekly VIX vs NLP Subreddit Sentiment", y=1.02, fontsize=13)
    plt.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_scatter(
    agg: pd.DataFrame,
    corr: float,
    out_path: str,
) -> None:
    """Scatter plot of weekly VIX vs sentiment, with regression line and Pearson r."""
    ensure_dir(os.path.dirname(out_path))

    plt.style.use("seaborn-v0_8")
    fig, ax = plt.subplots(figsize=(6, 5))

    ax.scatter(
        agg["vix_close_mean"],
        agg["mean_sentiment"],
        color="#1f77b4",
        alpha=0.8,
    )
    ax.set_xlabel("Weekly VIX (mean close)")
    ax.set_ylabel("Weekly mean sentiment")
    ax.set_title("VIX vs Sentiment (weekly)")

    # regression line
    coef = np.polyfit(agg["vix_close_mean"], agg["mean_sentiment"], deg=1)
    x_line = np.linspace(
        agg["vix_close_mean"].min(), agg["vix_close_mean"].max(), 100
    )
    y_line = coef[0] * x_line + coef[1]
    ax.plot(x_line, y_line, color="#ff7f0e", linestyle="--", linewidth=2.0)

    # annotate correlation
    ax.text(
        0.05,
        0.95,
        f"Pearson r = {corr:.3f}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="gray", alpha=0.8),
    )

    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


# ============================================================
# Main entry
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--vix-path",
        type=str,
        default="data/csv/milestone2-nlp/external_data/vix_daily.csv",
        help="Path to daily VIX CSV with columns ['date', 'open', 'high', 'low', 'close'].",
    )
    parser.add_argument(
        "--sentiment-path",
        type=str,
        default="data/csv/milestone2-nlp/sentiment_subreddit/nlp_sentiment_subreddit.csv",
        help="Path to weekly subreddit sentiment CSV with columns "
             "['subreddit', 'week', 'mean_sentiment', 'n_docs'].",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="data/plots/milestone2-nlp/plots",
        help="Directory to save plots.",
    )
    args = parser.parse_args()

    vix = load_vix(args.vix_path)
    sent = load_sentiment(args.sentiment_path)

    agg, corr, top_vix = align_and_aggregate(vix, sent)

    print(f"Pearson correlation between weekly VIX and sentiment: {corr:.4f}")
    print("\nTop weeks by VIX (weekly mean close):")
    print(top_vix[["week", "vix_close_mean", "mean_sentiment", "total_docs"]])

    time_series_path = os.path.join(args.out_dir, "vix_sentiment_timeseries.png")
    scatter_path = os.path.join(args.out_dir, "vix_sentiment_scatter.png")

    plot_time_series(agg, top_vix, time_series_path)
    plot_scatter(agg, corr, scatter_path)

    print(f"\nSaved time series plot to: {time_series_path}")
    print(f"Saved scatter plot to:     {scatter_path}")


if __name__ == "__main__":
    main()