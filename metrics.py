"""
metrics.py  —  Part 1: Delivery Metrics Computation
----------------------------------------------------
Reads durations_clean.csv and produces:

  1. Console output    — human-readable summary for your own review
  2. metrics_summary.txt — structured text fed into Part 2 (AI narration)
  3. per_issue_metrics.csv — one row per issue with lead time + stage flags

Run:
    python metrics.py --input durations_clean.csv

Outputs are written to the same directory as the input file.

Design notes
------------
- FLOW_STAGES defines the intended delivery pipeline in order.
  Noise statuses (Invalid, UNREPRODUCIBLE, On Hold, Reopen, Analysis,
  Request for HDFC Approval) are tracked separately, not in the main flow.
- On Hold time is computed separately and noted — it inflates stage
  durations if left in.
- "Bottleneck" = stage with highest median duration in the main flow.
- "High variance" = stages where mean is >3x median (long tail of stuck items).
- Outliers = individual issues spending >2x the P90 in any single stage.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
import numpy as np


# ── Configuration ─────────────────────────────────────────────────────────────

FLOW_STAGES = [
    "Open",
    "In Dev",
    "Code Review",
    "QA Review",
    "UAT READY",
    "UAT Review",
    "Beta Ready",
    "Beta Review",
    "Prod Ready",
]

NOISE_STAGES = {
    "Backlog", "Analysis", "On Hold", "Reopen",
    "Invalid", "UNREPRODUCIBLE", "Request for HDFC Approval",
}

# These statuses are outside the scope of this analysis.
OUT_OF_SCOPE_STAGES = {
    "Prod Review",
    "Closed",
    "Deployment Ready",
}

# ── Helpers ───────────────────────────────────────────────────────────────────

def fmt(days):
    """Format a duration in days for display."""
    if pd.isna(days):
        return "—"
    return f"{days:.1f}d"


def variance_flag(median, mean):
    """Flag stages where the mean is much higher than the median."""
    if pd.isna(median) or pd.isna(mean) or median == 0:
        return ""
    if mean > 5 * median:
        return "  *** HIGH VARIANCE"
    if mean > 3 * median:
        return "  ** elevated variance"
    return ""


def section(title, width=64):
    return f"\n{'=' * width}\n  {title}\n{'=' * width}"


# ── Core computation ──────────────────────────────────────────────────────────

def compute_metrics(df):
    results = {}

    # ── Date range and scale ──────────────────────────────────────
    date_min = df["Entered"].min()
    date_max = df["Exited"].max()
    results["date_from"]    = date_min.date()
    results["date_to"]      = date_max.date()
    results["total_issues"] = df["Issue Key"].nunique()
    results["total_rows"]   = len(df)

    # ── Lead time per issue (first Entered → last Exited) ─────────
    span = df.groupby("Issue Key").agg(
        first_entered=("Entered", "min"),
        last_exited=("Exited",   "max"),
    ).dropna()
    span["lead_days"] = (span["last_exited"] - span["first_entered"]).dt.days
    results["lead_time"] = span["lead_days"]

    # ── On Hold time per issue ────────────────────────────────────
    on_hold = df[df["Status"] == "On Hold"].groupby("Issue Key")["Duration (days)"].sum()
    results["on_hold"] = on_hold
    results["pct_issues_on_hold"] = round(100 * len(on_hold) / results["total_issues"], 1)
    results["median_on_hold_days"] = round(on_hold.median(), 1) if len(on_hold) else 0

    # ── Reopen count ──────────────────────────────────────────────
    reopen_counts = df[df["Status"] == "Reopen"].groupby("Issue Key").size()
    results["issues_reopened"] = len(reopen_counts)
    results["pct_reopened"]    = round(100 * len(reopen_counts) / results["total_issues"], 1)

    # ── Stage-level stats (flow stages only) ─────────────────────
    flow_df = df[df["Status"].isin(FLOW_STAGES)]
    stage_stats = (
        flow_df.groupby("Status")["Duration (days)"]
        .agg(count="count", median="median", mean="mean",
             p90=lambda x: x.quantile(0.9), p80=lambda x: x.quantile(0.8), max="max")
        .round(2)
        .reindex([s for s in FLOW_STAGES if s in flow_df["Status"].unique()])
    )
    results["stage_stats"] = stage_stats

    # ── Bottleneck identification ─────────────────────────────────
    bottleneck_stage = stage_stats["median"].idxmax()
    results["bottleneck_stage"]        = bottleneck_stage
    results["bottleneck_median_days"]  = stage_stats.loc[bottleneck_stage, "median"]
    results["bottleneck_mean_days"]    = stage_stats.loc[bottleneck_stage, "mean"]
    results["bottleneck_p90_days"]     = stage_stats.loc[bottleneck_stage, "p90"]
    results["bottleneck_max_days"]     = stage_stats.loc[bottleneck_stage, "max"]

    # Second-worst stage (for comparison)
    sorted_stages = stage_stats["median"].sort_values(ascending=False)
    if len(sorted_stages) > 1:
        results["second_bottleneck_stage"]       = sorted_stages.index[1]
        results["second_bottleneck_median_days"] = sorted_stages.iloc[1]
    else:
        results["second_bottleneck_stage"]       = "—"
        results["second_bottleneck_median_days"] = 0

    # ── High-variance stages ──────────────────────────────────────
    high_var = stage_stats[
        (stage_stats["median"] > 0) &
        (stage_stats["mean"] / stage_stats["median"] > 3)
    ].index.tolist()
    results["high_variance_stages"] = high_var

    # ── Outlier issues — stuck in any single stage ────────────────
    outliers = []
    for stage in FLOW_STAGES:
        stage_data = flow_df[flow_df["Status"] == stage]
        if len(stage_data) < 5:
            continue
        p90 = stage_data["Duration (days)"].quantile(0.9)
        threshold = max(p90 * 2, 10)  # at least 10 days to be an outlier
        stuck = stage_data[stage_data["Duration (days)"] >= threshold].copy()
        for _, row in stuck.iterrows():
            outliers.append({
                "issue_key":    row["Issue Key"],
                "stage":        stage,
                "days":         row["Duration (days)"],
                "issue_type":   row["Issue Type"],
                "priority":     row["Priority"],
            })
    results["outliers"] = sorted(outliers, key=lambda x: -x["days"])

    # ── Issue type breakdown in bottleneck stage ──────────────────
    bn_issues = df[df["Status"] == bottleneck_stage]
    results["bottleneck_by_type"]     = bn_issues["Issue Type"].value_counts().to_dict()
    results["bottleneck_by_priority"] = bn_issues["Priority"].value_counts().to_dict()

    # ── Per-issue summary for CSV export ─────────────────────────
    per_issue = span.copy()
    per_issue["on_hold_days"]  = per_issue.index.map(on_hold).fillna(0)
    per_issue["reopened"]      = per_issue.index.isin(reopen_counts.index)
    per_issue["active_days"]   = per_issue["lead_days"] - per_issue["on_hold_days"]

    # Tag each issue with its longest stage
    longest_stage = (
        df[df["Status"].isin(FLOW_STAGES)]
        .sort_values("Duration (days)", ascending=False)
        .drop_duplicates("Issue Key")
        .set_index("Issue Key")[["Status", "Duration (days)"]]
        .rename(columns={"Status": "longest_stage", "Duration (days)": "longest_stage_days"})
    )
    per_issue = per_issue.join(longest_stage)
    results["per_issue"] = per_issue.reset_index()

    # ── Issue type and priority distribution (overall) ────────────
    results["issue_type_dist"] = (
        df.drop_duplicates("Issue Key")["Issue Type"].value_counts().to_dict()
    )
    results["priority_dist"] = (
        df.drop_duplicates("Issue Key")["Priority"].value_counts().to_dict()
    )

    return results


# ── Console report ────────────────────────────────────────────────────────────

def print_report(r):
    lead = r["lead_time"]

    print(section("OVERVIEW"))
    print(f"  Issues analysed : {r['total_issues']}")
    print(f"  Date range      : {r['date_from']}  →  {r['date_to']}")
    print(f"  Issue types     : {r['issue_type_dist']}")
    print(f"  Priorities      : {r['priority_dist']}")

    print(section("LEAD TIME  (first status entry → final exit)"))
    print(f"  Median  : {fmt(lead.median())}")
    print(f"  Mean    : {fmt(lead.mean())}")
    print(f"  P90     : {fmt(lead.quantile(0.9))}")
    print(f"  Max     : {fmt(lead.max())}")
    print(f"  Min     : {fmt(lead.min())}")

    print(section("STAGE-BY-STAGE DURATION (days)  —  flow stages only"))
    print(f"  {'Stage':<22} {'Count':>6} {'Median':>8} {'Mean':>8} {'P80':>7} {'P90':>8} {'Max':>8}")
    print(f"  {'-'*62}")
    for stage, row in r["stage_stats"].iterrows():
        flag = variance_flag(row["median"], row["mean"])
        print(f"  {stage:<22} {int(row['count']):>6} "
              f"{fmt(row['median']):>8} {fmt(row['mean']):>8} "
              f"{fmt(row['p80']):>7} {fmt(row['p90']):>8} {fmt(row['max']):>8}{flag}")

    print(section("BOTTLENECK"))
    print(f"  Primary   : {r['bottleneck_stage']}")
    print(f"    Median  : {fmt(r['bottleneck_median_days'])}")
    print(f"    Mean    : {fmt(r['bottleneck_mean_days'])}")
    print(f"    P90     : {fmt(r['bottleneck_p90_days'])}")
    print(f"    Max     : {fmt(r['bottleneck_max_days'])}")
    print(f"  Secondary : {r['second_bottleneck_stage']}  "
          f"(median {fmt(r['second_bottleneck_median_days'])})")
    print(f"\n  Bottleneck by issue type : {r['bottleneck_by_type']}")
    print(f"  Bottleneck by priority   : {r['bottleneck_by_priority']}")

    if r["high_variance_stages"]:
        print(section("HIGH-VARIANCE STAGES  (mean > 3x median — long tail of stuck items)"))
        for s in r["high_variance_stages"]:
            row = r["stage_stats"].loc[s]
            print(f"  {s:<22}  median {fmt(row['median'])}  /  mean {fmt(row['mean'])}  "
                  f"/  max {fmt(row['max'])}")

    print(section("FLOW FRICTION"))
    print(f"  Items that went On Hold : {r['pct_issues_on_hold']}% of issues")
    if r["pct_issues_on_hold"] > 0:
        print(f"    Median On Hold time   : {fmt(r['median_on_hold_days'])}")
    print(f"  Items reopened          : {r['pct_reopened']}% of issues "
          f"({r['issues_reopened']} items)")

    print(section("TOP OUTLIERS  (issues stuck >2x P90 in a single stage)"))
    shown = 0
    for o in r["outliers"]:
        if shown >= 10:
            print(f"  ... and {len(r['outliers']) - 10} more")
            break
        print(f"  {o['issue_key']}  |  {o['stage']:<22}  |  "
              f"{fmt(o['days'])}  |  {o['issue_type']}  |  {o['priority']}")
        shown += 1
    if not r["outliers"]:
        print("  None found above threshold.")


# ── Structured text for Part 2 (AI prompt) ───────────────────────────────────

def build_ai_summary(r) -> str:
    lead = r["lead_time"]
    ss   = r["stage_stats"]

    lines = []
    lines.append("DELIVERY METRICS SUMMARY")
    lines.append(f"Period        : {r['date_from']} to {r['date_to']}")
    lines.append(f"Total issues  : {r['total_issues']}")
    lines.append(f"Issue types   : {r['issue_type_dist']}")
    lines.append(f"Priorities    : {r['priority_dist']}")
    lines.append("")

    lines.append("LEAD TIME (days, first status entry to final exit)")
    lines.append(f"  Median : {lead.median():.1f}")
    lines.append(f"  Mean   : {lead.mean():.1f}")
    lines.append(f"  P90    : {lead.quantile(0.9):.1f}")
    lines.append(f"  Max    : {lead.max():.1f}")
    lines.append("")

    lines.append("STAGE DURATIONS (days) — delivery pipeline stages only")
    lines.append(f"{'Stage':<22} {'Median':>8} {'Mean':>8} {'P90':>8} {'Max':>8}")
    lines.append("-" * 56)
    for stage, row in ss.iterrows():
        lines.append(f"{stage:<22} {row['median']:>8.1f} {row['mean']:>8.1f} "
                     f"{row['p90']:>8.1f} {row['max']:>8.1f}")
    lines.append("")

    lines.append("PRIMARY BOTTLENECK")
    lines.append(f"  Stage  : {r['bottleneck_stage']}")
    lines.append(f"  Median : {r['bottleneck_median_days']:.1f} days")
    lines.append(f"  Mean   : {r['bottleneck_mean_days']:.1f} days")
    lines.append(f"  P90    : {r['bottleneck_p90_days']:.1f} days")
    lines.append(f"  Max    : {r['bottleneck_max_days']:.1f} days")
    lines.append(f"  Issue types in this stage : {r['bottleneck_by_type']}")
    lines.append(f"  Priorities in this stage  : {r['bottleneck_by_priority']}")
    lines.append("")

    lines.append("SECOND SLOWEST STAGE")
    lines.append(f"  Stage  : {r['second_bottleneck_stage']}")
    lines.append(f"  Median : {r['second_bottleneck_median_days']:.1f} days")
    lines.append("")

    if r["high_variance_stages"]:
        lines.append("HIGH-VARIANCE STAGES (mean > 3x median — items regularly get stuck here)")
        for s in r["high_variance_stages"]:
            row = ss.loc[s]
            lines.append(f"  {s}: median {row['median']:.1f}d / mean {row['mean']:.1f}d / "
                         f"max {row['max']:.1f}d")
        lines.append("")

    lines.append("FLOW FRICTION")
    lines.append(f"  {r['pct_issues_on_hold']}% of issues spent time On Hold "
                 f"(median {r['median_on_hold_days']} days when on hold)")
    lines.append(f"  {r['pct_reopened']}% of issues were reopened "
                 f"({r['issues_reopened']} items) — indicates quality or scope issues")
    lines.append("")

    if r["outliers"]:
        lines.append("NOTABLE OUTLIERS (issues stuck >2x P90 in a single stage)")
        for o in r["outliers"][:8]:
            lines.append(f"  {o['issue_key']} stuck {o['days']:.0f} days in "
                         f"{o['stage']} ({o['issue_type']}, {o['priority']})")
        lines.append("")

    return "\n".join(lines)


# ── Main ──────────────────────────────────────────────────────────────────────

def main(input_path: str):
    out_dir = Path(input_path).parent

    print(f"\nLoading : {input_path}")
    df = pd.read_csv(input_path, dtype=str, low_memory=False)
    df["Duration (days)"] = pd.to_numeric(df["Duration (days)"], errors="coerce")
    df["Entered"] = pd.to_datetime(df["Entered"], errors="coerce", utc=True)
    df["Exited"]  = pd.to_datetime(df["Exited"],  errors="coerce", utc=True)

    print(f"Loaded  : {len(df)} rows, {df['Issue Key'].nunique()} unique issues\n")

    r = compute_metrics(df)

    # ── Console report ────────────────────────────────────────────
    print_report(r)

    # ── Write metrics_summary.txt ─────────────────────────────────
    summary_path = out_dir / "metrics_summary.txt"
    ai_text = build_ai_summary(r)
    summary_path.write_text(ai_text, encoding="utf-8")
    print(f"\n\nWritten : {summary_path}")

    # ── Write per_issue_metrics.csv ───────────────────────────────
    per_issue_path = out_dir / "per_issue_metrics.csv"
    pi = r["per_issue"].copy()
    pi["first_entered"] = pi["first_entered"].dt.date
    pi["last_exited"]   = pi["last_exited"].dt.date
    pi.to_csv(per_issue_path, index=False)
    print(f"Written : {per_issue_path}")

    print("\nNext step → run metrics_summary.txt through Part 2 (AI narration).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Part 1: Compute delivery metrics.")
    parser.add_argument("--input", required=True,
                        help="Path to durations_clean.csv")
    args = parser.parse_args()

    if not Path(args.input).exists():
        print(f"Error: file not found: {args.input}")
        sys.exit(1)

    main(args.input)
