# analyse_results.py
# Author: M Currie
# Version: 1.3
# ============================================================
# Dissertation Data Analysis Script
# Loads all fault sheet CSVs from logs/ automatically
# Compares System A vs System B across all participants
# Produces per-participant breakdown
# Generates master HTML report viewable in Chrome
# Generates individual HTML report per participant  ← NEW v1.3
# ============================================================

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os
import glob
import base64
import datetime
from scipy import stats
import warnings

warnings.filterwarnings("ignore")

# ============================================================
# CONFIGURATION
# ============================================================

LOG_DIR    = "logs"
OUTPUT_DIR = "analysis_output"

COLOUR_A = "#e8a020"   # amber — System A
COLOUR_B = "#4a90a4"   # teal  — System B

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# STEP 1 — LOAD ALL FAULT SHEET CSV FILES
# ============================================================

def load_all_fault_sheets(log_dir):
    pattern = os.path.join(log_dir, "*_faults.csv")
    files   = glob.glob(pattern)

    if not files:
        print(f"\n  No fault sheet files found in {log_dir}/")
        print("  Make sure you have run at least one session first.\n")
        return None

    print(f"\n  Found {len(files)} fault sheet file(s):")
    for f in files:
        print(f"    {os.path.basename(f)}")

    dataframes = []
    for f in files:
        try:
            df = pd.read_csv(f, encoding="utf-8")
            dataframes.append(df)
        except Exception as e:
            print(f"  WARNING — Could not load {f}: {e}")

    if not dataframes:
        print("  No files could be loaded.")
        return None

    combined = pd.concat(dataframes, ignore_index=True)
    print(f"\n  Total rows loaded: {len(combined)}")
    print(f"  Systems found:     {combined['system'].unique().tolist()}")
    print(f"  Sessions found:    {combined['session_id'].nunique()}\n")

    return combined


# ============================================================
# STEP 2 — CLEAN AND PREPARE THE DATA
# ============================================================

def clean_data(df):
    df = df.fillna("Unknown")
    df["error_category"] = df["error_category"].str.strip().str.title()
    df["l1_transfer"]    = df["l1_transfer"].str.strip().str.title()
    df["cefr_estimate"]  = df["cefr_estimate"].str.strip().str.upper()
    df                   = df[df["error_category"] != "System"]
    df_a = df[df["system"] == "System_A"].copy()
    df_b = df[df["system"] == "System_B"].copy()

    print(f"  System A rows: {len(df_a)}")
    print(f"  System B rows: {len(df_b)}")

    return df, df_a, df_b


# ============================================================
# STEP 3 — SUMMARY TABLE
# ============================================================

def produce_summary_table(df, df_a, df_b):
    print("\n" + "=" * 60)
    print("  SUMMARY TABLE")
    print("=" * 60)

    total_a = len(df_a[df_a["error_type"] != "None"])
    total_b = len(df_b[df_b["error_type"] != "None"])
    print(f"\n  Total errors logged — System A : {total_a}")
    print(f"  Total errors logged — System B : {total_b}")

    clean_a = len(df_a[df_a["error_type"] == "None"])
    clean_b = len(df_b[df_b["error_type"] == "None"])
    print(f"\n  Error-free messages — System A : {clean_a}")
    print(f"  Error-free messages — System B : {clean_b}")

    l1_a = len(df_a[df_a["l1_transfer"] == "Yes"])
    l1_b = len(df_b[df_b["l1_transfer"] == "Yes"])
    print(f"\n  L1 transfer errors  — System A : {l1_a}")
    print(f"  L1 transfer errors  — System B : {l1_b}")

    print("\n  ERROR CATEGORY BREAKDOWN:")
    cat_counts = df.groupby(
        ["system", "error_category"]
    ).size().reset_index(name="count")
    print(cat_counts.to_string(index=False))

    summary_data = {
        "metric":   ["Total errors logged",
                     "Error-free messages",
                     "L1 transfer errors"],
        "System_A": [total_a, clean_a, l1_a],
        "System_B": [total_b, clean_b, l1_b]
    }
    summary_df = pd.DataFrame(summary_data)
    out_path   = os.path.join(OUTPUT_DIR, "summary_table.csv")
    summary_df.to_csv(out_path, index=False)
    print(f"\n  Summary saved to: {out_path}")

    return cat_counts, summary_df


# ============================================================
# STEP 4 — PER-PARTICIPANT BREAKDOWN
# ── One row per session ID
# ── Shows every participant's individual stats
# ── Saved as CSV and used in HTML report
# ============================================================

def produce_participant_breakdown(df):
    """
    Produces a per-participant (per session ID) breakdown
    showing individual error counts, categories,
    L1 transfer counts, and CEFR estimate for each session.
    """

    print("\n" + "=" * 60)
    print("  PER-PARTICIPANT BREAKDOWN")
    print("=" * 60)

    rows        = []
    session_ids = df["session_id"].unique()

    for sid in sorted(session_ids):
        participant_df = df[df["session_id"] == sid]
        system         = participant_df["system"].iloc[0]

        total_errors = len(
            participant_df[participant_df["error_type"] != "None"]
        )
        error_free = len(
            participant_df[participant_df["error_type"] == "None"]
        )
        l1_confirmed = len(
            participant_df[participant_df["l1_transfer"] == "Yes"]
        )
        l1_possible = len(
            participant_df[participant_df["l1_transfer"] == "Possible"]
        )

        errors_only = participant_df[
            participant_df["error_type"] != "None"
        ]

        if len(errors_only) > 0:
            top_category = (
                errors_only["error_category"].value_counts().idxmax()
            )
            top_error = (
                errors_only["error_type"].value_counts().idxmax()
            )
        else:
            top_category = "None"
            top_error    = "None"

        top_cefr = (
            participant_df["cefr_estimate"].value_counts().idxmax()
        )

        unique_errors     = errors_only["error_type"].unique().tolist()
        unique_errors_str = " | ".join(unique_errors) if unique_errors else "None"

        rows.append({
            "session_id":         sid,
            "system":             system,
            "total_errors":       total_errors,
            "error_free_msgs":    error_free,
            "l1_confirmed":       l1_confirmed,
            "l1_possible":        l1_possible,
            "top_error_category": top_category,
            "top_error_type":     top_error,
            "cefr_estimate":      top_cefr,
            "all_error_types":    unique_errors_str
        })

    breakdown_df = pd.DataFrame(rows)

    print()
    for _, row in breakdown_df.iterrows():
        print(f"  Participant ID : {row['session_id']}")
        print(f"  System         : {row['system']}")
        print(f"  Total errors   : {row['total_errors']}")
        print(f"  Error-free     : {row['error_free_msgs']}")
        print(f"  L1 confirmed   : {row['l1_confirmed']}")
        print(f"  L1 possible    : {row['l1_possible']}")
        print(f"  Top category   : {row['top_error_category']}")
        print(f"  Top error type : {row['top_error_type']}")
        print(f"  CEFR estimate  : {row['cefr_estimate']}")
        print(f"  All errors     : {row['all_error_types']}")
        print(f"  {'-' * 50}")

    out_path = os.path.join(OUTPUT_DIR, "participant_breakdown.csv")
    breakdown_df.to_csv(out_path, index=False)
    print(f"\n  Participant breakdown saved to: {out_path}")

    return breakdown_df


# ============================================================
# STEP 5 — CHART 1
# Error Category Comparison — Grouped Bar Chart
# ============================================================

def chart_error_categories(cat_counts):
    categories = cat_counts["error_category"].unique()

    vals_a = []
    vals_b = []
    for cat in categories:
        row_a = cat_counts[
            (cat_counts["system"] == "System_A") &
            (cat_counts["error_category"] == cat)
        ]
        row_b = cat_counts[
            (cat_counts["system"] == "System_B") &
            (cat_counts["error_category"] == cat)
        ]
        vals_a.append(int(row_a["count"].values[0]) if len(row_a) > 0 else 0)
        vals_b.append(int(row_b["count"].values[0]) if len(row_b) > 0 else 0)

    x      = range(len(categories))
    width  = 0.35
    fig, ax = plt.subplots(figsize=(10, 6))

    bars_a = ax.bar(
        [i - width/2 for i in x], vals_a,
        width, label="System A (Prompt-Engineered)",
        color=COLOUR_A, edgecolor="white"
    )
    bars_b = ax.bar(
        [i + width/2 for i in x], vals_b,
        width, label="System B (RAG-Based)",
        color=COLOUR_B, edgecolor="white"
    )

    for bar in bars_a:
        if bar.get_height() > 0:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.1,
                str(int(bar.get_height())),
                ha="center", va="bottom", fontsize=9
            )
    for bar in bars_b:
        if bar.get_height() > 0:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.1,
                str(int(bar.get_height())),
                ha="center", va="bottom", fontsize=9
            )

    ax.set_xticks(list(x))
    ax.set_xticklabels(categories, rotation=15, ha="right")
    ax.set_ylabel("Number of Errors Logged")
    ax.set_title(
        "Error Category Comparison — System A vs System B\n"
        "(RQ1: L1 Interference Error Detection)",
        fontsize=12, fontweight="bold"
    )
    ax.legend()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, "chart_01_error_categories.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Chart saved: {out_path}")


# ============================================================
# STEP 6 — CHART 2
# L1 Transfer Error Breakdown — Stacked Bar Chart
# ============================================================

def chart_l1_transfer(df_a, df_b):
    def get_transfer_counts(df, system_name):
        counts = df["l1_transfer"].value_counts()
        return {
            "system":   system_name,
            "Yes":      counts.get("Yes",      0),
            "Possible": counts.get("Possible", 0),
            "No":       counts.get("No",       0)
        }

    data     = [
        get_transfer_counts(df_a, "System A\n(Prompt-Engineered)"),
        get_transfer_counts(df_b, "System B\n(RAG-Based)")
    ]
    systems  = [d["system"]   for d in data]
    yes_vals = [d["Yes"]      for d in data]
    pos_vals = [d["Possible"] for d in data]
    no_vals  = [d["No"]       for d in data]

    fig, ax = plt.subplots(figsize=(8, 6))
    x = range(len(systems))

    ax.bar(x, yes_vals,
           label="Yes — confirmed L1 transfer",
           color="#e05c2a", edgecolor="white")
    ax.bar(x, pos_vals, bottom=yes_vals,
           label="Possible — likely L1 transfer",
           color="#f0a830", edgecolor="white")
    ax.bar(x, no_vals,
           bottom=[y + p for y, p in zip(yes_vals, pos_vals)],
           label="No — not L1 transfer",
           color="#aacce0", edgecolor="white")

    ax.set_xticks(list(x))
    ax.set_xticklabels(systems)
    ax.set_ylabel("Number of Errors")
    ax.set_title(
        "L1 Transfer Error Classification — System A vs System B\n"
        "(RQ1: Korean L1 Interference Detection)",
        fontsize=12, fontweight="bold"
    )
    ax.legend(loc="upper right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, "chart_02_l1_transfer.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Chart saved: {out_path}")


# ============================================================
# STEP 7 — CHART 3
# CEFR Estimate Distribution
# ============================================================

def chart_cefr_distribution(df_a, df_b):
    cefr_order = ["A1", "A2", "B1", "B2", "C1", "C2", "Unknown"]

    counts_a = df_a["cefr_estimate"].value_counts().reindex(
        cefr_order, fill_value=0)
    counts_b = df_b["cefr_estimate"].value_counts().reindex(
        cefr_order, fill_value=0)

    x     = range(len(cefr_order))
    width = 0.35
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.bar(
        [i - width/2 for i in x], counts_a,
        width, label="System A (Prompt-Engineered)",
        color=COLOUR_A, edgecolor="white"
    )
    ax.bar(
        [i + width/2 for i in x], counts_b,
        width, label="System B (RAG-Based)",
        color=COLOUR_B, edgecolor="white"
    )

    ax.set_xticks(list(x))
    ax.set_xticklabels(cefr_order)
    ax.set_ylabel("Frequency")
    ax.set_title(
        "CEFR Proficiency Estimate Distribution — System A vs System B",
        fontsize=12, fontweight="bold"
    )
    ax.legend()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, "chart_03_cefr_distribution.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Chart saved: {out_path}")


# ============================================================
# STEP 8 — CHART 4
# Error Frequency Per Session — Line Chart
# ============================================================

def chart_errors_per_session(df):
    errors_only    = df[df["error_type"] != "None"]
    session_counts = errors_only.groupby(
        ["session_id", "system"]
    ).size().reset_index(name="error_count")

    fig, ax = plt.subplots(figsize=(10, 6))

    for system, colour, label in [
        ("System_A", COLOUR_A, "System A (Prompt-Engineered)"),
        ("System_B", COLOUR_B, "System B (RAG-Based)")
    ]:
        subset = session_counts[
            session_counts["system"] == system
        ].sort_values("session_id")

        if len(subset) > 0:
            ax.plot(
                range(len(subset)),
                subset["error_count"].values,
                marker="o", linewidth=2,
                color=colour, label=label
            )
            ax.set_xticks(range(len(subset)))
            ax.set_xticklabels(
                [f"P{i+1}" for i in range(len(subset))],
                rotation=0
            )

    ax.set_xlabel("Participant")
    ax.set_ylabel("Errors Logged in Session")
    ax.set_title(
        "Errors Logged Per Participant Session — System A vs System B\n"
        "(RQ2: Adaptive Performance Across Sessions)",
        fontsize=12, fontweight="bold"
    )
    ax.legend()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, "chart_04_errors_per_session.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Chart saved: {out_path}")


# ============================================================
# STEP 9 — CHART 5
# Per-Participant Error Count — Grouped Bar Chart
# ============================================================

def chart_per_participant(breakdown_df):
    """
    Grouped bar chart showing total errors per participant.
    Colour coded by system.
    Makes individual differences between participants
    immediately visible.
    """

    fig, ax = plt.subplots(figsize=(12, 6))

    system_a_rows = breakdown_df[
        breakdown_df["system"] == "System_A"
    ].reset_index(drop=True)
    system_b_rows = breakdown_df[
        breakdown_df["system"] == "System_B"
    ].reset_index(drop=True)

    for i, row in system_a_rows.iterrows():
        ax.bar(
            i * 2,
            row["total_errors"],
            color=COLOUR_A,
            edgecolor="white",
            width=0.8,
            label="System A (Prompt-Engineered)" if i == 0 else ""
        )
        ax.text(
            i * 2, row["total_errors"] + 0.05,
            str(row["session_id"]),
            ha="center", va="bottom",
            fontsize=7, rotation=45
        )

    offset = len(system_a_rows) * 2 + 1
    for i, row in system_b_rows.iterrows():
        ax.bar(
            offset + i * 2,
            row["total_errors"],
            color=COLOUR_B,
            edgecolor="white",
            width=0.8,
            label="System B (RAG-Based)" if i == 0 else ""
        )
        ax.text(
            offset + i * 2, row["total_errors"] + 0.05,
            str(row["session_id"]),
            ha="center", va="bottom",
            fontsize=7, rotation=45
        )

    ax.set_ylabel("Total Errors Logged")
    ax.set_title(
        "Total Errors Per Participant — System A vs System B\n"
        "(Session IDs shown above each bar)",
        fontsize=12, fontweight="bold"
    )
    ax.set_xticks([])
    ax.legend()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, "chart_05_per_participant.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Chart saved: {out_path}")


# ============================================================
# STEP 10 — STATISTICAL TEST
# ============================================================

def run_chi_square_test(df):
    print("\n" + "=" * 60)
    print("  STATISTICAL TEST — CHI-SQUARE")
    print("=" * 60)

    contingency = pd.crosstab(
        df["error_category"],
        df["system"]
    )

    print("\n  Contingency table:")
    print(contingency.to_string())

    if contingency.shape[0] < 2 or contingency.shape[1] < 2:
        print("\n  Not enough data for chi-square test yet.")
        print("  Collect more sessions and re-run.\n")
        chi2, p, dof = None, None, None
    else:
        chi2, p, dof, expected = stats.chi2_contingency(contingency)
        print(f"\n  Chi-square statistic : {chi2:.4f}")
        print(f"  Degrees of freedom   : {dof}")
        print(f"  p-value              : {p:.4f}")
        if p < 0.05:
            print("\n  RESULT: Statistically significant (p < 0.05)")
        else:
            print("\n  RESULT: Not statistically significant (p >= 0.05)")

    out_path = os.path.join(OUTPUT_DIR, "contingency_table.csv")
    contingency.to_csv(out_path)
    print(f"\n  Contingency table saved: {out_path}")

    return chi2, p, dof


# ============================================================
# STEP 11 — EXCEL EXPORT
# ============================================================

def export_to_excel(df, df_a, df_b, breakdown_df):
    out_path = os.path.join(OUTPUT_DIR, "full_analysis_data.xlsx")
    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        df.to_excel(writer,           sheet_name="All Data",        index=False)
        df_a.to_excel(writer,         sheet_name="System A",        index=False)
        df_b.to_excel(writer,         sheet_name="System B",        index=False)
        breakdown_df.to_excel(writer, sheet_name="Per Participant", index=False)
    print(f"\n  Excel export saved: {out_path}")


# ============================================================
# STEP 12 — MASTER HTML REPORT
# ── Embeds all charts as base64 images
# ── Includes summary table and per-participant table
# ── Opens in Chrome — self-contained single file
# ============================================================

def generate_html_report(summary_df, breakdown_df,
                          chi2, p, dof,
                          total_sessions, total_rows):
    """
    Generates a self-contained master HTML report.
    All charts are embedded as base64 images so the
    file works without an internet connection.
    Open in Chrome for best results.
    """

    def img_to_base64(filename):
        path = os.path.join(OUTPUT_DIR, filename)
        if not os.path.exists(path):
            return ""
        with open(path, "rb") as f:
            data = f.read()
        return base64.b64encode(data).decode("utf-8")

    chart1 = img_to_base64("chart_01_error_categories.png")
    chart2 = img_to_base64("chart_02_l1_transfer.png")
    chart3 = img_to_base64("chart_03_cefr_distribution.png")
    chart4 = img_to_base64("chart_04_errors_per_session.png")
    chart5 = img_to_base64("chart_05_per_participant.png")

    summary_rows = ""
    for _, row in summary_df.iterrows():
        summary_rows += f"""
        <tr>
            <td>{row['metric']}</td>
            <td class="num">{row['System_A']}</td>
            <td class="num">{row['System_B']}</td>
        </tr>"""

    participant_rows = ""
    for _, row in breakdown_df.iterrows():
        system_class = "sys-a" if row["system"] == "System_A" else "sys-b"
        system_label = "System A" if row["system"] == "System_A" else "System B"
        # ── Link each session ID to its individual report  ← NEW v1.3
        report_link  = f"participants/{row['session_id']}_report.html"
        participant_rows += f"""
        <tr>
            <td>
                <a href="{report_link}" target="_blank"
                   style="color:#e8a020; font-weight:700;
                          text-decoration:none;">
                    {row['session_id']}
                </a>
            </td>
            <td><span class="badge {system_class}">{system_label}</span></td>
            <td class="num">{row['total_errors']}</td>
            <td class="num">{row['error_free_msgs']}</td>
            <td class="num">{row['l1_confirmed']}</td>
            <td class="num">{row['l1_possible']}</td>
            <td>{row['top_error_category']}</td>
            <td>{row['top_error_type']}</td>
            <td><span class="cefr">{row['cefr_estimate']}</span></td>
            <td class="small">{row['all_error_types']}</td>
        </tr>"""

    if chi2 is not None:
        significance = (
            "<span class='sig'>Statistically significant (p &lt; 0.05)</span>"
            if p < 0.05 else
            "<span class='notsig'>Not statistically significant (p &ge; 0.05)</span>"
        )
        stats_block = f"""
        <div class="stat-box">
            <div class="stat-item">
                <span class="stat-label">Chi-square</span>
                <span class="stat-value">{chi2:.4f}</span>
            </div>
            <div class="stat-item">
                <span class="stat-label">Degrees of freedom</span>
                <span class="stat-value">{dof}</span>
            </div>
            <div class="stat-item">
                <span class="stat-label">p-value</span>
                <span class="stat-value">{p:.4f}</span>
            </div>
            <div class="stat-result">{significance}</div>
        </div>"""
    else:
        stats_block = """
        <div class="stat-box">
            <p class="notsig">Not enough data for chi-square test yet.
            Collect more sessions and re-run.</p>
        </div>"""

    generated = datetime.datetime.now().strftime("%d %B %Y at %H:%M")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Dissertation Analysis Report</title>
    <style>
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{
            font-family: 'Segoe UI', Arial, sans-serif;
            background: #f5f0e8;
            color: #1a1a1a;
            line-height: 1.6;
        }}
        header {{
            background: #1a1a1a;
            color: #ffffff;
            padding: 32px 40px;
            border-bottom: 4px solid #e8a020;
        }}
        header h1 {{
            font-size: 1.6rem;
            font-weight: 700;
            color: #e8a020;
            margin-bottom: 6px;
        }}
        header p {{ font-size: 0.95rem; color: #cccccc; }}
        .container {{
            max-width: 1200px;
            margin: 0 auto;
            padding: 32px 24px;
        }}
        .meta-bar {{
            display: flex;
            gap: 20px;
            flex-wrap: wrap;
            margin-bottom: 36px;
        }}
        .meta-card {{
            background: #ffffff;
            border: 2px solid #e8a020;
            border-radius: 8px;
            padding: 16px 24px;
            min-width: 160px;
            text-align: center;
        }}
        .meta-card .val {{
            font-size: 2rem;
            font-weight: 700;
            color: #e8a020;
        }}
        .meta-card .lbl {{
            font-size: 0.8rem;
            color: #666666;
            margin-top: 4px;
        }}
        h2 {{
            font-size: 1.2rem;
            font-weight: 700;
            color: #1a1a1a;
            border-left: 4px solid #e8a020;
            padding-left: 12px;
            margin: 36px 0 16px 0;
        }}
        .chart-grid {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 24px;
            margin-bottom: 24px;
        }}
        .chart-box {{
            background: #ffffff;
            border: 1px solid #e0d8cc;
            border-radius: 8px;
            padding: 16px;
            text-align: center;
        }}
        .chart-box img {{
            width: 100%;
            height: auto;
            border-radius: 4px;
        }}
        .chart-box.full {{ grid-column: 1 / -1; }}
        table {{
            width: 100%;
            border-collapse: collapse;
            background: #ffffff;
            border-radius: 8px;
            overflow: hidden;
            border: 1px solid #e0d8cc;
            margin-bottom: 24px;
            font-size: 0.9rem;
        }}
        thead th {{
            background: #1a1a1a;
            color: #e8a020;
            padding: 12px 16px;
            text-align: left;
            font-weight: 600;
        }}
        tbody td {{
            padding: 10px 16px;
            border-bottom: 1px solid #f0ece4;
            vertical-align: top;
        }}
        tbody tr:last-child td {{ border-bottom: none; }}
        tbody tr:hover {{ background: #fdf8f0; }}
        .num {{ text-align: center; font-weight: 600; }}
        .small {{ font-size: 0.78rem; color: #666; }}
        .badge {{
            display: inline-block;
            padding: 2px 10px;
            border-radius: 12px;
            font-size: 0.78rem;
            font-weight: 600;
        }}
        .sys-a {{ background: #fff3d6; color: #a06010; }}
        .sys-b {{ background: #d6eef5; color: #1a6080; }}
        .cefr {{
            display: inline-block;
            padding: 2px 8px;
            background: #f0ece4;
            border-radius: 4px;
            font-weight: 600;
            font-size: 0.85rem;
        }}
        .stat-box {{
            background: #ffffff;
            border: 2px solid #e8a020;
            border-radius: 8px;
            padding: 24px;
            display: flex;
            flex-wrap: wrap;
            gap: 24px;
            align-items: center;
            margin-bottom: 24px;
        }}
        .stat-item {{ text-align: center; min-width: 140px; }}
        .stat-label {{
            display: block;
            font-size: 0.78rem;
            color: #666666;
            margin-bottom: 4px;
        }}
        .stat-value {{
            display: block;
            font-size: 1.8rem;
            font-weight: 700;
            color: #e8a020;
        }}
        .stat-result {{
            font-size: 1rem;
            font-weight: 600;
            margin-top: 8px;
            flex-basis: 100%;
        }}
        .sig    {{ color: #c0392b; }}
        .notsig {{ color: #27ae60; }}
        footer {{
            background: #1a1a1a;
            color: #888888;
            text-align: center;
            padding: 20px;
            font-size: 0.8rem;
            margin-top: 48px;
            border-top: 4px solid #e8a020;
        }}
    </style>
</head>
<body>

<header>
    <h1>Dissertation Analysis Report</h1>
    <p>Prompt-Engineered LLMs vs RAG-Based Adaptive Systems — ESL Korean L1 Learners</p>
    <p style="margin-top:8px; font-size:0.85rem;">Generated: {generated}</p>
</header>

<div class="container">

    <h2>Overview</h2>
    <div class="meta-bar">
        <div class="meta-card">
            <div class="val">{total_sessions}</div>
            <div class="lbl">Sessions analysed</div>
        </div>
        <div class="meta-card">
            <div class="val">{total_rows}</div>
            <div class="lbl">Total rows loaded</div>
        </div>
        <div class="meta-card">
            <div class="val">{int(summary_df[summary_df['metric']=='Total errors logged']['System_A'].values[0])}</div>
            <div class="lbl">System A errors</div>
        </div>
        <div class="meta-card">
            <div class="val">{int(summary_df[summary_df['metric']=='Total errors logged']['System_B'].values[0])}</div>
            <div class="lbl">System B errors</div>
        </div>
        <div class="meta-card">
            <div class="val">{int(summary_df[summary_df['metric']=='L1 transfer errors']['System_A'].values[0])}</div>
            <div class="lbl">System A L1 transfer</div>
        </div>
        <div class="meta-card">
            <div class="val">{int(summary_df[summary_df['metric']=='L1 transfer errors']['System_B'].values[0])}</div>
            <div class="lbl">System B L1 transfer</div>
        </div>
    </div>

    <h2>Summary — System A vs System B</h2>
    <table>
        <thead>
            <tr>
                <th>Metric</th>
                <th>System A — Prompt-Engineered</th>
                <th>System B — RAG-Based</th>
            </tr>
        </thead>
        <tbody>{summary_rows}</tbody>
    </table>

    <h2>Charts — RQ1: Error Detection (System A vs System B)</h2>
    <div class="chart-grid">
        <div class="chart-box">
            <img src="data:image/png;base64,{chart1}" alt="Error Categories">
        </div>
        <div class="chart-box">
            <img src="data:image/png;base64,{chart2}" alt="L1 Transfer">
        </div>
    </div>

    <h2>Charts — CEFR Distribution and Session Performance</h2>
    <div class="chart-grid">
        <div class="chart-box">
            <img src="data:image/png;base64,{chart3}" alt="CEFR Distribution">
        </div>
        <div class="chart-box">
            <img src="data:image/png;base64,{chart4}" alt="Errors Per Session">
        </div>
    </div>

    <h2>Chart — Per-Participant Error Counts</h2>
    <div class="chart-grid">
        <div class="chart-box full">
            <img src="data:image/png;base64,{chart5}" alt="Per Participant">
        </div>
    </div>

    <!-- ── Session ID column is now a clickable link  ← NEW v1.3 -->
    <h2>Per-Participant Breakdown
        <span style="font-size:0.85rem; font-weight:400;
                     color:#888; margin-left:12px;">
            Click a Session ID to open the individual report
        </span>
    </h2>
    <table>
        <thead>
            <tr>
                <th>Session ID</th>
                <th>System</th>
                <th>Errors</th>
                <th>Error-free</th>
                <th>L1 Yes</th>
                <th>L1 Possible</th>
                <th>Top Category</th>
                <th>Top Error Type</th>
                <th>CEFR</th>
                <th>All Error Types</th>
            </tr>
        </thead>
        <tbody>{participant_rows}</tbody>
    </table>

    <h2>Statistical Test — Chi-Square (Error Category Distribution)</h2>
    {stats_block}

</div>

<footer>
    Dissertation Analysis Report &mdash;
    M Currie &mdash;
    Generated {generated}
</footer>

</body>
</html>"""

    out_path = os.path.join(OUTPUT_DIR, "report.html")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"\n  Master HTML report saved: {out_path}")
    print("  Open in Chrome:  start analysis_output\\report.html")


# ============================================================
# STEP 13 — INDIVIDUAL PARTICIPANT REPORTS          ← NEW v1.3
# ── One HTML file per session ID
# ── Saved to analysis_output/participants/
# ── Session IDs in master report link directly here
# ============================================================

def generate_individual_report(session_id, participant_df,
                                participant_row):
    """
    Generates a full HTML report for a single participant.
    Includes four charts, error breakdown table,
    full raw fault rows, and a summary card.
    Saved to analysis_output/participants/SESSIONID_report.html
    """

    participants_dir = os.path.join(OUTPUT_DIR, "participants")
    os.makedirs(participants_dir, exist_ok=True)

    system       = participant_row["system"]
    system_label = (
        "System A — Prompt-Engineered GPT-4"
        if system == "System_A"
        else "System B — RAG-Based Adaptive System"
    )
    system_class = "sys-a" if system == "System_A" else "sys-b"
    generated    = datetime.datetime.now().strftime("%d %B %Y at %H:%M")
    colour       = COLOUR_A if system == "System_A" else COLOUR_B

    errors_only = participant_df[
        participant_df["error_type"] != "None"
    ].copy()

    # ── Helper — convert a saved PNG to base64
    def chart_to_b64(tmp_path):
        with open(tmp_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("utf-8")
        os.remove(tmp_path)
        return b64

    # ── Helper — empty chart placeholder
    def chart_block(b64, alt):
        if not b64:
            return (
                f'<p style="color:#999; padding:16px;">'
                f'No data available for this chart yet.</p>'
            )
        return (
            f'<img src="data:image/png;base64,{b64}" '
            f'alt="{alt}" style="width:100%; height:auto;">'
        )

    # ============================================================
    # CHART A — Error Type Horizontal Bar
    # ============================================================

    chart_a_b64 = ""
    if len(errors_only) > 0:
        error_type_counts = (
            errors_only["error_type"].value_counts().sort_values()
        )
        fig, ax = plt.subplots(
            figsize=(9, max(3, len(error_type_counts) * 0.5 + 1))
        )
        bars = ax.barh(
            error_type_counts.index,
            error_type_counts.values,
            color=colour, edgecolor="white"
        )
        for bar in bars:
            ax.text(
                bar.get_width() + 0.05,
                bar.get_y() + bar.get_height() / 2,
                str(int(bar.get_width())),
                va="center", fontsize=9
            )
        ax.set_xlabel("Occurrences")
        ax.set_title(
            f"Error Types — Participant {session_id}",
            fontsize=11, fontweight="bold"
        )
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        tmp = os.path.join(participants_dir, f"{session_id}_ca.png")
        plt.savefig(tmp, dpi=150)
        plt.close()
        chart_a_b64 = chart_to_b64(tmp)

    # ============================================================
    # CHART B — L1 Transfer Pie Chart
    # ============================================================

    chart_b_b64 = ""
    if len(errors_only) > 0:
        l1_counts = participant_df["l1_transfer"].value_counts()
        labels    = l1_counts.index.tolist()
        values    = l1_counts.values.tolist()
        colours   = []
        for lbl in labels:
            if   lbl == "Yes":      colours.append("#e05c2a")
            elif lbl == "Possible": colours.append("#f0a830")
            else:                   colours.append("#aacce0")

        fig, ax = plt.subplots(figsize=(6, 5))
        ax.pie(
            values, labels=labels, colors=colours,
            autopct="%1.0f%%", startangle=140,
            wedgeprops={"edgecolor": "white", "linewidth": 2}
        )
        ax.set_title(
            f"L1 Transfer — Participant {session_id}",
            fontsize=11, fontweight="bold"
        )
        plt.tight_layout()
        tmp = os.path.join(participants_dir, f"{session_id}_cb.png")
        plt.savefig(tmp, dpi=150)
        plt.close()
        chart_b_b64 = chart_to_b64(tmp)

    # ============================================================
    # CHART C — Error Category Bar
    # ============================================================

    chart_c_b64 = ""
    if len(errors_only) > 0:
        cat_counts = (
            errors_only["error_category"]
            .value_counts()
            .sort_values(ascending=False)
        )
        fig, ax = plt.subplots(figsize=(8, 4))
        bars = ax.bar(
            cat_counts.index, cat_counts.values,
            color=colour, edgecolor="white"
        )
        for bar in bars:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.05,
                str(int(bar.get_height())),
                ha="center", va="bottom", fontsize=9
            )
        ax.set_ylabel("Count")
        ax.set_title(
            f"Error Categories — Participant {session_id}",
            fontsize=11, fontweight="bold"
        )
        ax.set_xticklabels(cat_counts.index, rotation=15, ha="right")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        tmp = os.path.join(participants_dir, f"{session_id}_cc.png")
        plt.savefig(tmp, dpi=150)
        plt.close()
        chart_c_b64 = chart_to_b64(tmp)

    # ============================================================
    # CHART D — CEFR Timeline
    # ── Shows how CEFR estimate changed message by message
    # ============================================================

    chart_d_b64 = ""
    cefr_order  = ["A1", "A2", "B1", "B2", "C1", "C2"]
    cefr_map    = {c: i for i, c in enumerate(cefr_order)}
    cefr_values = [
        cefr_map.get(c, -1)
        for c in participant_df["cefr_estimate"].values
    ]
    cefr_labels = participant_df["cefr_estimate"].values

    if len(cefr_values) > 1:
        fig, ax = plt.subplots(figsize=(10, 3))
        ax.plot(
            range(len(cefr_values)), cefr_values,
            marker="o", linewidth=2, color=colour
        )
        for i, (val, lbl) in enumerate(zip(cefr_values, cefr_labels)):
            if val >= 0:
                ax.text(
                    i, val + 0.15, lbl,
                    ha="center", fontsize=8, color=colour
                )
        ax.set_yticks(range(len(cefr_order)))
        ax.set_yticklabels(cefr_order)
        ax.set_xlabel("Message number")
        ax.set_title(
            f"CEFR Estimate Across Session — Participant {session_id}",
            fontsize=11, fontweight="bold"
        )
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        tmp = os.path.join(participants_dir, f"{session_id}_cd.png")
        plt.savefig(tmp, dpi=150)
        plt.close()
        chart_d_b64 = chart_to_b64(tmp)

    # ============================================================
    # FAULT TABLE ROWS
    # ── Every row from this participant's fault sheet
    # ── Error-free rows highlighted green
    # ============================================================

    fault_rows_html = ""
    for _, row in participant_df.iterrows():
        l1_val = row["l1_transfer"]
        if   l1_val == "Yes":      l1_style = "color:#c0392b; font-weight:700;"
        elif l1_val == "Possible": l1_style = "color:#d68910; font-weight:700;"
        else:                      l1_style = "color:#27ae60;"

        row_style = (
            "background:#f0fff4;"
            if row["error_type"] == "None"
            else ""
        )

        fault_rows_html += f"""
        <tr style="{row_style}">
            <td class="small">{row['timestamp']}</td>
            <td class="small">{row['user_input']}</td>
            <td>{row['error_type']}</td>
            <td>{row['error_category']}</td>
            <td>{row['erroneous_form']}</td>
            <td>{row['correct_form']}</td>
            <td style="{l1_style}">{l1_val}</td>
            <td><span class="cefr">{row['cefr_estimate']}</span></td>
            <td class="small">{row['notes']}</td>
        </tr>"""

    # ============================================================
    # ASSEMBLE HTML
    # ============================================================

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Participant Report — {session_id}</title>
    <style>
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{
            font-family: 'Segoe UI', Arial, sans-serif;
            background: #f5f0e8;
            color: #1a1a1a;
            line-height: 1.6;
        }}
        header {{
            background: #1a1a1a;
            color: #ffffff;
            padding: 28px 40px;
            border-bottom: 4px solid #e8a020;
        }}
        header h1 {{
            font-size: 1.5rem;
            font-weight: 700;
            color: #e8a020;
            margin-bottom: 4px;
        }}
        header p {{ font-size: 0.9rem; color: #cccccc; }}
        .back-link {{
            display: inline-block;
            margin: 20px 0 0 0;
            padding: 6px 16px;
            background: #ffffff;
            border: 2px solid #e8a020;
            border-radius: 6px;
            color: #e8a020;
            font-size: 0.85rem;
            font-weight: 600;
            text-decoration: none;
        }}
        .back-link:hover {{ background: #fdf3e0; }}
        .container {{
            max-width: 1100px;
            margin: 0 auto;
            padding: 28px 24px;
        }}
        .summary-bar {{
            display: flex;
            flex-wrap: wrap;
            gap: 16px;
            margin-bottom: 32px;
        }}
        .summary-card {{
            background: #ffffff;
            border: 2px solid #e8a020;
            border-radius: 8px;
            padding: 14px 20px;
            min-width: 140px;
            text-align: center;
            flex: 1;
        }}
        .summary-card .val {{
            font-size: 1.9rem;
            font-weight: 700;
            color: #e8a020;
        }}
        .summary-card .lbl {{
            font-size: 0.75rem;
            color: #666666;
            margin-top: 4px;
        }}
        h2 {{
            font-size: 1.1rem;
            font-weight: 700;
            border-left: 4px solid #e8a020;
            padding-left: 12px;
            margin: 32px 0 14px 0;
        }}
        .chart-grid {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 20px;
            margin-bottom: 20px;
        }}
        .chart-box {{
            background: #ffffff;
            border: 1px solid #e0d8cc;
            border-radius: 8px;
            padding: 16px;
            text-align: center;
        }}
        .chart-box.full {{ grid-column: 1 / -1; }}
        table {{
            width: 100%;
            border-collapse: collapse;
            background: #ffffff;
            border: 1px solid #e0d8cc;
            border-radius: 8px;
            font-size: 0.82rem;
            margin-bottom: 24px;
        }}
        thead th {{
            background: #1a1a1a;
            color: #e8a020;
            padding: 10px 12px;
            text-align: left;
            font-weight: 600;
        }}
        tbody td {{
            padding: 8px 12px;
            border-bottom: 1px solid #f0ece4;
            vertical-align: top;
        }}
        tbody tr:last-child td {{ border-bottom: none; }}
        tbody tr:hover {{ background: #fdf8f0; }}
        .small {{ font-size: 0.75rem; color: #555; }}
        .cefr {{
            display: inline-block;
            padding: 2px 8px;
            background: #f0ece4;
            border-radius: 4px;
            font-weight: 700;
            font-size: 0.82rem;
        }}
        .badge {{
            display: inline-block;
            padding: 4px 14px;
            border-radius: 14px;
            font-size: 0.82rem;
            font-weight: 600;
        }}
        .sys-a {{ background: #fff3d6; color: #a06010; }}
        .sys-b {{ background: #d6eef5; color: #1a6080; }}
        .info-row {{
            display: flex;
            flex-wrap: wrap;
            gap: 12px;
            margin-bottom: 28px;
            align-items: center;
        }}
        .info-pill {{
            background: #ffffff;
            border: 1px solid #e0d8cc;
            border-radius: 20px;
            padding: 6px 16px;
            font-size: 0.85rem;
        }}
        .info-pill strong {{ color: #e8a020; }}
        footer {{
            background: #1a1a1a;
            color: #888888;
            text-align: center;
            padding: 18px;
            font-size: 0.78rem;
            margin-top: 48px;
            border-top: 4px solid #e8a020;
        }}
    </style>
</head>
<body>

<header>
    <h1>Individual Participant Report — ID: {session_id}</h1>
    <p>{system_label}</p>
    <p style="margin-top:6px; font-size:0.8rem;">Generated: {generated}</p>
</header>

<div class="container">

    <!-- ── Back link to master report ── -->
    <a href="../report.html" class="back-link">
        ← Back to Master Report
    </a>

    <!-- ── Info pills ── -->
    <div style="margin: 20px 0 10px 0;">
        <div class="info-row">
            <div class="info-pill">
                <strong>Session ID:</strong> {session_id}
            </div>
            <div class="info-pill">
                <strong>System:</strong>
                <span class="badge {system_class}">
                    {system_label.split('—')[0].strip()}
                </span>
            </div>
            <div class="info-pill">
                <strong>CEFR Estimate:</strong>
                <span class="cefr">{participant_row['cefr_estimate']}</span>
            </div>
            <div class="info-pill">
                <strong>Top Error:</strong> {participant_row['top_error_type']}
            </div>
        </div>
    </div>

    <!-- ── Summary cards ── -->
    <div class="summary-bar">
        <div class="summary-card">
            <div class="val">{participant_row['total_errors']}</div>
            <div class="lbl">Total errors logged</div>
        </div>
        <div class="summary-card">
            <div class="val">{participant_row['error_free_msgs']}</div>
            <div class="lbl">Error-free messages</div>
        </div>
        <div class="summary-card">
            <div class="val">{participant_row['l1_confirmed']}</div>
            <div class="lbl">L1 transfer confirmed</div>
        </div>
        <div class="summary-card">
            <div class="val">{participant_row['l1_possible']}</div>
            <div class="lbl">L1 transfer possible</div>
        </div>
        <div class="summary-card">
            <div class="val">{participant_row['top_error_category']}</div>
            <div class="lbl">Top error category</div>
        </div>
    </div>

    <!-- ── Charts ── -->
    <h2>Error Analysis Charts</h2>
    <div class="chart-grid">
        <div class="chart-box">
            {chart_block(chart_a_b64, "Error Types")}
        </div>
        <div class="chart-box">
            {chart_block(chart_b_b64, "L1 Transfer")}
        </div>
    </div>
    <div class="chart-grid">
        <div class="chart-box">
            {chart_block(chart_c_b64, "Error Categories")}
        </div>
        <div class="chart-box">
            {chart_block(chart_d_b64, "CEFR Timeline")}
        </div>
    </div>

    <!-- ── Raw fault data table ── -->
    <h2>Full Fault Sheet — Every Message This Participant Sent</h2>
    <table>
        <thead>
            <tr>
                <th>Timestamp</th>
                <th>User Input</th>
                <th>Error Type</th>
                <th>Category</th>
                <th>Erroneous Form</th>
                <th>Correct Form</th>
                <th>L1 Transfer</th>
                <th>CEFR</th>
                <th>Notes</th>
            </tr>
        </thead>
        <tbody>{fault_rows_html}</tbody>
    </table>

</div>

<footer>
    Individual Participant Report &mdash;
    Session ID: {session_id} &mdash;
    M Currie &mdash;
    Generated {generated}
</footer>

</body>
</html>"""

    out_path = os.path.join(
        participants_dir,
        f"{session_id}_report.html"
    )
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"  Individual report saved: {out_path}")
    return out_path


# ============================================================
# MAIN
# ============================================================

def main():
    print("\n" + "=" * 60)
    print("  DISSERTATION DATA ANALYSIS")
    print("  System A vs System B — Fault Sheet Analysis")
    print("=" * 60)

    df = load_all_fault_sheets(LOG_DIR)
    if df is None:
        return

    df, df_a, df_b = clean_data(df)

    cat_counts, summary_df = produce_summary_table(df, df_a, df_b)

    breakdown_df = produce_participant_breakdown(df)

    print("\n  Generating charts...")
    chart_error_categories(cat_counts)
    chart_l1_transfer(df_a, df_b)
    chart_cefr_distribution(df_a, df_b)
    chart_errors_per_session(df)
    chart_per_participant(breakdown_df)

    chi2, p, dof = run_chi_square_test(df)

    export_to_excel(df, df_a, df_b, breakdown_df)

    generate_html_report(
        summary_df, breakdown_df,
        chi2, p, dof,
        total_sessions=df["session_id"].nunique(),
        total_rows=len(df)
    )

    # ── Generate one individual report per participant  ← NEW v1.3
    print("\n  Generating individual participant reports...")
    for _, participant_row in breakdown_df.iterrows():
        sid            = participant_row["session_id"]
        participant_df = df[df["session_id"] == sid].copy()
        generate_individual_report(sid, participant_df, participant_row)

    print("\n" + "=" * 60)
    print("  ANALYSIS COMPLETE")
    print(f"  All output saved to:    {OUTPUT_DIR}/")
    print(f"  Master report:          {OUTPUT_DIR}/report.html")
    print(f"  Individual reports:     {OUTPUT_DIR}/participants/")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()