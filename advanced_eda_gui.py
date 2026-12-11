"""
ADVANCED EXPLORATORY DATA ANALYSIS (EDA) TOOLKIT
================================================
What it does:
1. Loads a CSV dataset.
2. Explores rows, columns, data types, and variable distributions.
3. Checks missing values, duplicates, invalid/infinite values, and possible outliers.
4. Finds numerical correlations and categorical associations.
5. Detects date-based trends when date columns are available.
6. Runs cautious, automatic hypothesis tests between suitable variables.
7. Saves charts, CSV summaries, and a text EDA report.

INSTALL ONCE:
    pip install pandas numpy matplotlib seaborn scipy statsmodels

RUN:
    1. Install the packages listed above.
    2. Run: python advanced_eda.py
    3. Use the desktop GUI to select your CSV file and output folder.

IMPORTANT:
Automatic tests are exploratory, not proof of causation. Review assumptions and
the generated results before drawing conclusions.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore", category=FutureWarning)
sns.set_theme(style="whitegrid", context="notebook")

# --------------------------- USER SETTINGS ---------------------------

FILE_PATH = "your_dataset.csv"       # <-- CHANGE THIS
TARGET_COLUMN = None                 # Example: "Sales" or "Customer_Churn"
DATE_COLUMNS = []                    # Optional: ["Order_Date"]; auto-detection also runs
MAX_CATEGORIES = 15
MAX_NUMERIC_PLOTS = 12
MAX_PAIRPLOT_COLUMNS = 6
OUTPUT_DIR = "eda_output"
RANDOM_STATE = 42

# --------------------------- HELPERS ---------------------------------

def safe_name(value: Any) -> str:
    """Convert a column name into a safe filename fragment."""
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in str(value))[:60]


def section(title: str) -> str:
    return "\n" + "=" * 78 + f"\n{title.upper()}\n" + "=" * 78 + "\n"


def save_figure(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def detect_date_columns(df: pd.DataFrame) -> list[str]:
    """Detect likely date columns without blindly converting every text field."""
    detected = set(DATE_COLUMNS)
    for col in df.select_dtypes(include=["object", "string"]).columns:
        name_hint = any(token in str(col).lower()
                        for token in ["date", "time", "timestamp", "created", "updated"])
        if name_hint:
            parsed = pd.to_datetime(df[col], errors="coerce")
            if parsed.notna().mean() >= 0.60:
                detected.add(col)
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            detected.add(col)
    return [c for c in detected if c in df.columns]


def cramers_v(x: pd.Series, y: pd.Series) -> float:
    """Bias-corrected Cramer's V for categorical association."""
    table = pd.crosstab(x, y)
    if table.empty or min(table.shape) < 2:
        return np.nan
    chi2 = stats.chi2_contingency(table, correction=False)[0]
    n = table.to_numpy().sum()
    if n <= 1:
        return np.nan
    phi2 = chi2 / n
    r, k = table.shape
    phi2_corr = max(0, phi2 - ((k - 1) * (r - 1)) / (n - 1))
    r_corr = r - ((r - 1) ** 2) / (n - 1)
    k_corr = k - ((k - 1) ** 2) / (n - 1)
    denominator = min(k_corr - 1, r_corr - 1)
    return float(np.sqrt(phi2_corr / denominator)) if denominator > 0 else np.nan


def bh_adjust(p_values: list[float]) -> list[float]:
    """Benjamini-Hochberg correction; preserves NaN values."""
    valid_idx = [i for i, p in enumerate(p_values) if np.isfinite(p)]
    adjusted = [np.nan] * len(p_values)
    if valid_idx:
        values = [p_values[i] for i in valid_idx]
        corrected = multipletests(values, method="fdr_bh")[1]
        for i, p in zip(valid_idx, corrected):
            adjusted[i] = float(p)
    return adjusted


def numeric_columns(df: pd.DataFrame) -> list[str]:
    return df.select_dtypes(include=np.number).columns.tolist()


def categorical_columns(df: pd.DataFrame) -> list[str]:
    return df.select_dtypes(include=["object", "category", "string", "bool"]).columns.tolist()


# --------------------------- LOAD DATA -------------------------------

def load_dataset(path: str) -> pd.DataFrame:
    file = Path(path)
    if not file.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file.resolve()}\n"
            "Place your CSV file beside this script or update FILE_PATH."
        )
    df = pd.read_csv(file, low_memory=False)
    if df.empty:
        raise ValueError("The dataset has no rows.")
    if df.columns.duplicated().any():
        duplicates = df.columns[df.columns.duplicated()].tolist()
        raise ValueError(f"Duplicate column names found: {duplicates}")
    return df


# --------------------------- EDA ENGINE ------------------------------

def run_eda(df_raw: pd.DataFrame) -> None:
    out = Path(OUTPUT_DIR)
    charts = out / "charts"
    out.mkdir(exist_ok=True)
    charts.mkdir(exist_ok=True)

    df = df_raw.copy()
    report: list[str] = []
    report.append("ADVANCED EXPLORATORY DATA ANALYSIS REPORT")
    report.append(f"Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report.append(f"Dataset shape: {df.shape[0]:,} rows x {df.shape[1]:,} columns")

    # 1. STRUCTURE AND MEANINGFUL QUESTIONS
    report.append(section("1. Dataset structure"))
    report.append(f"Rows: {len(df):,}\nColumns: {df.shape[1]:,}")
    report.append("\nColumn data types:\n" + df.dtypes.astype(str).to_string())
    report.append("\nFirst five rows:\n" + df.head().to_string())
    report.append("\nUnique values per column:\n" + df.nunique(dropna=True).to_string())

    questions = [
        "What does each row represent (customer, transaction, product, employee, etc.)?",
        "Which outcome or business metric are we trying to understand?",
        "Which variables could explain changes in that outcome?",
        "Are observations independent, or are there repeated records for the same entity?",
        "Does the dataset cover a meaningful time period or multiple groups?",
        "Are missing values or unusual values concentrated in particular columns or groups?",
        "Are there data collection changes that could explain sudden shifts or anomalies?",
    ]
    report.append(section("2. Meaningful questions to ask before analysis"))
    report.extend(f"- {q}" for q in questions)

    # 2. DATA QUALITY
    report.append(section("3. Data quality checks"))
    missing = pd.DataFrame({
        "missing_count": df.isna().sum(),
        "missing_percent": (df.isna().mean() * 100).round(2),
        "unique_values": df.nunique(dropna=True),
        "dtype": df.dtypes.astype(str),
    }).sort_values("missing_percent", ascending=False)
    missing.to_csv(out / "missing_values_and_structure.csv")
    report.append("Missing values / structure:\n" + missing.to_string())
    report.append(f"\nDuplicate rows: {df.duplicated().sum():,}")

    infinite_counts = {}
    for col in numeric_columns(df):
        count = int(np.isinf(df[col].to_numpy(dtype=float, na_value=np.nan)).sum())
        if count:
            infinite_counts[col] = count
    report.append(f"Infinite values: {infinite_counts if infinite_counts else 'None detected'}")

    # Check exact duplicate rows; do not remove them automatically.
    if df.duplicated().any():
        df.loc[df.duplicated(keep=False)].to_csv(out / "potential_duplicate_rows.csv", index=False)

    # 3. DATETIME PROCESSING
    date_cols = detect_date_columns(df)
    for col in date_cols:
        df[col] = pd.to_datetime(df[col], errors="coerce")
    report.append(section("4. Date/time variables"))
    report.append(f"Detected date columns: {date_cols if date_cols else 'None detected'}")
    for col in date_cols:
        report.append(
            f"{col}: valid dates={df[col].notna().sum():,}; "
            f"range={df[col].min()} to {df[col].max()}"
        )

    # 4. DESCRIPTIVE STATISTICS
    nums = numeric_columns(df)
    cats = categorical_columns(df)
    report.append(section("5. Descriptive statistics"))
    if nums:
        desc = df[nums].describe(percentiles=[.01, .05, .25, .5, .75, .95, .99]).T
        desc["skewness"] = df[nums].skew(numeric_only=True)
        desc["kurtosis"] = df[nums].kurtosis(numeric_only=True)
        desc.to_csv(out / "numerical_summary.csv")
        report.append("Numerical summary:\n" + desc.round(3).to_string())
    else:
        report.append("No numerical columns detected.")

    cat_summary = []
    for col in cats:
        top = df[col].value_counts(dropna=False).head(5)
        cat_summary.append({
            "column": col,
            "unique_values": df[col].nunique(dropna=True),
            "most_frequent_value": str(top.index[0]) if len(top) else "",
            "most_frequent_count": int(top.iloc[0]) if len(top) else 0,
        })
    if cat_summary:
        cat_df = pd.DataFrame(cat_summary)
        cat_df.to_csv(out / "categorical_summary.csv", index=False)
        report.append("\nCategorical summary:\n" + cat_df.to_string(index=False))

    # 5. OUTLIER SCREENING WITH IQR
    report.append(section("6. Potential numerical outliers (IQR rule)"))
    outlier_rows = []
    for col in nums:
        s = df[col].dropna()
        if len(s) < 4:
            continue
        q1, q3 = s.quantile([.25, .75])
        iqr = q3 - q1
        if iqr == 0:
            lower, upper = s.min(), s.max()
            count = 0
        else:
            lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            count = int(((s < lower) | (s > upper)).sum())
        outlier_rows.append({
            "column": col, "lower_fence": lower, "upper_fence": upper,
            "potential_outliers": count,
            "outlier_percent": round(count / len(s) * 100, 2)
        })
    outlier_df = pd.DataFrame(outlier_rows)
    if not outlier_df.empty:
        outlier_df.to_csv(out / "potential_outliers_iqr.csv", index=False)
        report.append(outlier_df.to_string(index=False))
    else:
        report.append("Not enough numeric data for IQR screening.")
    report.append("Note: IQR flags unusual observations; it does not prove that a value is wrong.")

    # 6. VISUALIZATION: NUMERIC DISTRIBUTIONS
    report.append(section("7. Visual exploration"))
    for col in nums[:MAX_NUMERIC_PLOTS]:
        values = df[col].replace([np.inf, -np.inf], np.nan).dropna()
        if values.empty:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        sns.histplot(values, kde=True, color="#6257E8", ax=axes[0])
        axes[0].set_title(f"Distribution: {col}")
        sns.boxplot(x=values, color="#0F9D8A", ax=axes[1])
        axes[1].set_title(f"Boxplot: {col}")
        save_figure(fig, charts / f"distribution_{safe_name(col)}.png")

    # Categorical bar charts
    for col in cats[:MAX_NUMERIC_PLOTS]:
        counts = df[col].astype("string").fillna("<MISSING>").value_counts().head(MAX_CATEGORIES)
        if counts.empty:
            continue
        fig, ax = plt.subplots(figsize=(10, max(4, len(counts) * .32)))
        sns.barplot(x=counts.values, y=counts.index.astype(str), color="#6257E8", ax=ax)
        ax.set_title(f"Top categories: {col}")
        ax.set_xlabel("Count")
        ax.set_ylabel(col)
        save_figure(fig, charts / f"categories_{safe_name(col)}.png")

    # Correlation matrix
    if len(nums) >= 2:
        corr = df[nums].corr(method="spearman")
        corr.to_csv(out / "spearman_correlation.csv")
        fig, ax = plt.subplots(figsize=(max(8, len(nums) * .7), max(6, len(nums) * .6)))
        sns.heatmap(corr, cmap="vlag", center=0, annot=len(nums) <= 12,
                    fmt=".2f", ax=ax, square=True)
        ax.set_title("Spearman correlation matrix")
        save_figure(fig, charts / "spearman_correlation_heatmap.png")
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        pairs = upper.stack().sort_values(key=lambda x: x.abs(), ascending=False).head(10)
        report.append("\nStrongest absolute Spearman correlations:\n" +
                      (pairs.to_string() if len(pairs) else "No pairs available."))
        report.append("Correlation indicates association, not causation.")

    # 7. DATE TRENDS
    report.append(section("8. Trend analysis"))
    for date_col in date_cols:
        valid_dates = df[date_col].dropna()
        if valid_dates.empty:
            continue
        for metric in nums[:5]:
            temp = df[[date_col, metric]].dropna().copy()
            if len(temp) < 3:
                continue
            temp = temp.set_index(date_col).sort_index()
            monthly = temp[metric].resample("MS").agg(["mean", "sum", "count"])
            if monthly.empty:
                continue
            monthly.to_csv(out / f"trend_{safe_name(date_col)}_{safe_name(metric)}.csv")
            fig, ax = plt.subplots(figsize=(11, 4))
            monthly["mean"].plot(ax=ax, marker="o")
            ax.set_title(f"Monthly average {metric} over time")
            ax.set_xlabel(date_col)
            ax.set_ylabel(f"Average {metric}")
            save_figure(fig, charts / f"trend_{safe_name(date_col)}_{safe_name(metric)}.png")
            report.append(
                f"{metric} by {date_col}: {len(monthly)} monthly periods; "
                f"monthly mean range={monthly['mean'].min():.3g} to {monthly['mean'].max():.3g}"
            )
    if not date_cols:
        report.append("No date columns detected; time trends could not be evaluated.")

    # 8. HYPOTHESIS TESTS
    report.append(section("9. Exploratory hypothesis testing"))
    report.append(
        "Tests below are selected automatically from available variable types. "
        "They are screening tests; check sample size, independence, measurement "
        "quality, and test assumptions before making a formal claim."
    )
    tests = []

    # Numerical outcome compared across categorical groups.
    for num_col in nums:
        for cat_col in cats:
            group_data = []
            for _, group in df[[cat_col, num_col]].dropna().groupby(cat_col):
                vals = group[num_col].replace([np.inf, -np.inf], np.nan).dropna().to_numpy()
                if len(vals) >= 3:
                    group_data.append(vals)
            if len(group_data) < 2 or len(group_data) > 10:
                continue
            if sum(map(len, group_data)) > 100000:
                group_data = [g[:10000] for g in group_data]
            try:
                if len(group_data) == 2:
                    test_name = "Welch's t-test"
                    statistic, p = stats.ttest_ind(group_data[0], group_data[1],
                                                   equal_var=False, nan_policy="omit")
                else:
                    test_name = "Kruskal-Wallis"
                    statistic, p = stats.kruskal(*group_data)
                tests.append({
                    "variable_1": num_col, "variable_2": cat_col,
                    "test": test_name, "statistic": float(statistic),
                    "p_value": float(p), "groups_tested": len(group_data),
                    "sample_size": sum(map(len, group_data))
                })
            except Exception:
                pass

    # Categorical-categorical association.
    for i, col1 in enumerate(cats):
        for col2 in cats[i + 1:]:
            a = df[col1].astype("string").fillna("<MISSING>")
            b = df[col2].astype("string").fillna("<MISSING>")
            if a.nunique() > 20 or b.nunique() > 20:
                continue
            table = pd.crosstab(a, b)
            if min(table.shape) < 2 or table.to_numpy().sum() < 10:
                continue
            try:
                chi2, p, dof, expected = stats.chi2_contingency(table)
                tests.append({
                    "variable_1": col1, "variable_2": col2,
                    "test": "Chi-square independence",
                    "statistic": float(chi2), "p_value": float(p),
                    "degrees_of_freedom": int(dof),
                    "minimum_expected_frequency": float(expected.min()),
                    "cramers_v": cramers_v(a, b)
                })
            except Exception:
                pass

    if tests:
        test_df = pd.DataFrame(tests)
        test_df["p_value_BH_adjusted"] = bh_adjust(test_df["p_value"].tolist())
        test_df["exploratory_significance_0_05"] = test_df["p_value_BH_adjusted"] < 0.05
        test_df = test_df.sort_values("p_value_BH_adjusted")
        test_df.to_csv(out / "hypothesis_test_results.csv", index=False)
        report.append(test_df.head(50).round(5).to_string(index=False))
        report.append(
            "\nInterpretation: adjusted p < 0.05 is a screening signal of an association "
            "or group difference, not evidence of causation. For chi-square tests, "
            "small expected cell counts may make the approximation unreliable."
        )
    else:
        report.append(
            "No suitable group comparisons or categorical association tests were found. "
            "Check whether the dataset contains numeric and categorical variables."
        )

    # 9. TARGET-FOCUSED VIEW
    report.append(section("10. Target variable analysis"))
    if TARGET_COLUMN and TARGET_COLUMN in df.columns:
        target = TARGET_COLUMN
        report.append(f"Selected target: {target}")
        if pd.api.types.is_numeric_dtype(df[target]):
            related = df[nums].corrwith(df[target], method="spearman").drop(target, errors="ignore")
            related = related.reindex(related.abs().sort_values(ascending=False).index)
            report.append("Variables most associated with target (Spearman):\n" +
                          related.head(15).round(3).to_string())
        else:
            report.append("Target is categorical. Class balance:\n" +
                          df[target].value_counts(dropna=False).head(20).to_string())
    elif TARGET_COLUMN:
        report.append(f"Configured target '{TARGET_COLUMN}' was not found in the dataset.")
    else:
        report.append("No TARGET_COLUMN selected. Set it near the top for focused analysis.")

    # 10. DATA ISSUES AND NEXT STEPS
    report.append(section("11. Potential data issues to investigate"))
    issues = []
    if df.isna().any().any():
        issues.append("Missing values exist. Investigate why they are missing before imputing or deleting.")
    if df.duplicated().any():
        issues.append("Duplicate rows exist. Confirm whether they are true duplicates or valid repeated events.")
    if infinite_counts:
        issues.append("Infinite numeric values exist. Trace the calculation or source that created them.")
    if not outlier_df.empty and (outlier_df["potential_outliers"] > 0).any():
        issues.append("IQR outlier flags exist. Validate them against domain rules; do not delete automatically.")
    constant_cols = [c for c in df.columns if df[c].nunique(dropna=False) <= 1]
    if constant_cols:
        issues.append(f"Constant or near-empty columns: {constant_cols}")
    if not issues:
        issues.append("No common structural issues were automatically flagged; domain validation is still required.")
    report.extend(f"- {item}" for item in issues)

    report.append("\nRecommended next steps:")
    report.extend([
        "- Confirm the meaning, unit, and valid range of every important variable.",
        "- Decide how to handle missing values based on why they are missing.",
        "- Verify duplicates and outliers with the data owner or business rules.",
        "- Investigate strong relationships with plots and domain knowledge.",
        "- Validate statistical assumptions and consider practical effect size, not only p-values.",
        "- Use a separate validation dataset before building predictive models.",
    ])

    report_path = out / "EDA_report.txt"
    report_path.write_text("\n".join(report), encoding="utf-8")

    # Export a compact profile of columns.
    profile = pd.DataFrame({
        "column": df.columns,
        "dtype": [str(df[c].dtype) for c in df.columns],
        "non_null": [int(df[c].notna().sum()) for c in df.columns],
        "missing": [int(df[c].isna().sum()) for c in df.columns],
        "missing_percent": [round(df[c].isna().mean() * 100, 2) for c in df.columns],
        "unique": [int(df[c].nunique(dropna=True)) for c in df.columns],
    })
    profile.to_csv(out / "column_profile.csv", index=False)

    print("\nEDA COMPLETED SUCCESSFULLY")
    print(f"Report: {report_path.resolve()}")
    print(f"Charts folder: {charts.resolve()}")
    print(f"Other CSV summaries: {out.resolve()}")
    print("\nTop data-quality observations:")
    print(profile.sort_values("missing_percent", ascending=False).head(10).to_string(index=False))


# --------------------------- DESKTOP GUI -----------------------------

import queue
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from contextlib import redirect_stdout
import io
import os
import sys
import subprocess


# A deterministic, realistic demo dataset so the application can be explored
# immediately without the user having to find or prepare a CSV file.
def create_sample_dataset(rows: int = 650, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-01-01", periods=365, freq="D")
    order_dates = rng.choice(dates, size=rows, replace=True)
    regions = rng.choice(["North", "South", "East", "West", "Central"], rows,
                         p=[.23, .20, .18, .21, .18])
    categories = rng.choice(["Electronics", "Home & Kitchen", "Fashion", "Beauty", "Sports"],
                            rows, p=[.24, .22, .20, .19, .15])
    channels = rng.choice(["Online", "Retail Store", "Marketplace"], rows, p=[.52, .30, .18])
    segments = rng.choice(["Consumer", "Corporate", "Small Business"], rows, p=[.58, .27, .15])
    products = {"Electronics": 420, "Home & Kitchen": 145, "Fashion": 78,
                "Beauty": 52, "Sports": 110}
    base = np.array([products[c] for c in categories], dtype=float)
    units = rng.integers(1, 8, rows)
    discount = np.clip(rng.normal(.12, .08, rows), 0, .45)
    seasonal = 1 + .12 * np.sin(2 * np.pi * pd.DatetimeIndex(order_dates).dayofyear / 365)
    sales = base * units * (1 - discount) * seasonal * rng.normal(1, .16, rows)
    sales = np.maximum(sales, 8).round(2)
    profit_margin = rng.normal(.23, .07, rows) - discount * .45
    profit = (sales * profit_margin).round(2)
    shipping_days = np.clip(rng.normal(3.8, 1.5, rows), 1, 12).round().astype(int)
    ratings = np.clip(np.rint(rng.normal(4.1, .75, rows)), 1, 5).astype(int)
    customer_age = np.clip(np.rint(rng.normal(36, 11, rows)), 18, 75).astype(int)
    payment = rng.choice(["Card", "UPI", "Wallet", "Cash on Delivery"], rows,
                         p=[.36, .34, .12, .18])
    df = pd.DataFrame({
        "Order_ID": [f"ORD-{i:05d}" for i in range(1, rows + 1)],
        "Order_Date": pd.to_datetime(order_dates),
        "Region": regions,
        "Category": categories,
        "Sales_Channel": channels,
        "Customer_Segment": segments,
        "Payment_Method": payment,
        "Units_Sold": units,
        "Unit_Price": (sales / units).round(2),
        "Discount": discount.round(3),
        "Sales": sales,
        "Profit": profit,
        "Shipping_Days": shipping_days,
        "Customer_Age": customer_age,
        "Customer_Rating": ratings,
    })
    # Add a few realistic data-quality examples for EDA demonstrations.
    missing_idx = rng.choice(df.index, size=18, replace=False)
    df.loc[missing_idx[:7], "Customer_Rating"] = np.nan
    df.loc[missing_idx[7:13], "Discount"] = np.nan
    df.loc[missing_idx[13:], "Region"] = np.nan
    outlier_idx = rng.choice(df.index, size=3, replace=False)
    df.loc[outlier_idx, "Sales"] *= 5
    df.loc[outlier_idx, "Profit"] *= 4
    # One deliberate duplicate row, clearly useful for demonstrating duplicate checks.
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    return df


class EDAApp:
    """Polished Tkinter desktop interface for the advanced EDA engine."""

    BG = "#F4F6FC"
    WHITE = "#FFFFFF"
    NAVY = "#111827"
    NAVY_SOFT = "#1F2937"
    TEXT = "#172033"
    MUTED = "#718096"
    ACCENT = "#6257E8"
    ACCENT_DARK = "#4F46D8"
    TEAL = "#0F9D8A"
    BORDER = "#E6EAF2"

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("InsightLab | Advanced EDA Studio")
        self.root.geometry("1360x860")
        self.root.minsize(1080, 720)
        self.root.configure(bg=self.BG)
        self.file_path = tk.StringVar()
        self.output_path = tk.StringVar(value=str(Path.cwd() / OUTPUT_DIR))
        self.target_var = tk.StringVar(value="(No target selected)")
        self.status_var = tk.StringVar(value="Ready to explore your data")
        self.row_count = tk.StringVar(value="—")
        self.col_count = tk.StringVar(value="—")
        self.missing_count = tk.StringVar(value="—")
        self.duplicate_count = tk.StringVar(value="—")
        self.df_preview: pd.DataFrame | None = None
        self.events: queue.Queue = queue.Queue()
        self.running = False
        self._style()
        self._build_ui()
        self.root.after(120, self._poll_events)

    def _style(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("TFrame", background=self.BG)
        style.configure("Card.TFrame", background=self.WHITE)
        style.configure("Sidebar.TFrame", background=self.NAVY)
        style.configure("TLabel", background=self.BG, foreground=self.TEXT,
                        font=("Segoe UI", 10))
        style.configure("Hero.TLabel", background=self.NAVY, foreground="white",
                        font=("Segoe UI", 23, "bold"))
        style.configure("HeroSub.TLabel", background=self.NAVY, foreground="#B8C2D6",
                        font=("Segoe UI", 10))
        style.configure("Section.TLabel", background=self.WHITE, foreground=self.TEXT,
                        font=("Segoe UI", 12, "bold"))
        style.configure("Muted.TLabel", background=self.WHITE, foreground=self.MUTED,
                        font=("Segoe UI", 9))
        style.configure("SideTitle.TLabel", background=self.NAVY, foreground="#A5B4FC",
                        font=("Segoe UI", 9, "bold"))
        style.configure("SideText.TLabel", background=self.NAVY, foreground="#E5E7EB",
                        font=("Segoe UI", 9))
        style.configure("MetricLabel.TLabel", background=self.WHITE, foreground=self.MUTED,
                        font=("Segoe UI", 9, "bold"))
        style.configure("MetricValue.TLabel", background=self.WHITE, foreground=self.TEXT,
                        font=("Segoe UI", 23, "bold"))
        style.configure("Accent.TButton", background=self.ACCENT, foreground="white",
                        font=("Segoe UI", 10, "bold"), padding=(12, 11), borderwidth=0)
        style.map("Accent.TButton", background=[("active", self.ACCENT_DARK),
                                                  ("disabled", "#A5A3D8")])
        style.configure("Demo.TButton", background="#293449", foreground="white",
                        font=("Segoe UI", 9, "bold"), padding=(10, 9), borderwidth=0)
        style.map("Demo.TButton", background=[("active", "#394761")])
        style.configure("TButton", font=("Segoe UI", 9), padding=(9, 7))
        style.configure("TEntry", padding=7, fieldbackground="#F8FAFC")
        style.configure("TCombobox", padding=6)
        style.configure("Treeview", rowheight=29, font=("Segoe UI", 9),
                        background="white", fieldbackground="white", borderwidth=0)
        style.configure("Treeview.Heading", font=("Segoe UI", 9, "bold"),
                        background="#EEF1F8", foreground="#344054", padding=8)
        style.map("Treeview", background=[("selected", "#E8E7FF")],
                  foreground=[("selected", self.TEXT)])
        style.configure("TNotebook", background=self.WHITE, borderwidth=0)
        style.configure("TNotebook.Tab", padding=(15, 9), font=("Segoe UI", 9, "bold"))
        style.map("TNotebook.Tab", background=[("selected", self.WHITE), ("!selected", "#EEF1F8")],
                  foreground=[("selected", self.ACCENT), ("!selected", self.MUTED)])
        style.configure("Horizontal.TProgressbar", troughcolor="#E9ECF5",
                        background=self.ACCENT, thickness=8)

    def _build_ui(self):
        # Header / hero banner
        hero = tk.Frame(self.root, bg=self.NAVY, height=112)
        hero.pack(fill="x")
        hero.pack_propagate(False)
        hero_inner = tk.Frame(hero, bg=self.NAVY)
        hero_inner.pack(fill="both", expand=True, padx=28, pady=18)
        title_box = tk.Frame(hero_inner, bg=self.NAVY)
        title_box.pack(side="left", anchor="w")
        ttk.Label(title_box, text="InsightLab", style="Hero.TLabel").pack(anchor="w")
        ttk.Label(title_box, text="ADVANCED EXPLORATORY DATA ANALYSIS STUDIO",
                  style="HeroSub.TLabel").pack(anchor="w", pady=(3, 0))
        badge = tk.Label(hero_inner, text="  DATA  •  DISCOVER  •  DECIDE  ",
                         bg="#293449", fg="#DDE3FF", font=("Segoe UI", 9, "bold"),
                         padx=12, pady=8)
        badge.pack(side="right", anchor="center")

        content = tk.Frame(self.root, bg=self.BG)
        content.pack(fill="both", expand=True, padx=20, pady=18)

        # Dark left control rail
        sidebar = ttk.Frame(content, style="Sidebar.TFrame", padding=(17, 18))
        sidebar.pack(side="left", fill="y", padx=(0, 16))
        sidebar.configure(width=285)
        sidebar.pack_propagate(False)
        ttk.Label(sidebar, text="WORKSPACE", style="SideTitle.TLabel").pack(anchor="w", pady=(2, 12))

        ttk.Label(sidebar, text="Dataset source", style="SideText.TLabel").pack(anchor="w")
        file_row = tk.Frame(sidebar, bg=self.NAVY)
        file_row.pack(fill="x", pady=(6, 5))
        self.file_entry = ttk.Entry(file_row, textvariable=self.file_path)
        self.file_entry.pack(fill="x", expand=True)
        ttk.Button(sidebar, text="Browse CSV file", command=self._browse_file).pack(fill="x", pady=(4, 7))
        ttk.Button(sidebar, text="✦  Load sample dataset", style="Demo.TButton",
                   command=self._load_sample).pack(fill="x", pady=(0, 18))

        ttk.Label(sidebar, text="ANALYSIS SETTINGS", style="SideTitle.TLabel").pack(anchor="w", pady=(0, 8))
        ttk.Label(sidebar, text="Target variable (optional)", style="SideText.TLabel").pack(anchor="w")
        self.target_combo = ttk.Combobox(sidebar, textvariable=self.target_var,
                                         state="readonly", values=["(No target selected)"])
        self.target_combo.pack(fill="x", pady=(6, 14))
        ttk.Label(sidebar, text="Save results to", style="SideText.TLabel").pack(anchor="w")
        ttk.Entry(sidebar, textvariable=self.output_path).pack(fill="x", pady=(6, 5))
        ttk.Button(sidebar, text="Choose output folder", command=self._browse_output).pack(fill="x", pady=(0, 17))

        self.run_button = ttk.Button(sidebar, text="▶  RUN FULL EDA", style="Accent.TButton",
                                     command=self._run)
        self.run_button.pack(fill="x", pady=(0, 8))
        self.progress = ttk.Progressbar(sidebar, mode="indeterminate")
        self.progress.pack(fill="x", pady=(2, 8))
        ttk.Label(sidebar, textvariable=self.status_var, style="SideText.TLabel",
                  wraplength=245).pack(anchor="w", pady=(0, 16))

        divider = tk.Frame(sidebar, bg="#344054", height=1)
        divider.pack(fill="x", pady=(0, 13))
        ttk.Label(sidebar, text="WHAT YOU GET", style="SideTitle.TLabel").pack(anchor="w", pady=(0, 7))
        for item in ["✓  Data quality checks", "✓  Statistical summaries",
                     "✓  Correlation & trend analysis", "✓  Hypothesis testing",
                     "✓  Exportable charts & reports"]:
            ttk.Label(sidebar, text=item, style="SideText.TLabel").pack(anchor="w", pady=3)
        ttk.Button(sidebar, text="Open results folder", command=self._open_output).pack(side="bottom", fill="x", pady=(15, 0))

        # Main dashboard area
        main = tk.Frame(content, bg=self.BG)
        main.pack(side="left", fill="both", expand=True)
        top_line = tk.Frame(main, bg=self.BG)
        top_line.pack(fill="x", pady=(0, 12))
        tk.Label(top_line, text="Dataset overview", bg=self.BG, fg=self.TEXT,
                 font=("Segoe UI", 16, "bold")).pack(side="left")
        tk.Label(top_line, text="Live snapshot • updates when a dataset is loaded",
                 bg=self.BG, fg=self.MUTED, font=("Segoe UI", 9)).pack(side="right", anchor="s")

        metrics = tk.Frame(main, bg=self.BG)
        metrics.pack(fill="x", pady=(0, 14))
        metric_specs = [
            ("TOTAL RECORDS", self.row_count, "▤", "#6257E8"),
            ("VARIABLES", self.col_count, "▦", "#0F9D8A"),
            ("MISSING CELLS", self.missing_count, "◌", "#D97706"),
            ("DUPLICATE ROWS", self.duplicate_count, "⧉", "#DB5275"),
        ]
        for i, (label, variable, icon, accent) in enumerate(metric_specs):
            card = tk.Frame(metrics, bg=self.WHITE, highlightbackground=self.BORDER,
                            highlightthickness=1, padx=15, pady=12)
            card.grid(row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 9, 0))
            tk.Label(card, text=icon, bg=self.WHITE, fg=accent,
                     font=("Segoe UI", 18, "bold")).pack(anchor="w")
            tk.Label(card, text=label, bg=self.WHITE, fg=self.MUTED,
                     font=("Segoe UI", 8, "bold")).pack(anchor="w", pady=(5, 0))
            tk.Label(card, textvariable=variable, bg=self.WHITE, fg=self.TEXT,
                     font=("Segoe UI", 22, "bold")).pack(anchor="w", pady=(2, 0))
            metrics.columnconfigure(i, weight=1)

        panel = tk.Frame(main, bg=self.WHITE, highlightbackground=self.BORDER, highlightthickness=1)
        panel.pack(fill="both", expand=True)
        panel_top = tk.Frame(panel, bg=self.WHITE)
        panel_top.pack(fill="x", padx=16, pady=(13, 5))
        tk.Label(panel_top, text="Explore your dataset", bg=self.WHITE, fg=self.TEXT,
                 font=("Segoe UI", 12, "bold")).pack(side="left")
        tk.Label(panel_top, text="Preview  •  Visuals  •  Run log", bg=self.WHITE, fg=self.MUTED,
                 font=("Segoe UI", 9)).pack(side="right")

        self.tabs = ttk.Notebook(panel)
        self.tabs.pack(fill="both", expand=True, padx=12, pady=(5, 12))
        self.preview_tab = tk.Frame(self.tabs, bg=self.WHITE)
        self.visual_tab = tk.Frame(self.tabs, bg=self.WHITE)
        self.activity_tab = tk.Frame(self.tabs, bg=self.WHITE)
        self.tabs.add(self.preview_tab, text="  Data preview  ")
        self.tabs.add(self.visual_tab, text="  Quick visual  ")
        self.tabs.add(self.activity_tab, text="  Activity log  ")
        self._build_preview_tab()
        self._build_visual_tab()
        self._build_activity_tab()
        self._log("Welcome to InsightLab. Load the sample dataset to explore the application immediately.")

    def _build_preview_tab(self):
        top = tk.Frame(self.preview_tab, bg=self.WHITE)
        top.pack(fill="x", padx=10, pady=(10, 7))
        self.preview_info = tk.StringVar(value="No dataset loaded yet")
        tk.Label(top, textvariable=self.preview_info, bg=self.WHITE, fg=self.MUTED,
                 font=("Segoe UI", 9)).pack(side="left")
        wrap = ttk.Frame(self.preview_tab)
        wrap.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        self.tree = ttk.Treeview(wrap, show="headings")
        yscroll = ttk.Scrollbar(wrap, orient="vertical", command=self.tree.yview)
        xscroll = ttk.Scrollbar(wrap, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=yscroll.set, xscrollcommand=xscroll.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        yscroll.grid(row=0, column=1, sticky="ns")
        xscroll.grid(row=1, column=0, sticky="ew")
        wrap.rowconfigure(0, weight=1)
        wrap.columnconfigure(0, weight=1)

    def _build_visual_tab(self):
        self.chart_host = tk.Frame(self.visual_tab, bg=self.WHITE)
        self.chart_host.pack(fill="both", expand=True, padx=8, pady=8)
        self.chart_hint = tk.Label(self.chart_host,
            text="Your quick dataset visualization will appear here.\nLoad the sample dataset or browse for a CSV file.",
            bg=self.WHITE, fg=self.MUTED, font=("Segoe UI", 11), justify="center")
        self.chart_hint.pack(expand=True)
        self.figure_canvas = None

    def _build_activity_tab(self):
        self.log = tk.Text(self.activity_tab, wrap="word", bg="#111827", fg="#DCE7F5",
                           insertbackground="white", relief="flat", padx=14, pady=12,
                           font=("Consolas", 9), state="disabled")
        self.log.pack(fill="both", expand=True, padx=10, pady=10)

    def _log(self, message: str):
        self.log.configure(state="normal")
        self.log.insert("end", message.rstrip() + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def _update_snapshot(self, frame: pd.DataFrame, full_row_count: int | None = None):
        self.df_preview = frame.copy()
        rows = full_row_count if full_row_count is not None else len(frame)
        self.row_count.set(f"{rows:,}")
        self.col_count.set(f"{len(frame.columns):,}")
        self.missing_count.set(f"{int(frame.isna().sum().sum()):,}" + ("*" if rows > len(frame) else ""))
        self.duplicate_count.set(f"{int(frame.duplicated().sum()):,}" + ("*" if rows > len(frame) else ""))
        cols = ["(No target selected)"] + [str(c) for c in frame.columns]
        self.target_combo.configure(values=cols)
        if self.target_var.get() not in cols:
            self.target_var.set(cols[0])
        self._show_preview(frame)
        self._draw_quick_visual(frame)
        self.preview_info.set(f"Showing up to 100 rows and 14 columns • {rows:,} total records")

    def _show_preview(self, frame: pd.DataFrame):
        self.tree.delete(*self.tree.get_children())
        columns = [str(c) for c in frame.columns[:14]]
        self.tree["columns"] = columns
        for col in columns:
            self.tree.heading(col, text=col)
            self.tree.column(col, width=125, minwidth=85, anchor="w", stretch=True)
        for _, row in frame.iloc[:100].iterrows():
            values = []
            for col in frame.columns[:14]:
                value = row[col]
                try:
                    missing = pd.isna(value)
                except (TypeError, ValueError):
                    missing = False
                values.append("—" if missing else str(value)[:70])
            self.tree.insert("", "end", values=values)

    def _draw_quick_visual(self, frame: pd.DataFrame):
        try:
            from matplotlib.figure import Figure
            from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
            for widget in self.chart_host.winfo_children():
                widget.destroy()
            nums = frame.select_dtypes(include=np.number).columns.tolist()
            cats = frame.select_dtypes(include=["object", "category", "string"]).columns.tolist()
            fig = Figure(figsize=(8.6, 4.5), dpi=100, facecolor="white")
            ax = fig.add_subplot(111)
            if nums:
                col = "Sales" if "Sales" in nums else nums[0]
                vals = pd.to_numeric(frame[col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
                ax.hist(vals, bins=24, edgecolor="white", linewidth=0.8, alpha=0.9)
                ax.set_title(f"Distribution of {col}", loc="left", fontsize=13, fontweight="bold", pad=14)
                ax.set_xlabel(col)
                ax.set_ylabel("Frequency")
                ax.spines[["top", "right"]].set_visible(False)
                ax.grid(axis="y", alpha=.2)
            elif cats:
                col = cats[0]
                counts = frame[col].astype("string").fillna("<Missing>").value_counts().head(12)
                ax.barh(counts.index.astype(str)[::-1], counts.values[::-1])
                ax.set_title(f"Top categories in {col}", loc="left", fontsize=13, fontweight="bold", pad=14)
                ax.set_xlabel("Records")
                ax.spines[["top", "right", "left"]].set_visible(False)
                ax.grid(axis="x", alpha=.2)
            else:
                ax.text(.5, .5, "No suitable columns to plot", ha="center", va="center")
            fig.tight_layout(pad=2)
            self.figure_canvas = FigureCanvasTkAgg(fig, master=self.chart_host)
            self.figure_canvas.draw()
            self.figure_canvas.get_tk_widget().pack(fill="both", expand=True)
        except Exception as exc:
            self._log(f"Chart preview could not be drawn: {exc}")

    def _browse_file(self):
        path = filedialog.askopenfilename(title="Select dataset",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")])
        if not path:
            return
        try:
            preview = pd.read_csv(path, low_memory=False, nrows=500)
            row_count = sum(1 for _ in open(path, "rb")) - 1
            self.file_path.set(path)
            self._update_snapshot(preview, max(row_count, 0))
            self.status_var.set(f"Loaded {Path(path).name}")
            self._log(f"Loaded dataset: {path}")
            self._log(f"Preview loaded: {len(preview):,} rows; {len(preview.columns):,} columns")
            self.tabs.select(self.preview_tab)
        except Exception as exc:
            messagebox.showerror("Could not load dataset", str(exc))

    def _load_sample(self):
        try:
            sample = create_sample_dataset()
            sample_dir = Path.cwd() / "sample_data"
            sample_dir.mkdir(exist_ok=True)
            sample_path = sample_dir / "insightlab_sample_sales.csv"
            sample.to_csv(sample_path, index=False)
            self.file_path.set(str(sample_path.resolve()))
            self._update_snapshot(sample.head(500), len(sample))
            self.status_var.set("Sample dataset loaded — ready to analyze")
            self._log("Loaded built-in sample sales dataset.")
            self._log(f"Saved reusable sample CSV: {sample_path.resolve()}")
            self._log("Demo data includes sales, profit, dates, categories, regions, missing values and a few outliers.")
            self.tabs.select(self.preview_tab)
        except Exception as exc:
            messagebox.showerror("Sample data error", str(exc))

    def _browse_output(self):
        path = filedialog.askdirectory(title="Choose output folder")
        if path:
            self.output_path.set(path)

    def _run(self):
        global TARGET_COLUMN, OUTPUT_DIR
        if self.running:
            return
        path = self.file_path.get().strip()
        if not path or not Path(path).is_file():
            messagebox.showwarning("Dataset required", "Load the sample dataset or browse for a valid CSV first.")
            return
        out = self.output_path.get().strip()
        if not out:
            messagebox.showwarning("Output folder required", "Please choose an output folder.")
            return
        self.running = True
        self.run_button.configure(state="disabled")
        self.progress.start(12)
        self.status_var.set("Analysis is running…")
        self._log("\nStarting full EDA analysis…")
        selected_target = self.target_var.get()
        TARGET_COLUMN = None if selected_target == "(No target selected)" else selected_target
        OUTPUT_DIR = out
        threading.Thread(target=self._worker, args=(path,), daemon=True).start()

    def _worker(self, path: str):
        try:
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                dataset = load_dataset(path)
                run_eda(dataset)
            self.events.put(("success", buffer.getvalue()))
        except Exception as exc:
            self.events.put(("error", f"{type(exc).__name__}: {exc}"))

    def _poll_events(self):
        try:
            while True:
                kind, payload = self.events.get_nowait()
                self.progress.stop()
                self.running = False
                self.run_button.configure(state="normal")
                if kind == "success":
                    self._log(payload)
                    self.status_var.set("Analysis complete — reports and charts are ready")
                    self._log("EDA finished successfully. Open the results folder to view your outputs.")
                    messagebox.showinfo("EDA completed", f"Analysis completed successfully.\n\nResults saved in:\n{OUTPUT_DIR}")
                    self.tabs.select(self.activity_tab)
                else:
                    self.status_var.set("Analysis failed — check the activity log")
                    self._log("ERROR: " + payload)
                    messagebox.showerror("EDA failed", payload)
        except queue.Empty:
            pass
        self.root.after(120, self._poll_events)

    def _open_output(self):
        path = Path(self.output_path.get())
        if not path.exists():
            messagebox.showinfo("Output not created", "Run the analysis first to create the output folder.")
            return
        try:
            if sys.platform.startswith("win"):
                os.startfile(str(path))
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(path)])
            else:
                subprocess.Popen(["xdg-open", str(path)])
        except Exception as exc:
            messagebox.showerror("Could not open folder", str(exc))


def main():
    root = tk.Tk()
    EDAApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
