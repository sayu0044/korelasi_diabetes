import argparse
import os
import sys

import matplotlib
import pandas as pd
import seaborn as sns

REQUIRED_COLUMNS = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
    "Outcome",
]

CLINICAL_ZERO_AS_NAN_COLUMNS = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
]

PREDICTOR_COLUMNS = [col for col in REQUIRED_COLUMNS if col != "Outcome"]


def load_data(path):
    """Load dataset and validate required columns."""
    df = pd.read_csv(path)
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        missing_str = ", ".join(missing)
        raise ValueError(
            f"Kolom wajib tidak ditemukan: {missing_str}. "
            f"Kolom tersedia: {', '.join(df.columns)}"
        )
    return df


def prepare_eda_dataframe(df):
    """Create EDA dataframe with clinical zeros converted to NaN."""
    df_eda = df.copy()
    for col in CLINICAL_ZERO_AS_NAN_COLUMNS:
        df_eda[col] = df_eda[col].replace(0, pd.NA)
    return df_eda


def _format_mean_sd(series):
    mean_val = series.mean()
    std_val = series.std()
    return f"{mean_val:.2f} +/- {std_val:.2f}"


def print_summary_table(df_raw, df_eda):
    """Print concise EDA summary table to terminal."""
    outcome_counts = df_raw["Outcome"].value_counts()
    outcome_0 = int(outcome_counts.get(0, 0))
    outcome_1 = int(outcome_counts.get(1, 0))

    rows = [
        ("Number of cases", f"{len(df_raw)}"),
        ("Outcome (0:1)", f"{outcome_0}:{outcome_1}"),
        ("Mean Age (years)", _format_mean_sd(df_eda["Age"])),
        ("Mean BMI", _format_mean_sd(df_eda["BMI"])),
        ("Mean Glucose", _format_mean_sd(df_eda["Glucose"])),
        ("Mean BloodPressure", _format_mean_sd(df_eda["BloodPressure"])),
        ("Mean SkinThickness", _format_mean_sd(df_eda["SkinThickness"])),
        ("Mean Insulin", _format_mean_sd(df_eda["Insulin"])),
        (
            "Mean DiabetesPedigreeFunction",
            _format_mean_sd(df_eda["DiabetesPedigreeFunction"]),
        ),
        ("Mean Pregnancies", _format_mean_sd(df_eda["Pregnancies"])),
    ]

    left_width = max(len("Variables"), max(len(left) for left, _ in rows))
    right_width = max(
        len("Absolute or mean values +/- SD"), max(len(right) for _, right in rows)
    )
    sep = f"+-{'-' * left_width}-+-{'-' * right_width}-+"

    print(sep)
    print(
        f"| {'Variables'.ljust(left_width)} | "
        f"{'Absolute or mean values +/- SD'.ljust(right_width)} |"
    )
    print(sep)
    for left, right in rows:
        print(f"| {left.ljust(left_width)} | {right.ljust(right_width)} |")
    print(sep)
    print(
        "Catatan: Untuk statistik klinis (Glucose, BloodPressure, SkinThickness, "
        "Insulin, BMI), nilai 0 diperlakukan sebagai NaN."
    )


def create_histograms(df_eda, output_dir):
    """Create and save histogram grid for predictor features."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()

    for idx, col in enumerate(PREDICTOR_COLUMNS):
        ax = axes[idx]
        sns.histplot(df_eda[col].dropna(), bins=20, kde=False, ax=ax, color="#1f77b4")
        ax.set_title(col)
        ax.set_xlabel(col)
        ax.set_ylabel("Count")

    fig.suptitle("Histogram of Predictor Features", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    output_path = os.path.join(output_dir, "histogram_grid.png")
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    return fig


def create_boxplot(df_eda, output_dir):
    """Create and save boxplot for predictor features."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 6))
    long_df = df_eda[PREDICTOR_COLUMNS].melt(var_name="Feature", value_name="Value")
    sns.boxplot(data=long_df, x="Value", y="Feature", ax=ax, color="#87b4e0")
    ax.set_title("Boxplot of Predictor Features")
    ax.set_xlabel("Value")
    ax.set_ylabel("Feature")
    fig.tight_layout()

    output_path = os.path.join(output_dir, "boxplot_features.png")
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    return fig


def create_scatter_matrix(df_eda, output_dir):
    """Create and save scatter matrix (pairplot) by Outcome."""
    scatter_cols = ["Glucose", "BMI", "Age", "Insulin"]
    pair_df = df_eda[scatter_cols + ["Outcome"]].dropna().copy()
    pair_df["Outcome"] = pair_df["Outcome"].map({0: "Non-Diabetes", 1: "Diabetes"})

    grid = sns.pairplot(
        pair_df,
        vars=scatter_cols,
        hue="Outcome",
        diag_kind="hist",
        corner=False,
        plot_kws={"alpha": 0.7, "s": 30},
    )
    grid.fig.suptitle("Scatter Matrix of Selected Features by Outcome", y=1.02)

    output_path = os.path.join(output_dir, "scatter_matrix_outcome.png")
    grid.fig.savefig(output_path, dpi=300, bbox_inches="tight")
    return grid.fig


def main():
    parser = argparse.ArgumentParser(
        description="Eksplorasi data dan visualisasi untuk dataset diabetes."
    )
    parser.add_argument(
        "--input",
        default="diabetes.csv",
        help="Path file input CSV (default: diabetes.csv)",
    )
    parser.add_argument(
        "--output-dir",
        default="output",
        help="Folder output untuk menyimpan visualisasi (default: output)",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Jangan tampilkan plot, hanya simpan ke file PNG.",
    )
    args = parser.parse_args()

    if args.no_show:
        matplotlib.use("Agg")

    try:
        df_raw = load_data(args.input)
    except FileNotFoundError:
        print(f"Error: File tidak ditemukan: {args.input}", file=sys.stderr)
        sys.exit(1)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    except Exception as exc:  # pragma: no cover
        print(f"Error saat membaca data: {exc}", file=sys.stderr)
        sys.exit(1)

    os.makedirs(args.output_dir, exist_ok=True)
    df_eda = prepare_eda_dataframe(df_raw)

    print_summary_table(df_raw, df_eda)
    fig_hist = create_histograms(df_eda, args.output_dir)
    fig_box = create_boxplot(df_eda, args.output_dir)
    fig_scatter = create_scatter_matrix(df_eda, args.output_dir)

    if args.no_show:
        import matplotlib.pyplot as plt

        plt.close(fig_hist)
        plt.close(fig_box)
        plt.close(fig_scatter)
    else:
        import matplotlib.pyplot as plt

        plt.show()

    print(f"\nVisualisasi berhasil disimpan di folder: {args.output_dir}")
    print("- histogram_grid.png")
    print("- boxplot_features.png")
    print("- scatter_matrix_outcome.png")


if __name__ == "__main__":
    main()
