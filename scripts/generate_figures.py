"""Generate real EDA and model-benchmark visualizations using Matplotlib and Seaborn."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from fit_intel.config import settings


def generate_all_figures(
    clean_parquet: Path | None = None,
    benchmark_json: Path | None = None,
    figures_dir: Path | None = None,
) -> list[str]:
    clean_parquet = clean_parquet or (settings.data_processed_dir / "modcloth_clean.parquet")
    benchmark_json = benchmark_json or (settings.reports_dir / "model_benchmark.json")
    figures_dir = figures_dir or settings.figures_dir
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="muted")

    created: list[str] = []
    if clean_parquet.exists():
        df = pd.read_parquet(clean_parquet)

        # 1. Fit class distribution
        fig, ax = plt.subplots(figsize=(7, 4.5))
        order = ["small", "fit", "large"]
        counts = df["fit"].value_counts().reindex(order, fill_value=0)
        bars = ax.bar(order, counts.values, color=["#E07A5F", "#3D405B", "#81B29A"])
        ax.set_title("ModCloth Fit Class Distribution (Cleaned Dataset)")
        ax.set_ylabel("Number of Records")
        for b, v in zip(bars, counts.values, strict=False):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,}\n({v/len(df)*100:.1f}%)", ha="center", va="bottom", fontsize=9)
        p = figures_dir / "fit_class_distribution.png"
        fig.tight_layout()
        fig.savefig(p, dpi=140)
        plt.close(fig)
        created.append(str(p))

        # 2. Category-wise fit distribution
        ct = pd.crosstab(df["category_clean"], df["fit"], normalize="index").reindex(columns=order, fill_value=0) * 100
        fig, ax = plt.subplots(figsize=(9, 5))
        ct.plot(kind="bar", stacked=True, color=["#E07A5F", "#3D405B", "#81B29A"], ax=ax)
        ax.set_title("Fit Distribution (%) by Apparel Category")
        ax.set_ylabel("Percentage (%)")
        ax.set_xlabel("Category")
        ax.legend(title="Fit", bbox_to_anchor=(1.02, 1), loc="upper left")
        p = figures_dir / "category_fit_distribution.png"
        fig.tight_layout()
        fig.savefig(p, dpi=140)
        plt.close(fig)
        created.append(str(p))

        # 3. Correlation heatmap (numeric body & size features)
        num_cols = ["waist_in", "hips_in", "bra_size_num", "height_in", "shoe_size_us", "size_num", "fit_label"]
        corr = df[num_cols].corr()
        fig, ax = plt.subplots(figsize=(7.5, 6))
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
        ax.set_title("Numeric Feature Correlation Matrix (ModCloth)")
        p = figures_dir / "correlation_heatmap.png"
        fig.tight_layout()
        fig.savefig(p, dpi=140)
        plt.close(fig)
        created.append(str(p))

        # 4. Missingness bar chart
        miss_pct = (df[["waist_in", "hips_in", "bra_size_num", "height_in", "shoe_size_us", "size_num"]].isna().mean() * 100).sort_values(ascending=False)
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        miss_pct.plot(kind="barh", color="#F2CC8F", edgecolor="#3D405B", ax=ax)
        ax.set_title("Missingness (%) in Numeric Measurement Columns")
        ax.set_xlabel("Missing (%)")
        ax.invert_yaxis()
        p = figures_dir / "missingness.png"
        fig.tight_layout()
        fig.savefig(p, dpi=140)
        plt.close(fig)
        created.append(str(p))

    if benchmark_json.exists():
        bench = json.loads(benchmark_json.read_text(encoding="utf-8"))
        rows = [
            {
                "model": m["model"],
                "val_macro_f1": m["val"]["macro_f1"],
                "test_macro_f1": m["test"]["macro_f1"],
                "test_accuracy": m["test"]["accuracy"],
            }
            for m in bench.get("models", [])
        ]
        if rows:
            bdf = pd.DataFrame(rows).sort_values("val_macro_f1", ascending=True)
            fig, ax = plt.subplots(figsize=(8.5, 4.8))
            y = np.arange(len(bdf))
            h = 0.36
            ax.barh(y - h / 2, bdf["val_macro_f1"], h, label="Validation Macro F1", color="#3D405B")
            ax.barh(y + h / 2, bdf["test_macro_f1"], h, label="Test Macro F1", color="#81B29A")
            ax.set_yticks(y)
            ax.set_yticklabels(bdf["model"])
            ax.set_xlabel("Macro F1 Score")
            ax.set_title("Model Benchmark — Unseen Customers (Leak-Free Split)")
            ax.legend()
            p = figures_dir / "model_comparison_macro_f1.png"
            fig.tight_layout()
            fig.savefig(p, dpi=140)
            plt.close(fig)
            created.append(str(p))

        # Best model confusion matrix
        best_name = bench.get("best_model_by_val_macro_f1")
        best_entry = next((m for m in bench.get("models", []) if m["model"] == best_name), None)
        if best_entry:
            cm = np.asarray(best_entry["test"]["confusion_matrix"])
            fig, ax = plt.subplots(figsize=(5.5, 4.5))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["small", "fit", "large"], yticklabels=["small", "fit", "large"], ax=ax)
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            ax.set_title(f"Test Confusion Matrix — {best_name}")
            p = figures_dir / "best_model_confusion_matrix.png"
            fig.tight_layout()
            fig.savefig(p, dpi=140)
            plt.close(fig)
            created.append(str(p))

    return created


if __name__ == "__main__":
    outs = generate_all_figures()
    print(f"Generated {len(outs)} figures:")
    for o in outs:
        print(f" - {o}")
