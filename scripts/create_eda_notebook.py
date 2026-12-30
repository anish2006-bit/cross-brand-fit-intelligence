"""Generate a reproducible EDA Jupyter notebook (notebooks/01_eda_modcloth.ipynb)."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf


def create_notebook(out_path: Path) -> None:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        nbf.v4.new_markdown_cell(
            "# ModCloth Clothing Fit — Exploratory Data Analysis\n\n"
            "Inspects the cleaned UCSD McAuley Lab ModCloth dataset produced by `scripts/run_pipeline.py`.\n"
            "Zero post-purchase leakage features are used in modeling."
        ),
        nbf.v4.new_code_cell(
            "import json\nfrom pathlib import Path\nimport pandas as pd\nimport matplotlib.pyplot as plt\nimport seaborn as sns\n\n"
            "ROOT = Path('..').resolve()\n"
            "df = pd.read_parquet(ROOT / 'data' / 'processed' / 'modcloth_clean.parquet')\n"
            "qa = json.loads((ROOT / 'reports' / 'data_quality_report.json').read_text())\n"
            "print(f'Clean rows: {len(df):,} | Users: {df.user_id.nunique():,} | Items: {df.item_id.nunique():,}')\n"
            "df.head()"
        ),
        nbf.v4.new_code_cell(
            "# Class distribution\n"
            "order = ['small', 'fit', 'large']\n"
            "ax = df['fit'].value_counts().reindex(order).plot(kind='bar', color=['#E07A5F', '#3D405B', '#81B29A'])\n"
            "ax.set_title('Fit Class Distribution')\nplt.show()\n"
            "print(df['fit'].value_counts(normalize=True).reindex(order).round(4))"
        ),
        nbf.v4.new_code_cell(
            "# Missingness and numeric summary\n"
            "num_cols = ['waist_in', 'hips_in', 'bra_size_num', 'height_in', 'shoe_size_us', 'size_num']\n"
            "display((df[num_cols].isna().mean() * 100).round(2).rename('missing_pct'))\n"
            "display(df[num_cols].describe().round(2))"
        ),
        nbf.v4.new_code_cell(
            "# Correlation heatmap\n"
            "plt.figure(figsize=(7, 5))\n"
            "sns.heatmap(df[num_cols + ['fit_label']].corr(), annot=True, fmt='.2f', cmap='coolwarm', center=0)\n"
            "plt.title('Numeric Correlations')\nplt.show()"
        ),
        nbf.v4.new_code_cell(
            "# Category-wise fit distribution\n"
            "ct = pd.crosstab(df['category_clean'], df['fit'], normalize='index').reindex(columns=order, fill_value=0) * 100\n"
            "ct.plot(kind='bar', stacked=True, figsize=(9, 4.5), color=['#E07A5F', '#3D405B', '#81B29A'])\n"
            "plt.ylabel('Percent (%)')\nplt.title('Fit Distribution by Category')\nplt.show()"
        ),
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, out_path)
    print(f"Wrote notebook: {out_path}")


if __name__ == "__main__":
    create_notebook(Path(__file__).resolve().parents[1] / "notebooks" / "01_eda_modcloth.ipynb")
