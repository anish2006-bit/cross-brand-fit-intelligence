"""End-to-end reproducible pipeline runner: preprocess -> train -> NLP/FAISS -> figures."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Keep HuggingFace / Matplotlib caches in the project cache
PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / "models" / "cache" / "huggingface"))
os.environ.setdefault("TORCH_HOME", str(PROJECT_ROOT / "models" / "cache" / "torch"))
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / "models" / "cache" / "matplotlib"))

sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402

from fit_intel.config import settings  # noqa: E402
from fit_intel.data.preprocessing import prepare_and_save_modcloth  # noqa: E402
from fit_intel.models.train import run_benchmark  # noqa: E402
from fit_intel.nlp.review_search import ReviewSearchIndex  # noqa: E402
from scripts.generate_figures import generate_all_figures  # noqa: E402


def main() -> None:
    import truststore
    truststore.inject_into_ssl()
    parser = argparse.ArgumentParser(description="Run full Cross-Brand Fit Intelligence pipeline.")
    parser.add_argument("--skip-sfnet", action="store_true", help="Skip PyTorch SizeFitNet training.")
    parser.add_argument("--skip-dense-nlp", action="store_true", help="Build TF-IDF index only (skip MiniLM/FAISS).")
    parser.add_argument("--max-reviews", type=int, default=8000, help="Max historical reviews to index for retrieval.")
    args = parser.parse_args()

    raw_modcloth = settings.data_raw_dir / "modcloth_final_data.json.gz"
    if not raw_modcloth.exists():
        raise FileNotFoundError(f"Missing raw ModCloth dataset at {raw_modcloth}. Run scripts/download_data.py first.")

    print("=== STEP 1: Leakage-free Preprocessing & Validation ===")
    qa = prepare_and_save_modcloth(
        raw_path=raw_modcloth,
        processed_dir=settings.data_processed_dir,
        reports_dir=settings.reports_dir,
        seed=settings.random_seed,
    )
    print(json.dumps({k: qa[k] for k in ["raw_rows", "clean_rows", "duplicates_removed", "unique_users", "unique_items", "class_distribution"]}, indent=2))

    print("\n=== STEP 2: Model Training & Benchmarking (Unseen Customers) ===")
    summary = run_benchmark(
        parquet_path=settings.data_processed_dir / "modcloth_clean.parquet",
        artifacts_dir=settings.artifacts_dir,
        reports_dir=settings.reports_dir,
        seed=settings.random_seed,
        run_sfnet=not args.skip_sfnet,
    )
    print(f"Best model (val macro_f1): {summary['best_model_by_val_macro_f1']}")

    print("\n=== STEP 3: NLP & FAISS Review Retrieval Index ===")
    reviews_df = pd.read_parquet(settings.data_processed_dir / "modcloth_reviews.parquet")
    idx = ReviewSearchIndex(settings.faiss_dir)
    nlp_rep = idx.build(
        reviews_df=reviews_df,
        max_reviews=args.max_reviews,
        use_sentence_transformers=settings.enable_sentence_transformers and not args.skip_dense_nlp,
        embedding_model_name=settings.embedding_model_name,
        seed=settings.random_seed,
    )
    print(json.dumps(nlp_rep, indent=2))

    print("\n=== STEP 4: Generate EDA & Benchmark Figures ===")
    figs = generate_all_figures()
    print(f"Generated {len(figs)} figures in {settings.figures_dir}")
    print("\n=== PIPELINE COMPLETE ===")


if __name__ == "__main__":
    main()
