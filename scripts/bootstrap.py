"""Build CPU serving artifacts from pinned ModCloth data."""

import pandas as pd
import truststore

from fit_intel.config import settings as cfg
from fit_intel.data.preprocessing import prepare_and_save_modcloth
from fit_intel.models.train import run_benchmark
from fit_intel.nlp.review_search import ReviewSearchIndex
from scripts.download_data import DATASET_SOURCES, download_file, sha256_file

if __name__ == "__main__":
    truststore.inject_into_ssl()
    source = DATASET_SOURCES["modcloth"]
    raw = download_file(source["url"], cfg.data_raw_dir / source["filename"])
    if sha256_file(raw) != "fff2a84a667bcf015b4cbe3baad7614476e43f5e58e1eb089403da3f551c8fcb":
        raise ValueError("Unexpected ModCloth checksum")
    prepare_and_save_modcloth(raw, cfg.data_processed_dir, cfg.reports_dir)
    run_benchmark(
        cfg.data_processed_dir / "modcloth_clean.parquet",
        cfg.artifacts_dir,
        cfg.reports_dir,
        compact=True,
    )
    ReviewSearchIndex(cfg.faiss_dir).build(
        pd.read_parquet(cfg.data_processed_dir / "modcloth_reviews.parquet"),
        max_reviews=8000,
        use_sentence_transformers=False,
    )
