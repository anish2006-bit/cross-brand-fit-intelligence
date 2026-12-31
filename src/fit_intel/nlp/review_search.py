"""NLP aspect analysis, TF-IDF baseline, and FAISS semantic review retrieval."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

FIT_ASPECT_KEYWORDS: dict[str, list[str]] = {
    "tightness": [
        "tight",
        "snug",
        "small",
        "narrow",
        "squeeze",
        "pinch",
        "constrict",
        "too tight",
        "runs small",
    ],
    "looseness": [
        "loose",
        "baggy",
        "large",
        "big",
        "roomy",
        "oversized",
        "gaping",
        "too big",
        "runs large",
        "wide",
    ],
    "comfort": [
        "comfortable",
        "comfy",
        "soft",
        "flattering",
        "perfect",
        "great fit",
        "love",
        "cozy",
        "itchy",
        "scratchy",
    ],
    "fabric": [
        "fabric",
        "material",
        "stretch",
        "stretchy",
        "thin",
        "thick",
        "cotton",
        "polyester",
        "sheer",
        "stiff",
    ],
    "inconsistency": [
        "size up",
        "size down",
        "inconsistent",
        "weird fit",
        "odd fit",
        "between sizes",
        "short",
        "long",
    ],
}


def clean_review_text(text: str) -> str:
    s = str(text or "").lower()
    s = re.sub(r"https?://\S+|www\.\S+", " ", s)
    s = re.sub(r"[^a-z0-9\s'-]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def extract_fit_aspects(text: str) -> dict[str, list[str]]:
    cleaned = clean_review_text(text)
    found: dict[str, list[str]] = {}
    for aspect, keywords in FIT_ASPECT_KEYWORDS.items():
        hits = [kw for kw in keywords if kw in cleaned]
        if hits:
            found[aspect] = hits
    return found


def summarize_aspects(texts: list[str] | pd.Series) -> dict[str, int]:
    counts = {k: 0 for k in FIT_ASPECT_KEYWORDS}
    for t in texts:
        cleaned = clean_review_text(t)
        for aspect, keywords in FIT_ASPECT_KEYWORDS.items():
            if any(kw in cleaned for kw in keywords):
                counts[aspect] += 1
    return counts


class ReviewSearchIndex:
    """Persisted TF-IDF baseline + optional Sentence-Transformers/FAISS semantic search."""

    def __init__(self, faiss_dir: Path) -> None:
        self.faiss_dir = faiss_dir
        self.vectorizer: TfidfVectorizer | None = None
        self.tfidf_matrix: Any = None
        self.metadata_df: pd.DataFrame | None = None
        self.faiss_index: Any = None
        self.dense_embeddings: np.ndarray | None = None
        self.embedding_model_name: str | None = None
        self.recommended_dense_backend: str = "numpy_cosine"
        self._st_model: Any = None

    def build(
        self,
        reviews_df: pd.DataFrame,
        max_reviews: int = 10000,
        use_sentence_transformers: bool = True,
        embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        seed: int = 42,
    ) -> dict[str, Any]:
        """Build TF-IDF index and (if available) normalized MiniLM + FAISS index."""
        self.faiss_dir.mkdir(parents=True, exist_ok=True)
        # Prefer historical reviews (train split) to avoid leaking test/val target reviews
        if "split" in reviews_df.columns:
            hist_df = reviews_df.loc[reviews_df["split"] == "train"].copy()
            if len(hist_df) == 0:
                raise ValueError("Training split required")
        else:
            raise ValueError("Training split required")

        hist_df = hist_df.loc[hist_df["review_text_clean"].str.len() >= 15].copy()
        if len(hist_df) > max_reviews:
            hist_df = hist_df.sample(n=max_reviews, random_state=seed)
        hist_df = hist_df.reset_index(drop=True)
        hist_df["cleaned_text"] = hist_df["review_text_clean"].map(clean_review_text)
        hist_df = hist_df.loc[hist_df["cleaned_text"].str.len() >= 10].reset_index(drop=True)

        self.faiss_index = self.dense_embeddings = self._st_model = self.embedding_model_name = None
        (self.faiss_dir / "index_report.json").unlink(missing_ok=True)
        # Save metadata (excluding user_id for privacy minimization)
        meta_cols = [
            c
            for c in [
                "item_id",
                "category_clean",
                "size_num",
                "fit",
                "review_text_clean",
                "cleaned_text",
            ]
            if c in hist_df.columns
        ]
        self.metadata_df = hist_df[meta_cols].copy()
        self.metadata_df.to_parquet(self.faiss_dir / "review_metadata.parquet", index=False)

        # 1. TF-IDF baseline (use min_df=1 on tiny corpora so unit tests/small slices keep vocabulary)
        t0 = time.perf_counter()
        min_df = 2 if len(self.metadata_df) >= 20 else 1
        self.vectorizer = TfidfVectorizer(
            max_features=12000, ngram_range=(1, 2), stop_words="english", min_df=min_df
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(self.metadata_df["cleaned_text"].tolist())
        tfidf_build_s = time.perf_counter() - t0
        joblib.dump(self.vectorizer, self.faiss_dir / "tfidf_vectorizer.joblib")
        joblib.dump(self.tfidf_matrix, self.faiss_dir / "tfidf_matrix.joblib")

        report: dict[str, Any] = {
            "num_reviews_indexed": int(len(self.metadata_df)),
            "tfidf_vocab_size": int(len(self.vectorizer.vocabulary_)),
            "tfidf_build_time_s": round(tfidf_build_s, 3),
            "dense_enabled": False,
            "faiss_enabled": False,
            "source_split_policy": "train_split_only_no_test_leakage",
        }

        # 2. Optional Sentence-Transformers + FAISS
        if use_sentence_transformers:
            try:
                import faiss
                from sentence_transformers import SentenceTransformer

                t1 = time.perf_counter()
                model = SentenceTransformer(embedding_model_name, device="cpu")
                texts = self.metadata_df["review_text_clean"].tolist()
                emb = model.encode(
                    texts,
                    batch_size=128,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                ).astype(np.float32)
                np.save(self.faiss_dir / "dense_embeddings.npy", emb)

                index = faiss.IndexFlatIP(emb.shape[1])
                index.add(emb)
                faiss.write_index(index, str(self.faiss_dir / "reviews.faiss"))

                self.dense_embeddings = emb
                self.faiss_index = index
                self.embedding_model_name = embedding_model_name
                dense_build_s = time.perf_counter() - t1

                # Benchmark FAISS vs direct numpy cosine similarity
                q_vec = emb[:50]
                t_f0 = time.perf_counter()
                scores, _ = index.search(q_vec, min(10, len(emb)))
                faiss_ms = (time.perf_counter() - t_f0) * 1000 / len(q_vec)

                t_n0 = time.perf_counter()
                direct = q_vec @ emb.T
                top = np.sort(
                    np.partition(direct, -scores.shape[1], axis=1)[:, -scores.shape[1] :], axis=1
                )[:, ::-1]
                numpy_ms = (time.perf_counter() - t_n0) * 1000 / len(q_vec)

                np.testing.assert_allclose(scores, top, atol=1e-5)
                recommended_backend = "numpy_cosine" if numpy_ms <= faiss_ms else "faiss"
                self.recommended_dense_backend = recommended_backend
                report.update(
                    {
                        "dense_enabled": True,
                        "faiss_enabled": True,
                        "embedding_model": embedding_model_name,
                        "embedding_dim": int(emb.shape[1]),
                        "dense_build_time_s": round(dense_build_s, 3),
                        "faiss_avg_query_ms": round(faiss_ms, 4),
                        "numpy_cosine_avg_query_ms": round(numpy_ms, 4),
                        "recommended_dense_backend": recommended_backend,
                    }
                )
            except Exception as exc:
                report["dense_error"] = type(exc).__name__

        (self.faiss_dir / "index_report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        return report

    def load(self) -> bool:
        meta_path = self.faiss_dir / "review_metadata.parquet"
        vec_path = self.faiss_dir / "tfidf_vectorizer.joblib"
        mat_path = self.faiss_dir / "tfidf_matrix.joblib"
        if not (meta_path.exists() and vec_path.exists() and mat_path.exists()):
            return False

        self.metadata_df = pd.read_parquet(meta_path)
        self.vectorizer = joblib.load(vec_path)
        self.tfidf_matrix = joblib.load(mat_path)

        report_path = self.faiss_dir / "index_report.json"
        if report_path.exists():
            rep = json.loads(report_path.read_text(encoding="utf-8"))
            self.embedding_model_name = rep.get("embedding_model")
            self.recommended_dense_backend = rep.get("recommended_dense_backend") or (
                "numpy_cosine"
                if (
                    rep.get("numpy_cosine_avg_query_ms") is not None
                    and rep.get("faiss_avg_query_ms") is not None
                    and rep["numpy_cosine_avg_query_ms"] <= rep["faiss_avg_query_ms"]
                )
                else "faiss"
            )

        emb_path = self.faiss_dir / "dense_embeddings.npy"
        if self.embedding_model_name and emb_path.exists():
            try:
                self.dense_embeddings = np.load(emb_path)
            except Exception:
                self.dense_embeddings = None
        # Only eagerly load FAISS if the benchmark selected it (or lazily on method='faiss').
        faiss_path = self.faiss_dir / "reviews.faiss"
        if (
            self.embedding_model_name
            and faiss_path.exists()
            and self.recommended_dense_backend == "faiss"
        ):
            self._ensure_faiss_index()
        return True

    def _ensure_faiss_index(self) -> bool:
        if self.faiss_index is not None:
            return True
        faiss_path = self.faiss_dir / "reviews.faiss"
        if not (self.embedding_model_name and faiss_path.exists()):
            return False
        try:
            import faiss

            self.faiss_index = faiss.read_index(str(faiss_path))
            return True
        except Exception:
            self.faiss_index = None
            return False

    def search(
        self,
        query: str,
        top_k: int = 5,
        method: str = "auto",
        item_id: str | None = None,
        category: str | None = None,
    ) -> dict[str, Any]:
        if self.metadata_df is None or self.vectorizer is None or self.tfidf_matrix is None:
            if not self.load():
                return {
                    "method_used": "none",
                    "results": [],
                    "query_ms": 0.0,
                    "warning": "Review index not built yet.",
                }

        assert (
            self.metadata_df is not None
            and self.vectorizer is not None
            and self.tfidf_matrix is not None
        )
        cleaned_q = clean_review_text(query)
        if not cleaned_q:
            return {
                "method_used": "none",
                "results": [],
                "query_ms": 0.0,
                "warning": "Empty query.",
            }

        # Optional filtering mask
        mask = np.ones(len(self.metadata_df), dtype=bool)
        if item_id:
            mask &= (self.metadata_df["item_id"].astype(str) == str(item_id)).values
        if category and category != "all":
            mask &= (self.metadata_df["category_clean"].astype(str) == category.lower()).values
        valid_indices = np.where(mask)[0]
        if len(valid_indices) == 0:
            return {
                "method_used": "none",
                "results": [],
                "query_ms": 0.0,
                "warning": "No reviews match filters.",
            }

        t0 = time.perf_counter()
        has_dense_vectors = (
            self.dense_embeddings is not None and self.embedding_model_name is not None
        )
        has_faiss_file = (self.faiss_dir / "reviews.faiss").exists()
        use_dense = (
            method in {"faiss", "auto"}
            and self.embedding_model_name is not None
            and (has_dense_vectors or has_faiss_file)
        )
        method_used = "tfidf_cosine"
        warning = (
            "Dense index unavailable, using TF-IDF."
            if method == "faiss" and not use_dense
            else None
        )

        if use_dense:
            try:
                from sentence_transformers import SentenceTransformer

                if self._st_model is None:
                    self._st_model = SentenceTransformer(self.embedding_model_name, device="cpu")
                q_emb = self._st_model.encode(
                    [query], convert_to_numpy=True, normalize_embeddings=True
                ).astype(np.float32)

                unfiltered = len(valid_indices) == len(self.metadata_df)
                prefer_faiss = (method == "faiss") or (
                    method == "auto" and self.recommended_dense_backend == "faiss"
                )
                if unfiltered and prefer_faiss and self._ensure_faiss_index():
                    scores, idxs = self.faiss_index.search(q_emb, min(top_k, len(self.metadata_df)))
                    top_indices = idxs[0]
                    top_scores = scores[0]
                    method_used = "faiss_minilm"
                elif has_dense_vectors:
                    assert self.dense_embeddings is not None
                    sub_emb = (
                        self.dense_embeddings
                        if unfiltered
                        else self.dense_embeddings[valid_indices]
                    )
                    sims = (q_emb @ sub_emb.T).ravel()
                    k = min(top_k, len(sims))
                    part = np.argpartition(sims, -k)[-k:]
                    order = part[np.argsort(sims[part])[::-1]]
                    top_indices = order if unfiltered else valid_indices[order]
                    top_scores = sims[order]
                    method_used = (
                        "minilm_numpy_cosine" if unfiltered else "minilm_cosine_filtered"
                    )
                else:
                    raise RuntimeError("Dense embeddings unavailable")
            except Exception:
                warning = "Encoder unavailable, using TF-IDF."
                use_dense = False

        if not use_dense:
            q_vec = self.vectorizer.transform([cleaned_q])
            sub_mat = self.tfidf_matrix[valid_indices]
            sims = cosine_similarity(q_vec, sub_mat).ravel()
            order = np.argsort(sims)[::-1][:top_k]
            top_indices = valid_indices[order]
            top_scores = sims[order]
            method_used = "tfidf_cosine"

        query_ms = (time.perf_counter() - t0) * 1000
        results = []
        for idx, score in zip(top_indices, top_scores, strict=False):
            if score <= 0:
                continue
            row = self.metadata_df.iloc[int(idx)]
            txt = str(row["review_text_clean"])
            results.append(
                {
                    "item_id": str(row["item_id"]),
                    "category": str(row.get("category_clean", "unknown")),
                    "size_num": None
                    if pd.isna(row.get("size_num"))
                    else float(row.get("size_num")),
                    "historical_fit_label": str(row.get("fit", "unknown")),
                    "review_text": txt,
                    "similarity_score": round(float(score), 4),
                    "detected_aspects": extract_fit_aspects(txt),
                }
            )

        out: dict[str, Any] = {
            "query": query,
            "method_used": method_used,
            "query_ms": round(query_ms, 3),
            "results": results,
        }
        if warning:
            out["warning"] = warning
        return out

    def summarize_item_fit_sentiment(
        self,
        item_id: str,
        category: str | None = None,
        min_reviews: int = 5,
    ) -> dict[str, Any]:
        """Compute bounded aggregate fit-direction sentiment for a ModCloth train-split item.

        Never returns raw review text and falls back to neutral when evidence is insufficient
        or when queried for unrelated/unseen products.
        """
        if self.metadata_df is None and not self.load():
            return {
                "status": "insufficient_evidence",
                "signal": "neutral",
                "review_count": 0,
                "directional_score": 0.0,
                "uncertainty": "high",
                "note": "Review index unavailable.",
            }
        assert self.metadata_df is not None
        sub = self.metadata_df.loc[self.metadata_df["item_id"].astype(str) == str(item_id).strip()]
        if category and category != "all":
            sub = sub.loc[sub["category_clean"].astype(str).str.lower() == category.strip().lower()]
        count = int(len(sub))
        if count < max(1, int(min_reviews)):
            return {
                "item_id": str(item_id),
                "category": category or "all",
                "status": "insufficient_evidence",
                "signal": "neutral",
                "review_count": count,
                "directional_score": 0.0,
                "uncertainty": "high",
                "note": f"Fewer than {min_reviews} matching ModCloth training reviews; neutral fallback applied.",
            }

        fit_counts = sub["fit"].astype(str).str.lower().value_counts()
        small_n = int(fit_counts.get("small", 0))
        fit_n = int(fit_counts.get("fit", 0))
        large_n = int(fit_counts.get("large", 0))
        # Bounded directional score in [-1, +1]: negative -> runs small, positive -> runs large
        score = max(-1.0, min(1.0, (large_n - small_n) / max(count, 1)))
        if score <= -0.20:
            signal = "runs_small"
        elif score >= 0.20:
            signal = "runs_large"
        else:
            signal = "true_to_size"

        uncertainty = "low" if count >= 25 else ("moderate" if count >= 10 else "high")
        aspect_counts = summarize_aspects(sub["review_text_clean"])
        return {
            "item_id": str(item_id),
            "category": category or str(sub["category_clean"].iloc[0]),
            "status": "supported_modcloth_item",
            "signal": signal,
            "review_count": count,
            "counts": {"small": small_n, "fit": fit_n, "large": large_n},
            "directional_score": round(float(score), 4),
            "uncertainty": uncertainty,
            "aspect_counts": aspect_counts,
            "note": "ModCloth training-split aggregate only; do not transfer to unrelated brands or men's items.",
        }
