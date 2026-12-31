# Cross-Brand Clothing Fit Prediction & E-commerce Intelligence

[Open the public dashboard](https://cross-brand-fit-dashboard.onrender.com) · [API documentation](https://cross-brand-fit-api.onrender.com/docs) · [Backend readiness](https://cross-brand-fit-api.onrender.com/ready) · [![CI](https://github.com/anish2006-bit/cross-brand-fit-intelligence/actions/workflows/ci.yml/badge.svg)](https://github.com/anish2006-bit/cross-brand-fit-intelligence/actions/workflows/ci.yml)

Both free Render services may sleep after inactivity. Allow a moment for cold startup, then click **Recheck API** in the sidebar if needed. Production MongoDB Atlas is connected on the backend (`GET /health` reports `connected: true`, `database: "fit_intelligence"`, `is_atlas: true`); when unconfigured in a local/self-hosted environment, persistence routes return an honest HTTP `503`.

![Overview of the Streamlit fit intelligence dashboard](reports/figures/dashboard.png)

## Motivation and Problem Statement

Online shoppers cannot try clothes on before buying, and the same size label rarely means the same thing across brands. A chest measurement that fits a Nike medium can fall into a different size at Adidas, H&M, or Uniqlo, and shoppers with identical body measurements often disagree on whether a garment fits depending on whether they prefer a slim, regular, or loose cut.

Conventional size charts solve part of the problem by publishing body-measurement ranges, but they do not account for unseen garments, missing measurements, conflicting proportions (for example, chest pointing to one size while waist points to another), or a shopper's past experience with tight and loose items. This project combines deterministic brand chart matching, leakage-free machine learning where observed-fit data genuinely exists, explainable predictions, review-derived metadata, and a bounded tool-using shopping assistant inside one deployable web application.

## Our Approach

The system intentionally separates **what is learned from data** from **what comes from published brand charts**:

1. **Women's personalized ML fit prediction (UCSD ModCloth):** Predicts whether a selected garment size will run `small`, `fit`, or `large` using customer measurements, selected size, missingness indicators, body ratios, and training-only item statistics. Unseen products automatically route to a category-level cold-start model.
2. **Men's and women's rule-based cross-brand sizing:** Matches user body measurements (`cm` or `in`) against nine stored official chart snapshots across Nike, Adidas, H&M, Uniqlo, and Levi's, surfacing boundary warnings, measurement conflicts, out-of-range flags, Nike Men's tall hints (>72 in), and source verification dates.
3. **Men's rule-based fit fallback (not ML):** Because no legally reusable public men's tabular dataset with body measurements, garment sizes, and observed `small`/`fit`/`large` outcomes was available during our dataset search (UCSD ModCloth and Rent the Runway cover women's apparel; Amazon BodyM provides body measurements without garment fit outcomes; SIZER/FIT are 3D/image datasets), men's personalized fit estimation compares the shopper's selected size directly against official brand body ranges and labels the result as rule-based rather than ML.
4. **Hybrid cross-brand recommendation engine:** Ranks candidate brand-size matches using a transparent weighted heuristic (`chart_fit`, `coverage`, `preference`, and optional consented `fit_history`), keeping compatibility scores (0–100) explicitly distinct from calibrated ML probabilities.
5. **Bounded tool-using shopping assistant:** Parses natural-language requests (including mixed units like `"175 cm tall with a 34-inch waist"`), asks clarifying questions when essential measurements are missing, executes allowlisted backend tools, checks for prompt injection, and returns grounded recommendations with an observable tool-activity summary.
6. **Review-derived intelligence:** Indexes up to 8,000 training-split ModCloth reviews for fit-aspect extraction and similarity search. Outside explicit `development`/`local` mode, raw `review_text` is stripped at the API layer because the dataset source does not establish redistribution rights for free text.

![Local personalized fit prediction and SHAP explanation](reports/figures/prediction.png)

## What Makes This Project Different

Rather than forcing every brand and gender into a single unvalidated classifier, this project keeps evidence boundaries explicit:

- Women's ModCloth ML predictions and reviews are never extrapolated to Nike, Adidas, H&M, Uniqlo, Levi's, or men's garments.
- Rule-based compatibility scores are clearly separated from ML probabilities and qualitative uncertainty labels.
- Every automated prediction and recommendation includes an explanation—SHAP feature attributions for tree models, dimension-by-dimension range deltas for brand charts, and a step-by-step tool trace for the shopping assistant.
- The shopping assistant runs safely as a deterministic tool router when no external LLM key is configured, and only sends extracted measurements to Gemini when both a backend `GEMINI_API_KEY` and explicit user consent are provided.

## Architecture

```mermaid
flowchart LR
  UCSD["UCSD ModCloth (SHA-256 checked)"] --> Build[Preprocessing & Training]
  Build --> Data[Clean Parquet & QA Reports]
  Build --> Models[Preprocessor, XGBoost, Category Model]
  Build --> Index[Train-Split TF-IDF Index]
  Data --> UI["Streamlit Dashboard (10 pages)"]
  UI -->|HTTP| API[FastAPI Backend]
  Models --> API
  Charts[Verified Brand Charts JSON] --> API
  Index --> API
  API --> Hybrid[Hybrid Recommender]
  API --> Agent[Tool-Using Assistant]
  Agent -.->|Optional, consent-gated| Gemini[Gemini REST API]
  API -.->|Optional, strict TLS| Mongo[MongoDB Atlas]
```

### Shopping Assistant Workflow

```mermaid
flowchart LR
  M[User Message] --> G[Intent & Prompt-Injection Guard]
  G --> E[Extract Measurements & Mixed Units]
  E --> C{Missing Core Measure?}
  C -- Yes --> Q[Ask Clarifying Question]
  C -- No --> T["Run Tools: Charts / Hybrid Ranker / Men's Fallback / Review Metadata"]
  T --> L{Gemini Key + User Consent?}
  L -- Yes --> S1[Grounded Gemini Summary]
  L -- No --> S2[Deterministic Tool Summary]
```

## Technical Decisions

- **XGBoost for compact serving:** Random Forest achieved the highest validation macro F1 (`0.4549`, test `0.4645`) in the full local benchmark, while XGBoost achieved nearly identical performance (`0.4496` val, `0.4575` test) at a fraction of the artifact size (`3.6 MB` vs `65.8 MB`), fitting comfortably within free-tier Docker and Render budgets.
- **TF-IDF in production, MiniLM/FAISS optionally locally:** On a 2,000-review local benchmark of normalized 384-dimensional MiniLM vectors, direct NumPy cosine search (`0.1438 ms`/query) outperformed FAISS `IndexFlatIP` (`0.2412 ms`/query), and loading sentence-transformers on startup exceeds free-tier memory/cold-start budgets. Production therefore serves fast TF-IDF search (`~4 ms`), while local research runs keep MiniLM with automatic NumPy-vs-FAISS selection.
- **SHAP (plus native CatBoost ShapValues):** Provides local and global attributions for tree models. During Windows testing, `shap.TreeExplainer` caused a native access violation on CatBoost trees after XGBoost ran in the same process; switching CatBoost to its native `get_feature_importance(Pool(X), type="ShapValues")` resolved the crash with exact Shapley additivity.
- **FastAPI + Streamlit:** Clean separation between API logic (validation, rate limiting, privacy filtering, MongoDB pooling) and an interactive 10-page dashboard with Plotly charts.
- **Lightweight deterministic/optional-Gemini agent:** A bounded (`MAX_AGENT_STEPS = 6`) state machine using `httpx` avoids heavy agent-framework memory overhead on free hosting while supporting real multi-step tool execution, multi-turn context, clarifying questions, and optional consent-gated Gemini phrasing.
- **MongoDB Atlas with strict TLS:** PyMongo with connection pooling, bounded timeouts (`5s`/`5s`/`10s`), safe error-category logging, failed-client reset, and SHA-256 session-hashed `fit_history` isolation. TLS verification stays strict on every platform—passing `certifi.where()` directly on Linux (Docker/Render) and injecting `truststore` once before importing `pymongo` on Windows.

## Supported Coverage

| Department | Category | Brands & Ranges | Sizes | Verification |
|---|---|---|---|---|
| Women | Tops | Nike (standard & plus), Adidas, H&M | XXS–XXL / 0X–4X / 2XS–2XL / XXS–3XL | Verified (`2026-12-31`) |
| Women | Tops | Uniqlo (metric snapshot) | XXS–3XL | Regional variance noted |
| Women | Jeans | Levi's (US even sizes) | 24–34 | Verified (`2026-12-31`) |
| Men | Tops | Nike, Adidas | XXS–4XL / XS–3XL | Verified (`2026-12-31`) |
| Men | Jeans | Levi's | 26–44 | Verified (`2026-12-31`) |

**Zara** is intentionally omitted because it uses dynamic per-product sizing widgets rather than a single static official table. All charts store body measurements (not finished garment dimensions), source URLs, and verification dates in [brands.json](data/size_charts/brands.json).

## Dashboard Pages (10)

1. **Overview** — ModCloth KPIs, fit distributions, customer segments, and department scope notice.
2. **Personalized Fit Prediction** — Women's ModCloth ML (XGBoost / category fallback + local SHAP) and Men's transparent official-chart rule-based estimate (no bra band or cup size inputs).
3. **Cross-Brand Size Comparison** — Side-by-side `cm`/`in` matching with dimension breakdowns and coverage matrix.
4. **Smart Recommendations** — Ranked hybrid compatibility scoring (`0–100` heuristic), score-breakdown chart, fit preference adjustment, and optional fit-history inputs.
5. **AI Shopping Assistant** — Natural-language chat, example prompts, tool activity trace, mode badge (`Deterministic Tool Router` vs optional `Gemini LLM`), consent control, and session reset.
6. **Product & Review Intelligence** — Product fit-mismatch risk table, bias-vs-entropy scatter, TF-IDF / dense review search (raw text withheld publicly), and aspect counts.
7. **Model Comparison** — Unseen-customer benchmark table, macro F1 chart, confusion matrix, cold-start evaluation metrics, and SizeFitNet training curve.
8. **Explainable AI (SHAP)** — Global feature importance and separation between ML attributions and rule-based explanations.
9. **Dataset & Methodology** — KPIs, missingness and split charts, structured QA/outlier/coverage tables, limitations, leakage controls, attribution, and sanitized JSON expander (no internal paths).
10. **Feedback** — Live MongoDB status, optional aggregate counts, minimized feedback form (`extra="forbid"`), and honest HTTP `503` handling when unconfigured.

## Experiments, Results, and Challenges

### Key Challenges Encountered

- **Missing measurements:** In the cleaned ModCloth dataset (`82,413` of `82,790` raw rows; `377` duplicates removed), `waist` (`96.5%`), `bust` (`85.7%`), and `shoe_size_us` (`66.3%`) are heavily missing and require training-only median imputation plus missingness flags.
- **Class imbalance:** `fit` represents `68.58%`, `small` `15.65%`, and `large` `15.77%`, so accuracy alone is misleading (the majority baseline hits `68.2%` test accuracy with `0.2703` macro F1). Balanced class weighting improves macro F1 but distorts raw probability calibration.
- **Unseen products (cold start):** Only 62 customer-test rows contained unseen products. On a separate item-grouped split (208 held-out items, 9,286 rows), LightGBM with zeroed item history scored `0.2650` macro F1. Training a dedicated balanced logistic regression using category-level purchase statistics raised unseen-product macro F1 to **`0.3376`** versus **`0.2606`** for the majority baseline ([cold_start.json](reports/cold_start.json)).
- **Data leakage prevention:** `GroupShuffleSplit` by `user_id` keeps zero customer overlap across train (`57,496`), validation (`12,437`), and test (`12,480`) splits. Post-purchase columns (`quality`, `length`, `review_text`, `review_summary`, `fit`, `user_name`) are excluded from model features.
- **Redistribution & privacy:** Because UCSD ModCloth does not establish free-text redistribution rights, public API endpoints fail closed and strip `review_text` whenever `APP_ENV` is not explicitly `development` or `local`. Public feedback summaries omit arbitrary free-form brand names and comments.

### Full Local Benchmark (Unseen Customers)

| Model | Validation Macro F1 | Test Macro F1 |
|---|---:|---:|
| Random Forest | 0.4549 | 0.4645 |
| XGBoost | 0.4496 | 0.4575 |
| LightGBM | 0.4468 | 0.4561 |
| CatBoost | 0.4290 | 0.4405 |
| SizeFitNet (PyTorch, MIT-adapted) | 0.4104 | 0.4239 |
| Logistic regression | 0.3638 | 0.3714 |
| Majority baseline | 0.2723 | 0.2703 |

*(Compact Docker/Render builds retrain XGBoost standalone for artifact size; in the deployed compact build, XGBoost recorded `0.4504` validation macro F1 and `0.4581` test macro F1 due to minor version/environment differences.)*

### Error Analysis, Optuna Tuning, Ablation, and Latency

Full reproducible results live in [research_enhancement.json](reports/research_enhancement.json) (generated via `python scripts/run_research_enhancement.py`):

- **Error analysis & balanced accuracy:** Majority baseline hits `68.2%` test accuracy with `0.3333` balanced accuracy (`0.00` F1 on `small`/`large`). Random Forest achieves the lowest extreme `small ↔ large` error rate (`5.21%`), while default XGBoost raises minority recall (`small` `0.5663`, `large` `0.5876`, balanced accuracy `0.5369`, extreme error `5.61%`).
- **Optuna tuning (XGBoost, 12 TPE trials, `seed=42`, `92.8s`, optimizing validation macro F1 only):** Default val `0.4496` / test `0.4575` → tuned val **`0.4538`** (`+0.0042`) / untouched test **`0.4616`** (`+0.0041`), balanced accuracy `0.5396`, log loss `0.9609` (down from `0.9616`). Existing production artifacts were preserved unchanged for deployment stability.
- **Hybrid ablation (synthetic functional verification — not real-world accuracy or return reduction):** Fit preference resolved 2/4 boundary cases (`S` vs `M`), fit history adjusted 2/4 cases (`M→L` too tight, `L→M` too loose), and the unrelated-brand review guard kept 4/4 external-brand cases neutral. On compatible ModCloth data, item `539980` (`61` training reviews: `10` small, `50` fit, `1` large) produced `true_to_size` (`-0.1475`, low uncertainty), while `nike-air-999` returned `neutral` (`insufficient_evidence`).
- **Warm API latency (`n=30`, Windows 11, Python 3.13.5, 16 CPUs, in-process `TestClient` excluding network and cold start):** `GET /brands` `41.7 ms` median (`58.2 ms` p95); `POST /recommend/hybrid` `42.2 ms` (`56.6 ms` p95); `POST /predict/fit` men's rule fallback `46.6 ms` (`72.1 ms` p95); `POST /assistant/chat` `49.0 ms` (`62.2 ms` p95); `POST /reviews/search` TF-IDF `62.3 ms` (`79.9 ms` p95); unseen category `200.0 ms` (`274.0 ms` p95); known XGBoost + local SHAP `1,134.9 ms` (`1,506.1 ms` p95). Separately measured Render free-tier cold start: `GET /ready` `36.87s`.

## API Endpoints

| Method | Route | Purpose |
|---|---|---|
| GET | `/health`, `/ready`, `/brands`, `/metrics` | Readiness, capabilities, charts, benchmark report |
| GET | `/analytics/overview`, `/analytics/products`, `/reviews/aspects` | Aggregate e-commerce & aspect analytics |
| POST | `/predict/fit` | Women's ModCloth ML (`XGBoost`/`category`) or men's rule-based estimate (`department="men"`) |
| POST | `/recommend/cross-brand`, `/recommend/hybrid` | Rule-based chart matching and ranked heuristic recommendations |
| POST | `/assistant/chat` | Bounded tool-using assistant (deterministic router or optional consent-gated Gemini) |
| POST | `/reviews/search` | Review similarity search (raw `review_text` stripped outside `development`/`local`) |
| POST, GET | `/fit-history` | Consented, SHA-256 session-isolated fit history (`X-Session-Token`; HTTP `503` without MongoDB) |
| POST | `/feedback` | Minimized fit feedback (`extra="forbid"`; HTTP `503` without MongoDB) |
| GET | `/feedback/summary` | Public aggregate counts only (`total_count`, `actual_fit_counts`) |
| GET | `/feedback` | Admin-only minimized rows (`FEEDBACK_ADMIN_TOKEN`; `403` if unset, `401` if invalid) |

## Security and Privacy Controls

- **Fail-closed review privacy:** `_search_reviews()` strips raw `review_text` across `/reviews/search` and known-item `/predict/fit` outside explicit `development`/`local` mode.
- **Credential & path protection:** `.env` and `*.env` are ignored (keeping `.env.example` placeholder-only); secrets are excluded from Pydantic `repr`/`model_dump`, redacted from logs, and never placed in frontend code; internal filesystem paths (`*_path`, `*_dir`, `*_file`) are stripped before rendering optional QA JSON.
- **Strict TLS & MongoDB isolation:** Unsafe Atlas flags (`tlsInsecure`, `tlsAllowInvalidCertificates`, `tlsAllowInvalidHostnames`, `tls=false`) are rejected. Session fit history hashes tokens with SHA-256 before storage and omits raw body measurements.
- **Abuse & injection protection:** Sliding-window rate limiting (HTTP `429` + `Retry-After`), `extra="forbid"` schemas, sanitized validation/500 errors, security headers (`nosniff`, `DENY`, `no-referrer`), production CORS wildcard blocking, and prompt-injection filtering in the shopping assistant.

## Local Setup and Docker

```powershell
# Windows (compact deployment stack)
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-deploy.txt pytest ruff
python -m pip install --no-deps -e .
python -m scripts.bootstrap
.\start.cmd
```

For the full local research pipeline (LightGBM, CatBoost, PyTorch SizeFitNet, MiniLM/FAISS), install `requirements.txt` and run `python scripts/run_pipeline.py --max-reviews 2000`.

```bash
# Docker Compose (MongoDB + FastAPI + Streamlit)
docker compose up --build
```

In production on Render ([render.yaml](render.yaml)), both `cross-brand-fit-api` and `cross-brand-fit-dashboard` build from the checksum-checked ModCloth download and bind to `$PORT`. Set `APP_ENV=production`, `MONGODB_URI`, `MONGODB_DB_NAME=fit_intelligence`, `FEEDBACK_ADMIN_TOKEN`, `CORS_ALLOWED_ORIGINS`, and optional `GEMINI_API_KEY` only on the API service.

## Limitations and Future Improvements

- **Men's ML data gap:** Obtaining a legally reusable, tabular men's e-commerce dataset with body measurements and observed fit outcomes would enable replacing the men's rule-based fallback with a validated classifier.
- **Brand & category coverage:** Expanding official charts beyond the current 5 brands (and resolving dynamic widget brands like Zara) would improve cross-brand utility.
- **Temporal & calibration validation:** Splitting chronologically and calibrating probabilities (e.g., isotonic/temperature scaling) would improve real-world probability reliability beyond class-weighted macro F1.
- **Production scaling:** Free Render services sleep after inactivity, and the in-memory rate limiter is per process (a shared store such as Redis would be needed for multi-worker deployments).

## Suggested CV Bullets

- Built and deployed an end-to-end clothing fit intelligence platform (FastAPI, Streamlit, XGBoost, SHAP, Optuna, Docker, Render) on 82,413 cleaned UCSD ModCloth records with leakage-free `GroupShuffleSplit` validation (XGBoost test macro F1 `0.4575` default → `0.4616` Optuna-tuned; Random Forest `0.4645`; category cold-start fallback `0.3376` vs `0.2606` majority).
- Developed a hybrid cross-brand recommendation engine and bounded tool-using shopping assistant (deterministic tool router with optional consent-gated Gemini REST grounding) covering 9 verified Nike, Adidas, H&M, Uniqlo, and Levi's charts across women's and men's sizing, with an explicit rule-based men's fallback where observed-fit ML data is unavailable.
- Hardened production security and CI/CD with fail-closed review-text redaction, strict TLS for MongoDB Atlas (`certifi` on Linux, `truststore` on Windows), safe error diagnostics, SHA-256 session-isolated fit history, rate limiting, and GitHub Actions testing including Linux Docker Compose integration.

## Research, Attribution, and License

- Misra et al., [Decomposing Fit Semantics for Product Size Recommendation in Metric Spaces](https://cseweb.ucsd.edu/~jmcauley/pdfs/recsys18e.pdf).
- Sheikh et al., [A Deep Learning System for Predicting Size and Fit in Fashion E-Commerce](https://arxiv.org/abs/1907.09844).
- `SFNet` and `SkipBlock` adapted from [Hareesh Bahuleyan's SizeFitNet](https://github.com/HareeshBahuleyan/size-fit-net), Copyright (c) 2020 Hareesh Bahuleyan ([MIT license](THIRD_PARTY_NOTICES/SIZE_FIT_NET_LICENSE.txt)).
- Dataset: [UCSD McAuley Lab Clothing Fit Datasets](https://cseweb.ucsd.edu/~jmcauley/datasets.html#clothing_fit). No dataset redistribution rights are implied.
- Package metadata declares MIT. Brand charts and third-party components retain their respective terms.
