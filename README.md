# Cross-Brand Clothing Fit Prediction & E-commerce Intelligence

The same size label can represent different measurements across brands. This project compares body measurements with stored chart ranges and separately estimates how a selected ModCloth size might fit. Review search helps a shopper inspect historical evidence.

![Local Streamlit dashboard](reports/figures/dashboard.png)

## Architecture

```mermaid
flowchart LR
  UCSD -->|SHA-256 checked download| Build
  Build --> Data[Clean Parquet and reports]
  Build --> Models[Preprocessor and classifiers]
  Build --> Index[Training review index]
  Data --> Streamlit
  Streamlit -->|HTTP| FastAPI
  Models --> FastAPI
  Charts[Brand chart JSON] --> FastAPI
  Index --> FastAPI
  FastAPI -->|Optional feedback| MongoDB
```

Python, pandas and scikit-learn prepare the data. FastAPI serves predictions and search. Streamlit and Plotly render analytics from local Parquet files and reports. The dashboard probes the configured backend at `/ready` and takes its model menu from that response.

| Capability | Compact build (Docker / Render) | Local research build |
|---|---|---|
| Known product, automatic selection | XGBoost | Best validation macro F1, currently Random Forest |
| New or missing product ID | Category logistic regression | Same |
| Model selection | XGBoost and category model | Also LightGBM, CatBoost, Random Forest, logistic regression, SizeFitNet (PyTorch) and majority baseline |
| Explanations | XGBoost SHAP | Tree SHAP including native CatBoost contributions |
| Review search | TF-IDF over up to 8,000 training reviews | TF-IDF and optional MiniLM with FAISS or NumPy |

Explicit model selection overrides automatic routing. Local SHAP ranks contributions to the predicted class. Global SHAP summarizes the named model on a validation sample. Historical reviews attached to predictions match a training item and category.

### Chart matching

[Nine snapshots](data/size_charts/brands.json) cover Nike, Adidas, H&M and Uniqlo tops and Levi?s jeans. Each chart records its source and verification status. Uniqlo has regional uncertainty. The matcher converts centimeters to inches, compares body measurements with ranges, and flags conflicts and out-of-range results. International equivalents are approximate. Check the product page for garment cut and current sizing. The ModCloth labels provide no evidence about fit at these five brands.

### Retrieval benchmark

The local index contains 2,000 normalized, 384-dimensional MiniLM vectors. The build compared top-10 scores for a batch of 50 indexed vectors and checked agreement within 0.00001. Average search time per vector was **0.1438 ms for NumPy** and **0.2412 ms for FAISS IndexFlatIP** in the saved index report. A separate repeat with two OpenMP threads and one OpenBLAS thread gave median batch times per vector of 0.211 ms and 1.351 ms respectively over ten runs after warm-up. Both measurements exclude encoding and HTTP time. Automatic selection uses the faster recorded backend. Filtered dense queries score the matching subset. The timing measures search cost, not relevance or scaling to a larger catalog.

![Local fit prediction](reports/figures/prediction.png)

## Windows setup

Use Python 3.13 and PowerShell at the repository root. The compact build downloads data and generates local artifacts. Run it in a fresh checkout because it replaces local benchmark reports, model selection and indexes.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-deploy.txt pytest ruff
python -m pip install --no-deps -e .
python -m scripts.bootstrap
.\start.cmd
```

On subsequent runs, double-click `start.cmd`. It starts the API on loopback port 8000, waits for readiness, starts Streamlit on 8501 or a free port and opens the browser. Press Ctrl+C in the launcher to stop both services. If port 8000 is occupied, check the existing process first.

For manual startup, run `python -m uvicorn api.main:app --host 127.0.0.1 --port 8000` and `python -m streamlit run dashboard/app.py` in separate activated terminals. Set `API_BASE_URL` before starting Streamlit for a remote backend. Check [API readiness](http://127.0.0.1:8000/ready) independently of local file status.

## Data and evaluation

The [UCSD McAuley Lab dataset](https://cseweb.ucsd.edu/~jmcauley/datasets.html#clothing_fit) contains 82,790 ModCloth records. Cleaning retained 82,413. Fit accounts for 68.58%, small 15.65% and large 15.77%. Macro F1 weights classes equally. Class weighting can distort probability calibration.

GroupShuffleSplit separates customers into 57,496 training, 12,437 validation and 12,480 test records. Training supplies imputation, scaling, category encoding and item counts, size distributions and measurement medians. Inputs include measurements, missingness, ratios, chosen size, category and differences from item statistics. Review text, quality, length and outcome are excluded from predictors. These splits test group separation without establishing temporal ordering.

| Model | Validation macro F1 | Test macro F1 |
|---|---:|---:|
| Random Forest | 0.4549 | 0.4645 |
| XGBoost | 0.4496 | 0.4575 |
| LightGBM | 0.4468 | 0.4561 |
| CatBoost | 0.4290 | 0.4405 |
| SizeFitNet | 0.4104 | 0.4239 |
| Logistic regression | 0.3638 | 0.3714 |
| Majority | 0.2723 | 0.2703 |

The [full benchmark](reports/model_benchmark.json) ranks individual models by validation macro F1. Random Forest wins. Compact builds use XGBoost for its smaller artifact (3.6 MB versus 65.8 MB). CatBoost serving is enabled via native `.cbm` model serialization (`catboost.cbm`, 759 KB) with `thread_count=1` and verified across direct predictor, SHAP, and live FastAPI HTTP inference. These scores describe individual models before automatic routing.

Only 62 customer-test rows have unseen products. On a separate item-grouped test of 208 products and 9,286 rows, LightGBM with missing item history scored 0.2650. Zero history counts and global medians differ from the item features seen during training. A balanced logistic regression trained with category-level statistics in both phases scored **0.3376** against **0.2606** for the training majority on [the same rows](reports/cold_start.json). Users may overlap in this second evaluation. Neither experiment establishes generalization to other retailers or predicts actual returns.

## API and tests

[Linux CI on 5d66cba](https://github.com/anish2006-bit/cross-brand-fit-intelligence/actions/runs/52986188506) passed Ruff and 37 tests with two optional-model skips. The Compose job built the artifacts, started three healthy services and checked both prediction routes, review search and feedback. The local research suite now passes 40 tests, including production response privacy. Training scores can vary across dependency versions and platforms.


```powershell
Invoke-RestMethod http://127.0.0.1:8000/ready
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict/fit -ContentType application/json -Body '{"waist":28,"hips":38,"unit":"in","category":"dresses","size_num":8}'
python -m pytest -ra
ruff check .
python -m pip install playwright
python scripts/browser_smoke.py
```

The browser test requires Chrome and both local services. Set `DASHBOARD_URL` to the printed address if port 8501 was busy. It captures the overview and checks the feedback failure path when MongoDB is unavailable. The compact environment skips the optional PyTorch and CatBoost tests.

| Method | Routes |
|---|---|
| GET | /health, /ready, /brands, /metrics |
| GET | /reviews/aspects, /analytics/overview, /analytics/products |
| POST | /predict/fit, /recommend/cross-brand, /reviews/search |
| POST | /feedback (minimized fields only; `extra="forbid"`; HTTP 503 when MongoDB unavailable) |
| GET | /feedback/summary (public aggregate counts only) |
| GET | /feedback (admin-only via `FEEDBACK_ADMIN_TOKEN`; returns 403 if unset, 401 if invalid) |

For the full research pipeline, install requirements.txt after the compact setup and run `python scripts/run_pipeline.py --max-reviews 2000`. This retrains the benchmark. Use --skip-dense-nlp for TF-IDF only. Use only trusted, locally generated model files. Dense retrieval requires a cached or accessible encoder and FAISS. Review text may contain personal details. Check dataset usage and redistribution terms before hosting.

## Feedback and deployment

FastAPI uses a pooled PyMongo client with bounded timeouts. Feedback stores fit outcomes, optional product context, source, timestamp and optional comments. Avoid personal data in free text. Public summaries aggregate counts. Individual reads require an admin header or bearer token and omit comments. MongoDB outages return HTTP 503 for feedback while predictions remain available.

- Run `docker compose up --build` for MongoDB with a named volume, API and dashboard. Compose reads local environment overrides including `MONGODB_URI`. Use `docker compose --env-file /dev/null up --build` on Linux to ignore the project dotenv file. The Linux integration job builds the services, exercises both model routes and checks feedback before cleanup.
- [Render configuration](render.yaml) defines two Python services. Each build downloads the checksum-checked dataset and generates compact artifacts. Both bind to the platform port. Set the dashboard?s `API_BASE_URL` to the API?s HTTPS origin. Check `/ready` and `/_stcore/health`. The [free instance hours](https://render.com/docs/free) are shared across services. Allow for cold starts and verify memory under load before public use.
- Supply `MONGODB_URI`, `FEEDBACK_ADMIN_TOKEN` and explicit `CORS_ALLOWED_ORIGINS` in the API environment. Use verified TLS with Atlas. Keep secrets out of the dashboard and repository. Rate limits are per process and client address. Dashboard sessions may share a quota. Production search and predictions omit raw review text because redistribution permission is unconfirmed. Public feedback summaries exclude free-form brand entries.

## Research and attribution

- Misra et al., [Decomposing Fit Semantics for Product Size Recommendation in Metric Spaces](https://cseweb.ucsd.edu/~jmcauley/pdfs/recsys18e.pdf).
- Sheikh et al., [A Deep Learning System for Predicting Size and Fit in Fashion E-Commerce](https://arxiv.org/abs/1907.09844).
- SFNet and SkipBlock adapted from [Hareesh Bahuleyan's SizeFitNet](https://github.com/HareeshBahuleyan/size-fit-net). Copyright 2020 Hareesh Bahuleyan. [MIT license](THIRD_PARTY_NOTICES/SIZE_FIT_NET_LICENSE.txt).

Package metadata declares MIT. The dataset, brand charts and third-party code retain their respective terms. No dataset redistribution rights are implied.
