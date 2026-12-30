# Cross-brand fit intelligence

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

- **Charts** compare inches or centimeters with local Nike and Uniqlo tops and Levi's jeans ranges. Only women's tops have multiple brands. Body measurements differ from finished garment measurements. Check [Nike women](https://www.nike.com/size-fit/womens-tops-tees), [Nike men](https://www.nike.com/size-fit/mens-tops-t-shirts), [Uniqlo](https://www.uniqlo.com/us/en/content/size-chart.html) and [Levi's](https://www.levi.com/US/en_US/features/sizechart) before ordering. Snapshot accuracy remains unconfirmed. International equivalents are approximate. An existing size is context only.
- **ML** classifies a selected numeric size as small, fit or large. Automatic selection uses a category model for new items. Explicit model selection overrides routing. Tree SHAP shows the leading contributions for the predicted class. The global plot describes the named benchmark model.
- **Reviews** supply separate evidence for known ModCloth items when the item and category match. Search uses TF-IDF or optional normalized MiniLM vectors. No brand mapping links those reviews to the other charts.

## Windows setup

Use Python 3.11 or 3.13 and PowerShell at the repository root. The compact build downloads data and generates local artifacts. Run it in a fresh checkout because it replaces local benchmark reports, model selection and indexes.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-deploy.txt pytest ruff
python -m pip install --no-deps -e .
python -m scripts.bootstrap
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

In a second PowerShell window run the dashboard.

```powershell
.\.venv\Scripts\Activate.ps1
python -m streamlit run dashboard/app.py --server.address 127.0.0.1 --server.port 8501
```

Open [Streamlit](http://127.0.0.1:8501) or [API docs](http://127.0.0.1:8000/docs). Set API_BASE_URL if the backend moves. Feedback needs MONGODB_URI and optionally MONGODB_DB_NAME in the API environment. Keep credentials out of Git. Without MongoDB feedback returns 503. Avoid personal information in comments.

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

The [full benchmark](reports/model_benchmark.json) ranks individual models by validation macro F1. Random Forest wins. Compact builds use XGBoost for its smaller artifact (3.6 MB versus 65.8 MB). CatBoost is benchmark-only after a Windows serving failure. These scores describe individual models before automatic routing.

Only 62 customer-test rows have unseen products. On a separate item-grouped test of 208 products and 9,286 rows, LightGBM with missing item history scored 0.2650. Zero history counts and global medians differ from the item features seen during training. A balanced logistic regression trained with category-level statistics in both phases scored **0.3376** against **0.2606** for the training majority on [the same rows](reports/cold_start.json). Users may overlap in this second evaluation. Neither experiment establishes generalization to other retailers or predicts actual returns.

## API and tests

```powershell
Invoke-RestMethod http://127.0.0.1:8000/ready
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict/fit -ContentType application/json -Body '{"waist":28,"hips":38,"unit":"in","category":"dresses","size_num":8}'
python -m pytest -ra
ruff check .
python -m pip install playwright
python scripts/browser_smoke.py
```

The browser test requires Chrome and both local services. It captures the overview and checks the feedback failure path when MongoDB is unavailable. The compact environment skips the optional Torch test.

| Method | Routes |
|---|---|
| GET | /health, /ready, /brands, /metrics |
| GET | /reviews/aspects, /analytics/overview, /analytics/products |
| POST | /predict/fit, /recommend/cross-brand, /reviews/search |
| POST, GET | /feedback |

For the full research pipeline, install requirements.txt after the compact setup and run `python scripts/run_pipeline.py --max-reviews 2000`. This retrains the benchmark. Use --skip-dense-nlp for TF-IDF only. The pipeline uses system trust for HTTPS. Dense retrieval requires a cached or accessible encoder and FAISS. Review text may contain personal details. Check dataset usage and redistribution terms before hosting.

## Deployment

Run `docker compose up --build` for local API, dashboard and MongoDB with a named volume. The Docker build needs outbound HTTPS. Render's render.yaml defines the API only. Build with PYTHONPATH=./src and `python -m scripts.bootstrap` after installing requirements-deploy.txt. Bind Uvicorn to 0.0.0.0 and the assigned PORT. Check /ready and make a prediction before directing traffic. Keep dashboard reports and model metadata aligned with the backend.

The build verifies the compressed file against a pinned digest and generates trusted local model files. Never load untrusted joblib files. Dependencies have version ranges, so builds can vary. Linux, Docker, remote deployment and database durability still need verification. Add authentication, rate limits and a retention policy before public access.

## Research and attribution

- Misra et al., [Decomposing Fit Semantics for Product Size Recommendation in Metric Spaces](https://cseweb.ucsd.edu/~jmcauley/pdfs/recsys18e.pdf).
- Sheikh et al., [A Deep Learning System for Predicting Size and Fit in Fashion E-Commerce](https://arxiv.org/abs/1907.09844).
- SFNet and SkipBlock adapted from [Hareesh Bahuleyan's SizeFitNet](https://github.com/HareeshBahuleyan/size-fit-net). Copyright 2020 Hareesh Bahuleyan. [MIT license](THIRD_PARTY_NOTICES/SIZE_FIT_NET_LICENSE.txt).
