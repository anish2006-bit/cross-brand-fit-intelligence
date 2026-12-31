"""Professional Streamlit + Plotly dashboard for Cross-Brand Clothing Fit Intelligence."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from fit_intel.analytics.ecommerce import (  # noqa: E402
    build_analytics_overview,
    compute_product_fit_summary,
)
from fit_intel.config import settings  # noqa: E402
from fit_intel.models.predictor import FitPredictor  # noqa: E402
from fit_intel.nlp.review_search import summarize_aspects  # noqa: E402
from fit_intel.recommender.cross_brand import (  # noqa: E402
    load_size_charts,
)

st.set_page_config(
    page_title="Cross-Brand Fit Intelligence",
    page_icon="👗",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle clean visual styling
st.markdown(
    """
    <style>
    .metric-card {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 14px 16px;
    }
    .badge-note {
        font-size: 0.85rem;
        color: #475569;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_predictor() -> FitPredictor:
    pred = FitPredictor(settings.artifacts_dir)
    pred.load()
    return pred


@st.cache_data
def load_clean_data() -> pd.DataFrame | None:
    pq = settings.data_processed_dir / "modcloth_clean.parquet"
    return pd.read_parquet(pq, columns=["item_id", "user_id", "fit", "fit_label", "category_clean", "waist_in", "size_num"]) if pq.exists() else None


@st.cache_data
def load_reviews_data() -> pd.DataFrame | None:
    pq = settings.data_processed_dir / "modcloth_reviews.parquet"
    if not pq.exists():
        return None
    reviews = pd.read_parquet(pq, columns=["review_text_clean"])
    return reviews.sample(n=min(5000, len(reviews)), random_state=42)


@st.cache_data
def load_json_if_exists(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


@st.cache_data
def cached_overview(_df: pd.DataFrame) -> dict:
    return build_analytics_overview(_df)


@st.cache_data
def cached_product_summary(_df: pd.DataFrame, min_rev: int) -> pd.DataFrame:
    return compute_product_fit_summary(_df, min_reviews=min_rev)


API_URL = settings.api_base_url.rstrip("/")
CONNECT_HELP = (
    "Cannot reach the Fit API. On Windows run start.cmd from the project folder. "
    "For a remote API, check API_BASE_URL and restart Streamlit."
)


def backend_status():
    try:
        response = httpx.get(API_URL + "/ready", timeout=5)
        if response.status_code == 503:
            return None, "API reachable but serving artifacts are missing. Check the backend build."
        response.raise_for_status()
        info = response.json()
        if info.get("status") == "ready" and info.get("models"):
            return info, ""
        return None, "Unexpected readiness response. Check API_BASE_URL and restart the updated API."
    except httpx.TimeoutException:
        return None, "API readiness timed out. Wait for startup and recheck the connection."
    except httpx.HTTPStatusError as exc:
        return None, f"API readiness returned HTTP {exc.response.status_code}. Check API_BASE_URL."
    except (ValueError, AttributeError, httpx.HTTPError, httpx.InvalidURL):
        return None, CONNECT_HELP


def post(route, payload):
    try:
        response = httpx.post(API_URL + route, json=payload, timeout=90)
        if response.is_error:
            detail = {
                400: "Invalid input or unavailable model. Recheck the API.",
                422: "Check the input ranges, units and required fields.",
                429: "Request limit reached. Wait a minute and retry.",
                503: "Database unavailable, feedback not persisted." if route == "/feedback"
                else "Service unavailable. Recheck API readiness.",
            }.get(response.status_code, f"Request failed (HTTP {response.status_code})")
            st.error(detail)
            st.stop()
        return response.json()
    except httpx.TimeoutException:
        st.error("API request timed out. Recheck the backend before retrying.")
        st.stop()
    except (httpx.HTTPError, httpx.InvalidURL, ValueError):
        st.error(CONNECT_HELP)
        st.stop()


predictor = get_predictor()
df_clean = load_clean_data()
qa_report = load_json_if_exists(settings.reports_dir / "data_quality_report.json")
benchmark = load_json_if_exists(settings.reports_dir / "model_benchmark.json")
charts_path = settings.size_charts_dir / "brands.json"
charts_data = load_size_charts(charts_path) if charts_path.exists() else {"charts": []}
nlp_report = load_json_if_exists(settings.faiss_dir / "index_report.json")

st.sidebar.title("Fit Intelligence")
st.sidebar.caption("Real UCSD ModCloth Data · Leakage-Free ML · Brand Charts")

page = st.sidebar.radio(
    "Navigate",
    [
        "Overview",
        "Personalized Fit Prediction",
        "Cross-Brand Size Comparison",
        "Product & Review Intelligence",
        "Model Comparison",
        "Explainable AI (SHAP)",
        "Dataset & Methodology",
        "Feedback",
    ],
)

st.sidebar.markdown("---")
st.sidebar.markdown("**Prediction API**")
st.sidebar.button("Recheck API")
backend, connection_error = backend_status()
if backend:
    st.sidebar.success("API ready")
else:
    st.sidebar.warning(connection_error)
st.sidebar.markdown("**Local dashboard files**")
st.sidebar.write(f"- Dataset: {'✅ Ready' if df_clean is not None else '⚠️ Missing'}")
st.sidebar.write(f"- ML Models: {'✅ Ready' if predictor.loaded else '⚠️ Not trained'}")
st.sidebar.write(
    f"- Brand Charts: {'✅ ' + str(len(charts_data.get('charts', []))) + ' charts' if charts_data.get('charts') else '⚠️ Missing'}"
)
st.sidebar.write(f"- Review Index: {'✅ Ready' if nlp_report is not None else '⚠️ Not built'}")


if page == "Overview":
    st.title("Cross-Brand Clothing Fit Prediction & E-Commerce Intelligence")
    st.caption(
        "Evidence-based sizing recommendations, leakage-free ML benchmarking, and review analytics."
    )

    if df_clean is None:
        st.warning(
            "Processed dataset not found. Run `python scripts/run_pipeline.py` to generate data and models."
        )
        st.stop()

    overview = cached_overview(df_clean)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Cleaned Records", f"{overview['total_records']:,}")
    c2.metric("Unique Customers", f"{overview['unique_users']:,}")
    c3.metric("Unique Products", f"{overview['unique_items']:,}")
    c4.metric("True-to-Fit Rate", f"{overview['overall_fit_pct']:.1f}%")

    col_l, col_r = st.columns(2)
    with col_l:
        dist_df = pd.DataFrame(
            {
                "Fit Outcome": ["Too small", "Fit", "Too large"],
                "Share (%)": [
                    overview["overall_small_pct"],
                    overview["overall_fit_pct"],
                    overview["overall_large_pct"],
                ],
            }
        )
        fig = px.bar(
            dist_df,
            x="Fit Outcome",
            y="Share (%)",
            color="Fit Outcome",
            color_discrete_map={"Too small": "#E07A5F", "Fit": "#3D405B", "Too large": "#81B29A"},
            title="Overall Self-Reported Fit Distribution",
            text_auto=".1f",
        )
        fig.update_layout(showlegend=False, height=360)
        st.plotly_chart(fig, width="stretch")

    with col_r:
        cat_df = pd.DataFrame(overview["categories"])
        fig2 = px.bar(
            cat_df,
            x="category_clean",
            y=["small_pct", "fit_pct", "large_pct"],
            title="Fit Distribution (%) by Apparel Category",
            labels={"value": "Percent (%)", "category_clean": "Category", "variable": "Fit"},
            color_discrete_map={
                "small_pct": "#E07A5F",
                "fit_pct": "#3D405B",
                "large_pct": "#81B29A",
            },
        )
        fig2.update_layout(barmode="stack", height=360)
        st.plotly_chart(fig2, width="stretch")

    st.subheader("Customer Segments")
    seg_df = pd.DataFrame(overview["customer_segments"])
    st.dataframe(seg_df, width="stretch", hide_index=True)
    st.info(overview["disclaimer"])


elif page == "Personalized Fit Prediction":
    st.title("Personalized Fit Prediction (ModCloth ML Models)")
    st.caption(
        "Predicts whether a selected garment size will run **small**, **fit**, or **large** for an unseen customer."
    )

    if not backend:
        st.error(connection_error)
        st.stop()

    available_models = ["auto", *backend["models"]]
    default_model = "auto"
    available_cats = backend["categories"]
    available_cups = backend["cups"]

    unit = st.selectbox("Measurement unit", ["in", "cm"], index=0)
    with st.form("fit_pred_form"):
        c1, c2, c3 = st.columns(3)
        waist = c1.number_input(
            "Waist (optional)",
            min_value=0.0,
            max_value=170.0,
            value=28.0 if unit == "in" else 71.0,
            step=0.5,
        )
        hips = c1.number_input(
            "Hips (optional)",
            min_value=0.0,
            max_value=200.0,
            value=38.0 if unit == "in" else 96.5,
            step=0.5,
        )

        height = c2.number_input(
            "Height",
            min_value=0.0,
            max_value=220.0,
            value=65.0 if unit == "in" else 165.0,
            step=0.5,
        )
        bra_size = c2.number_input(
            "Bra band size (US, optional)", min_value=26.0, max_value=56.0, value=34.0, step=2.0
        )
        cup_size = c2.selectbox(
            "Cup size",
            available_cups,
            index=available_cups.index("c") if "c" in available_cups else 0,
        )

        category = c3.selectbox("ModCloth category", available_cats, index=0)
        size_num = c3.number_input(
            "Selected ModCloth numeric size", min_value=0.0, max_value=50.0, value=8.0, step=1.0
        )
        shoe_size = c3.number_input(
            "US Shoe size (optional, 0 = skip)", min_value=0.0, max_value=16.0, value=0.0, step=0.5
        )

        c4, c5 = st.columns(2)
        item_id = c4.text_input(
            "ModCloth item ID (optional; leave blank for unseen product)", value=""
        )
        model_choice = c5.selectbox(
            "Model",
            available_models,
            index=available_models.index(default_model) if default_model in available_models else 0,
        )
        submitted = st.form_submit_button("Predict Fit", type="primary")

    if submitted:
        try:
            res = post(
                "/predict/fit",
                dict(
                    waist=waist or None,
                    hips=hips or None,
                    height=height or None,
                    unit=unit,
                    bra_size=bra_size,
                    shoe_size_us=shoe_size or None,
                    size_num=size_num,
                    cup_size=cup_size,
                    category=category,
                    item_id=item_id.strip() or None,
                    model_name=None if model_choice == "auto" else model_choice,
                ),
            )
            if res.get("historical_reviews"):
                with st.expander("Related training reviews (separate from prediction)"):
                    for review in res["historical_reviews"]:
                        if "review_text" in review:
                            st.text(review["review_text"])
                        else:
                            st.write(f"Size {review['size_num']} ? Reported fit {review['historical_fit_label']}")
            r1, r2 = st.columns([1, 2])
            r1.metric("Predicted Fit Outcome", res["predicted_fit"].upper())
            r1.caption(
                f"Model used: `{res['model_used']}` · Known product: `{res['known_product']}`"
            )

            prob_df = pd.DataFrame(
                {
                    "Outcome": list(res["class_probabilities"].keys()),
                    "Probability": list(res["class_probabilities"].values()),
                }
            )
            fig = px.bar(
                prob_df,
                x="Outcome",
                y="Probability",
                color="Outcome",
                color_discrete_map={"small": "#E07A5F", "fit": "#3D405B", "large": "#81B29A"},
                range_y=[0, 1],
                text_auto=".3f",
                title="Predicted Class Probabilities (Unseen Customer)",
            )
            fig.update_layout(showlegend=False, height=320)
            r2.plotly_chart(fig, width="stretch")

            if res["local_shap_top_features"]:
                st.subheader("Individual Prediction Explanation (Local SHAP)")
                shap_df = pd.DataFrame(res["local_shap_top_features"]).sort_values("shap_impact")
                fig_s = px.bar(
                    shap_df,
                    x="shap_impact",
                    y="feature",
                    orientation="h",
                    color="shap_impact",
                    color_continuous_scale="RdBu",
                    title=f"Top SHAP Contributions toward '{res['predicted_fit']}'",
                )
                fig_s.update_layout(height=340)
                st.plotly_chart(fig_s, width="stretch")
            else:
                st.caption(
                    "Local SHAP contributions are shown for tree-based models (XGBoost, LightGBM, Random Forest, CatBoost)."
                )

            for w in res["warnings"]:
                st.warning(w)
        except Exception:
            st.error("Prediction unavailable. Check the API and model artifacts.")


elif page == "Cross-Brand Size Comparison":
    st.title("Cross-Brand Size Recommendation (Chart Snapshots)")
    st.caption(
        "Strictly rule-based matching against local brand size charts with official source URLs. Separate from ModCloth ML predictions."
    )

    all_brands = sorted({c["brand"] for c in charts_data.get("charts", [])})
    unit = st.selectbox("Measurement unit", ["cm", "in"], index=0)
    with st.form("brand_form"):
        c1, c2, c3 = st.columns(3)
        gender = c1.selectbox("Sizing department", ["women", "men"], index=0)
        category = c1.selectbox("Category", ["all", "tops", "jeans"], index=0)

        chest = c2.number_input(
            "Chest / Bust (0 = skip)",
            min_value=0.0,
            max_value=180.0,
            value=90.0 if unit == "cm" else 35.5,
            step=0.5,
        )
        waist = c2.number_input(
            "Waist (0 = skip)",
            min_value=0.0,
            max_value=160.0,
            value=72.0 if unit == "cm" else 28.5,
            step=0.5,
        )
        hips = c2.number_input(
            "Hips (0 = skip)",
            min_value=0.0,
            max_value=190.0,
            value=96.0 if unit == "cm" else 38.0,
            step=0.5,
        )

        height = c3.number_input(
            "Height (0 = skip)",
            min_value=0.0,
            max_value=220.0,
            value=168.0 if unit == "cm" else 66.0,
            step=0.5,
        )
        preferred_fit = c3.selectbox("Preferred fit", ["tight", "regular", "loose"], index=1)
        selected_brands = c3.multiselect("Filter brands (optional)", all_brands, default=all_brands)

        c4, c5 = st.columns(2)
        existing_brand = c4.text_input("Current comfortable brand (optional)", value="")
        existing_size = c5.text_input("Current comfortable size (optional)", value="")
        run_btn = st.form_submit_button("Compare Sizes Across Brands", type="primary")

    if run_btn:
        out = post(
            "/recommend/cross-brand",
            dict(
                chest=chest if chest > 0 else None,
                waist=waist if waist > 0 else None,
                hips=hips if hips > 0 else None,
                height=height if height > 0 else None,
                unit=unit,
                gender=gender,
                category=category,
                preferred_fit=preferred_fit,
                preferred_brands=selected_brands or None,
                existing_brand=existing_brand.strip() or None,
                existing_size=existing_size.strip() or None,
            ),
        )
        if out["recommendations"]:
            table_rows = []
            for r in out["recommendations"]:
                intl = r["international_equiv"]
                table_rows.append(
                    {
                        "Brand": r["brand"],
                        "Category": r["category"],
                        "Range": r.get("range", "standard"),
                        "Chart Type": r["measurement_type"],
                        "Recommended Size": r["recommended_size"],
                        "Alternative": r["alternative_size"] or "—",
                        "US / UK / EU": f"{intl.get('US', '—')} / {intl.get('UK', '—')} / {intl.get('EU', '—')}"
                        if intl
                        else "—",
                        "Uncertainty": r["uncertainty"],
                        "Verified": r.get("verified_date") or "unverified",
                        "Official Source": r["source_url"],
                    }
                )
            st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)

            for r in out["recommendations"]:
                with st.expander(
                    f"{r['brand']} ({r['gender']} {r['category']}) — Explanation & Dimension Breakdown"
                ):
                    st.write(r["explanation"])
                    st.markdown(f"Chart source: [{r['source_url']}]({r['source_url']})")
                    if r["per_dimension_matches"]:
                        st.dataframe(
                            pd.DataFrame.from_dict(
                                r["per_dimension_matches"], orient="index"
                            ).reset_index(names=["Dimension"]),
                            width="stretch",
                            hide_index=True,
                        )
                    for w in r["warnings"]:
                        st.warning(w)
        else:
            st.warning("No charts matched your selected gender/category/brand filter.")

        for n in out["notes"]:
            st.info(n)
        st.caption(out["data_source_disclaimer"])


elif page == "Product & Review Intelligence":
    st.title("Product Fit Risk & Semantic Review Intelligence")
    if df_clean is None:
        st.warning("Dataset missing.")
        st.stop()

    min_rev = st.slider("Minimum reviews per product", min_value=5, max_value=100, value=25, step=5)
    prod_df = cached_product_summary(df_clean, min_rev)

    st.subheader("Top Products by Non-Fit Rate (Sizing Inconsistency Risk)")
    st.caption("Fit-mismatch indicators reflect self-reported fit labels, NOT confirmed returns.")
    display_cols = [
        "item_id",
        "category_clean",
        "total_records",
        "small_rate",
        "fit_rate",
        "large_rate",
        "non_fit_rate",
        "fit_entropy",
        "directional_bias",
        "fit_risk_tier",
    ]
    st.dataframe(prod_df[display_cols].head(25).round(3), width="stretch", hide_index=True)

    fig = px.scatter(
        prod_df.head(150),
        x="directional_bias",
        y="fit_entropy",
        size="total_records",
        color="fit_risk_tier",
        hover_data=["item_id", "category_clean", "non_fit_rate"],
        title="Product Sizing Bias (negative=runs small, positive=runs large) vs Fit Entropy",
    )
    st.plotly_chart(fig, width="stretch")

    st.markdown("---")
    st.subheader("Similar Review Retrieval")
    if settings.app_env.lower() == "production":
        st.caption("Search shows match details and fit aspects. Review text stays private.")
    dense = bool(nlp_report and nlp_report.get("dense_enabled"))
    if nlp_report and not dense:
        st.caption(f"TF-IDF search over {nlp_report['num_reviews_indexed']:,} training reviews.")
    elif dense:
        rec_backend = nlp_report.get("recommended_dense_backend") or (
            "numpy_cosine"
            if (
                nlp_report.get("numpy_cosine_avg_query_ms") is not None
                and nlp_report.get("faiss_avg_query_ms") is not None
                and nlp_report["numpy_cosine_avg_query_ms"] <= nlp_report["faiss_avg_query_ms"]
            )
            else "faiss"
        )
        st.caption(
            f"Indexed {nlp_report.get('num_reviews_indexed', 0):,} train-split reviews · "
            f"Dense enabled: `{nlp_report.get('dense_enabled', False)}` · "
            f"Auto backend: `{rec_backend}` · "
            f"FAISS avg query: `{nlp_report.get('faiss_avg_query_ms', 'N/A')} ms` vs "
            f"NumPy cosine: `{nlp_report.get('numpy_cosine_avg_query_ms', 'N/A')} ms`"
        )

    c1, c2, c3 = st.columns([3, 1, 1])
    query = c1.text_input(
        "Search historical customer reviews", value="tight in the waist and bust runs small"
    )
    method = c2.selectbox("Method", ["auto", "faiss", "tfidf"] if dense else ["tfidf"], index=0)
    top_k = c3.slider("Results", 3, 15, 5)

    product = st.text_input("Filter reviews by item ID").strip()
    if st.button("Search Reviews", type="primary"):
        res = post(
            "/reviews/search",
            dict(query=query, top_k=top_k, method=method, item_id=product or None),
        )
        st.write(f"Method used: `{res['method_used']}` · Latency: `{res['query_ms']} ms`")
        if res.get("warning"):
            st.warning(res["warning"])
        for row in res.get("results", []):
            with st.container(border=True):
                st.markdown(
                    f"**Item `{row['item_id']}`** · Category: `{row['category']}` · Size: `{row['size_num']}` · "
                    f"Fit label: `{row['historical_fit_label']}` · Similarity: `{row['similarity_score']}`"
                )
                if "review_text" in row:
                    st.text(row["review_text"])
                if row["detected_aspects"]:
                    st.caption(f"Detected aspects: {row['detected_aspects']}")

    df_reviews = load_reviews_data()
    if df_reviews is not None:
        st.subheader("Fit Aspect Prevalence (Sample of 5,000 Reviews)")
        asp = summarize_aspects(
            df_reviews["review_text_clean"]
        )
        asp_df = pd.DataFrame({"Aspect": list(asp.keys()), "Mentions": list(asp.values())})
        st.plotly_chart(
            px.bar(
                asp_df,
                x="Aspect",
                y="Mentions",
                color="Aspect",
                title="Aspect Mentions in Historical Reviews",
            ),
            width="stretch",
        )


elif page == "Model Comparison":
    st.title("Model Benchmark — Unseen Customers")
    if not benchmark:
        st.warning("Benchmark results not found. Run `python scripts/run_pipeline.py`.")
        st.stop()

    st.success(
        f"Best model selected strictly on **validation macro F1**: `{benchmark['best_model_by_val_macro_f1']}` "
        f"(Split: {benchmark['split_policy']})"
    )

    rows = []
    for m in benchmark["models"]:
        rows.append(
            {
                "Model": m["model"],
                "Val Macro F1": m["val"]["macro_f1"],
                "Test Macro F1": m["test"]["macro_f1"],
                "Test Accuracy": m["test"]["accuracy"],
                "Test Weighted F1": m["test"]["weighted_f1"],
                "Test Precision (Macro)": m["test"]["precision_macro"],
                "Test Recall (Macro)": m["test"]["recall_macro"],
                "Test ROC-AUC (OVR)": m["test"]["roc_auc_ovr_macro"],
                "Test Log Loss": m["test"]["log_loss"],
                "Train Time (s)": m["train_time_s"],
                "Latency (ms/sample)": m["inference_ms_per_sample"],
                "RSS After (MB)": m["rss_mb_after"],
            }
        )
    mdf = pd.DataFrame(rows)
    st.dataframe(mdf, width="stretch", hide_index=True)

    fig = px.bar(
        mdf.melt(id_vars=["Model"], value_vars=["Val Macro F1", "Test Macro F1", "Test Accuracy"]),
        x="Model",
        y="value",
        color="variable",
        barmode="group",
        title="Model Comparison: Macro F1 vs Accuracy",
    )
    st.plotly_chart(fig, width="stretch")

    best_entry = next(
        (m for m in benchmark["models"] if m["model"] == benchmark["best_model_by_val_macro_f1"]),
        None,
    )
    if best_entry:
        cm = best_entry["test"]["confusion_matrix"]
        fig_cm = go.Figure(
            data=go.Heatmap(
                z=cm,
                x=["small", "fit", "large"],
                y=["small", "fit", "large"],
                text=cm,
                texttemplate="%{text}",
                colorscale="Blues",
            )
        )
        fig_cm.update_layout(
            title=f"Test Confusion Matrix — {best_entry['model']}",
            xaxis_title="Predicted",
            yaxis_title="Actual",
            height=380,
        )
        st.plotly_chart(fig_cm, width="stretch")

    cold = load_json_if_exists(settings.reports_dir / "cold_start.json")
    if cold:
        st.subheader("Unseen products - category fallback vs majority")
        st.json(cold)
    if benchmark.get("unseen_product_eval"):
        st.subheader("Secondary Cold-Start Unseen-Product Evaluation")
        st.json(benchmark["unseen_product_eval"])

    if benchmark.get("sfnet_history"):
        st.subheader("PyTorch SizeFitNet Training Curve (MIT-Adapted)")
        hdf = pd.DataFrame(benchmark["sfnet_history"])
        st.plotly_chart(
            px.line(hdf, x="epoch", y=["train_loss", "val_loss", "val_macro_f1"], markers=True),
            width="stretch",
        )


elif page == "Explainable AI (SHAP)":
    st.title("Explainable AI — Global SHAP & Rule Transparency")
    shap_data = load_json_if_exists(settings.artifacts_dir / "shap_global.json")
    if shap_data and shap_data.get("features"):
        sdf = pd.DataFrame(shap_data["features"]).sort_values("mean_abs_shap", ascending=True)
        st.subheader(f"Global Feature Importance (SHAP) — `{shap_data['model']}`")
        st.caption(
            f"Computed on {shap_data['sample_size']} validation-set samples (unseen customers)."
        )
        fig = px.bar(
            sdf,
            x="mean_abs_shap",
            y="feature",
            orientation="h",
            title="Mean |SHAP Value| Across All 3 Fit Classes",
        )
        fig.update_layout(height=520)
        st.plotly_chart(fig, width="stretch")
    else:
        st.warning("Global SHAP summary not generated yet.")

    st.info(
        "**Separation of Explanations:**\n"
        "- **ML Predictions (ModCloth):** Explained via SHAP feature attributions on anthropometric measurements, selected size, and training-only item statistics.\n"
        "- **Cross-Brand Recommendations:** Explained transparently via deterministic rule matching against official published brand size charts (no ML black box or arbitrary percentages)."
    )


elif page == "Dataset & Methodology":
    st.title("Dataset Quality, Leakage Prevention & Attribution")
    if qa_report:
        st.json(qa_report)
    st.subheader("Strict Data Leakage Controls")
    st.markdown(
        """
        - **Customer-grouped splits (`GroupShuffleSplit` by `user_id`)** ensure zero customer overlap across train, validation, and test sets.
        - **Secondary product-grouped evaluation** measures cold-start generalization on unseen garments.
        - **Excluded post-purchase fields:** `quality`, `length`, `review_text`, `review_summary`, `fit`, `user_name`. (Note: the original SizeFitNet reference script included `quality` as an item feature; we intentionally removed both `quality` and `length` to eliminate post-purchase leakage.)
        - **Train-only statistics & preprocessing:** Imputers, scalers, encoders, and historical item medians are fitted strictly on the training split.
        """
    )
    st.subheader("Third-Party Attribution")
    st.markdown(
        """
        - **SizeFitNet (`SFNet` / `SkipBlock`)**: Adapted from [HareeshBahuleyan/size-fit-net](https://github.com/HareeshBahuleyan/size-fit-net) (MIT License, Copyright © 2020 Hareesh Bahuleyan).
        - **Datasets**: UCSD McAuley Lab public academic clothing fit datasets ([ModCloth & Rent the Runway](https://cseweb.ucsd.edu/~jmcauley/datasets.html#clothing_fit)).
        - **Brand Size Charts**: Nike Women's (Standard & Plus) / Men's Tops, Adidas Women's / Men's Tops, H&M Women's Tops, Uniqlo Women's Body Chart (metric snapshot with regional-variance note), and Levi's Women's / Men's Jeans (source URLs and verification dates shown in the comparison table). Zara is intentionally omitted because it uses dynamic per-product widgets rather than a single official static chart.
        """
    )


elif page == "Feedback":
    st.title("Submit Fit Feedback")
    try:
        health = httpx.get(settings.api_base_url.rstrip("/") + "/health", timeout=90).raise_for_status().json()[
            "mongodb"
        ]
    except (httpx.HTTPError, httpx.InvalidURL, ValueError, KeyError, TypeError):
        st.error("API unavailable")
        st.stop()
    if health["connected"]:
        st.success(
            f"MongoDB connected (`{health['database']}`, {health['feedback_count']} feedback entries stored)."
        )
        try:
            agg_resp = httpx.get(
                settings.api_base_url.rstrip("/") + "/feedback/summary", timeout=10
            )
            if agg_resp.is_success:
                agg = agg_resp.json()
                st.caption(
                    f"Aggregate counts (no individual feedback exposed): "
                    f"small={agg['actual_fit_counts']['small']}, "
                    f"fit={agg['actual_fit_counts']['fit']}, "
                    f"large={agg['actual_fit_counts']['large']}"
                )
        except (httpx.HTTPError, httpx.InvalidURL, ValueError, KeyError, TypeError):
            pass
    else:
        st.warning(
            "MongoDB is not reachable right now. Feedback submissions will NOT be falsely simulated as saved. "
            "Configure MONGODB_URI on the backend or start local MongoDB."
        )

    with st.form("feedback_form"):
        brand = st.text_input("Brand", value="Nike")
        category = st.selectbox("Category", ["tops", "jeans", "dresses", "outerwear", "bottoms"])
        rec_size = st.text_input("Recommended size", value="M")
        pred_fit = st.selectbox("Model predicted fit (optional)", ["", "small", "fit", "large"])
        actual_fit = st.selectbox("Actual fit outcome", ["small", "fit", "large"], index=1)
        comment = st.text_area("Notes (no personal contact details)", max_chars=500)
        send = st.form_submit_button("Save Feedback")

    if send:
        try:
            saved = post(
                "/feedback",
                {
                    "source": "streamlit",
                    "brand": brand,
                    "category": category,
                    "recommended_size": rec_size,
                    "predicted_fit": pred_fit or None,
                    "actual_fit": actual_fit,
                    "comment": comment,
                },
            )
            st.success(f"Saved to MongoDB! Document ID: `{saved['id']}`")
        except RuntimeError:
            st.error("Feedback could not be saved. Check the API and MongoDB.")
