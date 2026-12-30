"""Fit without item history using category purchase statistics."""

import json

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from fit_intel.data.preprocessing import (
    MODEL_NUMERIC_COLS,
    add_derived_features,
    compute_train_only_item_stats,
)


def category_features(rows, stats, medians):
    return add_derived_features(rows.assign(item_id=rows.category_clean), stats, medians)


def fit_category(rows):
    from fit_intel.models.train import build_preprocessor

    stats = compute_train_only_item_stats(rows.assign(item_id=rows.category_clean))
    medians = rows[MODEL_NUMERIC_COLS].median().to_dict()
    prep = build_preprocessor()
    X = prep.fit_transform(category_features(rows, stats, medians))
    clf = LogisticRegression(class_weight="balanced", max_iter=500).fit(X, rows.fit_label)
    return stats, medians, prep, clf


def train_cold(df, artifacts, reports):
    for group, split in [("user_id", "split"), ("item_id", "item_split")]:
        if df.groupby(group)[split].nunique().max() != 1:
            raise ValueError("Group overlap")
    train = df[df.item_split == "train"]
    test = df[df.item_split == "test"]
    stats, medians, prep, clf = fit_category(train)
    pred = clf.predict(prep.transform(category_features(test, stats, medians)))
    majority = train.fit_label.mode()[0]
    report = {
        "test_rows": len(test),
        "items": test.item_id.nunique(),
        "category_macro_f1": f1_score(test.fit_label, pred, average="macro"),
        "majority_macro_f1": f1_score(test.fit_label, [majority] * len(test), average="macro"),
    }
    (reports / "cold_start.json").write_text(json.dumps(report, indent=2))
    joblib.dump(fit_category(df[df.split == "train"]), artifacts / "category.joblib")
    return report
