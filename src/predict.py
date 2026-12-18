"""Parts B and F: loading the refund-risk models and scoring orders.

predict_one(order_dict)            real-time: one cleaned order in, a probability out
predict_batch(input_csv, output_csv) batch: a CSV of cleaned orders in, probabilities and flags out
"""
import json
import os
import time

import joblib
import numpy as np
import pandas as pd

from src.features import build_features
from src.segments import SEGMENTS_CSV, SEGMENTER_PKL, assign_segment

# Cheapest threshold in the cost table of docs/modelling_report.md section 6
# (FP = INR 15, FN = INR 120). Chosen on the test set, as the brief instructs.
RISK_THRESHOLD = 0.2
DEFAULT_VERSION = "v2"
MODEL_FILES = {"v1": os.path.join("models", "model_v1.pkl"), "v2": os.path.join("models", "model_v2.pkl")}
FEATURE_COLUMNS_JSON = os.path.join("models", "feature_columns.json")

_cache = {}


def load_model(version=DEFAULT_VERSION):
    """Load models/model_<version>.pkl ("v1" = best untuned baseline, "v2" = champion)."""
    if version not in MODEL_FILES:
        raise ValueError(f"unknown model version {version!r}; use one of {sorted(MODEL_FILES)}")
    key = ("model", version)
    if key not in _cache:
        _cache[key] = joblib.load(MODEL_FILES[version])
    return _cache[key]


def _resources():
    if "res" not in _cache:
        with open(FEATURE_COLUMNS_JSON) as f:
            cols = json.load(f)
        seg_map = pd.read_csv(SEGMENTS_CSV).set_index("customer_id")["segment"].to_dict()
        _cache["res"] = (cols, seg_map, joblib.load(SEGMENTER_PKL))
    return _cache["res"]


def _model_matrix(orders):
    """Cleaned orders (DataFrame) -> model matrix in the training column order."""
    from src.train import make_X
    cols, seg_map, segmenter = _resources()
    feats = build_features(orders.drop(columns=["refund_requested"], errors="ignore"))
    seg = feats["customer_id"].map(seg_map)
    unknown = seg.isna()
    if unknown.any():  # customer never seen in training: nearest K-Means centroid
        seg[unknown] = assign_segment(segmenter, feats.loc[unknown])
    feats["segment"] = seg.astype(int)
    return make_X(feats).reindex(columns=cols)


def _score(orders, version):
    return load_model(version).predict_proba(_model_matrix(orders))[:, 1]


def predict_one(order_dict, version=DEFAULT_VERSION):
    """Return the refund-risk probability (float) of one cleaned order.

    order_dict holds the columns of a cleaned order (refund_requested is not needed), including
    customer_id. order_date may be 'YYYY-MM-DD' or 'DD-MM-YYYY'; restaurant_rating / customer_age may
    be missing (filled with the saved medians) and is_high_value_order may be omitted (computed from
    the saved IQR fences).
    """
    return float(_score(pd.DataFrame([order_dict]), version)[0])


def predict_batch(input_csv, output_csv, version=DEFAULT_VERSION):
    """Score every order in input_csv; write order_id, refund_risk and risk_flag to output_csv.

    Returns a DataFrame with those columns (probabilities kept in full float precision).
    """
    orders = pd.read_csv(input_csv)
    prob = _score(orders, version)
    out = pd.DataFrame({"order_id": orders["order_id"].values, "refund_risk": prob,
                        "risk_flag": prob >= RISK_THRESHOLD})
    if output_csv:
        os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
        out.to_csv(output_csv, index=False, float_format="%.12f")
    return out


def timing_benchmark(n_single=100, input_csv=os.path.join("data", "processed", "orders_clean.csv")):
    """Time predict_one over n_single orders and one predict_batch over the whole file (Part F task 3)."""
    orders = pd.read_csv(input_csv)
    sample = orders.drop(columns=["refund_requested"]).head(n_single).to_dict("records")
    predict_one(sample[0])  # warm-up: load model and lookup tables once
    t = time.perf_counter()
    singles = [predict_one(o) for o in sample]
    single_total = time.perf_counter() - t
    t = time.perf_counter()
    batch = predict_batch(input_csv, os.path.join("data", "processed", "orders_scored.csv"))
    batch_total = time.perf_counter() - t
    max_diff = float(np.max(np.abs(np.array(singles) - batch["refund_risk"].values[:n_single])))
    return {"n_single": n_single, "single_avg_ms": single_total / n_single * 1000,
            "batch_rows": len(batch), "batch_total_ms": batch_total * 1000,
            "batch_per_order_ms": batch_total / len(batch) * 1000, "max_abs_diff_one_vs_batch": max_diff}


if __name__ == "__main__":
    print(timing_benchmark())
