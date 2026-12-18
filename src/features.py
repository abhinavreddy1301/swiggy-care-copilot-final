"""Part A: feature engineering for the cleaned order table.

Run from the repository root:  python -m src.features
It reads data/processed/orders_clean.csv and writes data/processed/orders_features.csv.

build_features also accepts a single order (one-row DataFrame) whose order_date is still
text and whose is_high_value_order / missing values have not been filled; it then uses the
statistics saved by clean_orders in data/processed/cleaning_params.json. This is how the
agent tool (Part E) and the API (Part F) build features for one order.
"""
import os

import numpy as np
import pandas as pd

from src.data import CLEAN_ORDERS, load_cleaning_params

FEATURES_CSV = os.path.join("data", "processed", "orders_features.csv")

DISTANCE_EDGES = [0, 2, 4, 6, 9, 14]
DISTANCE_LABELS = ["0-2km", "2-4km", "4-6km", "6-9km", "9-14km"]
MEMBERSHIP_ORDER = {"Basic": 0, "Silver": 1, "Gold": 2}
ONE_HOT_CATEGORIES = {
    "city_tier": ["Metro", "Tier-2"],
    "cuisine_category": ["Biryani", "Chinese", "Desserts", "Fast Food", "North Indian", "South Indian"],
    "payment_mode": ["Card", "Cash on Delivery", "UPI", "Wallet"],
    "weather": ["Clear", "Rain"],
}
NUMERIC_KEEP = ["order_hour", "items_count", "order_value_inr", "delivery_distance_km", "promised_eta_min",
                "actual_delivery_min", "restaurant_rating", "customer_age", "customer_tenure_days",
                "orders_last_90d", "avg_order_value_inr"]


def _complete_single_rows(df):
    """Fill what clean_orders would have filled, using the saved cleaning statistics."""
    df = df.copy()
    need_params = ("is_high_value_order" not in df.columns
                   or df[["restaurant_rating", "customer_age"]].isna().any().any())
    if need_params:
        p = load_cleaning_params()
        df["restaurant_rating"] = pd.to_numeric(df["restaurant_rating"]).fillna(p["restaurant_rating_fill"])
        df["customer_age"] = pd.to_numeric(df["customer_age"]).fillna(p["customer_age_fill"])
        if "is_high_value_order" not in df.columns:
            v = df["order_value_inr"]
            df["is_high_value_order"] = (v < p["order_value_lower_fence"]) | (v > p["order_value_upper_fence"])
    if not pd.api.types.is_datetime64_any_dtype(df["order_date"]):
        s = df["order_date"].astype(str)
        # cleaned files store ISO dates; raw-style input uses DD-MM-YYYY
        iso = s.str.match(r"^\d{4}-\d{2}-\d{2}$")
        df["order_date"] = pd.to_datetime(s.where(iso), format="%Y-%m-%d")
        df.loc[~iso, "order_date"] = pd.to_datetime(s[~iso], format="%d-%m-%Y")
        df["order_date"] = pd.to_datetime(df["order_date"])
    df["is_high_value_order"] = df["is_high_value_order"].astype(str).str.lower().isin(["true", "1"])
    return df


def build_features(df):
    """Return the model-ready feature table for cleaned orders (no scaling).

    Columns: order_id, customer_id, refund_requested (if present), the kept numeric columns,
    is_high_value_order, order_month, order_dayofweek, is_weekend, delay_min, delay_ratio,
    value_per_item, distance_band, membership_level_code, and one-hot columns for
    city_tier, cuisine_category, payment_mode and weather.
    """
    df = _complete_single_rows(df)
    out = pd.DataFrame({"order_id": df["order_id"].values, "customer_id": df["customer_id"].values})
    for c in NUMERIC_KEEP:
        out[c] = pd.to_numeric(df[c]).values.astype(float)
    out["is_high_value_order"] = df["is_high_value_order"].astype(int).values
    # date-time features
    out["order_month"] = df["order_date"].dt.month.values
    out["order_dayofweek"] = df["order_date"].dt.dayofweek.values  # Monday = 0
    out["is_weekend"] = (out["order_dayofweek"] >= 5).astype(int)
    # derived features
    out["delay_min"] = out["actual_delivery_min"] - out["promised_eta_min"]
    out["delay_ratio"] = out["delay_min"] / out["promised_eta_min"]
    out["value_per_item"] = out["order_value_inr"] / out["items_count"]
    # binned feature
    out["distance_band"] = pd.cut(out["delivery_distance_km"], bins=DISTANCE_EDGES, labels=DISTANCE_LABELS,
                                  right=True, include_lowest=True).astype(str)
    assert not out["distance_band"].isin(["nan"]).any(), "a distance fell outside every band"
    # ordinal encoding
    out["membership_level_code"] = df["membership_level"].map(MEMBERSHIP_ORDER).values
    assert out["membership_level_code"].notna().all(), "unknown membership level"
    # one-hot encoding against fixed category lists
    for col, cats in ONE_HOT_CATEGORIES.items():
        vals = df[col].values
        unknown = set(pd.unique(vals)) - set(cats)
        assert not unknown, f"unknown {col} values {unknown}"
        for cat in cats:
            out[f"{col}_{cat}"] = (vals == cat).astype(int)
    if "refund_requested" in df.columns:
        out["refund_requested"] = df["refund_requested"].astype(int).values
    return out


if __name__ == "__main__":
    clean = pd.read_csv(CLEAN_ORDERS)
    feats = build_features(clean)
    feats.to_csv(FEATURES_CSV, index=False)
    print("orders_features", feats.shape)
    print(feats["distance_band"].value_counts().sort_index().to_dict())
