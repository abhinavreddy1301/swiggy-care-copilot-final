"""Part E: the four agent tools. Each is a plain function that returns a dictionary and never raises
on bad input (malformed or unknown order IDs come back as {"error": ...})."""
import os
import re

import pandas as pd

CLEAN_ORDERS = os.path.join("data", "processed", "orders_clean.csv")
ORDER_ID_RE = re.compile(r"^ORD\d{6}$")
P01_RULES = [(60, 100), (30, 50)]  # (minimum delay in minutes, wallet credit in INR), checked in order
_orders = None


def _order_table():
    global _orders
    if _orders is None:
        _orders = pd.read_csv(CLEAN_ORDERS).set_index("order_id", drop=False)
    return _orders


def _lookup(order_id):
    """Return (row, None) or (None, error message)."""
    if not isinstance(order_id, str) or not ORDER_ID_RE.match(order_id):
        return None, f"malformed order ID {order_id!r}: expected ORD followed by exactly six digits"
    t = _order_table()
    if order_id not in t.index:
        return None, f"order {order_id} not found"
    return t.loc[order_id], None


def get_order_details(order_id):
    """Look an order up in data/processed/orders_clean.csv.

    Returns {order_id, city, payment_mode, promised_eta_min, actual_delivery_min, delay_min,
    order_value_inr, membership_level}, or {"error": ...} if the ID is malformed or not found.
    """
    row, err = _lookup(order_id)
    if err:
        return {"error": err}
    return {"order_id": order_id, "city": row["city"], "payment_mode": row["payment_mode"],
            "promised_eta_min": int(row["promised_eta_min"]), "actual_delivery_min": int(row["actual_delivery_min"]),
            "delay_min": int(row["actual_delivery_min"] - row["promised_eta_min"]),
            "order_value_inr": int(row["order_value_inr"]), "membership_level": row["membership_level"]}


def check_delay_compensation(order_id):
    """Apply policy P01 exactly: delay >= 60 min -> INR 100; delay >= 30 min -> INR 50; otherwise INR 0.

    Returns {order_id, delay_min, compensation_inr, policy_id: "P01"}, or {"error": ...}.
    """
    d = get_order_details(order_id)
    if "error" in d:
        return d
    amount = next((inr for minimum, inr in P01_RULES if d["delay_min"] >= minimum), 0)
    return {"order_id": order_id, "delay_min": d["delay_min"], "compensation_inr": amount, "policy_id": "P01"}


def predict_refund_risk(order_id):
    """Build the order's features with the Part A functions, score it with models/model_v2.pkl and compare
    with RISK_THRESHOLD.

    Returns {order_id, risk_probability, risk_threshold, high_risk, model_version}, or {"error": ...}.
    """
    from src.predict import RISK_THRESHOLD, predict_one
    row, err = _lookup(order_id)
    if err:
        return {"error": err}
    p = predict_one(row.drop(labels=["refund_requested"]).to_dict(), version="v2")
    return {"order_id": order_id, "risk_probability": round(p, 4), "risk_threshold": RISK_THRESHOLD,
            "high_risk": bool(p >= RISK_THRESHOLD), "model_version": "v2"}


def search_policy(query):
    """Retrieve the top-3 policy sections for `query` (Part D retrieval over the section store).

    Returns {query, results: [{policy_id, score, text}, ...]} sorted by descending cosine score.
    """
    from src.rag import retrieve
    if not str(query).strip():
        return {"error": "empty query"}
    hits = retrieve(str(query), k=3)
    return {"query": query, "results": [{"policy_id": h["policy_id"], "score": round(h["score"], 4), "text": h["text"]}
                                        for h in hits]}


TOOLS = {"get_order_details": get_order_details, "check_delay_compensation": check_delay_compensation,
         "predict_refund_risk": predict_refund_risk, "search_policy": search_policy}
