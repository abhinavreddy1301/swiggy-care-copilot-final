"""Part F: start the API on localhost, send real requests, time them and write docs/api_log.md.
Also times predict_one versus predict_batch and checks that they agree.

Run from the repository root:  python -m src.api_log
"""
import json
import os
import random
import subprocess
import sys
import time

import httpx
import numpy as np
import pandas as pd

from src.predict import RISK_THRESHOLD, predict_batch, predict_one, timing_benchmark

REPORT = os.path.join("docs", "api_log.md")
HOST, PORT = "127.0.0.1", 8000
START_CMD = f"uvicorn app:app --host {HOST} --port {PORT}"
BASE = f"http://{HOST}:{PORT}"


def order_payload(order_id):
    o = pd.read_csv(os.path.join("data", "processed", "orders_clean.csv")).set_index("order_id", drop=False)
    r = o.loc[order_id].drop(labels=["refund_requested"]).to_dict()
    out = {k: (v.item() if hasattr(v, "item") else v) for k, v in r.items()}
    out["is_high_value_order"] = bool(out["is_high_value_order"])
    return out


def call(client, method, path, body=None):
    t = time.perf_counter()
    resp = client.request(method, BASE + path, json=body)
    ms = (time.perf_counter() - t) * 1000
    try:
        data = resp.json()
    except ValueError:
        data = resp.text
    return resp.status_code, data, ms


def block(title, method, path, body, status, data, ms):
    shown = json.dumps(data, indent=1)
    if len(shown) > 4000:  # long agent traces: keep the head so the log stays readable
        shown = shown[:4000] + "\n ... (truncated in this log)"
    return [f"#### {title}", "", f"`{method} {path}` -> HTTP {status} in **{ms:.1f} ms**", "",
            "Request:", "", "```json", json.dumps(body, indent=1) if body is not None else "(no body)", "```", "",
            "Response:", "", "```json", shown, "```", ""]


def main():
    env = dict(os.environ)
    proc = subprocess.Popen(START_CMD.split(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
    R = ["# API log (Part F)", "",
         "Written by `python -m src.api_log`, which starts the server, sends real HTTP requests with `httpx` and "
         "records the status, the JSON bodies and the client-side response time.", "",
         "## Start command", "", "Run from the repository root:", "", "```bash", START_CMD, "```", ""]
    try:
        with httpx.Client(timeout=120) as client:
            for _ in range(240):
                try:
                    if client.get(BASE + "/health").status_code == 200:
                        break
                except httpx.HTTPError:
                    time.sleep(0.5)
            else:
                raise RuntimeError("server did not start")
            # warm-up so model loading is not counted in the logged timings
            call(client, "POST", "/triage", {"text": "warm up"})
            call(client, "POST", "/ask", {"message": "warm up", "session_id": "warmup"})

            st, d, ms = call(client, "GET", "/health")
            R += ["## GET /health", ""] + block("Health check", "GET", "/health", None, st, d, ms)

            R += ["## POST /predict-risk", ""]
            p1 = order_payload("ORD000266")
            p2 = order_payload("ORD000002")
            p2["order_date"] = "02-03-2026"  # raw-file date style is also accepted
            p2.pop("is_high_value_order")
            p2["restaurant_rating"] = None   # missing rating is filled with the saved median
            bad = dict(order_payload("ORD000001"))
            bad.update({"order_id": "ORD00026", "payment_mode": "Bitcoin", "items_count": 0})
            for title, body in [("Valid: very late order ORD000266", p1),
                                ("Valid: on-time order ORD000002 (DD-MM-YYYY date, missing rating, flag omitted)", p2),
                                ("Invalid: malformed order_id, unknown payment_mode, items_count 0", bad)]:
                st, d, ms = call(client, "POST", "/predict-risk", body)
                R += block(title, "POST", "/predict-risk", body, st, d, ms)

            R += ["## POST /triage", ""]
            for title, body in [("Valid: late delivery", {"text": "my order has not arrived and it is late"}),
                                ("Valid: payment problem", {"text": "Money got debited twice but the app says payment "
                                                                    "pending!!! order #ORD001234"}),
                                ("Invalid: blank text", {"text": "   "}),
                                ("Invalid: wrong field name", {"ticket": "app crashes"})]:
                st, d, ms = call(client, "POST", "/triage", body)
                R += block(title, "POST", "/triage", body, st, d, ms)

            R += ["## POST /ask", ""]
            for title, body in [
                ("Valid: order with delay (new session s1)", {"message": "My order ORD000266 was very late.",
                                                              "session_id": "s1"}),
                ("Valid: follow-up in the same session uses memory (no order ID)",
                 {"message": "Will I get any compensation for it?", "session_id": "s1"}),
                ("Valid: policy question", {"message": "How long does a card refund take?", "session_id": "s2"}),
                ("Valid input, refused by the agent: malformed order ID", {"message": "Where is ORD00026?",
                                                                           "session_id": "s3"}),
                ("Invalid: missing session_id", {"message": "hello"}),
            ]:
                st, d, ms = call(client, "POST", "/ask", body)
                R += block(title, "POST", "/ask", body, st, d, ms)
    finally:
        proc.terminate()
        proc.wait(timeout=30)

    # --------------------------------------------------------------- batch versus real-time
    b = timing_benchmark(100)
    clean = pd.read_csv(os.path.join("data", "processed", "orders_clean.csv"))
    batch = predict_batch(os.path.join("data", "processed", "orders_clean.csv"), None)
    idx = random.Random(42).sample(range(len(clean)), 20)
    singles = np.array([predict_one(clean.drop(columns=["refund_requested"]).iloc[i].to_dict()) for i in idx])
    max_mem = float(np.max(np.abs(singles - batch["refund_risk"].values[idx])))
    written = pd.read_csv(os.path.join("data", "processed", "orders_scored.csv"))
    max_csv = float(np.max(np.abs(singles - written["refund_risk"].values[idx])))
    assert max_mem <= 1e-9 and max_csv <= 1e-6
    timing = pd.DataFrame([
        {"mode": "real-time `predict_one`", "orders": b["n_single"], "total time (ms)": b["single_avg_ms"] * b["n_single"],
         "time per order (ms)": b["single_avg_ms"]},
        {"mode": "batch `predict_batch`", "orders": b["batch_rows"], "total time (ms)": b["batch_total_ms"],
         "time per order (ms)": b["batch_per_order_ms"]}]).set_index("mode")
    R += ["## Batch versus real-time prediction (`src/predict.py`)", "",
          f"Measured in-process with `time.perf_counter()` after one warm-up call (model v2, RISK_THRESHOLD = "
          f"{RISK_THRESHOLD}). The batch call scores all orders in `data/processed/orders_clean.csv` and writes "
          "`data/processed/orders_scored.csv`.", "",
          timing.to_markdown(floatfmt=".3f"), "",
          f"Average `predict_one` time over 100 calls: **{b['single_avg_ms']:.2f} ms**; one `predict_batch` over "
          f"{b['batch_rows']} orders: **{b['batch_total_ms']:.1f} ms** ({b['single_avg_ms'] / b['batch_per_order_ms']:.0f} "
          "times less time per order).", "",
          f"**Agreement check** on 20 random orders (`random.Random(42)`): largest difference between `predict_one` and "
          f"the in-memory `predict_batch` probabilities = **{max_mem:.1e}** (required <= 1e-9); against the written "
          f"CSV = {max_csv:.1e} (required <= 1e-6).", "",
          "**Which mode for which use case.**",
          "- **Batch** for the nightly (or hourly) proactive-check list: score every order delivered that day, sort by "
          "risk and hand care managers the orders at or above the threshold. Throughput matters and nobody is waiting, "
          "so the vectorised batch path (a fraction of a millisecond per order) is the right tool.",
          "- **Real-time** for live channels: a customer writing in chat (`/ask`), an agent opening an order, or a ticket "
          f"arriving at `/predict-risk`. One order must be scored immediately; about {b['single_avg_ms']:.0f} ms per call "
          "is well within a chat response, and per-call overhead (building one row of features) does not matter.", ""]
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write("\n".join(R) + "\n")
    print(timing); print("max diff", max_mem, max_csv)


if __name__ == "__main__":
    sys.exit(main())
