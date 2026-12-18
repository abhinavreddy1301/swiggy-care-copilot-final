# API log (Part F)

Written by `python -m src.api_log`, which starts the server, sends real HTTP requests with `httpx` and records the status, the JSON bodies and the client-side response time.

## Start command

Run from the repository root:

```bash
uvicorn app:app --host 127.0.0.1 --port 8000
```

## GET /health

#### Health check

`GET /health` -> HTTP 200 in **1.3 ms**

Request:

```json
(no body)
```

Response:

```json
{
 "status": "ok",
 "model_version": "v2",
 "risk_threshold": 0.2,
 "routing_classifier": "mlp",
 "active_sessions": 1
}
```

## POST /predict-risk

#### Valid: very late order ORD000266

`POST /predict-risk` -> HTTP 200 in **41.2 ms**

Request:

```json
{
 "order_id": "ORD000266",
 "customer_id": "C0861",
 "order_date": "2026-05-08",
 "order_hour": 22,
 "city": "Bengaluru",
 "city_tier": "Metro",
 "cuisine_category": "North Indian",
 "membership_level": "Gold",
 "payment_mode": "UPI",
 "weather": "Clear",
 "items_count": 2,
 "order_value_inr": 406,
 "delivery_distance_km": 2.5,
 "promised_eta_min": 30,
 "actual_delivery_min": 134,
 "restaurant_rating": 3.7,
 "customer_age": 35.0,
 "customer_tenure_days": 899,
 "orders_last_90d": 15,
 "avg_order_value_inr": 338,
 "is_high_value_order": false
}
```

Response:

```json
{
 "order_id": "ORD000266",
 "risk_probability": 0.668532,
 "risk_threshold": 0.2,
 "high_risk": true,
 "model_version": "v2"
}
```

#### Valid: on-time order ORD000002 (DD-MM-YYYY date, missing rating, flag omitted)

`POST /predict-risk` -> HTTP 200 in **18.6 ms**

Request:

```json
{
 "order_id": "ORD000002",
 "customer_id": "C0973",
 "order_date": "02-03-2026",
 "order_hour": 16,
 "city": "Hyderabad",
 "city_tier": "Metro",
 "cuisine_category": "Fast Food",
 "membership_level": "Silver",
 "payment_mode": "UPI",
 "weather": "Rain",
 "items_count": 6,
 "order_value_inr": 688,
 "delivery_distance_km": 3.5,
 "promised_eta_min": 29,
 "actual_delivery_min": 37,
 "restaurant_rating": null,
 "customer_age": 26.0,
 "customer_tenure_days": 347,
 "orders_last_90d": 8,
 "avg_order_value_inr": 811
}
```

Response:

```json
{
 "order_id": "ORD000002",
 "risk_probability": 0.053396,
 "risk_threshold": 0.2,
 "high_risk": false,
 "model_version": "v2"
}
```

#### Invalid: malformed order_id, unknown payment_mode, items_count 0

`POST /predict-risk` -> HTTP 422 in **1.6 ms**

Request:

```json
{
 "order_id": "ORD00026",
 "customer_id": "C0304",
 "order_date": "2026-02-15",
 "order_hour": 21,
 "city": "Bengaluru",
 "city_tier": "Metro",
 "cuisine_category": "Biryani",
 "membership_level": "Gold",
 "payment_mode": "Bitcoin",
 "weather": "Clear",
 "items_count": 0,
 "order_value_inr": 334,
 "delivery_distance_km": 2.4,
 "promised_eta_min": 31,
 "actual_delivery_min": 60,
 "restaurant_rating": 3.8,
 "customer_age": 30.0,
 "customer_tenure_days": 978,
 "orders_last_90d": 18,
 "avg_order_value_inr": 283,
 "is_high_value_order": false
}
```

Response:

```json
{
 "detail": [
  {
   "type": "string_pattern_mismatch",
   "loc": [
    "body",
    "order_id"
   ],
   "msg": "String should match pattern '^ORD\\d{6}$'",
   "input": "ORD00026",
   "ctx": {
    "pattern": "^ORD\\d{6}$"
   }
  },
  {
   "type": "literal_error",
   "loc": [
    "body",
    "payment_mode"
   ],
   "msg": "Input should be 'UPI', 'Card', 'Cash on Delivery' or 'Wallet'",
   "input": "Bitcoin",
   "ctx": {
    "expected": "'UPI', 'Card', 'Cash on Delivery' or 'Wallet'"
   }
  },
  {
   "type": "greater_than_equal",
   "loc": [
    "body",
    "items_count"
   ],
   "msg": "Input should be greater than or equal to 1",
   "input": 0,
   "ctx": {
    "ge": 1
   }
  }
 ]
}
```

## POST /triage

#### Valid: late delivery

`POST /triage` -> HTTP 200 in **11.4 ms**

Request:

```json
{
 "text": "my order has not arrived and it is late"
}
```

Response:

```json
{
 "category": "late_delivery",
 "confidence": 0.9607,
 "classifier": "mlp"
}
```

#### Valid: payment problem

`POST /triage` -> HTTP 200 in **8.9 ms**

Request:

```json
{
 "text": "Money got debited twice but the app says payment pending!!! order #ORD001234"
}
```

Response:

```json
{
 "category": "payment_failure",
 "confidence": 0.9569,
 "classifier": "mlp"
}
```

#### Invalid: blank text

`POST /triage` -> HTTP 422 in **1.2 ms**

Request:

```json
{
 "text": "   "
}
```

Response:

```json
{
 "detail": [
  {
   "type": "value_error",
   "loc": [
    "body",
    "text"
   ],
   "msg": "Value error, text must not be blank",
   "input": "   ",
   "ctx": {
    "error": {}
   }
  }
 ]
}
```

#### Invalid: wrong field name

`POST /triage` -> HTTP 422 in **0.9 ms**

Request:

```json
{
 "ticket": "app crashes"
}
```

Response:

```json
{
 "detail": [
  {
   "type": "missing",
   "loc": [
    "body",
    "text"
   ],
   "msg": "Field required",
   "input": {
    "ticket": "app crashes"
   }
  },
  {
   "type": "extra_forbidden",
   "loc": [
    "body",
    "ticket"
   ],
   "msg": "Extra inputs are not permitted",
   "input": "app crashes"
  }
 ]
}
```

## POST /ask

#### Valid: order with delay (new session s1)

`POST /ask` -> HTTP 200 in **44.5 ms**

Request:

```json
{
 "message": "My order ORD000266 was very late.",
 "session_id": "s1"
}
```

Response:

```json
{
 "session_id": "s1",
 "answer": "Order ORD000266 was promised in 30 minutes and delivered in 134 minutes, a delay of 104 minutes. Under policy P01 a delay of 60 minutes or more earns a 100 INR wallet credit, so you will receive INR 100, added automatically within 24 hours. [P01]",
 "rule": "R4",
 "tools_called": [
  "get_order_details",
  "check_delay_compensation",
  "predict_refund_risk"
 ],
 "trace": [
  {
   "thought": "The message contains the well-formed order ID ORD000266 (category late_delivery), so I look the order up first, then apply P01 and score its refund risk.",
   "action": "get_order_details",
   "action_input": "ORD000266",
   "observation": {
    "order_id": "ORD000266",
    "city": "Bengaluru",
    "payment_mode": "UPI",
    "promised_eta_min": 30,
    "actual_delivery_min": 134,
    "delay_min": 104,
    "order_value_inr": 406,
    "membership_level": "Gold"
   }
  },
  {
   "thought": "Next planned step: check_delay_compensation.",
   "action": "check_delay_compensation",
   "action_input": "ORD000266",
   "observation": {
    "order_id": "ORD000266",
    "delay_min": 104,
    "compensation_inr": 100,
    "policy_id": "P01"
   }
  },
  {
   "thought": "Next planned step: predict_refund_risk.",
   "action": "predict_refund_risk",
   "action_input": "ORD000266",
   "observation": {
    "order_id": "ORD000266",
    "risk_probability": 0.6685,
    "risk_threshold": 0.2,
    "high_risk": true,
    "model_version": "v2"
   }
  },
  {
   "thought": "I have what I need; I pass the observations to the language model through the prompt.",
   "action": "mock_llm",
   "action_input": "prompt with 4 context chunks (sufficient=True)",
   "observation": "Order ORD000266 was promised in 30 minutes and delivered in 134 minutes, a delay of 104 minutes. Under policy P01 a delay of 60 minutes or more earns a 100 INR wallet credit, so you will receive INR 100, added automatically within 24 hours. [P01]"
  }
 ],
 "turn": 1
}
```

#### Valid: follow-up in the same session uses memory (no order ID)

`POST /ask` -> HTTP 200 in **36.4 ms**

Request:

```json
{
 "message": "Will I get any compensation for it?",
 "session_id": "s1"
}
```

Response:

```json
{
 "session_id": "s1",
 "answer": "Order ORD000266 was promised in 30 minutes and delivered in 134 minutes, a delay of 104 minutes. Under policy P01 a delay of 60 minutes or more earns a 100 INR wallet credit, so you will receive INR 100, added automatically within 24 hours. [P01]",
 "rule": "R5",
 "tools_called": [
  "get_order_details",
  "check_delay_compensation",
  "predict_refund_risk"
 ],
 "trace": [
  {
   "thought": "No order ID in this message, but it is about lateness or compensation and I remember order ORD000266 from earlier, so I use that order.",
   "action": "get_order_details",
   "action_input": "ORD000266",
   "observation": {
    "order_id": "ORD000266",
    "city": "Bengaluru",
    "payment_mode": "UPI",
    "promised_eta_min": 30,
    "actual_delivery_min": 134,
    "delay_min": 104,
    "order_value_inr": 406,
    "membership_level": "Gold"
   }
  },
  {
   "thought": "Next planned step: check_delay_compensation.",
   "action": "check_delay_compensation",
   "action_input": "ORD000266",
   "observation": {
    "order_id": "ORD000266",
    "delay_min": 104,
    "compensation_inr": 100,
    "policy_id": "P01"
   }
  },
  {
   "thought": "Next planned step: predict_refund_risk.",
   "action": "predict_refund_risk",
   "action_input": "ORD000266",
   "observation": {
    "order_id": "ORD000266",
    "risk_probability": 0.6685,
    "risk_threshold": 0.2,
    "high_risk": true,
    "model_version": "v2"
   }
  },
  {
   "thought": "I have what I need; I pass the observations to the language model through the prompt.",
   "action": "mock_llm",
   "action_input": "prompt with 5 context chunks (sufficient=True)",
   "observation": "Order ORD000266 was promised in 30 minutes and delivered in 134 minutes, a delay of 104 minutes. Under policy P01 a delay of 60 minutes or more earns a 100 INR wallet credit, so you will receive INR 100, added automatically within 24 hours. [P01]"
  }
 ],
 "turn": 2
}
```

#### Valid: policy question

`POST /ask` -> HTTP 200 in **21.2 ms**

Request:

```json
{
 "message": "How long does a card refund take?",
 "session_id": "s2"
}
```

Response:

```json
{
 "session_id": "s2",
 "answer": "Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]",
 "rule": "R7",
 "tools_called": [
  "search_policy"
 ],
 "trace": [
  {
   "thought": "This is a policy question or a complaint without an order ID (category refund_status), so I search the policy handbook.",
   "action": "search_policy",
   "action_input": "How long does a card refund take?",
   "observation": {
    "query": "How long does a card refund take?",
    "results": [
     {
      "policy_id": "P02",
      "score": 0.668,
      "text": "P02 - Refund Timelines. Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed."
     },
     {
      "policy_id": "P05",
      "score": 0.3242,
      "text": "P05 - Failed Payments with Amount Deducted. If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference."
     },
     {
      "policy_id": "P01",
      "score": 0.3027,
      "text": "P01 - Late Delivery Compensation. When an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request."
     }
    ]
   }
  },
  {
   "thought": "I have what I need; I pass the observations to the language model through the prompt.",
   "action": "mock_llm",
   "action_input": "prompt with 4 context chunks (sufficient=True)",
   "observation": "Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]"
  }
 ],
 "turn": 1
}
```

#### Valid input, refused by the agent: malformed order ID

`POST /ask` -> HTTP 200 in **13.6 ms**

Request:

```json
{
 "message": "Where is ORD00026?",
 "session_id": "s3"
}
```

Response:

```json
{
 "session_id": "s3",
 "answer": "Sorry, ORD00026 does not look like a valid order ID. Order IDs are ORD followed by six digits (for example ORD000026). Could you please check it and send it again?",
 "rule": "R2",
 "tools_called": [],
 "trace": [
  {
   "thought": "ORD00026 is not a valid order ID (it must be ORD followed by exactly six digits), so I must not call any tool and should ask for the correct ID.",
   "action": "none (validation failed)",
   "action_input": "Where is ORD00026?",
   "observation": "refused before any tool call"
  }
 ],
 "turn": 1
}
```

#### Invalid: missing session_id

`POST /ask` -> HTTP 422 in **1.3 ms**

Request:

```json
{
 "message": "hello"
}
```

Response:

```json
{
 "detail": [
  {
   "type": "missing",
   "loc": [
    "body",
    "session_id"
   ],
   "msg": "Field required",
   "input": {
    "message": "hello"
   }
  }
 ]
}
```

## Batch versus real-time prediction (`src/predict.py`)

Measured in-process with `time.perf_counter()` after one warm-up call (model v2, RISK_THRESHOLD = 0.2). The batch call scores all orders in `data/processed/orders_clean.csv` and writes `data/processed/orders_scored.csv`.

| mode                    |   orders |   total time (ms) |   time per order (ms) |
|:------------------------|---------:|------------------:|----------------------:|
| real-time `predict_one` |  100.000 |          1219.784 |                12.198 |
| batch `predict_batch`   | 4000.000 |            39.175 |                 0.010 |

Average `predict_one` time over 100 calls: **12.20 ms**; one `predict_batch` over 4000 orders: **39.2 ms** (1245 times less time per order).

**Agreement check** on 20 random orders (`random.Random(42)`): largest difference between `predict_one` and the in-memory `predict_batch` probabilities = **0.0e+00** (required <= 1e-9); against the written CSV = 4.6e-13 (required <= 1e-6).

**Which mode for which use case.**
- **Batch** for the nightly (or hourly) proactive-check list: score every order delivered that day, sort by risk and hand care managers the orders at or above the threshold. Throughput matters and nobody is waiting, so the vectorised batch path (a fraction of a millisecond per order) is the right tool.
- **Real-time** for live channels: a customer writing in chat (`/ask`), an agent opening an order, or a ticket arriving at `/predict-risk`. One order must be scored immediately; about 12 ms per call is well within a chat response, and per-call overhead (building one row of features) does not matter.

