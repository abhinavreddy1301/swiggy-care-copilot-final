"""Part F: the Swiggy Care Copilot API (localhost only).

Start from the repository root:
    uvicorn app:app --host 127.0.0.1 --port 8000

Endpoints
    GET  /health        status and model version
    POST /predict-risk  one cleaned order -> refund-risk probability, RISK_THRESHOLD, flag
    POST /triage        ticket text -> category and confidence
    POST /ask           message + session_id -> agent answer and trace (one Memory per session_id)
"""
import json
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.agent import run_agent
from src.memory import Memory
from src.predict import DEFAULT_VERSION, RISK_THRESHOLD, load_model, predict_one
from src.text import ROUTING_CLASSIFIER, classify_ticket

app = FastAPI(title="Swiggy Care Copilot", version="1.0.0")
SESSIONS: dict[str, Memory] = {}


class OrderIn(BaseModel):
    """The cleaned-order fields predict_one needs (refund_requested is not an input)."""
    model_config = ConfigDict(extra="forbid")
    order_id: str = Field(pattern=r"^ORD[0-9]{6}$")
    customer_id: str = Field(pattern=r"^C\d{4,}$")
    order_date: str = Field(pattern=r"^(\d{4}-\d{2}-\d{2}|\d{2}-\d{2}-\d{4})$",
                            description="YYYY-MM-DD (cleaned file) or DD-MM-YYYY (raw file)")
    order_hour: int = Field(ge=0, le=23)
    city: str = Field(min_length=1)
    city_tier: Literal["Metro", "Tier-2"]
    cuisine_category: Literal["North Indian", "South Indian", "Biryani", "Fast Food", "Desserts", "Chinese"]
    membership_level: Literal["Basic", "Silver", "Gold"]
    payment_mode: Literal["UPI", "Card", "Cash on Delivery", "Wallet"]
    weather: Literal["Clear", "Rain"]
    items_count: int = Field(ge=1, le=50)
    order_value_inr: float = Field(gt=0)
    delivery_distance_km: float = Field(gt=0, le=14)
    promised_eta_min: int = Field(gt=0)
    actual_delivery_min: int = Field(gt=0)
    restaurant_rating: Optional[float] = Field(default=None, ge=1, le=5)
    customer_age: Optional[float] = Field(default=None, ge=10, le=100)
    customer_tenure_days: int = Field(ge=0)
    orders_last_90d: int = Field(ge=0)
    avg_order_value_inr: float = Field(gt=0)
    is_high_value_order: Optional[bool] = None


class TicketIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=2000)

    @field_validator("text")
    @classmethod
    def not_blank(cls, v):
        if not v.strip():
            raise ValueError("text must not be blank")
        return v


class AskIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: str = Field(max_length=2000)
    session_id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_\-]+$")


@app.get("/health")
def health():
    load_model(DEFAULT_VERSION)
    return {"status": "ok", "model_version": DEFAULT_VERSION, "risk_threshold": RISK_THRESHOLD,
            "routing_classifier": ROUTING_CLASSIFIER, "active_sessions": len(SESSIONS)}


@app.post("/predict-risk")
def predict_risk(order: OrderIn):
    data = order.model_dump()
    if data.get("is_high_value_order") is None:
        data.pop("is_high_value_order")  # computed from the saved IQR fences
    try:
        p = predict_one(data)
    except (ValueError, KeyError, AssertionError) as e:
        raise HTTPException(status_code=400, detail=f"could not score order: {e}")
    return {"order_id": order.order_id, "risk_probability": round(p, 6), "risk_threshold": RISK_THRESHOLD,
            "high_risk": p >= RISK_THRESHOLD, "model_version": DEFAULT_VERSION}


@app.post("/triage")
def triage(ticket: TicketIn):
    category, confidence = classify_ticket(ticket.text)
    return {"category": category, "confidence": round(confidence, 4), "classifier": ROUTING_CLASSIFIER}


@app.post("/ask")
def ask(req: AskIn):
    memory = SESSIONS.setdefault(req.session_id, Memory())
    r = run_agent(req.message, memory)
    trace = json.loads(json.dumps(r["trace"], default=str))  # make numpy values JSON-safe
    return {"session_id": req.session_id, "answer": r["answer"], "rule": r["rule"], "tools_called": r["tools_called"],
            "trace": trace, "turn": r["turn"]}
