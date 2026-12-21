"""Part F: FastAPI service for the Swiggy Care Copilot (localhost only).

Start:  uvicorn app:app --host 127.0.0.1 --port 8000
"""
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from src.agent import run_agent
from src.memory import Memory
from src.predict import DEFAULT_VERSION, RISK_THRESHOLD, load_model, predict_one
from src.text import classify_ticket

app = FastAPI(title="Swiggy Care Copilot", version="1.0")
SESSIONS: dict = {}


class OrderIn(BaseModel):
    """A cleaned order (every orders_clean.csv column except refund_requested; is_high_value_order is optional
    and recomputed from the saved IQR fences when missing)."""
    order_id: str = Field(pattern=r"^ORD\d{6}$")
    customer_id: str = Field(pattern=r"^C\d{4}$")
    order_date: str = Field(pattern=r"^(\d{2}-\d{2}-\d{4}|\d{4}-\d{2}-\d{2})$", description="DD-MM-YYYY or YYYY-MM-DD")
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
    actual_delivery_min: int = Field(ge=0)
    restaurant_rating: float = Field(ge=1, le=5)
    customer_age: float = Field(ge=10, le=100)
    customer_tenure_days: int = Field(ge=0)
    orders_last_90d: int = Field(ge=0)
    avg_order_value_inr: float = Field(gt=0)
    is_high_value_order: Optional[bool] = None


class TicketIn(BaseModel):
    text: str = Field(min_length=1, max_length=2000)

    @field_validator("text")
    @classmethod
    def not_blank(cls, v):
        if not v.strip():
            raise ValueError("text must not be blank")
        return v


class AskIn(BaseModel):
    message: str = Field(max_length=2000)
    session_id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")


@app.get("/health")
def health():
    bundle = load_model(DEFAULT_VERSION)
    return {"status": "ok", "model_version": DEFAULT_VERSION, "model_type": bundle["name"],
            "risk_threshold": RISK_THRESHOLD}


@app.post("/predict-risk")
def predict_risk(order: OrderIn):
    data = order.model_dump()
    if data["is_high_value_order"] is None:
        data.pop("is_high_value_order")
    try:
        p = predict_one(data)
    except (ValueError, KeyError) as e:
        raise HTTPException(status_code=422, detail=str(e))
    return {"order_id": order.order_id, "risk_probability": round(p, 6), "risk_threshold": RISK_THRESHOLD,
            "is_high_risk": p >= RISK_THRESHOLD, "model_version": DEFAULT_VERSION}


@app.post("/triage")
def triage(ticket: TicketIn):
    category, confidence = classify_ticket(ticket.text)
    return {"category": category, "confidence": round(confidence, 4)}


@app.post("/ask")
def ask(req: AskIn):
    mem = SESSIONS.setdefault(req.session_id, Memory())
    r = run_agent(req.message, mem)
    return {"session_id": req.session_id, "answer": r["answer"], "tools_called": r["tools_called"], "rule": r["rule"],
            "trace": r["trace"], "memory": r["memory"]}
