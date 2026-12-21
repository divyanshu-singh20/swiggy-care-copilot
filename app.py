"""Part F: FastAPI service for the Swiggy Care Copilot (localhost only).

Start:  uvicorn app:app --host 127.0.0.1 --port 8000
"""
import re
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.agent import run_agent
from src.agent_store import list_tickets
from src.care_db import customer_profile, faqs_for, order_profile
from src.memory import Memory
from src.predict import DEFAULT_VERSION, RISK_THRESHOLD, load_model, predict_one
from src.text import classify_ticket

app = FastAPI(title="Swiggy Care Copilot", version="1.0",
              description="Refund-risk scoring (/predict-risk: a full order), ticket routing (/triage: ticket text) "
                          "and the care agent (/ask: a message and a session_id). Synthetic data, localhost only.")
SESSIONS: dict = {}

SAMPLE_ORDER = {"order_id": "ORD000266", "customer_id": "C0001", "order_date": "15-03-2026", "order_hour": 20,
                "city": "Jaipur", "city_tier": "Tier-2", "cuisine_category": "Biryani", "membership_level": "Basic",
                "payment_mode": "Wallet", "weather": "Rain", "items_count": 5, "order_value_inr": 650,
                "delivery_distance_km": 6.2, "promised_eta_min": 30, "actual_delivery_min": 134,
                "restaurant_rating": 3.2, "customer_age": 29, "customer_tenure_days": 40, "orders_last_90d": 2,
                "avg_order_value_inr": 600}
HINTS = {"/predict-risk": "This endpoint needs a full order (order_id, city, delivery minutes, rating, ...). "
                          "To route ticket text use POST /triage; to chat with the agent use POST /ask.",
         "/triage": 'This endpoint needs {"text": "<ticket text>"}.',
         "/ask": 'This endpoint needs {"message": "<customer message>", "session_id": "<any id>"}.'}


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    """Same 422 errors as FastAPI's default, plus a one-line hint about what the endpoint expects."""
    return JSONResponse(status_code=422, content={"detail": jsonable_encoder(exc.errors()),
                                                  "hint": HINTS.get(request.url.path, "")})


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

    model_config = ConfigDict(json_schema_extra={"examples": [SAMPLE_ORDER]})


class TicketIn(BaseModel):
    text: str = Field(min_length=1, max_length=2000)

    model_config = ConfigDict(json_schema_extra={"examples": [{"text": "my order has not arrived and it is late"}]})

    @field_validator("text")
    @classmethod
    def not_blank(cls, v):
        if not v.strip():
            raise ValueError("text must not be blank")
        return v


class AskIn(BaseModel):
    message: str = Field(max_length=2000)
    session_id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")

    model_config = ConfigDict(json_schema_extra={"examples": [{"message": "My order ORD000266 was very late.",
                                                               "session_id": "demo"}]})


@app.get("/health", summary="Server status and loaded model version")
def health():
    bundle = load_model(DEFAULT_VERSION)
    return {"status": "ok", "model_version": DEFAULT_VERSION, "model_type": bundle["name"],
            "risk_threshold": RISK_THRESHOLD}


@app.post("/predict-risk", summary="Refund risk for ONE ORDER (full order JSON, not ticket text)")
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


@app.post("/triage", summary="Route a TICKET TEXT to its category: {\"text\": ...}")
def triage(ticket: TicketIn):
    category, confidence = classify_ticket(ticket.text)
    return {"category": category, "confidence": round(confidence, 4)}


@app.post("/ask", summary="Chat with the care agent: {\"message\": ..., \"session_id\": ...}")
def ask(req: AskIn):
    mem = SESSIONS.setdefault(req.session_id, Memory(session_id=req.session_id))
    r = run_agent(req.message, mem)
    return {"session_id": req.session_id, "answer": r["answer"], "tools_called": r["tools_called"], "rule": r["rule"],
            "ticket": r["ticket"], "token_budget": r["token_budget"], "trace": r["trace"], "memory": r["memory"]}


@app.get("/orders/{order_id}", summary="Order profile: customer, supplier (restaurant) and logistics details")
def get_order(order_id: str):
    if not re.match(r"^ORD\d{6}$", order_id):
        raise HTTPException(status_code=422, detail="order_id must be ORD followed by six digits")
    prof = order_profile(order_id)
    if prof is None:
        raise HTTPException(status_code=404, detail=f"order {order_id} not found")
    return prof


@app.get("/customers/{customer_id}", summary="Customer details: name, phone, address, age, payment, purchase frequency")
def get_customer(customer_id: str):
    if not re.match(r"^C\d{4}$", customer_id):
        raise HTTPException(status_code=422, detail="customer_id must be C followed by four digits")
    prof = customer_profile(customer_id)
    if prof is None:
        raise HTTPException(status_code=404, detail=f"customer {customer_id} not found")
    return prof


@app.get("/faqs", summary="Frequently asked questions from the care database (optionally for one policy)")
def get_faqs(policy_id: Optional[str] = Query(default=None, pattern=r"^P\d{2}$")):
    return {"policy_id": policy_id, "faqs": faqs_for(policy_id)}


@app.get("/tickets", summary="Tickets the agent has raised (optionally for one session)")
def get_tickets(session_id: Optional[str] = Query(default=None, max_length=64)):
    return {"session_id": session_id, "tickets": list_tickets(session_id)}
