#!/usr/bin/env python3
"""
magicpin AI Challenge — Vera Bot
Team: [Your Team Name]
Model: claude-sonnet-4-6
"""
import os
import time
from datetime import datetime, timezone
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from typing import Any, Optional

# Import composer and conversation handler functions
from composer import compose as compose_message
from conversation_handlers import compose_reply

# =============================================================================
# APP INITIALIZATION
# =============================================================================

app = FastAPI(title="Vera Bot", version="1.0.0")
START_TIME = time.time()

# In-memory stores
contexts: dict[tuple[str, str], dict] = {}  # (scope, context_id) -> {version, payload}
conversations: dict[str, list] = {}  # conversation_id -> [turns]
sent_suppression_keys: set[str] = set()

# =============================================================================
# PYDANTIC MODELS
# =============================================================================

class ContextBody(BaseModel):
    scope: str
    context_id: str
    version: int
    payload: dict[str, Any]
    delivered_at: str


class TickBody(BaseModel):
    now: str
    available_triggers: list[str] = Field(default_factory=list)


class ReplyBody(BaseModel):
    conversation_id: str
    merchant_id: Optional[str] = None
    customer_id: Optional[str] = None
    from_role: str
    message: str
    received_at: str
    turn_number: int

# =============================================================================
# CONTEXT HELPERS
# =============================================================================

def get_category_context(merchant_payload: dict) -> Optional[dict]:
    """Fetch category context for a merchant"""
    category_slug = merchant_payload.get("category_slug")
    if not category_slug:
        return None
    return contexts.get(("category", category_slug), {}).get("payload")


def get_merchant_context(merchant_id: str) -> Optional[dict]:
    """Fetch merchant context by ID"""
    return contexts.get(("merchant", merchant_id), {}).get("payload")


def get_trigger_context(trigger_id: str) -> Optional[dict]:
    """Fetch trigger context by ID"""
    return contexts.get(("trigger", trigger_id), {}).get("payload")


def get_customer_context(customer_id: str) -> Optional[dict]:
    """Fetch customer context by ID"""
    if not customer_id:
        return None
    return contexts.get(("customer", customer_id), {}).get("payload")


def validate_composition_inputs(
    category: dict, merchant: dict, trigger: dict
) -> tuple[bool, str]:
    """Validate all required contexts are present"""
    if not category:
        return False, "Missing category context"
    if not merchant:
        return False, "Missing merchant context"
    if not trigger:
        return False, "Missing trigger context"
    return True, "OK"


def _template_name_for_trigger(trigger: dict) -> str:
    """Choose a sensible pre-approved template name for first outbound sends."""
    scope = trigger.get("scope", "merchant")
    kind = trigger.get("kind", "generic")
    if scope == "customer":
        return f"merchant_{kind}_v1"
    if kind in {"research_digest", "regulation_change", "cde_opportunity"}:
        return "vera_research_digest_v1"
    if kind in {"perf_dip", "perf_spike", "milestone_reached", "review_theme_emerged"}:
        return "vera_performance_nudge_v1"
    if kind in {"renewal_due", "winback_eligible", "dormant_with_vera"}:
        return "vera_growth_checkin_v1"
    return "vera_contextual_nudge_v1"


def _template_params(merchant: dict, trigger: dict, customer: Optional[dict] = None) -> list[str]:
    identity = merchant.get("identity", {})
    payload = trigger.get("payload", {})
    params = [
        identity.get("owner_first_name") or identity.get("name", ""),
        trigger.get("kind", "update").replace("_", " "),
    ]
    if customer:
        params.insert(0, customer.get("identity", {}).get("name", ""))
    if payload:
        first_value = next((str(v) for v in payload.values() if isinstance(v, (str, int, float))), "")
        if first_value:
            params.append(first_value)
    return params[:4]

# =============================================================================
# ENDPOINTS
# =============================================================================

@app.get("/v1/healthz")
async def healthz():
    """Liveness probe - judge polls every 60s"""
    counts = {"category": 0, "merchant": 0, "customer": 0, "trigger": 0}
    for (scope, _), _ in contexts.items():
        counts[scope] = counts.get(scope, 0) + 1
    return {
        "status": "ok",
        "uptime_seconds": int(time.time() - START_TIME),
        "contexts_loaded": counts
    }


@app.get("/v1/metadata")
async def metadata():
    """Bot identity"""
    return {
        "team_name": os.getenv("TEAM_NAME", "Vera Challenge Bot"),
        "team_members": [m.strip() for m in os.getenv("TEAM_MEMBERS", "Piyush Rathore").split(",") if m.strip()],
        "model": os.getenv("LLM_PROVIDER", "fallback"),
        "approach": "Multi-LLM composer with hybrid heuristic/LLM intent detection",
        "contact_email": os.getenv("CONTACT_EMAIL", "piyush@example.com"),
        "version": "3.0.0",
        "submitted_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    }


@app.post("/v1/context")
async def push_context(body: ContextBody):
    """Receive context pushes from judge (idempotent on version)"""
    # Validate scope
    valid_scopes = {"category", "merchant", "customer", "trigger"}
    if body.scope not in valid_scopes:
        return JSONResponse(
            status_code=400,
            content={"accepted": False, "reason": "invalid_scope",
                     "details": f"Must be one of: {sorted(valid_scopes)}"}
        )

    key = (body.scope, body.context_id)
    cur = contexts.get(key)

    if cur and cur["version"] == body.version:
        return {
            "accepted": True,
            "ack_id": f"ack_{body.context_id}_v{body.version}",
            "stored_at": cur.get("stored_at", datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")),
            "idempotent": True
        }

    if cur and cur["version"] > body.version:
        return JSONResponse(
            status_code=409,
            content={"accepted": False, "reason": "stale_version",
                     "current_version": cur["version"]}
        )

    # Store new version
    stored_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    contexts[key] = {"version": body.version, "payload": body.payload, "stored_at": stored_at}

    return {
        "accepted": True,
        "ack_id": f"ack_{body.context_id}_v{body.version}",
        "stored_at": stored_at
    }


@app.post("/v1/tick")
async def tick(body: TickBody):
    """Periodic wake-up - bot decides what to send"""
    actions = []
    for trg_id in body.available_triggers:
        if len(actions) >= 20:
            break

        trg = get_trigger_context(trg_id)
        if not trg:
            continue

        suppression_key = trg.get("suppression_key") or trg_id
        if suppression_key in sent_suppression_keys:
            continue

        merchant_id = trg.get("merchant_id")
        if not merchant_id:
            continue

        merchant = get_merchant_context(merchant_id)
        category = get_category_context(merchant) if merchant else None

        if not (merchant and category):
            continue

        # Get customer context if trigger is customer-scoped
        customer = None
        if trg.get("scope") == "customer" and trg.get("customer_id"):
            customer = get_customer_context(trg.get("customer_id")) or {
                "customer_id": trg.get("customer_id"),
                "merchant_id": merchant_id,
                "identity": {"name": "there", "language_pref": "en"},
                "relationship": {},
                "state": "unknown",
                "preferences": {},
                "consent": {}
            }

        composed = compose_message(category, merchant, trg, customer)
        conversation_id = f"conv_{merchant_id}_{trg_id}_{int(time.time() * 1000)}"

        actions.append({
            "conversation_id": conversation_id,
            "merchant_id": merchant_id,
            "customer_id": trg.get("customer_id"),
            "send_as": composed.get("send_as", "vera"),
            "trigger_id": trg_id,
            "template_name": _template_name_for_trigger(trg),
            "template_params": _template_params(merchant, trg, customer),
            "body": composed.get("body", ""),
            "cta": composed.get("cta", "open_ended"),
            "suppression_key": composed.get("suppression_key", suppression_key),
            "rationale": composed.get("rationale", "")
        })
        conversations[conversation_id] = [{
            "from": "vera" if trg.get("scope") == "merchant" else "merchant_on_behalf",
            "msg": composed.get("body", ""),
            "turn": 1,
            "trigger_id": trg_id
        }]
        sent_suppression_keys.add(suppression_key)

    return {"actions": actions}


@app.post("/v1/reply")
async def reply(body: ReplyBody):
    """Receive merchant/customer reply, respond with next action"""
    # Store conversation turn
    conv_turns = conversations.setdefault(body.conversation_id, [])
    conv_turns.append({
        "from": body.from_role,
        "msg": body.message,
        "turn": body.turn_number,
        "received_at": body.received_at
    })

    # Get context for this conversation
    merchant = get_merchant_context(body.merchant_id) if body.merchant_id else None
    category = get_category_context(merchant) if merchant else None

    # Compose reply
    reply_result = handle_reply(conv_turns, body.message, category, merchant)

    return reply_result

# =============================================================================
# REPLY HANDLER (WIRED TO CONVERSATION_HANDLERS.PY)
# =============================================================================

def handle_reply(conversation: list, merchant_message: str, category: dict = None, merchant: dict = None) -> dict:
    """
    Handle merchant reply and compose response.

    Delegates to conversation_handlers.compose_reply
    """
    return compose_reply(conversation, merchant_message, category, merchant)


@app.post("/v1/teardown")
async def teardown():
    """Wipe all state at end of test window."""
    contexts.clear()
    conversations.clear()
    sent_suppression_keys.clear()
    return {"status": "ok", "wiped_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")}


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080)
