#!/usr/bin/env python3
"""
magicpin AI Challenge - Multi-LLM Composer

Composes WhatsApp messages from the 4-context framework. The LLM path supports
common hosted APIs, while the deterministic fallback remains specific enough for
local testing and no-key challenge runs.
"""
import hashlib
import json
import os
import re
from typing import Any, Optional
from urllib import error as urlerror
from urllib import request as urlrequest

try:
    import anthropic as _anthropic_sdk
    _ANTHROPIC_SDK_AVAILABLE = True
except ImportError:
    _ANTHROPIC_SDK_AVAILABLE = False


LLM_PROVIDER = os.getenv("LLM_PROVIDER", "fallback").lower()
LLM_MODEL = os.getenv("LLM_MODEL", "")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")

DEFAULT_MODELS = {
    "claude": "claude-sonnet-4-6",
    "anthropic": "claude-sonnet-4-6",
    "gemini": "gemini-1.5-pro",
    "openai": "gpt-4o-mini",
    "deepseek": "deepseek-chat",
    "groq": "llama-3.1-70b-versatile",
    "openrouter": "anthropic/claude-3-haiku",
    "ollama": "llama3",
}

COMPOSER_VERSION = "composer_v3_multi_provider"


SYSTEM_PROMPT = """You are Vera, magicpin's AI merchant assistant. Compose concise WhatsApp messages.

STRICT RULES:
1. Use only facts provided in context: numbers, dates, source names, offers, locations.
2. Explain why now by tying the message to the trigger payload.
3. Match the category voice. Dentists are clinical/peer-like; restaurants are operator-like; salons are warm/practical; gyms are coach-like; pharmacies are precise.
4. Prefer service+price or concrete operational actions over generic discounts.
5. Use one primary CTA in the last sentence.
6. For customer-facing messages, write as the merchant, not as Vera.
7. Avoid internal labels like trigger_id, suppression_key, payload, CTR unless the merchant would understand them.

Return only valid JSON:
{
  "body": "<WhatsApp body>",
  "cta": "open_ended | binary_yes_no | binary_choice | none",
  "send_as": "vera | merchant_on_behalf",
  "suppression_key": "<from trigger>",
  "rationale": "<short rationale>"
}"""


def get_context_hash(category: dict, merchant: dict, trigger: dict) -> str:
    key_str = f"{category.get('slug', '')}{merchant.get('merchant_id', '')}{trigger.get('id', '')}"
    return hashlib.sha256(key_str.encode()).hexdigest()[:16]


def build_composer_prompt(
    category: dict, merchant: dict, trigger: dict, customer: Optional[dict] = None
) -> str:
    identity = merchant.get("identity", {})
    performance = merchant.get("performance", {})
    voice = category.get("voice", {})
    peer_stats = category.get("peer_stats", {})

    prompt = {
        "category": {
            "slug": category.get("slug"),
            "voice": voice,
            "peer_stats": peer_stats,
            "offer_catalog": category.get("offer_catalog", [])[:8],
            "digest": category.get("digest", [])[:5],
            "seasonal_beats": category.get("seasonal_beats", [])[:4],
            "trend_signals": category.get("trend_signals", [])[:4],
        },
        "merchant": {
            "merchant_id": merchant.get("merchant_id"),
            "identity": identity,
            "subscription": merchant.get("subscription", {}),
            "performance": performance,
            "offers": merchant.get("offers", []),
            "customer_aggregate": merchant.get("customer_aggregate", {}),
            "signals": merchant.get("signals", []),
            "review_themes": merchant.get("review_themes", []),
        },
        "trigger": trigger,
        "customer": customer,
    }
    return json.dumps(prompt, ensure_ascii=False)


def compose(
    category: dict, merchant: dict, trigger: dict, customer: Optional[dict] = None
) -> dict:
    prompt = build_composer_prompt(category, merchant, trigger, customer)
    llm_result = _compose_with_provider(prompt, trigger, customer)
    if llm_result:
        return _validate_result(llm_result, trigger, customer)
    return _fallback_compose(category, merchant, trigger, customer)


def _compose_with_provider(prompt: str, trigger: dict, customer: Optional[dict]) -> Optional[dict]:
    provider = LLM_PROVIDER
    if provider in {"fallback", "none", ""}:
        return None

    try:
        if provider in {"claude", "anthropic"}:
            text = _call_anthropic(prompt)
        elif provider == "gemini":
            text = _call_gemini(prompt)
        elif provider == "openai":
            text = _call_openai_like(
                "https://api.openai.com/v1/chat/completions",
                OPENAI_API_KEY or LLM_API_KEY,
                LLM_MODEL or DEFAULT_MODELS["openai"],
                prompt,
            )
        elif provider == "deepseek":
            text = _call_openai_like(
                "https://api.deepseek.com/v1/chat/completions",
                DEEPSEEK_API_KEY or LLM_API_KEY,
                LLM_MODEL or DEFAULT_MODELS["deepseek"],
                prompt,
            )
        elif provider == "groq":
            text = _call_openai_like(
                "https://api.groq.com/openai/v1/chat/completions",
                GROQ_API_KEY or LLM_API_KEY,
                LLM_MODEL or DEFAULT_MODELS["groq"],
                prompt,
            )
        elif provider == "openrouter":
            text = _call_openai_like(
                "https://openrouter.ai/api/v1/chat/completions",
                OPENROUTER_API_KEY or LLM_API_KEY,
                LLM_MODEL or DEFAULT_MODELS["openrouter"],
                prompt,
                extra_headers={"HTTP-Referer": "https://magicpin.com"},
            )
        elif provider == "ollama":
            text = _call_ollama(prompt)
        else:
            return None
        return _parse_json(text)
    except Exception:
        return None


def _call_anthropic(prompt: str) -> str:
    api_key = ANTHROPIC_API_KEY or LLM_API_KEY
    if not api_key:
        raise RuntimeError("missing Anthropic API key")
    model = LLM_MODEL or DEFAULT_MODELS["anthropic"]

    if _ANTHROPIC_SDK_AVAILABLE:
        client = _anthropic_sdk.Anthropic(api_key=api_key)
        message = client.messages.create(
            model=model,
            max_tokens=700,
            system=[
                {
                    "type": "text",
                    "text": SYSTEM_PROMPT,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            messages=[{"role": "user", "content": prompt}],
        )
        return message.content[0].text

    # Fallback to raw HTTP if SDK not installed
    body = {
        "model": model,
        "max_tokens": 700,
        "system": [
            {
                "type": "text",
                "text": SYSTEM_PROMPT,
                "cache_control": {"type": "ephemeral"},
            }
        ],
        "messages": [{"role": "user", "content": prompt}],
    }
    req = urlrequest.Request(
        "https://api.anthropic.com/v1/messages",
        data=json.dumps(body).encode("utf-8"),
        headers={
            "x-api-key": api_key,
            "Content-Type": "application/json",
            "anthropic-version": "2023-06-01",
            "anthropic-beta": "prompt-caching-2024-07-31",
        },
    )
    data = _read_json(req)
    return data["content"][0]["text"]


def _call_gemini(prompt: str) -> str:
    api_key = GOOGLE_API_KEY or LLM_API_KEY
    if not api_key:
        raise RuntimeError("missing Gemini API key")
    model = LLM_MODEL or DEFAULT_MODELS["gemini"]
    body = {
        "contents": [{"parts": [{"text": f"{SYSTEM_PROMPT}\n\n{prompt}"}]}],
        "generationConfig": {
            "temperature": 0.2,
            "maxOutputTokens": 700,
            "responseMimeType": "application/json",
        },
    }
    req = urlrequest.Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    data = _read_json(req)
    return data["candidates"][0]["content"]["parts"][0]["text"]


def _call_openai_like(
    url: str,
    api_key: str,
    model: str,
    prompt: str,
    extra_headers: Optional[dict[str, str]] = None,
) -> str:
    if not api_key:
        raise RuntimeError("missing OpenAI-compatible API key")
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.2,
        "max_tokens": 700,
    }
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    if extra_headers:
        headers.update(extra_headers)
    req = urlrequest.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers)
    data = _read_json(req)
    return data["choices"][0]["message"]["content"]


def _call_ollama(prompt: str) -> str:
    body = {
        "model": LLM_MODEL or DEFAULT_MODELS["ollama"],
        "prompt": f"{SYSTEM_PROMPT}\n\n{prompt}",
        "stream": False,
        "options": {"temperature": 0.2},
    }
    req = urlrequest.Request(
        f"{OLLAMA_URL.rstrip('/')}/api/generate",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    data = _read_json(req, timeout=60)
    return data["response"]


def _read_json(req: urlrequest.Request, timeout: int = 25) -> dict:
    try:
        resp = urlrequest.urlopen(req, timeout=timeout)
        return json.loads(resp.read().decode("utf-8"))
    except urlerror.HTTPError as exc:
        details = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"LLM HTTP {exc.code}: {details}") from exc


def _parse_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    match = re.search(r"\{[\s\S]*\}", text)
    if not match:
        raise ValueError("LLM returned no JSON object")
    return json.loads(match.group())


def _validate_result(result: dict, trigger: dict, customer: Optional[dict]) -> dict:
    send_as = "merchant_on_behalf" if customer else "vera"
    cta = result.get("cta", "open_ended")
    if cta not in {"open_ended", "binary_yes_no", "binary_choice", "none"}:
        cta = "open_ended"
    return {
        "body": str(result.get("body", "")).strip(),
        "cta": cta,
        "send_as": result.get("send_as") if result.get("send_as") in {"vera", "merchant_on_behalf"} else send_as,
        "suppression_key": result.get("suppression_key") or trigger.get("suppression_key", ""),
        "rationale": result.get("rationale") or "LLM-composed message aligned to trigger and merchant context.",
    }


def _fallback_compose(
    category: dict, merchant: dict, trigger: dict, customer: Optional[dict] = None
) -> dict:
    if customer:
        return _fallback_customer_message(category, merchant, trigger, customer)

    kind = trigger.get("kind", "")
    payload = trigger.get("payload", {})
    identity = merchant.get("identity", {})
    first = identity.get("owner_first_name") or identity.get("name", "there").split()[0]
    name = _salutation(category, first)
    merchant_name = identity.get("name", "your profile")
    body = ""
    cta = "open_ended"

    perf = merchant.get("performance", {})

    if kind in {"research_digest", "cde_opportunity", "regulation_change"}:
        item = _find_digest_item(category, payload)
        if item:
            body = f"{name}, worth a look: {item.get('title')} ({item.get('source')}). {item.get('actionable', 'Want me to turn this into a patient-ready post?')}"
        else:
            body = f"{name}, a new {category.get('slug', 'category')} update landed today. Want me to summarize what it changes for {merchant_name}?"
        cta = "open_ended"
    elif kind in {"perf_dip", "seasonal_perf_dip"}:
        metric = payload.get("metric", "calls")
        delta_raw = payload.get("delta_pct")
        delta = _pct(delta_raw)
        baseline = payload.get("vs_baseline") or perf.get("calls", "your baseline")
        body = f"{name}, {metric} are down {delta} in the last {payload.get('window', '7d')} vs your usual {baseline}. Want me to draft one recovery post using your best offer?"
        cta = "binary_yes_no"
    elif kind == "perf_spike":
        metric = payload.get("metric", "calls")
        delta_raw = payload.get("delta_pct")
        delta = _pct(delta_raw)
        driver = payload.get("likely_driver", "recent profile activity").replace("_", " ")
        body = f"{name}, {metric} are up {delta} this week, likely from {driver}. Want me to double down with a follow-up post today?"
        cta = "binary_yes_no"
    elif kind == "milestone_reached":
        value_now = payload.get("value_now")
        milestone = payload.get("milestone_value")
        if value_now and milestone:
            body = f"{name}, {merchant_name} is at {value_now} reviews, just {milestone - value_now} short of {milestone}. Want me to draft a polite review ask for today's happy customers?"
        else:
            offer = _best_offer(category, merchant)
            body = f"{name}, {merchant_name} just hit a growth milestone. Capitalise with a quick post around {offer}. Want me to draft it?"
        cta = "binary_yes_no"
    elif kind == "competitor_opened":
        comp = payload.get("competitor_name")
        dist = payload.get("distance_km")
        if comp and dist:
            body = f"{name}, {comp} opened {dist} km away on {payload.get('opened_date')} with {payload.get('their_offer')}. Want a sharper counter-post highlighting your rating and track record?"
        else:
            offer = _best_offer(category, merchant)
            body = f"{name}, a new competitor just opened nearby. Your profile and {offer} are your counter — want me to draft a differentiation post?"
        cta = "binary_yes_no"
    elif kind == "active_planning_intent":
        topic = payload.get("intent_topic", "your idea").replace("_", " ")
        last_msg = payload.get("merchant_last_message", "")
        offer = _best_offer(category, merchant)
        # If merchant already said yes or asked "what would it look like", go action mode
        action_words = ["yes", "good idea", "what would", "what should", "how would", "let's do", "lets do", "go ahead"]
        if any(w in last_msg.lower() for w in action_words):
            body = (
                f"{name}, here's the structure for {topic}: anchor the price 10-15% below your current offer "
                f"(e.g. {offer} base), with a clear minimum-order commitment. I've drafted the WhatsApp + Google post. "
                f"Want to go live today? Reply YES."
            )
        else:
            body = f"{name}, I can turn {topic} into a concrete offer like {offer}. Should I draft the exact WhatsApp + Google post?"
        cta = "binary_yes_no"
    elif kind == "curious_ask_due":
        ask = payload.get("ask_template", "this week's demand").replace("_", " ")
        offer = _best_offer(category, merchant)
        body = f"{name}, quick one: what's your most-requested service this week? I'll match it against what similar {category.get('slug', 'local')} businesses are promoting right now and draft a timely post around it."
        cta = "open_ended"
    elif kind in {"renewal_due", "winback_eligible", "dormant_with_vera"}:
        days = payload.get("days_remaining") or payload.get("days_since_expiry") or payload.get("days_since_last_merchant_message")
        if days:
            signal = "days remaining" if payload.get("days_remaining") else "days quiet"
            body = f"{name}, quick check: {days} {signal} and your profile still has missed growth signals. Want me to show the 2 actions most likely to recover calls this week?"
        else:
            body = f"{name}, your profile has some missed growth signals from the last few weeks. Want me to show the 2 quick actions most likely to recover calls?"
        cta = "binary_yes_no"
    elif kind in {"festival_upcoming", "ipl_match_today", "category_seasonal", "supply_alert", "gbp_unverified", "review_theme_emerged"}:
        body = _fallback_event_message(category, merchant, trigger)
        cta = "binary_yes_no"
    else:
        offer = _best_offer(category, merchant)
        body = f"{name}, I found one timely profile action for {merchant_name}: lead with {offer} and your latest numbers. Want me to draft it?"
        cta = "binary_yes_no"

    return {
        "body": _clean(body),
        "cta": cta,
        "send_as": "vera",
        "suppression_key": trigger.get("suppression_key", ""),
        "rationale": f"Rule-based fallback for {kind}, anchored to merchant and trigger context.",
    }


def _fallback_customer_message(category: dict, merchant: dict, trigger: dict, customer: dict) -> dict:
    identity = merchant.get("identity", {})
    customer_name = customer.get("identity", {}).get("name", "there")
    merchant_name = identity.get("name", "the clinic")
    payload = trigger.get("payload", {})
    kind = trigger.get("kind", "")

    kind_trigger = trigger.get("kind", "")
    if kind_trigger == "recall_due":
        service = payload.get("service_due", "follow-up").replace("_", " ")
        due = payload.get("due_date")
        slot = _first_slot(payload)
        due_str = f" around {due}" if due else ""
        body = f"Hi {customer_name}, this is {merchant_name}. Your {service} is due{due_str}. {slot} is available — reply YES to book or STOP to opt out."
    elif kind_trigger == "chronic_refill_due":
        meds = payload.get("molecule_list", [])
        deadline = (payload.get("stock_runs_out_iso") or "")[:10]
        if meds:
            med_str = ", ".join(meds[:3])
            deadline_str = f" Stock runs out {deadline}." if deadline else ""
            body = f"Hi {customer_name}, this is {merchant_name}.{deadline_str} Time to refill: {med_str}. Reply YES to order now or STOP."
        else:
            body = f"Hi {customer_name}, this is {merchant_name}. Your regular medicines may be due for a refill. Reply YES to order or STOP."
    elif kind_trigger in {"customer_lapsed_hard", "trial_followup", "wedding_package_followup"}:
        slot = _first_slot(payload)
        body = f"Hi {customer_name}, this is {merchant_name}. We noticed it's been a while — your next session is overdue. {slot} available. Reply YES to book or STOP."
    elif kind_trigger == "appointment_tomorrow":
        body = f"Hi {customer_name}, this is {merchant_name}. Reminder: your appointment is tomorrow. Reply RESCHEDULE if you need to change timing, or STOP to opt out."
    elif kind_trigger == "customer_lapsed_soft":
        offer = _best_offer(category, merchant)
        body = f"Hi {customer_name}, this is {merchant_name}. It's been a while since your last visit — we have {offer} available. Reply YES to book or STOP to opt out."
    else:
        body = f"Hi {customer_name}, this is {merchant_name}. We have a timely update for you. Reply YES for details or STOP."

    return {
        "body": _clean(body),
        "cta": "binary_yes_no",
        "send_as": "merchant_on_behalf",
        "suppression_key": trigger.get("suppression_key", ""),
        "rationale": f"Customer-facing fallback for {kind} using consented relationship context.",
    }


def _fallback_event_message(category: dict, merchant: dict, trigger: dict) -> str:
    kind = trigger.get("kind", "")
    payload = trigger.get("payload", {})
    identity = merchant.get("identity", {})
    first = identity.get("owner_first_name") or identity.get("name", "there").split()[0]
    name = _salutation(category, first)

    if kind == "festival_upcoming":
        festival = payload.get("festival") or "upcoming festival"
        date = payload.get("date") or "soon"
        return f"{name}, {festival} is coming on {date}. Want me to draft a service+price festive post using {_best_offer(category, merchant)}?"
    if kind == "ipl_match_today":
        match = payload.get("match") or "tonight's IPL match"
        city = payload.get("city") or "your city"
        match_time = (payload.get("match_time_iso") or "tonight")[:16].replace("T", " ") + " IST"
        return f"{name}, {match} tonight at {match_time} in {city}. Want a match-night WhatsApp offer around {_best_offer(category, merchant)}?"
    if kind == "category_seasonal":
        raw_trends = payload.get("trends", [])[:4]
        clean = []
        for t in raw_trends:
            # "ORS_demand_+40" → "ORS demand +40%"
            t2 = t.replace("_demand_", " demand ").replace("_+", " +").replace("_-", " -")
            if not t2.endswith("%") and any(c.isdigit() for c in t2):
                t2 += "%"
            clean.append(t2)
        trend_str = ", ".join(clean[:3])
        merchant_name2 = identity.get("name", "your store")
        return f"{name}, demand shift this season: {trend_str}. Want me to turn this into a shelf/profile action list for {merchant_name2}?"
    if kind == "supply_alert":
        batches = ", ".join(payload.get("affected_batches", [])[:2])
        return f"{name}, supply alert: {payload.get('molecule')} batches {batches} from {payload.get('manufacturer')} are flagged. Want a quick customer-safe response draft?"
    if kind == "gbp_unverified":
        return f"{name}, your Google profile is still unverified; verification can unlock about {_pct(payload.get('estimated_uplift_pct'))} more visibility. Want me to guide the phone/postcard step?"
    if kind == "review_theme_emerged":
        return f"{name}, {payload.get('occurrences_30d')} reviews now mention {payload.get('theme')}; one says \"{payload.get('common_quote', '')}\". Want me to draft a calm owner response?"
    return f"{name}, I found a timely profile action for today. Want me to draft it?"


def _find_digest_item(category: dict, payload: dict) -> Optional[dict]:
    wanted = payload.get("top_item_id") or payload.get("digest_item_id") or payload.get("alert_id")
    for item in category.get("digest", []):
        if wanted and item.get("id") == wanted:
            return item
    return category.get("digest", [None])[0]


def _best_offer(category: dict, merchant: dict) -> str:
    for offer in merchant.get("offers", []):
        if offer.get("status") == "active" and offer.get("title"):
            return offer["title"]
    for offer in category.get("offer_catalog", []):
        if offer.get("title"):
            return offer["title"]
    return "a concrete service+price offer"


def _salutation(category: dict, first_name: str) -> str:
    if category.get("slug") == "dentists" and not first_name.lower().startswith("dr"):
        return f"Dr. {first_name}"
    return first_name


def _pct(value: Any) -> str:
    if isinstance(value, (int, float)):
        return f"{abs(value) * 100:.0f}%"
    return str(value or "noticeably")


def _first_slot(payload: dict) -> str:
    slots = payload.get("available_slots") or payload.get("next_session_options") or []
    if slots:
        return slots[0].get("label", "one slot")
    return "A convenient slot"


def _clean(body: str) -> str:
    return re.sub(r"\s+", " ", body).strip()
