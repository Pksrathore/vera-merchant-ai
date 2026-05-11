#!/usr/bin/env python3
"""
Vera Bot — Comprehensive Endpoint Test Suite
Tests all 5 endpoints + conversation flows without needing an LLM judge key.
"""
import json
import time
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib import request as urlrequest, error as urlerror

BOT = "http://localhost:8080"
DATASET = Path(__file__).parent / "dataset"
PASS = 0; FAIL = 0; WARN = 0

def _ts():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

def req(method, path, body=None, expected=200):
    global PASS, FAIL
    url = f"{BOT}{path}"
    data = json.dumps(body).encode() if body else None
    r = urlrequest.Request(url, data=data, method=method,
                           headers={"Content-Type": "application/json"})
    try:
        resp = urlrequest.urlopen(r, timeout=15)
        code = resp.status
        d = json.loads(resp.read())
    except urlerror.HTTPError as e:
        code = e.code
        try: d = json.loads(e.read())
        except: d = {}
    return code, d

def ok(label, cond, detail=""):
    global PASS, FAIL
    sym = "\033[92m[PASS]\033[0m" if cond else "\033[91m[FAIL]\033[0m"
    print(f"{sym} {label}" + (f"  →  {detail}" if detail else ""))
    if cond: PASS += 1
    else: FAIL += 1
    return cond

def section(title):
    print(f"\n\033[96m\033[1m{'─'*60}\033[0m")
    print(f"\033[96m\033[1m  {title}\033[0m")
    print(f"\033[96m\033[1m{'─'*60}\033[0m")

# ─────────────────────────────────────────────────────────────
# Load dataset
# ─────────────────────────────────────────────────────────────
cats = {}
for f in (DATASET / "categories").glob("*.json"):
    d = json.load(open(f)); cats[d["slug"]] = d

merchants_raw = json.load(open(DATASET / "merchants_seed.json"))
merchants = {m["merchant_id"]: m for m in merchants_raw.get("merchants", [])}

triggers_raw = json.load(open(DATASET / "triggers_seed.json"))
triggers = {t["id"]: t for t in triggers_raw.get("triggers", [])}

customers_raw = json.load(open(DATASET / "customers_seed.json"))
customers = {c["customer_id"]: c for c in customers_raw.get("customers", [])}

print(f"\033[1mLoaded:\033[0m {len(cats)} categories, {len(merchants)} merchants, "
      f"{len(triggers)} triggers, {len(customers)} customers")

# ─────────────────────────────────────────────────────────────
section("1. HEALTH & METADATA")
# ─────────────────────────────────────────────────────────────
code, d = req("GET", "/v1/healthz")
ok("healthz returns 200", code == 200, str(d.get("status")))
ok("healthz has uptime_seconds", "uptime_seconds" in d)
ok("healthz has contexts_loaded", "contexts_loaded" in d)

code, d = req("GET", "/v1/metadata")
ok("metadata returns 200", code == 200)
ok("metadata has team_name", bool(d.get("team_name")))
ok("metadata has model", bool(d.get("model")))
ok("metadata has approach", bool(d.get("approach")))
ok("metadata has contact_email", bool(d.get("contact_email")))
print(f"  Team: {d.get('team_name')}  Model: {d.get('model')}")

# ─────────────────────────────────────────────────────────────
section("2. CONTEXT PUSH")
# ─────────────────────────────────────────────────────────────
pushed_cats = 0
for slug, cat in cats.items():
    code, d = req("POST", "/v1/context", {
        "scope": "category", "context_id": slug, "version": 1,
        "payload": cat, "delivered_at": _ts()
    })
    if ok(f"category/{slug}", code == 200 and d.get("accepted"), d.get("ack_id", "")):
        pushed_cats += 1

pushed_merchants = 0
for mid, m in list(merchants.items())[:8]:
    code, d = req("POST", "/v1/context", {
        "scope": "merchant", "context_id": mid, "version": 1,
        "payload": m, "delivered_at": _ts()
    })
    short = mid.split("_")[1] if "_" in mid else mid[:12]
    if ok(f"merchant/{short}", code == 200 and d.get("accepted")):
        pushed_merchants += 1

# Idempotent re-push (same version)
code, d = req("POST", "/v1/context", {
    "scope": "merchant", "context_id": list(merchants.keys())[0], "version": 1,
    "payload": list(merchants.values())[0], "delivered_at": _ts()
})
ok("idempotent same-version push accepted", code == 200 and d.get("accepted") and d.get("idempotent"))

# Stale version should 409
code, d = req("POST", "/v1/context", {
    "scope": "merchant", "context_id": list(merchants.keys())[0], "version": 0,
    "payload": {}, "delivered_at": _ts()
})
ok("stale version returns 409", code == 409, d.get("reason", ""))

# Invalid scope
code, d = req("POST", "/v1/context", {
    "scope": "unknown_scope", "context_id": "x", "version": 1,
    "payload": {}, "delivered_at": _ts()
})
ok("invalid scope returns 400", code == 400, d.get("reason", ""))

# Push triggers
pushed_trigs = 0
for tid, t in triggers.items():
    code, d = req("POST", "/v1/context", {
        "scope": "trigger", "context_id": tid, "version": 1,
        "payload": t, "delivered_at": _ts()
    })
    if d.get("accepted"): pushed_trigs += 1

print(f"  Pushed {pushed_trigs}/{len(triggers)} triggers")

# Push customers
for cid, c in list(customers.items())[:5]:
    req("POST", "/v1/context", {
        "scope": "customer", "context_id": cid, "version": 1,
        "payload": c, "delivered_at": _ts()
    })

# ─────────────────────────────────────────────────────────────
section("3. TICK — message composition")
# ─────────────────────────────────────────────────────────────
all_trig_ids = list(triggers.keys())
code, d = req("POST", "/v1/tick", {"now": _ts(), "available_triggers": all_trig_ids})
ok("tick returns 200", code == 200)
actions = d.get("actions", [])
ok("tick returns actions list", isinstance(actions, list))
ok(f"tick produced actions (got {len(actions)})", len(actions) > 0)

conv_ids = []
for i, action in enumerate(actions[:6]):
    ok(f"action[{i}] has body", bool(action.get("body", "").strip()))
    ok(f"action[{i}] has valid cta",
       action.get("cta") in {"open_ended","binary_yes_no","binary_choice","none"})
    ok(f"action[{i}] has send_as", action.get("send_as") in {"vera","merchant_on_behalf"})
    ok(f"action[{i}] has conversation_id", bool(action.get("conversation_id")))
    ok(f"action[{i}] has template_name", bool(action.get("template_name")))
    ok(f"action[{i}] body not None-literal", "None" not in action.get("body",""))
    conv_ids.append((action.get("conversation_id"), action.get("merchant_id")))
    if i < 3:
        body_preview = action["body"][:100].replace("\n", " ")
        print(f"  \033[2m[{action.get('send_as')}] {body_preview}...\033[0m")

# Second tick — suppression dedup: already-sent triggers must not fire again
# (first tick capped at 20; remaining unsent triggers may fire, but already-sent must not)
code2, d2 = req("POST", "/v1/tick", {"now": _ts(), "available_triggers": all_trig_ids})
ok("second tick returns 200", code2 == 200)
actions2 = d2.get("actions", [])
sent_trig_ids = {a.get("trigger_id") for a in actions}
duplicates = [a for a in actions2 if a.get("trigger_id") in sent_trig_ids]
ok("suppression dedup: already-sent triggers never re-fire",
   len(duplicates) == 0, f"{len(duplicates)} duplicates")

# Max 20 cap
code3, d3 = req("POST", "/v1/tick", {"now": _ts(), "available_triggers": all_trig_ids * 5})
ok("tick caps at ≤20 actions", len(d3.get("actions", [])) <= 20,
   f"got {len(d3.get('actions', []))}")

# ─────────────────────────────────────────────────────────────
section("4. REPLY — conversation flows")
# ─────────────────────────────────────────────────────────────
mid = list(merchants.keys())[0]

# 4a. Action intent
code, d = req("POST", "/v1/reply", {
    "conversation_id": "conv_test_action",
    "merchant_id": mid, "customer_id": None,
    "from_role": "merchant",
    "message": "Yes, let's do it. Go ahead.",
    "received_at": _ts(), "turn_number": 2
})
ok("reply(action intent) returns 200", code == 200)
ok("reply(action intent) has body", bool(d.get("body", "").strip()))
ok("reply(action intent) is action/send", d.get("action") == "send")
print(f"  \033[2mAction reply: {d.get('body','')[:80]}...\033[0m")

# 4b. Question intent
code, d = req("POST", "/v1/reply", {
    "conversation_id": "conv_test_question",
    "merchant_id": mid, "customer_id": None,
    "from_role": "merchant",
    "message": "What is the price for this offer?",
    "received_at": _ts(), "turn_number": 2
})
ok("reply(question) returns 200", code == 200)
ok("reply(question) has body", bool(d.get("body", "").strip()))
ok("reply(question) action is send", d.get("action") == "send")

# 4c. Negative intent — should end
code, d = req("POST", "/v1/reply", {
    "conversation_id": "conv_test_negative",
    "merchant_id": mid, "customer_id": None,
    "from_role": "merchant",
    "message": "Not interested. Stop messaging me.",
    "received_at": _ts(), "turn_number": 2
})
ok("reply(negative) returns 200", code == 200)
ok("reply(negative) ends conversation", d.get("action") == "end",
   f"action={d.get('action')}")

# 4d. Hostile intent — should end
code, d = req("POST", "/v1/reply", {
    "conversation_id": "conv_test_hostile",
    "merchant_id": mid, "customer_id": None,
    "from_role": "merchant",
    "message": "This is spam and harassment. Fraud!",
    "received_at": _ts(), "turn_number": 2
})
ok("reply(hostile) returns 200", code == 200)
ok("reply(hostile) ends conversation", d.get("action") == "end",
   f"action={d.get('action')}")

# 4e. Auto-reply detection — first hit → wait
code, d = req("POST", "/v1/reply", {
    "conversation_id": "conv_test_auto1",
    "merchant_id": mid, "customer_id": None,
    "from_role": "merchant",
    "message": "Thank you for contacting us! Our team will respond shortly.",
    "received_at": _ts(), "turn_number": 2
})
ok("reply(auto-reply #1) waits", d.get("action") == "wait",
   f"action={d.get('action')}")
ok("reply(auto-reply #1) has wait_seconds", d.get("wait_seconds", 0) > 0)

# 4f. Auto-reply detection — repeat → end
code, d2 = req("POST", "/v1/reply", {
    "conversation_id": "conv_test_auto1",
    "merchant_id": mid, "customer_id": None,
    "from_role": "merchant",
    "message": "Thank you for contacting us! Our team will respond shortly.",
    "received_at": _ts(), "turn_number": 3
})
ok("reply(auto-reply #2) ends conversation", d2.get("action") == "end",
   f"action={d2.get('action')}")

# 4g. Hindi / Hinglish message
code, d = req("POST", "/v1/reply", {
    "conversation_id": "conv_test_hindi",
    "merchant_id": mid, "customer_id": None,
    "from_role": "merchant",
    "message": "Haan, mujhe yeh offer pasand hai",
    "received_at": _ts(), "turn_number": 2
})
ok("reply(hinglish) returns 200", code == 200)
ok("reply(hinglish) has body", bool(d.get("body", "").strip()))

# ─────────────────────────────────────────────────────────────
section("5. TEARDOWN")
# ─────────────────────────────────────────────────────────────
code, d = req("POST", "/v1/teardown")
ok("teardown returns 200", code == 200)
ok("teardown status ok", d.get("status") == "ok")
ok("teardown has wiped_at", bool(d.get("wiped_at")))

# After teardown, contexts are gone → tick produces 0 actions
code, d = req("POST", "/v1/tick", {"now": _ts(), "available_triggers": all_trig_ids})
ok("tick after teardown returns 0 actions (state wiped)", len(d.get("actions",[])) == 0,
   f"got {len(d.get('actions',[]))}")

# ─────────────────────────────────────────────────────────────
section("6. SUBMISSION.JSONL VALIDATION")
# ─────────────────────────────────────────────────────────────
jsonl = Path(__file__).parent / "submission.jsonl"
rows = []
if jsonl.exists():
    for i, line in enumerate(open(jsonl)):
        line = line.strip()
        if not line: continue
        try:
            row = json.loads(line)
            rows.append(row)
        except Exception as e:
            ok(f"jsonl line {i+1} valid JSON", False, str(e))
    ok(f"submission.jsonl has ≥30 rows", len(rows) >= 30, f"got {len(rows)}")

    none_count = sum(1 for r in rows if "None" in r.get("body","") or "None" in r.get("rationale",""))
    ok("no None literals in messages", none_count == 0, f"{none_count} rows with 'None'")

    has_body = sum(1 for r in rows if r.get("body","").strip())
    ok(f"all rows have body ({has_body}/{len(rows)})", has_body == len(rows))

    valid_cta = {"open_ended","binary_yes_no","binary_choice","none"}
    bad_cta = sum(1 for r in rows if r.get("cta") not in valid_cta)
    ok(f"all rows have valid cta", bad_cta == 0, f"{bad_cta} invalid")

    has_rationale = sum(1 for r in rows if r.get("rationale","").strip())
    ok(f"all rows have rationale ({has_rationale}/{len(rows)})", has_rationale == len(rows))
else:
    ok("submission.jsonl exists", False, "file not found")

# ─────────────────────────────────────────────────────────────
section("RESULTS")
# ─────────────────────────────────────────────────────────────
total = PASS + FAIL
pct = (PASS / total * 100) if total else 0
color = "\033[92m" if pct >= 80 else "\033[93m" if pct >= 60 else "\033[91m"
print(f"\n  {color}\033[1m{PASS}/{total} tests passed ({pct:.0f}%)\033[0m\n")
sys.exit(0 if FAIL == 0 else 1)
