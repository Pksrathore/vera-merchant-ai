#!/usr/bin/env python3
"""
magicpin AI Challenge - Conversation Handlers

Handles multi-turn dialogues with fast heuristics plus optional Gemini-backed
intent detection.
"""
import os
import json
from typing import Optional, List, Dict
from urllib import request as urlrequest, error as urlerror

# =============================================================================
# CONFIGURATION
# =============================================================================

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
LLM_INTENT_MODEL = "gemini-1.5-flash"

# =============================================================================
# AUTO-REPLY DETECTION
# =============================================================================

AUTO_REPLY_PHRASES = [
    "thank you for contacting",
    "will respond shortly",
    "automated assistant",
    "thank you for your message",
    "our team will get back",
    "business hours",
    "auto reply",
    "thanks for reaching out",
    "we appreciate your message",
    "canned response",
    "out of office"
]

def detect_auto_reply(conversation: list, current_message: str) -> bool:
    current_lower = current_message.lower().strip()
    for phrase in AUTO_REPLY_PHRASES:
        if phrase in current_lower:
            return True
    if len(conversation) >= 2:
        previous_msgs = [
            t.get("msg", "").lower().strip()
            for t in conversation[:-1][-4:]
            if t.get("from") == "merchant"
        ]
        if previous_msgs.count(current_lower) >= 1:
            return True
    return False

# =============================================================================
# LLM INTENT DETECTION
# =============================================================================

def llm_detect_intent(message: str) -> str:
    """Use Gemini Flash to detect intent for ambiguous messages via HTTP."""
    if not GOOGLE_API_KEY:
        return "neutral"

    try:
        prompt = (
            f"Classify the merchant's message intent into exactly one word: "
            f"action, negative, question, hostile, or neutral.\n"
            f"Merchant Message: \"{message}\"\nCategory:"
        )
        body = json.dumps({
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.0, "maxOutputTokens": 10},
        }).encode("utf-8")
        req = urlrequest.Request(
            f"https://generativelanguage.googleapis.com/v1beta/models/{LLM_INTENT_MODEL}:generateContent?key={GOOGLE_API_KEY}",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        resp = urlrequest.urlopen(req, timeout=8)
        data = json.loads(resp.read().decode("utf-8"))
        text = data["candidates"][0]["content"]["parts"][0]["text"].strip().lower()
        for valid in ["action", "negative", "question", "hostile", "neutral"]:
            if valid in text:
                return valid
        return "neutral"
    except Exception:
        return "neutral"

# =============================================================================
# INTENT DETECTION (HYBRID)
# =============================================================================

def detect_intent(message: str) -> str:
    msg_lower = message.lower().strip()

    # Heuristics for speed
    action_phrases = [
        "let's do it", "lets do it", "go ahead", "please proceed",
        "yes do it", "ok do it", "okay do it", "i want to join",
        "i want to list", "sign me up", "proceed", "i'm interested",
        "i am interested", "sounds interesting", "what next", "whats next",
        "send it", "draft it", "create it", "update it", "add it",
        "yes please", "haan", "kar do"
    ]
    if any(p in msg_lower for p in action_phrases): return "action"

    hostile_phrases = ["spam", "useless", "idiot", "fraud", "harass"]
    if any(p in msg_lower for p in hostile_phrases):
        return "hostile"

    negative_phrases = [
        "not interested", "stop messaging", "stop message", "remove me",
        "unsubscribe", "no thanks", "don't contact", "dont contact"
    ]
    if any(p in msg_lower for p in negative_phrases): return "negative"

    if msg_lower.endswith("?") or msg_lower.startswith(("how", "what", "why", "when", "where", "can you", "price", "cost")):
        return "question"

    # Fallback to LLM for everything else
    return llm_detect_intent(message)

# =============================================================================
# LANGUAGE DETECTION
# =============================================================================

def detect_language(message: str) -> str:
    hindi_chars = any('ऀ' <= c <= 'ॿ' for c in message)
    if hindi_chars: return "hi"
    
    hinglish_words = ["hai", "ho", "hain", "kya", "mera", "meri", "nahi", "haan", "theek"]
    if sum(1 for word in hinglish_words if word in message.lower()) >= 2:
        return "mixed"
    return "en"

# =============================================================================
# REPLY COMPOSER
# =============================================================================

RESPONSES = {
    "action_confirm": {
        "en": "Great! I'm on it. I'll get this done and update you shortly.",
        "mixed": "Badhiya! I'm on it. I'll get this done and update you shortly."
    },
    "negative_exit": {
        "en": "No problem at all. I won't message you again. Best wishes!",
        "mixed": "Koi baat nahi. I won't message you again. Best wishes!"
    },
    "hostile_exit": {
        "en": "I understand. I'll stop messaging you. Apologies for the inconvenience.",
        "mixed": "Samajh gayi. I'll stop messaging you. Apologies."
    },
    "question_generic": {
        "en": "Good question! Let me help you with that. What specifically would you like to know?",
        "mixed": "Accha sawaal! Let me help you with that. Kya specifically jaanna chahte hain?"
    },
    "neutral_continue": {
        "en": "Thanks for the update! Anything else I can help with?",
        "mixed": "Update ke liye shukriya! Kuch aur madad kar sakti hoon?"
    }
}

def compose_reply(conversation: list, merchant_message: str, category: dict = None, merchant: dict = None) -> dict:
    language = detect_language(merchant_message)
    if detect_auto_reply(conversation, merchant_message):
        # Count prior auto-reply turns in this conversation
        prior_merchant_turns = [t.get("msg", "") for t in conversation[:-1] if t.get("from") == "merchant"]
        prior_auto_count = sum(1 for m in prior_merchant_turns if detect_auto_reply([], m))
        if prior_auto_count >= 1:
            return {"action": "end", "rationale": "Auto-reply detected repeatedly — gracefully exiting"}
        return {"action": "wait", "wait_seconds": 300, "rationale": "Auto-reply detected — backing off once"}

    intent = detect_intent(merchant_message)
    action_type = "send" if intent in ["action", "question", "neutral"] else "end"
    
    resp_key = {
        "action": "action_confirm",
        "negative": "negative_exit",
        "hostile": "hostile_exit",
        "question": "question_generic",
        "neutral": "neutral_continue"
    }.get(intent, "neutral_continue")

    response = RESPONSES[resp_key].get(language, RESPONSES[resp_key]["en"])
    
    return {
        "action": action_type,
        "body": response,
        "cta": "none" if intent == "action" else "open_ended",
        "rationale": f"Intent: {intent}, Lang: {language}"
    }
