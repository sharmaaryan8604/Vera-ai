import re
from typing import Dict, Any
import llm_client
from store import store

AUTO_REPLY_PATTERNS = [
    r"thank you for contacting",
    r"our team will respond",
    r"automated assistant",
    r"out of office",
    r"currently unavailable",
    r"hamari team tak pahuncha",
    r"we will get back to you shortly",
]

HOSTILE_PATTERNS = [
    r"\bstop\b",
    r"\bspam\b",
    r"\bunsubscribe\b",
    r"not interested",
    r"don't message",
    r"dont message",
    r"band karo",
    r"useless",
]

INTENT_PATTERNS = [
    r"let'?s do it",
    r"lets do it",
    r"what'?s next",
    r"whats next",
    r"i want to join",
    r"judna hai",
    r"go ahead",
    r"update kar do",
    r"\byes\b",
    r"\bproceed\b",
    r"kar dijiye",
]


def _matches_any(text: str, patterns: list[str]) -> bool:
    lower = text.lower().strip()
    return any(re.search(p, lower) for p in patterns)


def respond(conversation_id: str, merchant_id: str, message: str, turn_number: int) -> Dict[str, Any]:
    msg_norm = message.strip().lower()
    history = store.merchant_reply_history[merchant_id]
    repeat_count = history.count(msg_norm)
    history.append(msg_norm)

    # 1. Hostile / Opt-out -> graceful immediate exit
    if _matches_any(message, HOSTILE_PATTERNS):
        return {
            "action": "end",
            "body": "Understood—I won't message you again. Wishing you the best with your business.",
        }

    # 2. Auto-reply detection (repeat or canned phrase)
    is_auto = _matches_any(message, AUTO_REPLY_PATTERNS) or repeat_count >= 1
    if is_auto:
        if repeat_count >= 1 or turn_number >= 3:
            return {
                "action": "end",
                "body": "Got it, looks like an automated reply—I'll connect with the owner directly later.",
            }
        return {
            "action": "wait",
            "wait_seconds": 3600,
            "body": "",
        }

    # 3. Explicit commitment / intent -> immediate ACTION mode (no re-qualifying)
    if _matches_any(message, INTENT_PATTERNS):
        merchant = store.merchants.get(merchant_id, {})
        m_name = merchant.get("identity", {}).get("name", "your business")
        return {
            "action": "send",
            "body": (
                f"Done—moving straight to setup for {m_name}. "
                "Here is the next step: I'm sending over the ready draft now. "
                "Reply CONFIRM to publish it live."
            ),
        }

    # 4. General multi-turn reply via LLM
    merchant = store.merchants.get(merchant_id, {})
    system = (
        "You are Vera, magicpin's WhatsApp assistant. Reply concisely in the merchant's language. "
        "Be helpful, concrete, and never ask redundant qualifying questions."
    )
    prompt = f"Merchant: {merchant.get('identity', {})}\nMerchant said: \"{message}\"\nReply in 1-2 short sentences."
    reply_text = llm_client.complete(system, prompt, temperature=0.0, max_tokens=200).strip()
    return {"action": "send", "body": reply_text}