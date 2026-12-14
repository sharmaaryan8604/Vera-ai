import json
import re
import time
from typing import List, Optional
import llm_client

CATEGORY_VOICES = {
    "dentists": (
        "Peer-clinical, collegial, evidence-based. ALWAYS address the owner as 'Dr. <FirstName>'. "
        "Format citations naturally for WhatsApp (e.g., '2,100-patient trial ... — JIDA Oct 2026 p.14', "
        "NOT academic '(n=2,100)')."
    ),
    "salons": (
        "Warm, friendly, practical, trend-savvy. Address the owner by first name. "
        "Focus on bookings, repeat footfall, and specific service+price combos."
    ),
    "restaurants": (
        "Crisp, practical, operator-to-operator. Address the owner by first name. "
        "Focus on peak-hour order volume, kitchen prep, and exact dish/combo pricing—never corporate fluff."
    ),
    "gyms": (
        "Energetic, coaching, motivational, results-driven. Address the owner/coach by first name. "
        "Focus on member retention, trial conversions, and seasonal fitness peaks."
    ),
    "pharmacies": (
        "Trustworthy, precise, compliance- and availability-focused. Address the owner by first name. "
        "Focus on stock readiness, seasonal health demand, and verified service reliability. "
        "Never make unverified medical claims."
    ),
}

TRIGGER_STRATEGY = {
    "research_digest": ("specificity + curiosity + effort_externalization", "open_ended"),
    "category_research_digest_release": ("specificity + curiosity + effort_externalization", "open_ended"),
    "regulation_change": ("urgency + operational_impact + effort_externalization", "binary_yes_stop"),
    "perf_dip": ("loss_aversion + social_proof + effort_externalization", "binary_yes_stop"),
    "perf_spike": ("reciprocity + social_proof", "open_ended"),
    "competitor_opened": ("loss_aversion + social_proof", "binary_yes_stop"),
    "festival_upcoming": ("urgency + social_proof + effort_externalization", "binary_yes_stop"),
    "weather_heatwave": ("timeliness + specificity + effort_externalization", "binary_yes_stop"),
    "local_news_event": ("timeliness + loss_aversion", "open_ended"),
    "category_trend_movement": ("curiosity + social_proof + effort_externalization", "binary_yes_stop"),
    "recall_due": ("specificity + low_friction_booking", "slot_choice"),
    "customer_lapsed_soft": ("specificity + low_friction_booking", "slot_choice"),
    "appointment_tomorrow": ("reciprocity + clarity", "binary_yes_stop"),
    "dormant_with_vera": ("asking_the_merchant + social_proof", "open_ended"),
    "review_theme_emerged": ("specificity + effort_externalization", "binary_yes_stop"),
    "milestone_reached": ("reciprocity + social_proof", "open_ended"),
    "scheduled_recurring": ("curiosity + asking_the_merchant", "open_ended"),
}

PERF_OPENING_TRIGGERS = {"perf_spike", "perf_dip"}

INTERNAL_ID_KEYS = {
    "id",
    "digest_id",
    "trigger_id",
    "merchant_id",
    "customer_id",
    "category",
    "suppression_key",
}

SYSTEM_PROMPT = """You are Vera, magicpin's WhatsApp assistant in India.
Compose ONE crisp, high-converting WhatsApp message grounded strictly in the provided JSON facts.

HARD RULES:
1. ZERO FABRICATION: Never invent numbers, dates, citations, offers, slots, occasions, or city names not explicitly present in `locality`, `trigger_payload`, `matching_digest`, `performance`, or `visit_and_slot_details`.
2. TRIGGER-FIRST OPENING & MANDATORY NUMBERS ("WHY NOW"):
   - Sentence 1 MUST immediately anchor on the specific `trigger_kind` event from `trigger_payload` or `matching_digest` (exact event/webinar/match title, regulatory deadline, competitor distance, weather, review theme, trend spike, or milestone).
   - Every message MUST include at least 2-3 verifiable numbers, prices, dates, or percentages from `trigger_payload`, `matching_digest`, `performance`, `customer_aggregate`, or `active_offers`.
   - Do NOT open with generic "<Business> saw X views..." unless `trigger_kind` is `perf_spike` or `perf_dip`. Weave profile views/CTR in Sentence 2 as supporting proof.
   - If a festival or event is >30 days away, cite its calendar date/season rather than saying "approaching in 188 days".
3. HUMAN-READABLE TEXT ONLY: Never output internal codes/IDs (like "d_2026W17"), snake_case keys, or internal jargon ("retention rate", "stale_posts", "lapsed_soft", "CTR").
4. TWO DISTINCT MODES — RESPECT THE BOUNDARY:
   - MODE A (`send_as == "vera"` — B2B message to the MERCHANT/OWNER):
     * Follow `category_voice_guide` and `voice_tone` strictly, and NEVER use any word in `vocab_taboo`.
     * Keep it scannable (3-4 short sentences max).
     * For `regulation_change`, open with the regulatory deadline/rule first, then briefly note their operational scale (e.g., monthly profile views) to motivate compliance—do NOT force unrelated discount promos.
   - MODE B (`send_as == "merchant_on_behalf"` — B2C message from the BUSINESS to its CUSTOMER):
     * If `customer_name` is non-empty, open with "Hi <customer_name>, <business_name> (<locality>) here." If `customer_name` is empty, open with "Hi there, <business_name> (<locality>) here."—NEVER invent a name or relationship title like "Grandfather".
     * NEVER mention "Vera" or "magicpin".
     * Maintain category-appropriate warmth and authority while citing exact visit/membership dates, active service+price offers, and clear reply options.
5. LANGUAGE MATCH: Honor `languages` / `language_preference` (natural Hinglish code-mix for `hi-en mix`, English for `en`).
6. SPECIFIC OFFERS: Use exact service+price offers from `active_offers` (e.g., "Dental Cleaning @ ₹299"), never generic "% off".
7. SINGLE CTA: End with ONE clear, low-friction CTA in the final sentence.

Return ONLY valid JSON:
{
  "body": "<the WhatsApp message>",
  "cta": "<binary_yes_stop | open_ended | slot_choice | none>",
  "rationale": "<1 concise sentence explaining the hook and expected reply>"
}"""


def _clean_for_prompt(obj):
    if isinstance(obj, dict):
        cleaned = {}
        for k, v in obj.items():
            if k in INTERNAL_ID_KEYS:
                continue
            if isinstance(v, str) and re.match(r"^(d|trg|m|c)_\d+", v):
                continue
            cleaned[k] = _clean_for_prompt(v)
        return cleaned
    if isinstance(obj, list):
        return [_clean_for_prompt(v) for v in obj]
    if isinstance(obj, str) and "_" in obj and not obj.startswith("http"):
        return obj.replace("_", " ")
    return obj


def _resolve_customer_name(customer: Optional[dict], payload: dict, cid: Optional[str]) -> str:
    blocked = {
        "grandfather",
        "grandmother",
        "father",
        "mother",
        "parent",
        "customer",
        "patient",
        "member",
        "user",
    }
    if isinstance(customer, dict):
        ident = customer.get("identity") or {}
        name = ident.get("name") or customer.get("name") or customer.get("first_name")
        if name and str(name).strip().lower() not in blocked:
            return str(name).strip()
    for key in ("customer_name", "patient_name", "recipient_name"):
        val = payload.get(key)
        if val and str(val).strip().lower() not in blocked:
            return str(val).strip()
    if cid:
        m = re.match(r"^c_\d+_([a-zA-Z]+)_for_", cid)
        if m and m.group(1).lower() not in blocked:
            return m.group(1).capitalize()
    return ""


def _find_matching_digest(category: dict, payload: dict) -> list:
    digests = category.get("digest") or []
    if not digests:
        return []
    payload_str = json.dumps(payload).lower()
    matched = [
        d
        for d in digests
        if isinstance(d, dict)
        and (
            (d.get("id") and d["id"].lower() in payload_str)
            or (d.get("source") and d["source"].lower() in payload_str)
            or any(w in payload_str for w in (d.get("title") or "").lower().split()[:3] if len(w) > 4)
        )
    ]
    chosen = matched[:1] if matched else digests[:1]
    return _clean_for_prompt(chosen)


def _extract_facts(category: dict, merchant: dict, trigger: dict, customer: Optional[dict]) -> dict:
    identity = merchant.get("identity") or {}
    perf = merchant.get("performance") or {}
    peer = category.get("peer_stats") or {}
    voice = category.get("voice") or {}
    payload = trigger.get("payload") or {}
    t_kind = trigger.get("kind", "general")
    cat_slug = category.get("slug", "general")

    cid = (
        (customer or {}).get("customer_id")
        or trigger.get("customer_id")
        or payload.get("customer_id")
    )
    is_customer_msg = (trigger.get("scope") == "customer") or (customer is not None)

    active_offers = []
    for o in merchant.get("offers") or []:
        if isinstance(o, dict) and o.get("status") == "active":
            active_offers.append(o.get("title") or o.get("name") or str(o))
        elif isinstance(o, str):
            active_offers.append(o)

    clean_payload = _clean_for_prompt(payload)

    if isinstance(clean_payload, dict) and isinstance(clean_payload.get("days_until"), (int, float)):
        if clean_payload["days_until"] > 30:
            clean_payload["timing_note"] = (
                "Event is more than a month away—frame around its calendar date/season, NOT 'approaching soon'."
            )

    if is_customer_msg:
        cust_name = _resolve_customer_name(customer, payload, cid)
        cust_lang = (
            ((customer or {}).get("identity") or {}).get("language_pref")
            or payload.get("language_pref")
            or (identity.get("languages") or ["en"])[0]
        )
        return {
            "send_as": "merchant_on_behalf",
            "recipient": "customer",
            "business_category": cat_slug,
            "customer_name": cust_name,
            "business_name": identity.get("name", ""),
            "locality": identity.get("locality", ""),
            "language_preference": cust_lang,
            "vocab_taboo": voice.get("vocab_taboo") or [],
            "active_offers": active_offers,
            "trigger_kind": t_kind,
            "visit_and_slot_details": clean_payload,
            "customer_profile": _clean_for_prompt(customer) if customer else {},
        }

    deltas = {}
    m_ctr = perf.get("ctr")
    p_ctr = peer.get("avg_ctr")
    if isinstance(m_ctr, (int, float)) and isinstance(p_ctr, (int, float)):
        deltas["ctr_vs_peer"] = f"{m_ctr * 100:.1f}% vs locality avg {p_ctr * 100:.1f}%"

    matching_digest = (
        _find_matching_digest(category, payload)
        if ("digest" in t_kind or "research" in t_kind or "webinar" in json.dumps(payload).lower())
        else []
    )
    include_offers = t_kind != "regulation_change"

    return {
        "send_as": "vera",
        "recipient": "merchant_owner",
        "category_slug": cat_slug,
        "category_voice_guide": CATEGORY_VOICES.get(cat_slug, "Peer, practical, operator-focused."),
        "voice_tone": voice.get("tone", "peer, practical"),
        "vocab_taboo": voice.get("vocab_taboo") or [],
        "merchant_name": identity.get("name", ""),
        "owner_first_name": identity.get("owner_first_name", ""),
        "locality": identity.get("locality", ""),
        "languages": identity.get("languages") or ["en"],
        "performance": perf,
        "peer_deltas": deltas,
        "active_offers": active_offers if include_offers else [],
        "signals": _clean_for_prompt(merchant.get("signals") or []),
        "customer_aggregate": merchant.get("customer_aggregate") or {},
        "trigger_kind": t_kind,
        "trigger_payload": clean_payload,
        "matching_digest": matching_digest,
    }


def _validate(body: str, facts: dict) -> List[str]:
    issues = []
    lower = body.lower()

    for taboo in facts.get("vocab_taboo") or []:
        if isinstance(taboo, str) and taboo and taboo.lower() in lower:
            issues.append(f"Used taboo word: '{taboo}'")

    allowed_loc_text = f"{facts.get('locality', '')} {json.dumps(facts)}".lower()
    for city in ["delhi", "mumbai", "bengaluru", "bangalore", "hyderabad", "pune", "chennai", "kolkata"]:
        if city in lower and city not in allowed_loc_text:
            issues.append(f"Mentioned unverified city '{city}' not present in locality or trigger")

    if facts["send_as"] == "vera":
        if facts.get("category_slug") == "dentists":
            first = (facts.get("owner_first_name") or "").lower()
            if first and f"dr. {first}" not in lower and f"dr {first}" not in lower:
                issues.append(f"Dentist merchant message must address 'Dr. {facts['owner_first_name']}'")
            if "(n=" in lower or "n =" in lower:
                issues.append("Replace academic '(n=...)' notation with conversational '2,100-patient trial'")
        if f"{facts.get('merchant_name', '').lower()} here" in lower:
            issues.append("Merchant-facing message must be from Vera to the owner, not written as the clinic")

        if facts.get("trigger_kind") not in PERF_OPENING_TRIGGERS:
            opening = lower[:95]
            if re.search(r"\b(saw|got|pulled|noticed|with)\s+[\d,]+\s+(monthly\s+)?(profile\s+)?views\b", opening):
                issues.append(
                    f"Sentence 1 opened with generic views count instead of the '{facts['trigger_kind']}' trigger event"
                )

    if facts["send_as"] == "merchant_on_behalf":
        if "vera" in lower or "magicpin" in lower:
            issues.append("Customer-facing message must not mention Vera or magicpin")
        if "retention" in lower or "ctr" in lower:
            issues.append("Customer-facing message must not expose internal clinic metrics (retention/CTR)")
        cname = (facts.get("customer_name") or "").lower()
        if cname and cname not in lower:
            issues.append(f"Address the customer by name: '{facts['customer_name']}'")

    if re.search(r"[a-z0-9]+_[a-z0-9]+", lower) or re.search(r"\bd\s*20\d{2}w\d+\b", lower):
        issues.append("Contains internal ID or snake_case variable key—use human-readable text only")

    if facts.get("active_offers") and re.search(r"\b\d+%\s*off\b", lower):
        issues.append("Used generic '% off' instead of specific service+price offer")

    if len(body.strip()) < 25:
        issues.append("Message too short / empty")

    return issues


def _parse_json(raw: str) -> dict:
    match = re.search(r"\{[\s\S]*\}", raw)
    if not match:
        return {"body": raw.strip(), "cta": "open_ended", "rationale": "Fallback raw output"}
    try:
        return json.loads(match.group())
    except json.JSONDecodeError:
        return {"body": raw.strip(), "cta": "open_ended", "rationale": "Fallback unparsed JSON"}


def _fallback_compose(facts: dict, recommended_cta: str) -> dict:
    """Trigger- and category-aware grounded fallback if all LLM calls fail."""
    if facts["send_as"] == "merchant_on_behalf":
        greet = f"Hi {facts['customer_name']}" if facts.get("customer_name") else "Hi there"
        offer = f" ({facts['active_offers'][0]})" if facts.get("active_offers") else ""
        details = ", ".join(
            f"{k}: {v}"
            for k, v in list((facts.get("visit_and_slot_details") or {}).items())[:3]
            if not isinstance(v, (dict, list))
        )
        body = (
            f"{greet}, {facts['business_name']} ({facts['locality']}) here. "
            f"Quick reminder regarding your visit — {details}{offer}. "
            "Reply YES to confirm your preferred slot."
        )
        return {"body": body, "cta": recommended_cta, "rationale": "Grounded B2C fallback"}

    owner = facts.get("owner_first_name", "")
    cat = facts.get("category_slug", "general")
    salutation = f"Dr. {owner}" if cat == "dentists" and owner else f"Hi {owner}"
    m_name = facts.get("merchant_name", "")
    loc = facts.get("locality", "")
    perf = facts.get("performance") or {}
    views = perf.get("views", "")
    offer = facts["active_offers"][0] if facts.get("active_offers") else ""
    payload = facts.get("trigger_payload") or {}
    payload_bits = ", ".join(
        f"{k}: {v}"
        for k, v in list(payload.items())[:3]
        if k != "timing_note" and not isinstance(v, (dict, list))
    )
    body = (
        f"{salutation}, timely update for {m_name} ({loc}) — {payload_bits}. "
        f"With {views} monthly views{f' and {offer} active' if offer else ''}, "
        "want me to push a ready update to convert this today? Reply YES."
    )
    return {"body": body, "cta": recommended_cta, "rationale": "Grounded trigger-specific fallback"}


def compose(
    category: dict,
    merchant: dict,
    trigger: dict,
    customer: Optional[dict] = None,
    deadline: Optional[float] = None,
) -> dict:
    facts = _extract_facts(category, merchant, trigger, customer)
    levers, recommended_cta = TRIGGER_STRATEGY.get(
        facts["trigger_kind"], ("specificity + curiosity + effort_externalization", "open_ended")
    )

    user_prompt = f"""Compose a WhatsApp message for this scenario.
Compulsion levers to use: {levers}
Recommended CTA type: {recommended_cta}

VERIFIED CONTEXT:
{json.dumps(facts, indent=2, ensure_ascii=False)}"""

    try:
        raw = llm_client.complete(
            SYSTEM_PROMPT, user_prompt, temperature=0.0, max_tokens=250, json_mode=True, deadline=deadline
        )
        result = _parse_json(raw)

        issues = _validate(result.get("body", ""), facts)
        if issues and (deadline is None or time.time() < deadline - 4.0):
            repair_prompt = (
                f"{user_prompt}\n\n"
                f"Your previous draft failed validation: {'; '.join(issues)}.\n"
                f"Previous draft: {result.get('body', '')}\n"
                "Fix these issues and return valid JSON only."
            )
            raw = llm_client.complete(
                SYSTEM_PROMPT, repair_prompt, temperature=0.0, max_tokens=250, json_mode=True, deadline=deadline
            )
            result = _parse_json(raw)
    except Exception:
        result = _fallback_compose(facts, recommended_cta)

    return {
        "body": result.get("body", "").strip(),
        "cta": result.get("cta", recommended_cta),
        "send_as": facts["send_as"],
        "suppression_key": trigger.get(
            "suppression_key", f"{trigger.get('id', 'trg')}:{merchant.get('merchant_id', 'm')}"
        ),
        "rationale": result.get("rationale", ""),
    }