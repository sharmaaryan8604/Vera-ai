from concurrent.futures import ThreadPoolExecutor
import time
import traceback
from typing import Any, Dict, List, Optional
from fastapi import FastAPI
from pydantic import BaseModel
import bot
import conversation_handlers
import llm_client
from store import store

app = FastAPI(title="Vera AI Challenge Bot")


class ContextPayload(BaseModel):
    scope: str
    context_id: str
    version: int = 1
    payload: Dict[str, Any]
    delivered_at: Optional[str] = None


class TickRequest(BaseModel):
    now: Optional[str] = None
    available_triggers: List[str]


class ReplyRequest(BaseModel):
    conversation_id: str
    merchant_id: str
    customer_id: Optional[str] = None
    from_role: str = "merchant"
    message: str
    received_at: Optional[str] = None
    turn_number: int = 1


@app.get("/v1/healthz")
def healthz():
    store.sent_suppression_keys.clear()
    return {"status": "ok"}


@app.get("/v1/metadata")
def metadata():
    return {"team_name": "Team Vera-Next", "model": llm_client.get_model_label()}


@app.post("/v1/context")
def push_context(req: ContextPayload):
    store.upsert(req.scope, req.context_id, req.payload)
    return {"accepted": True}


def _process_single_trigger(args) -> Optional[Dict[str, Any]]:
    tid, deadline = args
    try:
        trigger = store.triggers.get(tid)
        if not trigger:
            return None

        payload = trigger.get("payload") or {}
        mid = payload.get("merchant_id") or trigger.get("merchant_id")
        is_cust_scope = trigger.get("scope") == "customer"
        cid = (payload.get("customer_id") or trigger.get("customer_id")) if is_cust_scope else None

        merchant = store.merchants.get(mid)
        if not merchant:
            return None

        cat_slug = merchant.get("category_slug") or payload.get("category", "")
        category = store.categories.get(cat_slug, {})
        customer = store.customers.get(cid) if cid else None

        skey = trigger.get("suppression_key", f"{tid}:{mid}")
        if skey in store.sent_suppression_keys:
            return None

        composed = bot.compose(category, merchant, trigger, customer, deadline=deadline)
        store.sent_suppression_keys.add(skey)

        return {
            "trigger_id": tid,
            "merchant_id": mid,
            "customer_id": cid,
            **composed,
        }
    except Exception as e:
        print(f"[ERROR] Trigger {tid} failed: {e}")
        traceback.print_exc()
        return None


@app.post("/v1/tick")
def tick(req: TickRequest):
    t0 = time.time()
    deadline = t0 + 13.5
    tasks = [(tid, deadline) for tid in req.available_triggers]
    with ThreadPoolExecutor(max_workers=5) as pool:
        results = list(pool.map(_process_single_trigger, tasks))

    actions = [r for r in results if r is not None]
    print(f"[TICK] {len(req.available_triggers)} triggers -> {len(actions)} actions in {time.time() - t0:.2f}s")
    return {"actions": actions}


@app.post("/v1/reply")
def reply(req: ReplyRequest):
    return conversation_handlers.respond(
        req.conversation_id, req.merchant_id, req.message, req.turn_number
    )