from collections import defaultdict
from typing import Any, Dict, List


class ContextStore:
    def __init__(self):
        self.categories: Dict[str, Dict[str, Any]] = {}
        self.merchants: Dict[str, Dict[str, Any]] = {}
        self.triggers: Dict[str, Dict[str, Any]] = {}
        self.customers: Dict[str, Dict[str, Any]] = {}
        self.sent_suppression_keys: set[str] = set()
        # Track merchant replies across conversation_ids (catches auto-reply loops)
        self.merchant_reply_history: Dict[str, List[str]] = defaultdict(list)
        self.conversations: Dict[str, List[Dict[str, str]]] = defaultdict(list)

    def upsert(self, scope: str, context_id: str, payload: Dict[str, Any]):
        if scope == "category":
            self.categories[context_id] = payload
        elif scope == "merchant":
            self.merchants[context_id] = payload
        elif scope == "trigger":
            self.triggers[context_id] = payload
        elif scope == "customer":
            self.customers[context_id] = payload


store = ContextStore()