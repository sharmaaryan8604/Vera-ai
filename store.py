import json
import os
import threading
from typing import Any, Dict, Set

STORE_PATH = "/tmp/vera_store.json"


class ContextStore:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.categories: Dict[str, Dict[str, Any]] = {}
        self.merchants: Dict[str, Dict[str, Any]] = {}
        self.triggers: Dict[str, Dict[str, Any]] = {}
        self.customers: Dict[str, Dict[str, Any]] = {}
        self.sent_suppression_keys: Set[str] = set()
        self._load()

    def _load(self) -> None:
        if not os.path.exists(STORE_PATH):
            return
        try:
            with open(STORE_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.categories = data.get("categories") or {}
            self.merchants = data.get("merchants") or {}
            self.triggers = data.get("triggers") or {}
            self.customers = data.get("customers") or {}
        except Exception:
            pass

    def _save(self) -> None:
        tmp = f"{STORE_PATH}.tmp"
        data = {
            "categories": self.categories,
            "merchants": self.merchants,
            "triggers": self.triggers,
            "customers": self.customers,
        }
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        os.replace(tmp, STORE_PATH)

    def upsert(self, scope: str, context_id: str, payload: Dict[str, Any]) -> None:
        with self._lock:
            s = (scope or "").lower()
            if s == "category":
                slug = payload.get("slug") or context_id.split("/")[-1]
                self.categories[slug] = payload
                self.categories[context_id] = payload
            elif s == "merchant":
                mid = payload.get("merchant_id") or context_id.split("/")[-1]
                self.merchants[mid] = payload
                self.merchants[context_id] = payload
            elif s == "trigger":
                tid = payload.get("trigger_id") or payload.get("id") or context_id.split("/")[-1]
                self.triggers[tid] = payload
                self.triggers[context_id] = payload
            elif s == "customer":
                cid = payload.get("customer_id") or context_id.split("/")[-1]
                self.customers[cid] = payload
                self.customers[context_id] = payload
            self._save()


store = ContextStore()