"""
Wrapper für den OpenAI-Client mit JSON-Schema-Antworten.
Cache und Retries werden verwendet um die Leistung zu verbessern.
"""

#Imports
from __future__ import annotations
import hashlib
import json
import os
import random
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from legalrag import config

#Helper Functions
def _stable_hash(obj: Any) -> str:
    data = json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(data).hexdigest()[:32]

#Definiert die LLMError-Klasse
class LLMError(RuntimeError):
    """Wird nach allen Retries geworfen."""

#Definiert die LLMResponse-Klasse
@dataclass
class LLMResponse:
    data: dict[str, Any]
    cached: bool
    latency_s: float = 0.0
    model: str = ""

#Definiert die OpenAIClient-Klasse
class OpenAIClient:

    #Main Function für das Initialisieren des Clients
    def __init__(
        self,
        model: str | None = None,
        cache_dir: Path | None = None,
        max_retries: int = 3,
        base_delay_s: float = 1.0,
        temperature: float = 0.0,
        request_timeout_s: float | None = None,
    ) -> None:
        self.model = model or config.OPENAI_EXTRACTION_MODEL
        self.cache_dir = (cache_dir or (config.CACHE_DIR / "llm")).resolve()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_retries = max_retries
        self.base_delay_s = base_delay_s
        self.temperature = temperature
        env_timeout = os.getenv("LEGALRAG_LLM_TIMEOUT_S")
        if request_timeout_s is not None:
            self.request_timeout_s: float | None = request_timeout_s
        elif env_timeout:
            try:
                self.request_timeout_s = float(env_timeout)
            except ValueError:
                self.request_timeout_s = None
        else:
            self.request_timeout_s = None
        self._client = None
        self._lock = threading.Lock()

    #Main Function für das Abrufen des Clients
    def _get_client(self):
        if self._client is not None:
            return self._client
        if not config.OPENAI_API_KEY:
            raise LLMError(
                "OPENAI_API_KEY ist nicht gesetzt. Bitte .env anlegen "
                "(siehe .env.example) oder Variable exportieren."
            )
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise LLMError("Paket 'openai' fehlt (pip install openai).") from exc
        self._client = OpenAI(api_key=config.OPENAI_API_KEY)
        return self._client

    #Main Function für das Generieren des Cache-Keys
    def _cache_key(self, payload: dict[str, Any]) -> str:
        return _stable_hash(payload)

    #Main Function für das Generieren des Cache-Pfades
    def _cache_path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    #Main Function für das Lesen des Cache
    def _read_cache(self, key: str) -> dict[str, Any] | None:
        path = self._cache_path(key)
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    #Main Function für das Schreiben des Cache
    def _write_cache(self, key: str, payload: dict[str, Any], response: dict[str, Any]) -> None:
        path = self._cache_path(key)
        tmp = Path(tempfile.mkstemp(dir=self.cache_dir, suffix=".tmp")[1])
        try:
            tmp.write_text(
                json.dumps({"payload": payload, "response": response}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            os.replace(tmp, path)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise

    #Main Function für das Ausführen des Chat-Calls
    def chat_json(
        self,
        system: str,
        user: str,
        schema: dict[str, Any],
        schema_name: str = "Response",
        model: str | None = None,
        temperature: float | None = None,
    ) -> LLMResponse:
        """
        Führt einen Chat-Call aus und gibt das geparste JSON zurück
        """
        mdl = model or self.model
        temp = self.temperature if temperature is None else temperature
        payload = {
            "model": mdl,
            "system": system,
            "user": user,
            "schema_name": schema_name,
            "schema": schema,
            "temperature": temp,
        }
        key = self._cache_key(payload)
        cached = self._read_cache(key)
        if cached is not None:
            return LLMResponse(data=cached["response"], cached=True, model=mdl)

        t0 = time.perf_counter()
        response_json = self._call_with_retries(payload)
        latency = time.perf_counter() - t0

        with self._lock:
            self._write_cache(key, payload, response_json)
        return LLMResponse(data=response_json, cached=False, latency_s=latency, model=mdl)

    #Main Function für das Überprüfen, ob das Modell die Temperatur unterstützt
    @staticmethod
    def _supports_temperature(model: str) -> bool:
        """
        GPT-5 und o1/o3/o4 Reasoning-Modelle akzeptieren nur die Default-Temperatur.
        """
        m = model.lower()
        return not (m.startswith("gpt-5") or m.startswith("o1") or m.startswith("o3") or m.startswith("o4"))

    #Main Function für das Ausführen des Chat-Calls mit Retries
    def _call_with_retries(self, payload: dict[str, Any]) -> dict[str, Any]:
        last_exc: Exception | None = None
        client = self._get_client()
        kwargs: dict[str, Any] = {
            "model": payload["model"],
            "messages": [
                {"role": "system", "content": payload["system"]},
                {"role": "user", "content": payload["user"]},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": payload["schema_name"],
                    "schema": payload["schema"],
                    "strict": True,
                },
            },
        }
        if self._supports_temperature(payload["model"]):
            kwargs["temperature"] = payload["temperature"]
        if self.request_timeout_s is not None:
            kwargs["timeout"] = self.request_timeout_s
        for attempt in range(self.max_retries):
            try:
                resp = client.chat.completions.create(**kwargs)
                content = resp.choices[0].message.content
                if not content:
                    raise LLMError("Leere LLM-Antwort.")
                return json.loads(content)
            except Exception as exc:  
                last_exc = exc
                if attempt == self.max_retries - 1:
                    break
                delay = self.base_delay_s * (2 ** attempt) + random.random() * 0.5
                time.sleep(delay)
        raise LLMError(f"LLM-Call nach {self.max_retries} Versuchen fehlgeschlagen: {last_exc}")
