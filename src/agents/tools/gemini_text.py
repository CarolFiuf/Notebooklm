import json
import logging
import re
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from config.settings import settings
from src.agents.tools.concurrency import vision_semaphore

logger = logging.getLogger(__name__)

# Shared across all tool instances: one client per API key + a per-(key, model) cooldown after
# a 429, so exhausting one model only advances the cascade rather than blocking the whole key.
_KEY_LOCK = threading.Lock()
_CLIENTS: Dict[str, Any] = {}
_COOLDOWN_UNTIL: Dict[Tuple[str, str], float] = {}


def _client_for(api_key: str) -> Any:
    """Build (and cache) a genai client per API key."""
    with _KEY_LOCK:
        client = _CLIENTS.get(api_key)
        if client is None:
            try:
                from google import genai
            except Exception as exc:
                raise RuntimeError(
                    "Missing google-genai. Install dependencies with `pip install -r requirements.txt`."
                ) from exc
            client = genai.Client(api_key=api_key)
            _CLIENTS[api_key] = client
        return client


def _current_free_model(api_key: str, cascade: List[str], now: float) -> Optional[str]:
    """First model in the cascade whose (key, model) is not currently cooling down."""
    for model in cascade:
        if _COOLDOWN_UNTIL.get((api_key, model), 0.0) <= now:
            return model
    return None


class GeminiTextTool:
    """Gemini text adapter with per-tier free-model cascade + free->paid key failover.

    On the FREE key each tier cascades DOWN through GEMINI_FREE_*_CASCADE as models hit 429
    (cooldown is per (key, model)). When a tier's whole free cascade is exhausted, that tier
    fails over to the PAID key's single cheap model. Coupling: the economy tier drops whatever
    model the quality tier is currently using (so both don't pile onto the same free-lite quota).
    Free cascades apply only when a paid fallback also exists; single-key setups stay on the
    cheap paid model (never burn a pricey 3.x model on a key of unknown billing).
    """

    def __init__(self, tier: str = "economy", api_key: Optional[str] = None, model: Optional[str] = None):
        # tier: "quality" (answer/verifier) | "economy" (planner/grader/compressor).
        # An explicit `model` pins that model on every key; an explicit `api_key` pins to one key.
        self.tier = "quality" if str(tier).lower() == "quality" else "economy"
        self._explicit_key = api_key
        self._explicit_model = model
        self.api_key = api_key if api_key is not None else (settings.GEMINI_API_KEY or settings.VISION_API_KEY)
        # Best-effort static model for logging/tests; the real choice happens per-call in _candidates.
        cands = self._candidates(time.time())
        self.model = cands[0][1] if cands else (model or "")

    def _paid_model(self) -> str:
        if self._explicit_model:
            return self._explicit_model
        return settings.GEMINI_PAID_ANSWER_MODEL if self.tier == "quality" else settings.GEMINI_PAID_AGENT_MODEL

    def _free_cascade(self, now: float) -> List[str]:
        """This tier's free-key model cascade. Economy drops the model quality is now using."""
        if self.tier == "quality":
            return list(settings.GEMINI_FREE_QUALITY_CASCADE)
        cascade = list(settings.GEMINI_FREE_ECONOMY_CASCADE)
        quality_now = _current_free_model(settings.GEMINI_API_KEY, settings.GEMINI_FREE_QUALITY_CASCADE, now)
        if quality_now in cascade:
            cascade = [m for m in cascade if m != quality_now]
        return cascade

    def _candidates(self, now: float) -> List[Tuple[str, str]]:
        """Ordered (api_key, model) attempts for this call."""
        free = settings.GEMINI_API_KEY
        paid = settings.GEMINI_API_KEY_PAID

        if self._explicit_key:  # pinned key: single key, cascade/paid model as configured
            model = self._explicit_model or self._paid_model()
            return [(self._explicit_key, model)]
        if self._explicit_model:  # pinned model: still fail over across keys
            return [(k, self._explicit_model) for k in (free, paid) if k]

        out: List[Tuple[str, str]] = []
        if free and paid:  # free cascade on primary, then the cheap paid model as final fallback
            out.extend((free, m) for m in self._free_cascade(now))
            out.append((paid, self._paid_model()))
        elif free:  # single key only -> stay on the cheap paid-tier model
            out.append((free, self._paid_model()))
        elif paid:
            out.append((paid, self._paid_model()))
        return out

    @property
    def is_configured(self) -> bool:
        return bool(self._candidates(time.time())) and settings.VISION_PROVIDER == "gemini"

    def generate(self, prompt: str) -> str:
        now = time.time()
        candidates = self._candidates(now)
        if not candidates or settings.VISION_PROVIDER != "gemini":
            raise RuntimeError("Gemini text model is not configured")

        from google.genai import errors as genai_errors

        cooldown = max(1, int(getattr(settings, "GEMINI_FREE_COOLDOWN_SECONDS", 60) or 60))
        transient = max(1, int(getattr(settings, "GEMINI_TRANSIENT_COOLDOWN_SECONDS", 5) or 5))
        transient_retries = max(0, int(getattr(settings, "GEMINI_TRANSIENT_RETRIES", 1) or 0))
        backoff = max(0.0, float(getattr(settings, "GEMINI_TRANSIENT_BACKOFF_SECONDS", 0.8) or 0.0))
        # Try not-cooling attempts first (cascade order preserved); cooling ones as a last resort.
        fresh = [c for c in candidates if _COOLDOWN_UNTIL.get(c, 0.0) <= now]
        cooling = [c for c in candidates if _COOLDOWN_UNTIL.get(c, 0.0) > now]
        last_exc: Optional[Exception] = None

        for api_key, model in (fresh + cooling):
            # Transient 5xx gets a quick same-model retry (backoff) before we downgrade the model.
            for attempt in range(transient_retries + 1):
                try:
                    client = _client_for(api_key)
                    with vision_semaphore:
                        response = client.models.generate_content(model=model, contents=prompt)
                    text = (getattr(response, "text", "") or "").strip()
                    # Off-path token/cost logging (no-op when Langfuse disabled).
                    try:
                        from src.observability import log_generation, gemini_cost
                        usage = getattr(response, "usage_metadata", None)
                        log_generation(
                            model=model,
                            tier=self.tier,
                            input_text=prompt,
                            output_text=text,
                            usage=usage,
                            cost=gemini_cost(model, usage) if usage is not None else None,
                            name="gemini",
                        )
                    except Exception:
                        pass
                    return text
                except genai_errors.APIError as exc:
                    code = getattr(exc, "code", None)
                    is_quota = code == 429 or "RESOURCE_EXHAUSTED" in str(exc)
                    is_transient = code in (500, 502, 503, 504) or "UNAVAILABLE" in str(exc)
                    if is_transient and attempt < transient_retries:
                        logger.info("Gemini %s on model=%s; same-model retry %d/%d.",
                                    code, model, attempt + 1, transient_retries)
                        time.sleep(backoff * (attempt + 1))
                        continue
                    if is_quota or is_transient:
                        # Quota (429) -> long cooldown; transient (5xx, retries spent) -> short cooldown.
                        hold = cooldown if is_quota else transient
                        with _KEY_LOCK:
                            _COOLDOWN_UNTIL[(api_key, model)] = time.time() + hold
                        logger.info(
                            "Gemini %s on model=%s (tier=%s); cooling %ss, advancing cascade/failover.",
                            code or ("quota" if is_quota else "5xx"), model, self.tier, hold,
                        )
                        last_exc = exc
                        break  # advance to the next (key, model) candidate
                    raise

        raise last_exc if last_exc else RuntimeError("Gemini generate failed: no usable model")

    def generate_json(self, prompt: str, fallback: Dict[str, Any]) -> Dict[str, Any]:
        try:
            text = self.generate(prompt)
            return self._parse_json(text)
        except Exception as exc:
            logger.info("Gemini JSON generation failed, using fallback: %s", exc)
            return fallback

    def _parse_json(self, text: str) -> Dict[str, Any]:
        text = text.strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?", "", text, flags=re.IGNORECASE).strip()
            text = re.sub(r"```$", "", text).strip()

        try:
            value = json.loads(text)
            if isinstance(value, dict):
                return value
        except json.JSONDecodeError:
            pass

        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if match:
            value = json.loads(match.group(0))
            if isinstance(value, dict):
                return value

        raise ValueError("Gemini response did not contain a JSON object")
