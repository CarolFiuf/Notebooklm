import json
import logging
import re
from typing import Any, Dict, Optional

from config.settings import settings
from src.agents.tools.concurrency import vision_semaphore

logger = logging.getLogger(__name__)


class GeminiTextTool:
    """Small Gemini text adapter for planner/grader/compressor/verifier nodes."""

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        self.api_key = api_key if api_key is not None else (settings.GEMINI_API_KEY or settings.VISION_API_KEY)
        self.model = model or settings.GEMINI_TEXT_MODEL
        self._client = None

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key and settings.VISION_PROVIDER == "gemini")

    def generate(self, prompt: str) -> str:
        if not self.is_configured:
            raise RuntimeError("Gemini text model is not configured")

        client = self._get_client()
        with vision_semaphore:
            response = client.models.generate_content(
                model=self.model,
                contents=prompt,
            )
        return (getattr(response, "text", "") or "").strip()

    def generate_json(self, prompt: str, fallback: Dict[str, Any]) -> Dict[str, Any]:
        try:
            text = self.generate(prompt)
            return self._parse_json(text)
        except Exception as exc:
            logger.info("Gemini JSON generation failed, using fallback: %s", exc)
            return fallback

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client

        try:
            from google import genai
        except Exception as exc:
            raise RuntimeError("Missing google-genai. Install dependencies with `pip install -r requirements.txt`.") from exc

        self._client = genai.Client(api_key=self.api_key)
        return self._client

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
