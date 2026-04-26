import threading

from config.settings import settings


llm_semaphore = threading.Semaphore(max(1, int(settings.AGENT_LLM_MAX_CONCURRENCY)))
vision_semaphore = threading.Semaphore(max(1, int(settings.AGENT_VISION_MAX_CONCURRENCY)))

# Backward-compatible alias for older imports. New code should use vision_semaphore.
ocr_semaphore = vision_semaphore
