import logging
from typing import List, Dict, Any, Optional
import os
from datetime import datetime
import threading

from llama_cpp import Llama

from config.settings import settings
from src.utils.exceptions import LLMServiceError
from src.utils.retry_utils import llm_retry

logger = logging.getLogger(__name__)

class LlamaCppService:
    """llama.cpp service for fast LLM inference"""
    
    def __init__(self):
        self.model_path = settings.model_path
        self.max_tokens = settings.LLM_MAX_TOKENS
        self.temperature = settings.LLM_TEMPERATURE
        self.top_p = settings.LLM_TOP_P
        self.context_length = settings.LLM_CONTEXT_LENGTH
        
        # llama.cpp specific settings
        self.n_gpu_layers = settings.LLAMACPP_N_GPU_LAYERS
        self.n_batch = settings.LLAMACPP_N_BATCH  
        self.n_threads = settings.LLAMACPP_N_THREADS
        self.verbose = settings.LLAMACPP_VERBOSE
        
        self.model_family = (getattr(settings, "LLM_MODEL_FAMILY", "gemma") or "gemma").lower()

        self.llm = None
        self._lock = threading.Lock()
        self._ensure_model_exists()
        self._initialize_llm()

    def _default_stop_tokens(self) -> List[str]:
        """Stop tokens by model family. Gemma uses <end_of_turn>/<eos>; Qwen uses <|im_end|>."""
        if self.model_family == "gemma":
            return ["<end_of_turn>", "<eos>", "</s>", "<start_of_turn>"]
        # Qwen / ChatML default
        return ["</s>", "<|endoftext|>", "<|im_end|>", "Human:", "User:"]
    
    def _ensure_model_exists(self):
        """Check that model file exists (no auto-download)"""
        try:
            if not self.model_path.exists():
                raise LLMServiceError(
                    f"Model not found at {self.model_path}\n"
                    f"Please download the model manually or place it in {self.model_path.parent}"
                )
            else:
                logger.info(f"Model found at {self.model_path}")

        except Exception as e:
            logger.error(f"Error checking model: {e}")
            raise LLMServiceError(f"Model check failed: {e}")
    
    def _strip_thinking_content(self, text: str) -> str:
        """
        Remove leading thinking/reasoning content from Qwen model output.

        Qwen3 thinking can appear as:
        1. <think>...</think> blocks (official tags)
        2. Unclosed <think>... when generation is truncated
        3. Untagged English thinking at the start, followed by the real answer
           usually preceded by a marker like "---", "**Trả lời", "Dựa trên", etc.

        Strategy: cut from start of text up to the first answer marker.
        Never cut from the middle to the end (the previous bug).

        Args:
            text: Raw generated text

        Returns:
            Text with thinking content removed
        """
        import re

        original_len = len(text)

        # Step 0: Harmony-format channel tags emitted by some Gemma/gpt-oss variants:
        # "<|channel>thought\n<channel|>...real answer..."
        # Strip the thought channel and keep content after the closing <channel|>.
        text = re.sub(
            r'<\|channel\|?>\s*(thought|analysis|reasoning)\s*[\n\r]*'
            r'.*?(?:<channel\|?>|<\|channel\|?>\s*(final|response|answer)\s*[\n\r]*)',
            '', text, flags=re.DOTALL | re.IGNORECASE
        )
        # Catch any leftover orphan channel tags
        text = re.sub(r'<\|?channel\|?>\s*(thought|analysis|reasoning|final|response|answer)?\s*',
                      '', text, flags=re.IGNORECASE)

        # Step 0c: mangled channel primer. llama.cpp can detokenize Gemma's
        # generation primer "<|channel>thought\n<channel|>" imperfectly, dropping
        # the angle brackets and leaving a bare keyword line at the very start,
        # e.g. "sthought\nRAG..." or "thought\n...". Only strip when the keyword
        # is a standalone leading line (anchored + followed by a newline), so we
        # never eat the word "thought/analysis" occurring inside a real answer.
        text = re.sub(
            r'^\s*[^\w\n]{0,4}\w{0,3}?(?:thought|analysis|reasoning|final|response|answer)s?'
            r'\s*[:\-]*\s*[\r\n]+',
            '', text, flags=re.IGNORECASE
        )

        # Step 1: closed <think>...</think> blocks (Qwen3 official format)
        text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL | re.IGNORECASE)

        # Step 2: unclosed <think>... — keep only what comes after the last </think>
        # if present, otherwise drop the <think> tag and continue with marker logic.
        if re.search(r'<think>', text, flags=re.IGNORECASE):
            after_close = re.split(r'</think>', text, maxsplit=1, flags=re.IGNORECASE)
            if len(after_close) == 2:
                text = after_close[1]
            else:
                text = re.sub(r'<think>', '', text, flags=re.IGNORECASE)

        # Step 3: untagged thinking — find the first answer marker and keep
        # everything from it onward. Markers are Vietnamese-answer cues that
        # the prompt and the model consistently use.
        answer_markers = [
            r'\*\*\s*Tr[ảa]\s*l[ờo]i\s*[:\*]',     # **Trả lời:** or **Trả lời**
            r'\n\s*---\s*\n\s*\*\*',                # markdown separator + bold heading
            r'\n\s*###?\s+\*?\*?\s*\d+\.\s+',       # "### 1. ..." or "## 1. ..."
            r'\n\s*\*\*\s*\d+\.\s+',                # "**1. ..."
            r'\n\s*\|\s*[^\n|]+\|',                 # markdown table row
            r'\n\s*Dựa\s+(trên|vào)\s+',
            r'\n\s*Theo\s+(quy định|tài liệu|văn bản)\s+',
            r'\n\s*Căn\s+cứ\s+',
        ]

        first_marker_pos = len(text)
        matched_marker = None
        for pattern in answer_markers:
            m = re.search(pattern, text, flags=re.IGNORECASE)
            if m and m.start() < first_marker_pos:
                first_marker_pos = m.start()
                matched_marker = pattern

        # Detect leading English thinking (typical Qwen3 CoT openers).
        leading_thinking = re.match(
            r'^\s*(Okay|Alright|Let\s+me|First[,\s]|I\s+need\s+to|I\s+should|'
            r'So,?\s+the\s+user|The\s+user|Wait[,\s]|Looking\s+at)\b',
            text, flags=re.IGNORECASE
        )

        if matched_marker and (leading_thinking or first_marker_pos > 200):
            stripped_prefix_len = first_marker_pos
            text = text[first_marker_pos:].lstrip(' \n\r\t-')
            logger.info(
                f"✂️ Stripped leading thinking: {stripped_prefix_len} chars removed "
                f"(marker: {matched_marker})"
            )
        elif leading_thinking and not matched_marker:
            # Pure English thinking with no Vietnamese answer (model truncated
            # before reaching the answer phase). Returning the thinking would
            # show raw CoT in English to the user. Return empty so the caller
            # falls back to its Vietnamese error message instead.
            logger.warning(
                f"⚠️ Pure thinking detected ({len(text)} chars) with no answer marker. "
                "Returning empty so caller can show fallback message."
            )
            return ""
        else:
            logger.debug("No thinking content detected.")

        # Cleanup whitespace
        text = re.sub(r'\n{3,}', '\n\n', text).strip()

        if len(text) != original_len:
            logger.info(f"_strip_thinking_content: {original_len} → {len(text)} chars")

        return text

    def _initialize_llm(self):
        """Initialize llama.cpp engine"""
        try:
            logger.info(f"Initializing llama.cpp with model: {self.model_path}")
            start_time = datetime.now()
            
            # Initialize Llama model with safe memory settings
            cpu_count = os.cpu_count() or 1
            safe_n_batch = self.n_batch

            self.llm = Llama(
                model_path=str(self.model_path),
                n_ctx=self.context_length,  # Context window
                n_batch=min(safe_n_batch, 512),  # Capped at 512 for stability
                n_threads=min(self.n_threads, cpu_count),  # Cap to available CPUs
                n_gpu_layers=self.n_gpu_layers,  # GPU layers (0 = CPU only)
                verbose=True,  # Enable verbose for debugging
                use_mmap=True,  # Use memory mapping
                use_mlock=False,  # Don't lock memory
                seed=42,  # For reproducible results
                logits_all=False,  # Don't compute all logits
                embedding=False,  # Not used for embeddings
            )
            
            init_time = (datetime.now() - start_time).total_seconds()
            logger.info(f"llama.cpp engine initialized successfully in {init_time:.2f}s")
            
            # Log model info
            logger.info(f"Context length: {self.context_length}")
            logger.info(f"GPU layers: {self.n_gpu_layers}")
            logger.info(f"CPU threads: {self.n_threads}")
            logger.info(f"Batch size (n_batch): {safe_n_batch}")
            
        except Exception as e:
            # Include traceback for easier diagnosis in container logs
            logger.exception("Error initializing llama.cpp")
            raise LLMServiceError(f"llama.cpp initialization failed: {e}")
    
    @llm_retry 
    def generate_response(
        self,
        prompt: str,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        stop: Optional[List[str]] = None
    ) -> str:
        """
        Generate response using llama.cpp with automatic retry on failures.

        Args:
            prompt: Input prompt
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Top-p sampling parameter
            stop: Stop sequences

        Returns:
            Generated text response

        Note:
            This method automatically retries up to 5 times with exponential backoff
            (4-30 seconds) on transient failures.
        """
        try:
            if not self.llm:
                raise LLMServiceError("LLM not initialized")

            # Prepare generation parameters
            generation_kwargs = {
                "prompt": prompt,
                "max_tokens": max_tokens or self.max_tokens,
                "temperature": temperature or self.temperature,
                "top_p": top_p or self.top_p,
                "echo": False,
                "stop": stop or self._default_stop_tokens(),
                "stream": False,
                "repeat_penalty": 1.1,
            }

            # Generate response
            logger.debug(f"Generating response for prompt: {prompt[:100]}...")

            response = self.llm(**generation_kwargs)

            # Extract generated text
            if response and "choices" in response and len(response["choices"]) > 0:
                generated_text = response["choices"][0]["text"].strip()

                # 🔍 DEBUG: Log raw LLM output before stripping thinking content
                logger.info("=" * 80)
                logger.info("[RAW LLM OUTPUT - BEFORE STRIPPING]")
                logger.info("=" * 80)
                logger.info(generated_text)
                logger.info("=" * 80)

                # Always strip: Qwen3 emits <think>...</think>; some Gemma variants
                # emit Harmony-style <|channel>thought<channel|>. Stripper is a no-op
                # if no markers found.
                generated_text = self._strip_thinking_content(generated_text)

                # 🔍 DEBUG: Log cleaned output after stripping
                logger.info("[CLEANED OUTPUT - AFTER STRIPPING]")
                logger.info("=" * 80)
                logger.info(generated_text)
                logger.info("=" * 80)

                logger.debug(f"Generated response: {generated_text[:100]}...")

                # Off-path generation logging (no-op when Langfuse disabled). Local model =>
                # cost 0; the signal is latency + token volume. Adapt llama.cpp's usage dict
                # (prompt_tokens/completion_tokens) to the field names log_generation expects.
                try:
                    from types import SimpleNamespace
                    from src.observability import log_generation
                    u = response.get("usage") or {}
                    usage = SimpleNamespace(
                        prompt_token_count=int(u.get("prompt_tokens", 0) or 0),
                        candidates_token_count=int(u.get("completion_tokens", 0) or 0),
                        total_token_count=int(u.get("total_tokens", 0) or 0),
                    )
                    log_generation(
                        model=settings.LLM_MODEL_NAME,
                        tier="local",
                        input_text=prompt,
                        output_text=generated_text,
                        usage=usage,
                        cost={"input": 0.0, "output": 0.0, "total": 0.0},
                        name="gemma",
                    )
                except Exception:
                    pass
                return generated_text
            else:
                logger.warning("No response generated from llama.cpp")
                return "I apologize, but I couldn't generate a response."

        except Exception as e:
            logger.error(f"Error generating response: {e}")
            raise LLMServiceError(f"Response generation failed: {e}")
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information"""
        try:
            model_size = self.model_path.stat().st_size if self.model_path.exists() else 0
            
            return {
                'model_path': str(self.model_path),
                'model_name': settings.LLM_MODEL_NAME,
                'model_size_mb': round(model_size / (1024 * 1024), 2),
                'context_length': self.context_length,
                'n_gpu_layers': self.n_gpu_layers,
                'n_threads': self.n_threads,
                'n_batch': self.n_batch,
                'backend': 'llama.cpp',
                'is_initialized': self.llm is not None,
                'model_exists': self.model_path.exists()
            }
        except Exception as e:
            logger.error(f"Error getting model info: {e}")
            return {'error': str(e)}
    
    @llm_retry  # ✅ Retry on transient failures
    def health_check(self) -> bool:
        """
        Check if LLM service is healthy with automatic retry.

        Note:
            This method automatically retries up to 5 times with exponential backoff
            (4-30 seconds) on transient failures.
        """
        try:
            if not self.llm:
                return False

            # Simple test generation
            test_response = self.generate_response(
                "Hello",
                max_tokens=5,
                temperature=0.1
            )
            return bool(test_response and len(test_response) > 0)
        except Exception as e:
            logger.error(f"LLM health check failed: {e}")
            return False
    
    def tokenize(self, text: str) -> List[int]:
        """
        Tokenize text using llama.cpp's built-in tokenizer

        Args:
            text: Text to tokenize

        Returns:
            List of token IDs
        """
        try:
            if not self.llm:
                raise LLMServiceError("LLM not initialized")

            # llama.cpp expects bytes
            tokens = self.llm.tokenize(text.encode('utf-8'))
            return tokens

        except Exception as e:
            logger.error(f"Error tokenizing text: {e}")
            return []

    def detokenize(self, tokens: List[int]) -> str:
        """
        Convert tokens back to text

        Args:
            tokens: List of token IDs

        Returns:
            Decoded text string
        """
        try:
            if not self.llm:
                raise LLMServiceError("LLM not initialized")

            # llama.cpp returns bytes
            text = self.llm.detokenize(tokens).decode('utf-8', errors='ignore')
            return text

        except Exception as e:
            logger.error(f"Error detokenizing: {e}")
            return ""

    def get_exact_token_count(self, text: str) -> int:
        """
        Get exact token count using model's tokenizer

        Args:
            text: Text to count tokens for

        Returns:
            Exact number of tokens
        """
        try:
            tokens = self.tokenize(text)
            return len(tokens)
        except Exception as e:
            logger.error(f"Error counting tokens: {e}")
            # Fallback to estimation
            return len(text) // 4

    def get_context_window_usage(self, prompt: str, max_tokens: int = None) -> Dict[str, Any]:
        """
        Calculate context window usage with exact token counting

        Args:
            prompt: Input prompt text
            max_tokens: Maximum tokens to generate

        Returns:
            Dictionary with token usage statistics
        """
        max_tokens = max_tokens or self.max_tokens

        # Use exact token counting instead of estimation
        prompt_tokens = self.get_exact_token_count(prompt)
        total_available = self.context_length

        return {
            'prompt_tokens': prompt_tokens,
            'max_new_tokens': max_tokens,
            'total_tokens': prompt_tokens + max_tokens,
            'context_window': total_available,
            'remaining_tokens': total_available - prompt_tokens - max_tokens,
            'usage_percentage': ((prompt_tokens + max_tokens) / total_available) * 100
        }

# Alias for backward compatibility
LLMService = LlamaCppService
