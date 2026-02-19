import logging
import time

import instructor
from pydantic import BaseModel

from config import LLM_BACKEND, OLLAMA_MODEL, CLAUDE_MODEL

logger = logging.getLogger(__name__)


class LLMClient:
    def __init__(self, backend: str = None, model: str = None):
        self.backend = backend or LLM_BACKEND

        if model:
            self.model = model
        elif self.backend == "claude":
            self.model = CLAUDE_MODEL
        else:
            self.model = OLLAMA_MODEL

        self._client = self._build_client()
        logger.info("[LLMClient] initialized backend=%s model=%s", self.backend, self.model)

    def _build_client(self):
        if self.backend == "claude":
            import anthropic
            return instructor.from_anthropic(anthropic.Anthropic())
        else:
            from openai import OpenAI
            return instructor.from_openai(
                OpenAI(base_url="http://localhost:11434/v1", api_key="ollama"),
                mode=instructor.Mode.JSON,
            )

    def complete(self, prompt: str, output_schema: type[BaseModel]) -> BaseModel:
        """Call the LLM with structured output via instructor.

        Retries up to 3 times with exponential backoff on validation failure.
        Raises RuntimeError after 3 failed attempts.
        """
        max_retries = 3
        delays = [2, 4, 8]

        for attempt in range(1, max_retries + 1):
            try:
                if self.backend == "claude":
                    result = self._client.messages.create(
                        model=self.model,
                        max_tokens=1024,
                        messages=[{"role": "user", "content": prompt}],
                        response_model=output_schema,
                    )
                else:
                    result = self._client.chat.completions.create(
                        model=self.model,
                        messages=[{"role": "user", "content": prompt}],
                        response_model=output_schema,
                    )

                logger.info(
                    "[LLMClient] backend=%s model=%s tokens=complete",
                    self.backend, self.model,
                )
                return result

            except Exception as e:
                logger.warning(
                    "[LLMClient] attempt %d/%d failed: %s", attempt, max_retries, e
                )
                if attempt < max_retries:
                    time.sleep(delays[attempt - 1])

        raise RuntimeError(
            f"LLMClient failed after {max_retries} attempts for schema {output_schema.__name__}"
        )
