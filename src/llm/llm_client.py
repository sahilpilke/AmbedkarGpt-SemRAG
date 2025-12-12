# src/llm/llm_client.py

"""
Lightweight wrapper for interacting with an Ollama LLM.
Keeps model usage isolated so it can later be replaced
(e.g., AWS Bedrock, Claude, Titan).
"""

import time
from langchain_community.llms import Ollama


class LLMClient:
    def __init__(self, model_name: str = "mistral", temperature: float = 0.0, max_retries: int = 3):
        self.model_name = model_name
        self.temperature = temperature
        self.max_retries = max_retries
        self.llm = Ollama(model=model_name)

    def generate(self, prompt: str) -> str:
        """Send a prompt to the LLM and return its response, with retry logic."""
        retries = 0
        while retries < self.max_retries:
            try:
                result = self.llm.invoke(prompt, temperature=self.temperature)
                return result if isinstance(result, str) else result.content
            except Exception as err:
                retries += 1
                print(f"[LLM Error] {err}. Retrying {retries}/{self.max_retries}...")
                time.sleep(1)

        return "LLM failed to generate a response after several attempts."


# Global client instance used across the project
llm_client = LLMClient()
