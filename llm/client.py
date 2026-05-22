from __future__ import annotations

import os

from loguru import logger


class LLMClient:
    """轻量 LLM 调用封装 — Anthropic / DeepSeek 双 provider。

    用法:
        llm = LLMClient()                    # 默认 anthropic
        llm = LLMClient(provider="deepseek") # DeepSeek
        answer = llm.generate(system="你是...", prompt="问题")
    """

    def __init__(self, provider: str = ""):
        self.provider = provider or os.getenv("LLM_PROVIDER", "anthropic")

        if self.provider == "anthropic":
            from anthropic import Anthropic

            self._client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
            self._model = os.getenv("LLM_MODEL", "claude-sonnet-4-6")

        elif self.provider == "deepseek":
            from openai import OpenAI

            self._client = OpenAI(
                api_key=os.getenv("DEEPSEEK_API_KEY"),
                base_url="https://api.deepseek.com/v1",
            )
            self._model = os.getenv("LLM_MODEL", "deepseek-chat")

        else:
            raise ValueError(f"Unknown provider: {self.provider}")

    def generate(self, system: str, prompt: str, max_tokens: int = 1024) -> str:
        """统一生成接口，自动适配 provider。"""
        if self.provider == "anthropic":
            return self._generate_anthropic(system, prompt, max_tokens)
        if self.provider == "deepseek":
            return self._generate_deepseek(system, prompt, max_tokens)
        raise RuntimeError("No LLM provider available")

    def _generate_anthropic(self, system: str, prompt: str, max_tokens: int) -> str:
        resp = self._client.messages.create(
            model=self._model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": prompt}],
        )
        for block in resp.content:
            if getattr(block, "text", None):
                return block.text
        return ""

    def _generate_deepseek(self, system: str, prompt: str, max_tokens: int) -> str:
        resp = self._client.chat.completions.create(
            model=self._model,
            max_tokens=max_tokens,
            temperature=0.3,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
        )
        return resp.choices[0].message.content or ""

    def generate_rag_answer(self, question: str, sources: list[str]) -> str:
        ctx = "\n\n---\n\n".join(sources[:5])
        system = "你是专业的竞品分析助手，仅基于提供的上下文回答问题。如果上下文中没有答案，就说不知道。用中文回答，简洁准确。"
        prompt = f"上下文:\n{ctx}\n\n问题: {question}"
        try:
            return self.generate(system, prompt)
        except Exception:
            logger.exception("LLM generation failed")
            return "抱歉，生成回答时出错。"
