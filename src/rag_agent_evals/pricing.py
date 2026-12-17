"""Per-model price table (USD per million tokens).

Source: OpenRouter public model list, https://openrouter.ai/api/v1/models (``pricing.prompt`` /
``pricing.completion`` are USD per token; multiplied by 1e6 here), read on 2026-12-17 without an
API key. ``openai/gpt-6-luna`` (the default judge) is listed at $0.0000001 / $0.0000005 per token
below its 272k-token prompt tier. Prices change: they are only a *fallback*. When the API reports
``usage.cost`` it is used instead (see ``providers/openrouter.py``). ``fake/extractive`` is a
synthetic price that exists so budget logic is exercised offline; costs derived from it are not
real money.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Price:
    input_per_mtok: float
    output_per_mtok: float

    def cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (
            prompt_tokens * self.input_per_mtok + completion_tokens * self.output_per_mtok
        ) / 1_000_000


PRICES: dict[str, Price] = {
    "anthropic/claude-sonnet-5.5": Price(2.0, 10.0),
    "anthropic/claude-haiku-5.5": Price(0.1, 0.5),
    # default LLM judge: a third family, neither Anthropic nor Mistral (see config.py)
    "openai/gpt-6-luna": Price(0.1, 0.5),
    "anthropic/claude-sonnet-4.5": Price(3.0, 15.0),
    "mistralai/mistral-medium-3-5": Price(1.5, 7.5),
    "fake/extractive": Price(0.5, 1.5),  # synthetic, see module docstring
}

# Unknown models are priced pessimistically so a budget can never be under-estimated.
UNKNOWN_MODEL_PRICE = Price(15.0, 75.0)


def price_for(model: str) -> Price:
    return PRICES.get(model, UNKNOWN_MODEL_PRICE)
