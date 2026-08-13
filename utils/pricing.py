import os
from typing import Dict, Any, Tuple

# Pricing rates per 1M tokens: (input_cost_per_1M, output_cost_per_1M)
PRICING: Dict[str, Tuple[float, float]] = {
    "gemini-3.6-flash": (1.50, 7.50),
    "gemini-3.1-flash-lite": (0.25, 1.50),
    "gemini-2.5-flash-lite": (0.25, 1.50),
    "gemini-2.5-flash": (1.50, 7.50),
    "gemini-1.5-flash": (0.25, 1.50),
    "gemini-embedding-001": (0.0, 0.0),
    "text-embedding-004": (0.0, 0.0),
}

DEFAULT_PRICING: Tuple[float, float] = (0.25, 1.50)

def get_pricing_for_model(model_name: str) -> Tuple[float, float]:
    """Retrieve (input_price_per_1M, output_price_per_1M) for a given model name."""
    if not model_name:
        return DEFAULT_PRICING
    
    # Strip any leading prefixes if present (e.g. 'models/')
    clean_name = model_name.split("/")[-1].lower()
    
    for key, rates in PRICING.items():
        if key.lower() in clean_name:
            return rates
            
    return DEFAULT_PRICING

def calc_usage(response: Any, step_name: str, model_name: str) -> Dict[str, Any]:
    """
    Shared usage calculation function for Gemini API responses.
    Calculates token counts, thinking tokens, and dollar costs ($ USD).
    """
    if not hasattr(response, "usage_metadata") or not response.usage_metadata:
        return {
            "step": step_name,
            "model": model_name,
            "input_tokens": 0,
            "output_tokens": 0,
            "thinking_tokens": 0,
            "total_tokens": 0,
            "input_cost": 0.0,
            "output_cost": 0.0,
            "total_cost": 0.0
        }

    meta = response.usage_metadata
    input_tokens = meta.prompt_token_count or 0
    output_tokens = meta.candidates_token_count or 0
    thinking_tokens = getattr(meta, "thoughts_token_count", 0) or 0
    total_output = output_tokens + thinking_tokens
    total_tokens = meta.total_token_count or (input_tokens + total_output)

    price_input_1m, price_output_1m = get_pricing_for_model(model_name)

    input_cost = (input_tokens / 1_000_000) * price_input_1m
    output_cost = (total_output / 1_000_000) * price_output_1m
    total_cost = input_cost + output_cost

    return {
        "step": step_name,
        "model": model_name,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "thinking_tokens": thinking_tokens,
        "total_tokens": total_tokens,
        "input_cost": round(input_cost, 6),
        "output_cost": round(output_cost, 6),
        "total_cost": round(total_cost, 6)
    }
