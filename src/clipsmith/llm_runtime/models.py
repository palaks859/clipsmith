from pydantic import BaseModel, Field


class LLMResponse(BaseModel):
    text: str
    model_name: str
    provider: str
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    latency_ms: float = Field(ge=0.0)
    cost_usd: float = Field(ge=0.0)
    cache_hit: bool = False


class ModelPricing(BaseModel):
    input_per_1m_usd: float = Field(ge=0.0)
    output_per_1m_usd: float = Field(ge=0.0)

    def estimate_cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        cost = (prompt_tokens / 1_000_000.0) * self.input_per_1m_usd + (
            completion_tokens / 1_000_000.0
        ) * self.output_per_1m_usd
        return round(cost, 8)
