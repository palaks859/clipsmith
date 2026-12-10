from pydantic import BaseModel, Field


class ClipCandidate(BaseModel):
    candidate_id: str
    source_id: str
    segment_id: int
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(ge=0.0)
    duration_sec: float = Field(gt=0.0)
    sentence_start_idx: int = Field(ge=0)
    sentence_end_idx: int = Field(ge=0)
    text: str = Field(min_length=1)


class ClipRubricScore(BaseModel):
    hook_strength: int = Field(ge=1, le=5)
    self_contained: int = Field(ge=1, le=5)
    insight_density: int = Field(ge=1, le=5)
    emotional_pull: int = Field(ge=1, le=5)
    clean_boundaries: int = Field(ge=1, le=5)
    rationale: str = Field(min_length=5, max_length=400)

    @property
    def overall_score(self) -> float:
        total = (
            self.hook_strength
            + self.self_contained
            + self.insight_density
            + self.emotional_pull
            + self.clean_boundaries
        )
        return round(total / 5.0, 3)


class ScoredClip(BaseModel):
    candidate: ClipCandidate
    score: ClipRubricScore
    overall_score: float
    model_name: str
    latency_ms: float
    retries_used: int = 0
