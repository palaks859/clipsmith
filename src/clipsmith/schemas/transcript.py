from pydantic import BaseModel, Field, model_validator


class WordTiming(BaseModel):
    word: str
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(ge=0.0)
    probability: float = Field(default=1.0, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_order(self) -> "WordTiming":
        if self.end_sec < self.start_sec:
            self.end_sec = self.start_sec
        return self


class SentenceSpan(BaseModel):
    sentence_id: int = Field(ge=0)
    text: str = Field(min_length=1)
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(ge=0.0)
    words: list[WordTiming] = Field(default_factory=list)


class TopicSegment(BaseModel):
    segment_id: int = Field(ge=0)
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(ge=0.0)
    sentence_start_idx: int = Field(ge=0)
    sentence_end_idx: int = Field(ge=0)
    text: str = Field(min_length=1)


class NormalizedTranscript(BaseModel):
    source_id: str
    title: str
    duration_sec: float = Field(ge=0.0)
    ingest_method: str
    words: list[WordTiming]
    sentences: list[SentenceSpan]
    segments: list[TopicSegment] = Field(default_factory=list)
