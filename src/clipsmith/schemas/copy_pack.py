from pydantic import BaseModel, Field

from clipsmith.schemas.clip import ScoredClip


class ClipCopyDraft(BaseModel):
    hook_variants: list[str] = Field(min_length=3, max_length=3)
    youtube_shorts_title: str = Field(min_length=5, max_length=100)
    linkedin_post: str = Field(min_length=20, max_length=1200)
    x_post: str = Field(min_length=15, max_length=280)
    supporting_quotes: list[str] = Field(min_length=1, max_length=5)


class CriticVerdict(BaseModel):
    grounded: bool
    unsupported_claims: list[str] = Field(default_factory=list)
    revision_instructions: str = ""


class VerifiedClipPackage(BaseModel):
    rank: int = Field(ge=1)
    scored_clip: ScoredClip
    copy_draft: ClipCopyDraft
    critic_verdict: CriticVerdict
    revision_rounds_used: int = Field(ge=0)
    verification_status: str = Field(pattern="^(verified|flagged_unverified)$")
