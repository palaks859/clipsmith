import re
from difflib import SequenceMatcher

from clipsmith.llm_runtime.client import UnifiedLLMClient
from clipsmith.llm_runtime.models import LLMResponse
from clipsmith.llm_runtime.providers import LLMProvider, approx_tokens
from clipsmith.schemas.clip import ClipCandidate, ScoredClip
from clipsmith.schemas.copy_pack import ClipCopyDraft, CriticVerdict, VerifiedClipPackage
from clipsmith.schemas.transcript import SentenceSpan

COPYWRITER_SYSTEM_PROMPT = (
    "You are an expert technical content strategist. Write platform copy strictly grounded in "
    "the provided transcript clip. Do NOT invent metrics, names, or claims not in the transcript. "
    "Never output placeholder text like '...' or template strings.\n"
    "Respond ONLY with a valid JSON object containing these exact keys:\n"
    "- hook_variants: array of 3 distinct, punchy hook strings (each 15-90 chars) "
    "derived from the transcript\n"
    "- youtube_shorts_title: catchy title string (10-70 chars) grounded in the transcript\n"
    "- linkedin_post: insightful 2-3 sentence summary string (50-400 chars) "
    "using only facts in the transcript\n"
    "- x_post: concise post string (30-240 chars) grounded in the transcript\n"
    "- supporting_quotes: array of 1-2 exact verbatim substrings "
    "copied word-for-word from the transcript"
)

CRITIC_SYSTEM_PROMPT = (
    "You are a strict factual grounding critic. Compare the draft social copy against the "
    "TRANSCRIPT. Flag any metric, claim, or quote not directly supported by the transcript.\n"
    "Respond ONLY with valid JSON matching:\n"
    '{"grounded": true, "unsupported_claims": [], "revision_instructions": ""}'
)


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", text.lower())).strip()


def _best_verbatim_span(quote: str, transcript_text: str) -> str:
    """Snap a slightly paraphrased LLM quote to the closest exact substring in transcript_text."""
    clean_t = re.sub(r"\s+", " ", transcript_text).strip()
    if not clean_t:
        return ""
    if _norm(quote) and _norm(quote) in _norm(clean_t):
        # Return exact-case slice if found
        q_words = _norm(quote).split()
        t_words = clean_t.split()
        n = len(q_words)
        for i in range(max(1, len(t_words) - n + 1)):
            cand_span = " ".join(t_words[i : i + n])
            if _norm(cand_span) == _norm(quote):
                return cand_span

    q_words = _norm(quote).split()
    t_words = clean_t.split()
    if not t_words:
        return clean_t[:200]
    win_len = min(len(t_words), max(6, len(q_words)))
    best_ratio = 0.0
    best_span = " ".join(t_words[:win_len])
    q_norm = " ".join(q_words)
    for i in range(max(1, len(t_words) - win_len + 1)):
        span = " ".join(t_words[i : i + win_len])
        ratio = SequenceMatcher(None, q_norm, _norm(span)).ratio()
        if ratio > best_ratio:
            best_ratio = ratio
            best_span = span
    return best_span


def _clean_clauses(text: str) -> list[str]:
    """Split punctuated or unpunctuated auto-caption text into clean capitalized clauses."""
    clean = re.sub(r"\s+", " ", text).strip()
    parts = [
        p.strip()
        for p in re.split(
            r"(?<=[.!?])\s+|\b(?:um|uh|so|and|but|now)\b\s+", clean, flags=re.IGNORECASE
        )
        if len(p.strip().split()) >= 5
    ]
    if not parts:
        words = clean.split()
        parts = [
            " ".join(words[i : i + 14])
            for i in range(0, min(len(words), 42), 14)
            if words[i : i + 14]
        ]
    formatted = []
    for p in parts:
        p = p.strip(" ,;:-")
        if p:
            formatted.append(p[0].upper() + p[1:])
    return formatted or [clean[:120]]


def _build_grounded_fallback_draft(transcript_text: str) -> ClipCopyDraft:
    clauses = _clean_clauses(transcript_text)
    c1 = clauses[0]
    c2 = clauses[1] if len(clauses) > 1 else c1
    c3 = clauses[2] if len(clauses) > 2 else c2

    _DANGLING = {
        "a",
        "an",
        "the",
        "and",
        "or",
        "but",
        "if",
        "of",
        "to",
        "in",
        "on",
        "for",
        "with",
        "is",
        "are",
        "was",
        "were",
        "that",
        "which",
        "who",
        "as",
        "by",
        "at",
    }

    def _trim_words(s: str, max_chars: int) -> str:
        cut = s if len(s) <= max_chars else s[:max_chars].rsplit(" ", 1)[0]
        words = cut.strip(" ,;:-").split()
        while len(words) > 3 and words[-1].lower().strip(".,!?") in _DANGLING:
            words.pop()
        cleaned = " ".join(words).strip(" ,;:-")
        return cleaned if len(cleaned) >= 10 else s[:max_chars].strip()

    q1 = _best_verbatim_span(c1, transcript_text)
    q2 = _best_verbatim_span(c2, transcript_text)
    quotes = [q1] if q1 == q2 else [q1, q2]

    title = _trim_words(c1, 68)
    if len(title) < 10:
        title = _trim_words(f"{c1} {c2}", 68)

    h1 = _trim_words(c1, 88)
    h2 = _trim_words(f"Why this matters: {c2}", 88)
    h3 = _trim_words(f"Key takeaway: {c3}", 88)
    if len(h1) < 15:
        h1 = _trim_words(f"Explained: {c1} {c2}", 88)

    li = _trim_words(f"{c1}. {c2}.", 380)
    if len(li) < 50:
        li = _trim_words(re.sub(r"\s+", " ", transcript_text).strip(), 380)

    xp = _trim_words(f"{c1}. {c2}", 230)
    if len(xp) < 30:
        xp = _trim_words(re.sub(r"\s+", " ", transcript_text).strip(), 230)

    return ClipCopyDraft(
        hook_variants=[h1, h2, h3],
        youtube_shorts_title=title,
        linkedin_post=li,
        x_post=xp,
        supporting_quotes=quotes,
    )


def deterministic_grounding_check(draft: ClipCopyDraft, transcript_text: str) -> list[str]:
    issues: list[str] = []
    norm_transcript = _norm(transcript_text)
    for quote in draft.supporting_quotes:
        if _norm(quote) not in norm_transcript:
            issues.append(f"Quote not found verbatim in transcript: '{quote[:60]}'")

    transcript_nums = set(re.findall(r"\b\d+(?:\.\d+)?%?\b", transcript_text))
    combined_copy = " ".join(
        [*draft.hook_variants, draft.youtube_shorts_title, draft.linkedin_post, draft.x_post]
    )
    copy_nums = set(re.findall(r"\b\d+(?:\.\d+)?%?\b", combined_copy))
    for num in sorted(copy_nums - transcript_nums):
        issues.append(f"Number '{num}' in copy does not appear in source transcript")
    return issues


class GroundedCopySimulator:
    """Deterministic copywriter and critic simulator for offline/CI execution."""

    def __init__(self, inject_hallucination_once: bool = False) -> None:
        self.provider_name = "copy_sim"
        self.model_name = "grounded-copy-v1"
        self.inject_hallucination_once = inject_hallucination_once
        self._did_inject = False

    def generate(
        self, system_prompt: str, user_prompt: str, temperature: float = 0.1
    ) -> LLMResponse:
        if "factual grounding critic" in system_prompt:
            t_match = re.search(r"TRANSCRIPT:\n(.+?)\n\nDRAFT_COPY:", user_prompt, flags=re.DOTALL)
            c_match = re.search(r"DRAFT_COPY:\n(.+)$", user_prompt, flags=re.DOTALL)
            t_text = t_match.group(1).strip() if t_match else ""
            c_raw = c_match.group(1).strip() if c_match else "{}"
            draft = ClipCopyDraft.model_validate_json(c_raw)
            issues = deterministic_grounding_check(draft, t_text)
            verdict = CriticVerdict(
                grounded=len(issues) == 0,
                unsupported_claims=issues,
                revision_instructions="; ".join(issues),
            )
            out = verdict.model_dump_json()
        else:
            t_match = re.search(
                r"TRANSCRIPT:\n(.+?)(?:\n\nREVISION_FEEDBACK:|$)", user_prompt, flags=re.DOTALL
            )
            clip_text = t_match.group(1).strip() if t_match else user_prompt
            sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", clip_text) if s.strip()]
            long_sents = [s for s in sents if len(s) >= 15]
            q1 = (long_sents[0] if long_sents else clip_text)[:450]
            q2 = (long_sents[1] if len(long_sents) > 1 else q1)[:450]

            hallucination = ""
            if (
                self.inject_hallucination_once
                and not self._did_inject
                and "REVISION_FEEDBACK:" not in user_prompt
            ):
                self._did_inject = True
                hallucination = " This boosts throughput by 999%."

            draft = ClipCopyDraft(
                hook_variants=[
                    q1[:110],
                    f"Key insight: {q1[:95]}",
                    f"Why this matters: {q2[:95]}",
                ],
                youtube_shorts_title=q1[:80],
                linkedin_post=f"{q1}\n\n{q2}{hallucination}",
                x_post=f"{q1[:210]}{hallucination}"[:280],
                supporting_quotes=[q1],
            )
            out = draft.model_dump_json()

        p_tok = approx_tokens(system_prompt + user_prompt)
        c_tok = approx_tokens(out)
        return LLMResponse(
            text=out,
            model_name=self.model_name,
            provider=self.provider_name,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            latency_ms=8.0,
            cost_usd=0.0,
        )


def generate_verified_clip_package(
    rank: int,
    scored_clip: ScoredClip,
    writer_provider: LLMProvider,
    critic_provider: LLMProvider,
    client: UnifiedLLMClient,
    run_id: str,
    max_revisions: int = 2,
) -> VerifiedClipPackage:
    cand: ClipCandidate = scored_clip.candidate
    base_writer_prompt = f"DURATION: {cand.duration_sec:.1f}s\nTRANSCRIPT:\n{cand.text}"
    writer_prompt = base_writer_prompt

    last_draft: ClipCopyDraft | None = None
    last_verdict = CriticVerdict(grounded=False, unsupported_claims=["Not evaluated"])

    for rev_round in range(max_revisions + 1):
        try:
            draft, _, _ = client.complete_structured(
                provider=writer_provider,
                schema=ClipCopyDraft,
                system_prompt=COPYWRITER_SYSTEM_PROMPT,
                user_prompt=writer_prompt,
                run_id=run_id,
                stage=f"copy_gen_r{rev_round}",
            )
        except RuntimeError:
            draft = _build_grounded_fallback_draft(cand.text)

        snapped_quotes = list(
            dict.fromkeys(
                s for s in (_best_verbatim_span(q, cand.text) for q in draft.supporting_quotes) if s
            )
        )
        if snapped_quotes:
            draft = draft.model_copy(update={"supporting_quotes": snapped_quotes})
        last_draft = draft

        det_issues = deterministic_grounding_check(draft, cand.text)
        critic_prompt = f"TRANSCRIPT:\n{cand.text}\n\nDRAFT_COPY:\n{draft.model_dump_json()}"
        llm_verdict, _, _ = client.complete_structured(
            provider=critic_provider,
            schema=CriticVerdict,
            system_prompt=CRITIC_SYSTEM_PROMPT,
            user_prompt=critic_prompt,
            run_id=run_id,
            stage=f"critic_r{rev_round}",
        )

        combined_issues = list(dict.fromkeys([*det_issues, *llm_verdict.unsupported_claims]))
        is_grounded = len(combined_issues) == 0 and llm_verdict.grounded
        last_verdict = CriticVerdict(
            grounded=is_grounded,
            unsupported_claims=combined_issues,
            revision_instructions=llm_verdict.revision_instructions or "; ".join(combined_issues),
        )
        if is_grounded:
            return VerifiedClipPackage(
                rank=rank,
                scored_clip=scored_clip,
                copy_draft=draft,
                critic_verdict=last_verdict,
                revision_rounds_used=rev_round,
                verification_status="verified",
            )

        writer_prompt = (
            f"{base_writer_prompt}\n\n"
            f"REVISION_FEEDBACK:\nRemove these unsupported claims: {combined_issues}. "
            "Use ONLY facts and numbers explicitly present in TRANSCRIPT."
        )

    assert last_draft is not None
    return VerifiedClipPackage(
        rank=rank,
        scored_clip=scored_clip,
        copy_draft=last_draft,
        critic_verdict=last_verdict,
        revision_rounds_used=max_revisions,
        verification_status="flagged_unverified",
    )


def format_srt_timestamp(sec: float) -> str:
    ms_total = max(0, int(round(sec * 1000.0)))
    hours, rem = divmod(ms_total, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    seconds, millis = divmod(rem, 1_000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


def build_clip_srt(candidate: ClipCandidate, sentences: list[SentenceSpan]) -> str:
    clip_sents = [
        s
        for s in sentences
        if s.sentence_id >= candidate.sentence_start_idx
        and s.sentence_id <= candidate.sentence_end_idx
    ]
    if not clip_sents:
        return (
            f"1\n{format_srt_timestamp(0.0)} --> {format_srt_timestamp(candidate.duration_sec)}\n"
            f"{candidate.text}\n"
        )

    origin = candidate.start_sec
    blocks: list[str] = []
    for idx, sent in enumerate(clip_sents, start=1):
        rel_start = max(0.0, sent.start_sec - origin)
        rel_end = max(rel_start + 0.2, sent.end_sec - origin)
        blocks.append(
            f"{idx}\n{format_srt_timestamp(rel_start)} --> {format_srt_timestamp(rel_end)}\n"
            f"{sent.text}"
        )
    return "\n\n".join(blocks) + "\n"
