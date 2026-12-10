import json
from pathlib import Path

from clipsmith.copywriter.critic_loop import build_clip_srt
from clipsmith.schemas.copy_pack import VerifiedClipPackage
from clipsmith.schemas.transcript import NormalizedTranscript


def export_verified_pack(
    transcript: NormalizedTranscript,
    packages: list[VerifiedClipPackage],
    out_root: Path = Path("data/exports"),
) -> Path:
    target_dir = out_root / transcript.source_id
    target_dir.mkdir(parents=True, exist_ok=True)

    json_path = target_dir / "clips_pack.json"
    payload = {
        "source_id": transcript.source_id,
        "title": transcript.title,
        "clips": [pkg.model_dump() for pkg in packages],
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md_lines = [f"# ClipSmith Export Pack — {transcript.title} (`{transcript.source_id}`)", ""]
    for pkg in packages:
        c = pkg.scored_clip.candidate
        srt_name = f"clip_{pkg.rank:02d}_{c.candidate_id}.srt"
        srt_content = build_clip_srt(c, transcript.sentences)
        (target_dir / srt_name).write_text(srt_content, encoding="utf-8")

        header = (
            f"## Clip #{pkg.rank} ({c.start_sec:.1f}s – {c.end_sec:.1f}s, {c.duration_sec:.0f}s)"
        )
        score_line = (
            f"- **Score:** {pkg.scored_clip.overall_score:.2f} (`{pkg.scored_clip.model_name}`)"
        )
        ver_line = (
            f"- **Verification:** `{pkg.verification_status}` "
            f"(revisions: {pkg.revision_rounds_used})"
        )
        md_lines.extend(
            [
                header,
                score_line,
                ver_line,
                f"- **YouTube Shorts Title:** {pkg.copy_draft.youtube_shorts_title}",
                f"- **Hook #1:** {pkg.copy_draft.hook_variants[0]}",
                f"- **Subtitle File:** `{srt_name}`",
                "",
                "### Transcript",
                f"> {c.text}",
                "",
            ]
        )

    (target_dir / "clips_pack.md").write_text("\n".join(md_lines), encoding="utf-8")
    return target_dir
