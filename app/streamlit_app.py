import json
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="ClipSmith — Hybrid LLM Video Clip Studio", layout="wide")
st.title("ClipSmith: Hybrid Local-Cloud Video Highlight & Copy Studio")

processed_dir = Path("data/processed_transcripts")
exports_dir = Path("data/exports")
eval_path = Path("data/eval_reports/benchmark_summary.json")

tab1, tab2, tab3 = st.tabs(
    ["1. Transcripts & Segments", "2. Verified Clip Packs", "3. Hybrid Router Benchmarks"]
)

with tab1:
    files = sorted(processed_dir.glob("src_*.json"))
    if not files:
        st.warning("No processed transcripts found. Run `clipsmith ingest-all` first.")
    else:
        selected = st.selectbox("Select source transcript", [f.stem for f in files])
        data = json.loads((processed_dir / f"{selected}.json").read_text(encoding="utf-8"))
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Words", len(data.get("words", [])))
        c2.metric("Sentences", len(data.get("sentences", [])))
        c3.metric("Topic Segments", len(data.get("segments", [])))
        c4.metric("Duration (s)", f"{data.get('duration_sec', 0.0):.1f}")
        st.subheader(data.get("title", selected))
        for seg in data.get("segments", [])[:10]:
            with st.expander(
                f"Segment #{seg['segment_id']} ({seg['start_sec']:.1f}s – {seg['end_sec']:.1f}s)"
            ):
                st.write(seg["text"])

with tab2:
    packs = sorted(exports_dir.glob("src_*/clips_pack.json"))
    if not packs:
        st.info("No export packs yet. Run `clipsmith generate-pack --source-id src_08`.")
    else:
        pack_src = st.selectbox("Select exported pack", [p.parent.name for p in packs])
        pack_data = json.loads(
            (exports_dir / pack_src / "clips_pack.json").read_text(encoding="utf-8")
        )
        for clip in pack_data.get("clips", []):
            cand = clip["scored_clip"]["candidate"]
            st.markdown(
                f"### Clip #{clip['rank']} — {cand['start_sec']:.1f}s to {cand['end_sec']:.1f}s "
                f"(Score: {clip['scored_clip']['overall_score']:.2f} | "
                f"Status: `{clip['verification_status']}`)"
            )
            st.write("**YouTube Shorts Title:**", clip["copy_draft"]["youtube_shorts_title"])
            st.write("**X Post:**", clip["copy_draft"]["x_post"])
            st.text_area(
                f"LinkedIn Post (Clip #{clip['rank']})",
                clip["copy_draft"]["linkedin_post"],
                height=120,
            )
            st.caption(f"Transcript: {cand['text']}")

with tab3:
    if not eval_path.exists():
        st.info("No benchmark report found yet. Run `clipsmith eval-all`.")
    else:
        bench = json.loads(eval_path.read_text(encoding="utf-8"))
        m1, m2, m3 = st.columns(3)
        m1.metric("Cost Savings vs Cloud-Only", f"{bench['cost_savings_hybrid_vs_cloud_pct']:.1f}%")
        m2.metric("Latency Reduction", f"{bench['latency_reduction_hybrid_vs_cloud_pct']:.1f}%")
        m3.metric("Grounding Pass Rate", f"{bench['grounding_verified_rate_pct']:.1f}%")
        st.dataframe(bench["policies"], use_container_width=True)
