import json
import time
from pathlib import Path

import yt_dlp

ROOT = Path(__file__).resolve().parents[1]
SOURCES_FILE = ROOT / "data" / "sources.json"
OUT_DIR = ROOT / "data" / "raw_transcripts"


def fetch_all() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = json.loads(SOURCES_FILE.read_text(encoding="utf-8"))

    ydl_opts: dict[str, object] = {
        "skip_download": True,
        "writesubtitles": True,
        "writeautomaticsub": True,
        "subtitleslangs": ["en"],
        "subtitlesformat": "json3",
        "quiet": True,
        "no_warnings": True,
    }

    for item in payload["sources"]:
        src_id = item["id"]
        sub_path = OUT_DIR / f"{src_id}.en.json3"
        if sub_path.exists():
            print(f"Skipping {src_id} (already fetched).")
            continue

        url = item["url"]
        opts = {**ydl_opts, "outtmpl": str(OUT_DIR / f"{src_id}.%(ext)s")}
        print(f"Fetching subtitles for {src_id}: {item['title']}...")
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=True) or {}

        meta_path = OUT_DIR / f"{src_id}.meta.json"
        meta_path.write_text(
            json.dumps(
                {
                    "id": src_id,
                    "title": info.get("title"),
                    "duration": info.get("duration"),
                    "license": info.get("license"),
                    "uploader": info.get("uploader"),
                    "ingest_mode": "subtitles",
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        time.sleep(3)


if __name__ == "__main__":
    fetch_all()
