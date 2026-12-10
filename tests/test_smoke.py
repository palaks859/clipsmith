import json
from pathlib import Path


def test_phase0_artifacts_exist() -> None:
    root = Path(__file__).resolve().parents[1]
    assert (root / "docs" / "rubric.md").exists()
    assert (root / "docs" / "DECISIONS.md").exists()
    sources_path = root / "data" / "sources.json"
    assert sources_path.exists()
    data = json.loads(sources_path.read_text(encoding="utf-8"))
    assert len(data["sources"]) == 15
