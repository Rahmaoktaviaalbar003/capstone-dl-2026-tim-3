"""Pemeriksaan reproduksibilitas ringan; tidak melatih model atau menilai split uji."""
import json
from pathlib import Path

from src.common import manifest, split


ROOT = Path(__file__).resolve().parents[1]


def test_manifest_hash_matches_sprint1_data():
    declared = json.loads((ROOT / "data" / "MANIFEST.json").read_text(encoding="utf-8"))["data_hash"]
    actual = manifest.data_hash(f"split:{split.SEED_SPLIT}".encode())
    assert actual == declared == "3630886cc3b357c2dd05e21ffcb820f3"
