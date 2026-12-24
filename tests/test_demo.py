"""La démo relit des prédictions calculées : ses données doivent être celles de results/."""

import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("export_demo", ROOT / "scripts/export_demo.py")
export_demo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(export_demo)


def test_houses_are_chosen_by_name_only():
    names = ["b_villa", "a_villa", "c_villa", "z_palazzo", "a_farmhouse", "a_townhouse"]
    assert [names[i] for i in export_demo.choose(names)] == [
        "a_farmhouse", "z_palazzo", "a_townhouse", "a_villa", "b_villa",
    ]  # fmt: skip


def test_demo_files_match_the_versioned_results():
    text, binary = export_demo.build()
    assert (ROOT / "demo/maisons.json").read_text(encoding="utf-8") == text
    assert (ROOT / "demo/maisons.bin").read_bytes() == binary


def test_scores_shown_can_be_recomputed_from_the_points_shown():
    data = json.loads((ROOT / "demo/maisons.json").read_text(encoding="utf-8"))
    raw, n = (ROOT / "demo/maisons.bin").read_bytes(), data["points"]
    assert len(data["houses"]) == 8 and len(raw) == 8 * n * 9
    for h, house in enumerate(data["houses"]):
        labels = np.frombuffer(raw, np.uint8, 3 * n, h * n * 9 + 6 * n).reshape(3, n)
        for m, model in enumerate(data["models"], start=1):
            accuracy = (labels[m] == labels[0]).mean()
            assert np.isclose(accuracy, house["models"][model]["accuracy"])
