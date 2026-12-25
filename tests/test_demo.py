"""La démo relit des prédictions calculées : ses données doivent être celles de results/."""

import importlib.util
import json
import re
from html.parser import HTMLParser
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


class Page(HTMLParser):
    """Balises, identifiants et cellules chiffrées d'une page."""

    def __init__(self, path):
        super().__init__()
        self.tags, self.cells, self.lang = [], [], None
        self.feed(path.read_text(encoding="utf-8"))

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        self.lang = attrs["lang"] if tag == "html" else self.lang
        self.tags.append((tag, attrs.get("id"), attrs.get("class"), attrs.get("data-model")))
        if tag == "td":
            self.cells.append("")

    def handle_data(self, text):
        if self.tags and self.tags[-1][0] == "td" and self.cells and text.strip():
            self.cells[-1] += text


def numbers(text):
    return re.findall(r"\d+\.\d+", text.replace(",", "."))


def test_french_and_english_pages_have_the_same_structure_and_scores():
    french, english = Page(ROOT / "demo/index.html"), Page(ROOT / "demo/en/index.html")
    assert (french.lang, english.lang) == ("fr", "en")
    assert french.tags == english.tags
    scores = [numbers(cell) for cell in french.cells]
    assert len(scores) == 8 and all(scores)
    assert scores == [numbers(cell) for cell in english.cells]


def test_scores_written_in_the_pages_are_those_of_the_readme_table():
    """Le tableau du README est lui-même vérifié contre results/ (test_results.py)."""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    rows = [line.split("|") for line in readme.splitlines() if line.startswith("| `complexe` |")]
    table = {row[2].strip(): numbers(row[4]) + numbers(row[5]) for row in rows}
    cells = [numbers(cell) for cell in Page(ROOT / "demo/index.html").cells]
    shown = [cells[i] + cells[i + 1] for i in range(0, len(cells), 2)]
    order = ["PointNet++", "PointNet", "Maison la plus proche (référence)"]
    assert shown == [table[m] for m in [*order, "Classe majoritaire (référence)"]]
