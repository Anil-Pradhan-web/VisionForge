"""Unit and contract tests for backend/scripts/prepare_yolo_dataset.py."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from PIL import Image

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "prepare_yolo_dataset.py"
SPEC = importlib.util.spec_from_file_location("prepare_yolo_dataset", SCRIPT_PATH)
assert SPEC and SPEC.loader
prep = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = prep
SPEC.loader.exec_module(prep)


def _write_rgb(path: Path, color: tuple[int, int, int], size: tuple[int, int] = (32, 32)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=color).save(path, format="JPEG")


def test_parse_and_clean_label_line_converts_polygon_and_clamps_bounds():
    row, status = prep.parse_and_clean_label_line(
        "5 -0.10 0.20 0.30 0.20 0.30 1.20 -0.10 1.20",
        nc=8,
    )
    assert status == "polygon_converted"
    assert row is not None
    parts = row.split()
    assert len(parts) == 5
    cls_id, cx, cy, w, h = int(parts[0]), *map(float, parts[1:])
    assert cls_id == 5
    assert abs(cx - 0.15) < 1e-5
    assert abs(cy - 0.60) < 1e-5
    assert abs(w - 0.30) < 1e-5
    assert abs(h - 0.80) < 1e-5


def test_clean_label_lines_drops_invalid_degenerate_and_duplicates():
    cleaned, counts, stats = prep.clean_label_lines(
        [
            "0 0.5 0.5 0.2 0.2",
            "0 0.500000 0.500000 0.200000 0.200000",  # exact dup after format
            "99 0.5 0.5 0.2 0.2",  # invalid class
            "1 0.5 0.5 0.0 0.2",  # degenerate zero width
            "2 0.5 0.5 0.1",  # bad format (odd fields)
        ],
        nc=8,
    )
    assert cleaned == ["0 0.500000 0.500000 0.200000 0.200000"]
    assert counts[0] == 1
    assert stats["duplicates_removed"] == 1
    assert stats["dropped_invalid"] == 2
    assert stats["dropped_degenerate"] == 1


def test_run_prepare_eliminates_leakage_duplicates_and_balances_classes(tmp_path: Path):
    src = tmp_path / "src_ds"
    out = tmp_path / "clean_ds"
    src.mkdir(parents=True, exist_ok=True)
    (src / "data.yaml").write_text(
        "path: .\ntrain: train/images\nval: valid/images\ntest: test/images\nnc: 3\nnames: [cap, res, seal]\n",
        encoding="utf-8",
    )

    # Create 6 distinct board groups; board0 has 2 Roboflow augmentations across splits,
    # board1 has an exact byte duplicate in train+test with fewer labels in test.
    samples = [
        ("train", "board0_jpg.rf.aaaa1111", (10, 0, 0), ["0 0.5 0.5 0.2 0.2"]),
        ("test", "board0_jpg.rf.bbbb2222", (20, 0, 0), ["0 0.4 0.4 0.2 0.2"]),
        ("train", "board1_jpg.rf.cccc3333", (30, 30, 30), ["1 0.5 0.5 0.2 0.2", "2 0.2 0.2 0.1 0.1"]),
        ("test", "board1_dup_jpg.rf.dddd4444", (30, 30, 30), ["1 0.5 0.5 0.2 0.2"]),  # identical pixels
        ("train", "board2_jpg.rf.eeee5555", (0, 50, 0), ["2 0.1 0.1 0.2 0.2 0.1 0.3"]),  # polygon
        ("train", "board3_jpg.rf.ffff6666", (0, 90, 0), ["2 0.5 0.5 0.2 0.2"]),
        ("train", "board4_jpg.rf.11112222", (0, 0, 120), ["0 0.5 0.5 0.2 0.2", "1 0.2 0.2 0.1 0.1"]),
        ("train", "board5_jpg.rf.33334444", (0, 0, 160), ["0 0.6 0.6 0.2 0.2", "1 0.3 0.3 0.1 0.1", "2 0.4 0.4 0.1 0.1"]),
        ("valid", "board6_jpg.rf.55556666", (120, 120, 0), ["0 0.5 0.5 0.2 0.2", "1 0.2 0.2 0.1 0.1"]),
    ]

    for split, stem, color, lines in samples:
        _write_rgb(src / split / "images" / f"{stem}.jpg", color)
        lbl_dir = src / split / "labels"
        lbl_dir.mkdir(parents=True, exist_ok=True)
        (lbl_dir / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    report = prep.run_prepare(src, out, ratios=(0.6, 0.2, 0.2), seed=7)
    assert report["exact_md5_duplicates_removed"] == 1
    assert report["load_stats"]["polygons_converted"] == 1
    assert report["audit"]["ok"] is True
    assert report["audit"]["md5_leaks"] == 0
    assert report["audit"]["group_leaks"] == 0
    assert report["audit"]["exact_dups_remaining"] == 0

    # Inject a polygon row and confirm audit_dataset_dir flags it immediately.
    first_lbl = next((out / "train" / "labels").glob("*.txt"))
    first_lbl.write_text("0 0.1 0.1 0.2 0.1 0.2 0.2 0.1 0.2\n", encoding="utf-8")
    broken_audit = prep.audit_dataset_dir(out, expected_nc=3)
    assert broken_audit["ok"] is False
    assert any("non-detection" in err for err in broken_audit["errors"])
