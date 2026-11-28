#!/usr/bin/env python3
"""End-to-end verification suite for kspr_offline (equations, schemas, zero-shot boundary, all 4 modes + CFCR)."""

from __future__ import annotations

import json
import pickle
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kspr_offline.config import SCHEMAS_DIR
from kspr_offline.encoder import DeterministicMockEncoder, FixedCLIPCritic
from kspr_offline.run_pipeline import main as run_cli
from kspr_offline.text_utils import (
    find_forbidden_term_hits,
    has_nonvisual_cue,
    parse_strict_json_object,
    validate_candidate_response,
)


def _validate_against_schema(instance: dict, schema_name: str) -> None:
    schema = json.loads((SCHEMAS_DIR / schema_name).read_text(encoding="utf-8"))
    try:
        import jsonschema

        jsonschema.validate(instance=instance, schema=schema)
    except ImportError:
        # Lightweight fallback check on required keys and additionalProperties=False
        for key in schema.get("required", []):
            assert key in instance, f"{schema_name}: missing required key {key}"
        if schema.get("additionalProperties") is False:
            extra = set(instance.keys()) - set(schema.get("properties", {}).keys())
            assert not extra, f"{schema_name}: unexpected keys {extra}"


def test_text_guards_and_strict_json() -> None:
    # Reject non-JSON wrapper text (no silent repair)
    try:
        parse_strict_json_object("Here is JSON: {\"a\": 1}")
        raise AssertionError("Should have rejected text outside JSON object")
    except ValueError:
        pass

    assert find_forbidden_term_hits("Golden fried rice on plate", ["fried rice"]) == ["fried rice"]
    assert find_forbidden_term_hits("Golden fried ricecake", ["fried rice"]) == []
    assert has_nonvisual_cue("A delicious sweet glaze") is True
    assert has_nonvisual_cue("A glossy golden-brown glaze with seared edges") is False

    # Reject wrong candidate count (must be exactly 10)
    try:
        validate_candidate_response({"candidates": []}, expected_count=10, forbidden_terms=["wonton"])
        raise AssertionError("Should have rejected wrong candidate count")
    except ValueError:
        pass


def test_critic_equations() -> None:
    enc = DeterministicMockEncoder(dim=512)
    cats = ["steamed buns", "breakfast rolls", "fried dumplings", "wonton", "congee", "egg tart"]
    critic = FixedCLIPCritic(enc, cats, k_comp=5, lambda_base=0.9, lambda_novel=0.9)
    assert len(critic.competitors["breakfast rolls"]) == 5
    assert critic.cat_to_idx["breakfast rolls"] not in critic.competitors["breakfast rolls"]

    # Eq. (6) unit L2 norm check
    proto = critic.encode_prototype(
        ["Elongated rolled dough with layered seams", "Golden folded crust with visible edge creases"],
        fallback_category="breakfast rolls",
    )
    assert proto.shape == (512,) and proto.dtype == np.float32
    assert abs(float(np.linalg.norm(proto)) - 1.0) < 1e-5


def test_end_to_end_cli_and_schemas() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        all_cats = [
            {"id": 1, "name": "steamed buns"},
            {"id": 2, "name": "fried dumplings"},
            {"id": 3, "name": "braised spareribs"},
            {"id": 4, "name": "breakfast rolls"},
            {"id": 5, "name": "wonton"},
        ]
        images = [{"id": i, "file_name": f"img_{i:04d}.jpg", "width": 320, "height": 240} for i in range(1, 7)]
        # Base training JSON only contains categories 1, 2, 3 (4 and 5 are strictly novel)
        base_anns = []
        aid = 1
        for cid in (1, 2, 3):
            for k in range(12):
                base_anns.append(
                    {
                        "id": aid,
                        "image_id": images[k % len(images)]["id"],
                        "category_id": cid,
                        "bbox": [10.0, 12.0, 80.0, 90.0],
                        "iscrowd": 0,
                    }
                )
                aid += 1

        all_ann_path = root / "all.json"
        base_ann_path = root / "base.json"
        all_ann_path.write_text(json.dumps({"images": images, "categories": all_cats, "annotations": []}), encoding="utf-8")
        base_ann_path.write_text(json.dumps({"images": images, "categories": all_cats, "annotations": base_anns}), encoding="utf-8")

        out_dir = root / "out"

        # 1. Full KSPR mode (Stages 1-5 + .npy export)
        run_cli(
            [
                "--stage", "all",
                "--domain", "food",
                "--all-ann", str(all_ann_path),
                "--base-ann", str(base_ann_path),
                "--train-images", str(root),
                "--mode", "kspr",
                "--out-dir", str(out_dir),
                "--mock",
            ]
        )

        # Verify strict zero-shot boundary
        base_ev = json.loads((out_dir / "base_visual_evidence.json").read_text(encoding="utf-8"))
        assert set(base_ev.keys()) == {"1", "2", "3"}, f"Novel category leaked into base evidence: {base_ev.keys()}"

        atlas = json.loads((out_dir / "correlation_atlas.json").read_text(encoding="utf-8"))
        assert len(atlas) > 0
        for entry in atlas:
            assert entry["source_category_id"] in {"1", "2", "3"}, "Novel category leaked into Atlas!"
            _validate_against_schema(entry, "atlas_entry.schema.json")

        records = json.loads((out_dir / "structured_records.json").read_text(encoding="utf-8"))
        assert set(records.keys()) == {"1", "2", "3", "4", "5"}
        for rec in records.values():
            _validate_against_schema(rec, "structured_record.schema.json")

        trace_lines = [
            json.loads(l)
            for l in (out_dir / "candidate_trace_kspr.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        ]
        # 2 novel classes * (1 initial + 4 refine) * 10 candidates = 100 trace rows
        assert len(trace_lines) == 100, f"Expected 100 candidate traces, got {len(trace_lines)}"
        for tr in trace_lines:
            _validate_against_schema(tr, "candidate_trace.schema.json")

        npy = np.load(out_dir / "kspr_prototypes_kspr.npy")
        assert npy.shape == (5, 512) and npy.dtype == np.float32
        norms = np.linalg.norm(npy, axis=1)
        assert np.allclose(norms, 1.0, atol=1e-5)

        # Verify automatic baseline .npy, audit report, and usage telemetry
        base_npy = np.load(out_dir / "class_name_baseline.npy")
        assert base_npy.shape == (5, 512)
        audit = json.loads((out_dir / "audit_report_kspr.json").read_text(encoding="utf-8"))
        assert audit["zero_shot_audit"]["passed"] is True
        assert (out_dir / "audit_report_kspr.md").exists()
        assert (out_dir / "api_usage_stats_kspr.json").exists()

        # 2. All three controlled ablation modes reusing Stages 1-3 cache
        for mode, extra in [
            ("no_atlas", []),
            ("shuffled_atlas", ["--shuffle-seed", "1"]),
            ("direct_retrieval", ["--direct-retrieval-k", "5"]),
        ]:
            run_cli(
                [
                    "--stage", "reconstruct",
                    "--domain", "food",
                    "--all-ann", str(all_ann_path),
                    "--base-ann", str(base_ann_path),
                    "--mode", mode,
                    "--out-dir", str(out_dir),
                    "--mock",
                    *extra,
                ]
            )
            suffix = f"{mode}_s1" if mode == "shuffled_atlas" else mode
            arr = np.load(out_dir / f"kspr_prototypes_{suffix}.npy")
            assert arr.shape == (5, 512)
            # Base prototypes (rows 0, 1, 2) must be bit-identical across all controlled modes
            assert np.allclose(arr[:3], npy[:3], atol=1e-6), f"Base prototypes drifted in mode={mode}"
        assert (out_dir / "comparison_report.md").exists()

        # 3. Stage 6: CFCR appearance narrative extraction + .pkl features
        run_cli(
            [
                "--stage", "cfcr",
                "--all-ann", str(all_ann_path),
                "--cfcr-ann", str(all_ann_path),
                "--cfcr-images", str(root),
                "--cfcr-limit", "3",
                "--out-dir", str(out_dir),
                "--mock",
            ]
        )
        cfcr_rows = [
            json.loads(l)
            for l in (out_dir / "cfcr_narratives.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        ]
        assert len(cfcr_rows) == 3
        for row in cfcr_rows:
            _validate_against_schema(row, "cfcr_narrative.schema.json")
        pkl_files = sorted((out_dir / "cfcr_features_pkl").glob("*.pkl"))
        assert len(pkl_files) == 3
        boxes, feats = pickle.loads(pkl_files[0].read_bytes())
        assert boxes.shape[1] == 4 and feats.shape[1] == 512 and boxes.shape[0] == feats.shape[0]


if __name__ == "__main__":
    test_text_guards_and_strict_json()
    test_critic_equations()
    test_end_to_end_cli_and_schemas()
    print("ALL TESTS PASSED!")
