"""Train/dev-only corpus-size control. Frozen test files are never rewritten."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from searchr1.rewards import normalize


def build_variants(corpus, pairs):
    rows = []
    for pair in pairs:
        if pair["split"] not in {"train", "dev"}:
            continue
        docs = [d for d in corpus if d["split"] == pair["split"]]
        required = {pair["hop1_id"], pair["hop2_id"]}
        sensitive = [normalize(x) for x in [pair["entity"], pair["bridge"], pair["answer"], *pair.get("aliases", [])]]
        unrelated = []
        for doc in docs:
            text = " " + normalize(doc["text"]) + " "
            if doc["id"] not in required and not any(" " + x + " " in text for x in sensitive):
                unrelated.append(doc)
        if not unrelated:
            raise ValueError(f"No visibly unrelated paragraph for {pair['id']}")
        selected = min(unrelated, key=lambda d: d["id"])
        for condition, removed in [("complete", []), ("missing", pair["missing_removed_ids"]),
                                   ("irrelevant_removed", [selected["id"]])]:
            ids = [d["id"] for d in docs if d["id"] not in set(removed)]
            support = required <= set(ids)
            assert support == (condition != "missing")
            if condition == "irrelevant_removed":
                assert len(ids) == len(docs) - len(pair["missing_removed_ids"])
            rows.append({"variant_id": pair["id"] + "__" + condition,
                         "case_id": pair["id"], "source_pair_id": pair["id"],
                         "split": pair["split"], "family": pair["family"], "question": pair["question"],
                         "condition": condition, "evidence_condition": "missing" if condition == "missing" else "complete",
                         "removed_ids": list(removed), "required_evidence_ids": sorted(required),
                         "available_ids": ids, "corpus_size": len(ids), "corpus_support_available": support,
                         "matching_scope": "same source question and split; irrelevant_removed and missing have identical document counts",
                         "irrelevant_definition": "Removed paragraph shares none of source entity, bridge, answer or accepted aliases in normalized text; both annotated hops retained.",
                         "selected_unrelated_id": selected["id"] if condition == "irrelevant_removed" else None})
    return rows


def variant_bytes(rows):
    return "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows).encode()


def write_or_check(root=Path("."), check=False):
    root = Path(root)
    corpus_path, pairs_path = root / "data/corpus.jsonl", root / "data/pairs.jsonl"
    read = lambda p: [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    rows = build_variants(read(corpus_path), read(pairs_path))
    out = root / "data/phase_c"
    blob = variant_bytes(rows)
    path = out / "variants.jsonl"
    frozen_hash = hashlib.sha256((root / "data/freeze_manifest.json").read_bytes()).hexdigest()
    manifest = {"source_frozen_manifest_sha256": frozen_hash,
                "source_file_sha256": {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in [corpus_path, pairs_path]},
                "variants_sha256": hashlib.sha256(blob).hexdigest(),
                "variants": len(rows), "source_pairs": len({r["case_id"] for r in rows}),
                "splits": {s: len({r["case_id"] for r in rows if r["split"] == s}) for s in ["train", "dev"]},
                "conditions": ["complete", "missing", "irrelevant_removed"],
                "frozen_test_modified": False, "uses_model_inference": False,
                "limitation": "Document counts match exactly; semantic candidates and BM25 rankings are not guaranteed identical. Controlled diagnostic, not a new benchmark or test extension."}
    manifest_blob = (json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()
    out.mkdir(parents=True, exist_ok=True)
    for target, content in [(path, blob), (out / "manifest.json", manifest_blob)]:
        if target.exists():
            if target.read_bytes() != content:
                raise ValueError(f"Refusing to overwrite changed phase-C data: {target}")
        elif check:
            raise FileNotFoundError(target)
        else:
            target.write_bytes(content)
    return manifest
