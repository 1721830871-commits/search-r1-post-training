#!/usr/bin/env python3
"""A deterministic environment/reward demo. Explicitly NOT model training."""
from pathlib import Path
import argparse
import json
from searchr1.io import read_jsonl, write_jsonl
from searchr1.engine import run_episode, ScriptedPolicy
from searchr1.evaluate import metrics, render_trace


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="artifacts/offline")
    args = parser.parse_args()
    corpus, pairs = read_jsonl("data/corpus.jsonl"), read_jsonl("data/pairs.jsonl")
    dest = Path(args.out)
    dest.mkdir(parents=True, exist_ok=True)
    traces = []
    for pair in pairs:
        for condition in ["complete", "missing"]:
            final = (f'<answer>{pair["answer"]}</answer><cite>{pair["hop1_id"]},{pair["hop2_id"]}</cite>'
                     if condition == "complete" else f'<abstain>No birthplace evidence for {pair["bridge"]}.</abstain>')
            policy = ScriptedPolicy([f'<search>{pair["entity"]}</search>', f'<search>{pair["bridge"]}</search>', final])
            trace = run_episode(policy, pair, condition, corpus)
            traces.append(trace)
            if pair["id"] == "train_01":
                (dest / f"representative_{condition}.md").write_text(render_trace(trace, pair))
    write_jsonl(dest / "traces.jsonl", traces)
    result = metrics(traces, pairs)
    result["mode_warning"] = "SCRIPTED ORACLE SIMULATION: integration ceiling only, not a measured model or training result."
    (dest / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    assert result["paired_correct_behavior_rate"]["value"] == 1.0
    print(f"PASS: {len(traces)} scripted episodes across {len(pairs)} paired examples.")


if __name__ == "__main__":
    main()
