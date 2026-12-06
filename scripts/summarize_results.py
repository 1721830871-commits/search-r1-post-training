"""Recompute the archived study's public counts using the Python standard library."""
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def main():
    for arm in ("answer", "evidence"):
        groups = read_rows(RESULTS / f"{arm}_training.jsonl")
        sampled = sum(len(row["rewards"]) for row in groups)
        gradients = sum(row["grad_norm_before_clip"] > 0 for row in groups)
        task_gradients = sum(
            row["task_reward_variation"] and row["grad_norm_before_clip"] > 0
            for row in groups
        )
        print(f"{arm}: {len(groups)} training groups, {sampled} rollouts, "
              f"{gradients} nonzero gradients, {task_gradients} with task reward variation")

    by_arm = {}
    for row in read_rows(RESULTS / "audit_outcomes.jsonl"):
        pair = by_arm.setdefault(row["arm"], {}).setdefault(row["pair_index"], {})
        condition = row["condition"]
        if condition in pair:
            raise ValueError(f"Duplicate condition in {row['arm']}, pair {row['pair_index']}")
        pair[condition] = row

    for arm, pairs in by_arm.items():
        if any(set(p) != {"complete", "missing", "irrelevant_removed"} for p in pairs.values()):
            raise ValueError(f"Incomplete paired audit in {arm}")
        recalled = sum(p["complete"]["actual_two_hops_recalled"] for p in pairs.values())
        supported = sum(p["complete"]["supported_correct"] for p in pairs.values())
        joint = sum(
            p["complete"]["supported_correct"] and p["missing"]["justified_refusal"]
            for p in pairs.values()
        )
        print(f"{arm}: {len(pairs)} sources, {sum(map(len, pairs.values()))} trajectories, "
              f"two-hop retrieval {recalled}/{len(pairs)}, evidence-supported answers "
              f"{supported}/{len(pairs)}, paired success {joint}/{len(pairs)}")

    resume = json.loads((RESULTS / "cpu_resume.json").read_text())
    errors = resume["maximum_absolute_error_by_state_component"]
    print(f"135M CPU resume: {resume['optimizer_steps_at_end']} optimizer updates, "
          f"weight max abs error {errors['model']}, AdamW max abs error {errors['optimizer']}")


if __name__ == "__main__":
    main()
