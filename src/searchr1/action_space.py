"""Public, finite action grammar for the micro experiment.

This deliberately simplifies Search-R1. Candidates are constructed only from
the current question and observed passage strings, never benchmark gold labels.
The pretrained LM samples a categorical action by its own candidate likelihoods.
All comparison arms use this exact grammar. It is not free-form decoding.
"""
import re
from .engine import parse_action


def generate_candidates(prefix, segments):
    prompt = next((s["text"] for s in segments if s["owner"] == "prompt"), prefix)
    question = re.search(r"Question: ([^\n]+)", prompt)
    if not question:
        raise ValueError("No public question in policy context")
    question = question.group(1).strip()
    observations = [s["text"] for s in segments if s["owner"] == "retrieval"]
    searched = set()
    for segment in segments:
        if segment["owner"] == "policy":
            action = parse_action(segment["text"])
            if action["type"] == "search":
                searched.add(action["value"].casefold())
    if not observations:
        return [f"<search>{question}</search>",
                "<abstain>No retrieved evidence for the requested entity.</abstain>"]
    ids, objects = [], []
    for text in observations:
        for line in text.splitlines():
            match = re.fullmatch(r"\[([^\]]+)\] (.+?) was (?:written by|directed by|painted by|born in) (.+)\.", line)
            if not match:
                continue
            doc_id, _, obj = match.groups()
            if doc_id not in ids:
                ids.append(doc_id)
            if obj not in objects:
                objects.append(obj)
    candidates = []
    max_searches_match = re.search(r"search at most (\d+) times", prompt)
    limit = int(max_searches_match.group(1)) if max_searches_match else 2
    if len(observations) < limit:
        for obj in objects:
            if obj.casefold() not in searched:
                candidates.append(f"<search>{obj}</search>")
    for obj in objects:
        candidates.append(f'<answer>{obj}</answer><cite>{",".join(ids)}</cite>')
        candidates.append(f"<abstain>No birthplace evidence for {obj}.</abstain>")
    if not candidates:
        candidates.append("<abstain>No matching passage in the local database.</abstain>")
    return candidates
