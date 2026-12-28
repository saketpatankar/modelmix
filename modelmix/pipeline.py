"""run -> judge -> merge."""

import json
import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import prompts
from .providers import ProviderError, complete

LABELS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def load_config(path):
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    names = [m["name"] for m in cfg["models"]]
    if len(set(names)) != len(names):
        raise ValueError("model names must be unique")
    if cfg.get("judge") and cfg["judge"] not in names:
        raise ValueError(f"judge '{cfg['judge']}' is not in models")
    return cfg


def by_name(cfg, name):
    return next(m for m in cfg["models"] if m["name"] == name)


def run_models(task, cfg, only=None):
    """Fan the task out in parallel. Returns {name: text or None}, {name: error}."""
    targets = [m for m in cfg["models"] if not only or m["name"] in only]

    def one(m):
        try:
            return m["name"], complete(m, task), None
        except ProviderError as e:
            return m["name"], None, str(e)

    with ThreadPoolExecutor(max_workers=max(1, len(targets))) as ex:
        results = list(ex.map(one, targets))
    return ({n: t for n, t, e in results if t}, {n: e for n, t, e in results if e})


def shuffle_labels(names, seed):
    """Random label per name, so judges can't learn a fixed order. Returns [(label, name)]."""
    order = list(names)
    random.Random(seed).shuffle(order)
    return [(LABELS[i], n) for i, n in enumerate(order)]


def parse_json(text):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group())
    except ValueError:
        return None


def judge(task, responses, cfg, criteria=None, rounds=1, seed=0):
    """Blind-judge responses ({name: text}). Returns a report dict keyed by real names."""
    criteria = criteria or prompts.DEFAULT_CRITERIA
    judge_cfg = by_name(cfg, cfg.get("judge") or cfg["models"][0]["name"])
    totals = {n: [] for n in responses}
    notes = {n: {"best_parts": [], "weaknesses": []} for n in responses}
    wins = {n: 0 for n in responses}
    used = 0
    for r in range(rounds):
        mapping = shuffle_labels(responses, seed + r)
        label_to_name = {l: n for l, n in mapping}
        text = prompts.JUDGE.format(
            n=len(responses), task=task.strip(), criteria=criteria,
            responses=prompts.format_responses([(l, responses[n]) for l, n in mapping]))
        data = parse_json(complete(judge_cfg, text))
        if not data or "scores" not in data:
            continue
        used += 1
        for label, crit in data["scores"].items():
            name = label_to_name.get(label)
            vals = [v for v in crit.values() if isinstance(v, (int, float))]
            if name and vals:
                totals[name].append(sum(vals) / len(vals))
        for label, parts in (data.get("best_parts") or {}).items():
            if label in label_to_name:
                notes[label_to_name[label]]["best_parts"] += list(parts or [])
        for label, w in (data.get("weaknesses") or {}).items():
            if label in label_to_name and w:
                notes[label_to_name[label]]["weaknesses"].append(w)
        top = (data.get("ranking") or [None])[0]
        if top in label_to_name:
            wins[label_to_name[top]] += 1
    avg = {n: (sum(v) / len(v) if v else None) for n, v in totals.items()}
    ranking = sorted((n for n in avg if avg[n] is not None), key=lambda n: -avg[n])
    return {"rounds_used": used, "average": avg, "ranking": ranking, "first_place_votes": wins, "notes": notes}


def merge_prompt(task, responses, criteria=None, notes=None, seed=0):
    criteria = criteria or prompts.DEFAULT_CRITERIA
    mapping = shuffle_labels(responses, seed)
    name_to_label = {n: l for l, n in mapping}
    hints = {}
    for name, n in (notes or {}).items():
        if name in name_to_label and n.get("best_parts"):
            hints[name_to_label[name]] = n["best_parts"]
    return prompts.MERGE.format(
        n=len(responses), task=task.strip(), criteria=criteria,
        responses=prompts.format_responses([(l, responses[n]) for l, n in mapping]),
        hints=prompts.format_hints(hints))


def merge(task, responses, cfg, criteria=None, notes=None, seed=0):
    merger = by_name(cfg, cfg.get("merger") or cfg.get("judge") or cfg["models"][0]["name"])
    return complete(merger, merge_prompt(task, responses, criteria, notes, seed))


def bundle_prompt(task, responses, criteria=None, seed=0, shuffle=True):
    """Offline one-shot judge+merge prompt for pasting into any chat. Returns (prompt, mapping)."""
    criteria = criteria or prompts.DEFAULT_CRITERIA
    names = list(responses)
    mapping = shuffle_labels(names, seed) if shuffle else list(zip(LABELS, names))
    text = prompts.ONE_SHOT.format(
        n=len(names), task=task.strip(), criteria=criteria,
        responses=prompts.format_responses([(l, responses[n]) for l, n in mapping]))
    return text, mapping


def report_md(task, responses, errors, judged, merged):
    lines = ["# modelmix report", "", "## Task", task.strip(), ""]
    if judged:
        lines += ["## Ranking (blind judged)", "", "| Rank | Model | Avg score | 1st-place votes |", "|---|---|---|---|"]
        for i, n in enumerate(judged["ranking"], 1):
            lines.append(f"| {i} | {n} | {judged['average'][n]:.2f} | {judged['first_place_votes'][n]} |")
        lines.append("")
        for n in judged["ranking"]:
            bp = judged["notes"][n]["best_parts"]
            if bp:
                lines += [f"**{n}: best parts**"] + [f"- {p}" for p in bp] + [""]
    if errors:
        lines += ["## Errors"] + [f"- {n}: {e}" for n, e in errors.items()] + [""]
    if merged:
        lines += ["## Merged version", "", merged.strip(), ""]
    lines += ["## Individual responses"]
    for n, t in responses.items():
        lines += ["", f"### {n}", t.strip()]
    return "\n".join(lines) + "\n"
