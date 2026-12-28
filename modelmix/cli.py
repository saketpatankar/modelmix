import argparse
import json
import sys
import time
from pathlib import Path

from . import __version__, pipeline
from .providers import ProviderError


def _task(arg: str) -> str:
    p = Path(arg)
    return p.read_text(encoding="utf-8") if len(arg) < 200 and p.is_file() else arg


def _save_run(out: Path, task, responses, errors):
    out.mkdir(parents=True, exist_ok=True)
    (out / "task.md").write_text(task, encoding="utf-8")
    for n, t in responses.items():
        (out / f"{n}.md").write_text(t, encoding="utf-8")
    (out / "errors.json").write_text(json.dumps(errors, indent=2), encoding="utf-8")


def _load_run(d: Path):
    task = (d / "task.md").read_text(encoding="utf-8")
    resp = {p.stem: p.read_text(encoding="utf-8") for p in sorted(d.glob("*.md"))
            if p.stem not in ("task", "report", "merged")}
    return task, resp


def _bundle(args):
    responses = {}
    for item in args.files:
        name, _, path = item.partition("=")
        if not path:
            name, path = Path(item).stem, item
        responses[name] = Path(path).read_text(encoding="utf-8")
    if len(responses) < 2:
        print("need at least two responses", file=sys.stderr)
        return 2
    text, mapping = pipeline.bundle_prompt(_task(args.task), responses, args.criteria,
                                           args.seed, not args.no_shuffle)
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
        print(f"wrote {args.output}", file=sys.stderr)
    else:
        print(text)
    print("\nlabel key (keep to yourself): " + ", ".join(f"{l}={n}" for l, n in mapping), file=sys.stderr)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="modelmix",
                                description="Compare AI models on one task, blind-judge them, merge the best parts.")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)

    def cfg_arg(sp):
        sp.add_argument("--config", required=True, help="models.json (see examples/models.json)")

    def common(sp):
        sp.add_argument("--criteria", help="comma-separated judging criteria")
        sp.add_argument("--seed", type=int, default=0, help="label shuffle seed")

    r = sub.add_parser("run", help="send the task to every model in parallel")
    r.add_argument("task", help="task text or path to a file")
    cfg_arg(r)
    r.add_argument("--out", help="output folder (default runs/<timestamp>)")

    j = sub.add_parser("judge", help="blind-judge a run folder")
    j.add_argument("run_dir")
    cfg_arg(j)
    common(j)
    j.add_argument("--rounds", type=int, default=2, help="judging rounds with different shuffles (default 2)")

    m = sub.add_parser("merge", help="merge a run folder into one best-of version")
    m.add_argument("run_dir")
    cfg_arg(m)
    common(m)

    a = sub.add_parser("all", help="run + judge + merge + report in one go")
    a.add_argument("task")
    cfg_arg(a)
    common(a)
    a.add_argument("--rounds", type=int, default=2)
    a.add_argument("--out")

    b = sub.add_parser("bundle", help="OFFLINE: build one prompt to paste into any chat (no API keys)")
    b.add_argument("files", nargs="+", help="response files, optionally name=path")
    b.add_argument("--task", required=True, help="the original task text or file")
    common(b)
    b.add_argument("--no-shuffle", action="store_true")
    b.add_argument("-o", "--output")

    args = p.parse_args(argv)
    if args.cmd == "bundle":
        return _bundle(args)

    cfg = pipeline.load_config(args.config)
    try:
        if args.cmd in ("run", "all"):
            task = _task(args.task)
            out = Path(args.out or f"runs/{time.strftime('%Y%m%d-%H%M%S')}")
            responses, errors = pipeline.run_models(task, cfg)
            _save_run(out, task, responses, errors)
            for n, e in errors.items():
                print(f"! {n}: {e}", file=sys.stderr)
            print(f"saved {len(responses)} response(s) to {out}")
            if args.cmd == "run":
                return 0 if responses else 1
        else:
            out = Path(args.run_dir)
            task, responses = _load_run(out)
            errors = {}
        if len(responses) < 2:
            print("need at least two responses to compare", file=sys.stderr)
            return 1
        crit = getattr(args, "criteria", None)
        seed = getattr(args, "seed", 0)
        judged = merged = None
        if args.cmd in ("judge", "all"):
            judged = pipeline.judge(task, responses, cfg, crit, getattr(args, "rounds", 2), seed)
            (out / "judge.json").write_text(json.dumps(judged, indent=2), encoding="utf-8")
            for i, n in enumerate(judged["ranking"], 1):
                print(f"{i}. {n}  {judged['average'][n]:.2f}")
        if args.cmd in ("merge", "all"):
            notes = judged["notes"] if judged else None
            if notes is None and (out / "judge.json").exists():
                notes = json.loads((out / "judge.json").read_text())["notes"]
            merged = pipeline.merge(task, responses, cfg, crit, notes, seed)
            (out / "merged.md").write_text(merged, encoding="utf-8")
            print(f"wrote {out / 'merged.md'}")
        if args.cmd == "all":
            (out / "report.md").write_text(pipeline.report_md(task, responses, errors, judged, merged),
                                           encoding="utf-8")
            print(f"wrote {out / 'report.md'}")
    except ProviderError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0
