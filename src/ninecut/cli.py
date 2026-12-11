"""ninecut CLI - the headless engine's front door."""
from __future__ import annotations

import argparse
import json
import os
import sys

from . import __version__


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="ninecut",
        description="the headless clipping engine: long video -> vertical "
                    "shorts, inspectable JSON at every step")
    p.add_argument("--version", action="version",
                   version=f"ninecut {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run the full pipeline")
    r.add_argument("media", help="path to the long video")
    r.add_argument("--platform", default="douyin",
                   help="douyin|xiaohongshu|bilibili|shipinhao|shorts|reels")
    r.add_argument("--out", default=None, help="workdir (default .ninecut/)")
    r.add_argument("--clips", type=int, default=10, help="max clips")
    r.add_argument("--hotwords", default="", help="comma-separated hotwords")

    ev = sub.add_parser("eval", help="run the reproducible eval suite")
    ev.add_argument("--json", action="store_true", help="JSON output")

    st = sub.add_parser("inspect", help="inspect a run's checkpoints")
    st.add_argument("workdir", help="a .ninecut/<video> workdir")

    args = p.parse_args(argv)

    if args.cmd == "eval":
        from .eval import format_report, run_eval
        report = run_eval()
        if args.json:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        else:
            print(format_report(report))
        return 0 if report["overall_ok"] else 1

    if args.cmd == "run":
        from .pipeline import Pipeline
        hotwords = [w.strip() for w in args.hotwords.split(",") if w.strip()]
        try:
            pipe = Pipeline(args.media, workdir=args.out,
                            platform=args.platform, max_clips=args.clips,
                            hotwords=hotwords)
        except KeyError as e:
            print(str(e), file=sys.stderr)
            return 2
        report = pipe.run()
        for s in report.steps:
            mark = "cache" if s.from_cache else ("ok" if s.ok else "FAIL")
            print(f"  [{mark}] {s.name}"
                  + (f" ({s.elapsed:.1f}s)" if s.elapsed else ""))
        for o in report.outputs:
            print(f"  -> {o}")
        print(f"pipeline {'OK' if report.ok else 'FAILED'}"
              + (" (resumed)" if report.resumed else ""))
        return 0 if report.ok else 1

    if args.cmd == "inspect":
        report_path = os.path.join(args.workdir, "report.json")
        if not os.path.exists(report_path):
            print(f"no report.json in {args.workdir}", file=sys.stderr)
            return 2
        rep = json.load(open(report_path, encoding="utf-8"))
        print(json.dumps(rep, ensure_ascii=False, indent=2))
        return 0

    p.print_help(sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
