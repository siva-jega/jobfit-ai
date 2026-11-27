"""Command-line interface.

jobfit extract resume.pdf
jobfit match resume.pdf job.txt
jobfit eval --extractor dictionary --extractor lexical --min-f1 0.85
jobfit serve
jobfit mcp
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from jobfit.extract import EXTRACTORS, get_extractor
from jobfit.match import gap_report, match
from jobfit.parsing import read_document


def _text(arg: str) -> str:
    path = Path(arg)
    return read_document(path) if path.exists() else arg


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="jobfit", description="Resume-to-job skill matching")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("extract", help="list skills in a file or string")
    p.add_argument("source")
    p.add_argument("--extractor", choices=EXTRACTORS, default="lexical")

    p = sub.add_parser("match", help="score a resume against a job description")
    p.add_argument("resume")
    p.add_argument("job")
    p.add_argument("--extractor", choices=EXTRACTORS, default="lexical")
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("eval", help="run the evaluation harness")
    p.add_argument("--extractor", action="append", choices=EXTRACTORS)
    p.add_argument("--min-f1", type=float, default=None, help="fail if the last extractor's holdout F1 is below this")
    p.add_argument("--out", default="evals/results")

    p = sub.add_parser("serve", help="start the HTTP API")
    p.add_argument("--port", type=int, default=8000)

    sub.add_parser("mcp", help="start the MCP server over stdio")

    args = parser.parse_args(argv)

    if args.cmd == "extract":
        result = get_extractor(args.extractor).extract(_text(args.source))
        print(json.dumps(result.model_dump(), indent=2))
    elif args.cmd == "match":
        result = match(_text(args.resume), _text(args.job), extractor=get_extractor(args.extractor))
        print(json.dumps(result.model_dump(), indent=2) if args.json else gap_report(result))
    elif args.cmd == "eval":
        from jobfit.evals import run

        names = args.extractor or ["dictionary", "lexical"]
        report = run(names, out_dir=Path(args.out))
        print((Path(args.out) / "latest.md").read_text())
        last = report["extraction"]["holdout"][-1]
        if args.min_f1 is not None and last["f1"] < args.min_f1:
            print(f"FAIL: {last['extractor']} holdout F1 {last['f1']} < {args.min_f1}", file=sys.stderr)
            return 1
    elif args.cmd == "serve":
        import uvicorn

        uvicorn.run("jobfit.api:app", host="0.0.0.0", port=args.port)
    elif args.cmd == "mcp":
        from jobfit.mcp_server import main as mcp_main

        mcp_main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
