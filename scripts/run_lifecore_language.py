"""Run a Lifecore source file or feed a receipt to a saved execution."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.ib_local.lifecore_language import compile_form, parse
from scripts.ib_local.lifecore_language_runtime import LanguageSession


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", default=":memory:", help="path to the continuing SQLite runtime")
    parser.add_argument("--steps", type=int, default=2048)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="execute a UTF-8 file")
    run.add_argument("source", type=Path)
    run.add_argument("--preview", action="store_true", help="compute without publishing or opening requests")
    expression = commands.add_parser("eval", help="execute a source expression")
    expression.add_argument("source")
    expression.add_argument("--preview", action="store_true")
    receive = commands.add_parser("receive", help="supply actual JSON received by a host")
    receive.add_argument("ticket")
    receive.add_argument("event")
    receive.add_argument("port")
    receive.add_argument("payload", type=Path)
    history = commands.add_parser("history", help="inspect version and provenance history")
    history.add_argument("name")
    args = parser.parse_args()
    with LanguageSession(args.state, steps=args.steps) as session:
        if args.command == "receive":
            payload = json.loads(args.payload.read_text(encoding="utf-8-sig"))
            outputs = [session.receive(args.ticket, args.event, args.port, payload)]
        elif args.command == "history":
            outputs = session.history(args.name)
        else:
            source = args.source.read_text(encoding="utf-8-sig") if args.command == "run" else args.source
            terms = [compile_form(form) for form in parse(source)]
            outputs = [session.execute(term, commit=not args.preview) for term in terms]
    for output in outputs:
        print(json.dumps(output, ensure_ascii=True, allow_nan=False))


if __name__ == "__main__":
    main()
