"""Upkeep from the command line: python -m credcheck.admin stats | corrections | done N | hide ID | show ID"""

from __future__ import annotations

import argparse
import sys

from .config import load_config
from .web.db import Database


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m credcheck.admin")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("stats", help="checks and model spending per day")
    commands.add_parser("corrections", help="mistakes reported by visitors and not handled yet")
    commands.add_parser("done", help="mark a correction as handled").add_argument("number", type=int)
    commands.add_parser("hide", help="take a report down and stop new checks of that paper").add_argument("report")
    commands.add_parser("show", help="undo hide").add_argument("report")
    args = parser.parse_args(argv)
    config = load_config()
    db = Database(config.data_dir)

    if args.command == "stats":
        for row in db.stats():
            print(f"{row['day']}  {row['checks']:>4} checks  ${row['usd']:.3f}")
        print(f"{db.public_count()} public reports. Today's budget: ${db.spent_today():.2f} of ${config.daily_budget_usd:.2f}")
        return 0
    if args.command == "corrections":
        for row in db.open_corrections():
            print(f"#{row['id']}  {config.site_url}/r/{row['report_id']}  {row['contact']}\n{row['message']}\n")
        return 0
    found = db.close_correction(args.number) if args.command == "done" else db.hide(args.report, args.command == "hide")
    print("Done." if found else "Nothing has that id.")
    return 0 if found else 1


if __name__ == "__main__":
    sys.exit(main())
