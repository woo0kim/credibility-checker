"""Run the evaluation cases and print pass rates and cost.

    python tools/fetch_real_papers.py                       # once, for the four real papers
    python -m eval.run_eval --reader claude-haiku-5-5 --trials 3
    python -m eval.run_eval --offline                       # no model, checks the plumbing only

Everything outside the model is a recording, so two runs differ only in what the model says.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

from credcheck.config import load_config
from credcheck.engine import audit
from credcheck.engine.model import ClaudeModel
from credcheck.engine.offline import OfflineModel
from credcheck.engine.outside import WorldOutside
from credcheck.engine.paper import load_file
from credcheck.engine.verdict import decide

from .grade import grade

HERE = Path(__file__).parent


def run_case(case: dict, model) -> dict | None:
    name = case["paper"]
    path = HERE / "papers" / (name if name.endswith(".pdf") else f"{name}.txt")
    if not path.exists():
        return None
    world_path = HERE / "worlds" / f"{case['world']}.json"
    title = json.loads(world_path.read_text()).get("titles", {}).get(case.get("arxiv_id"))
    paper = load_file(path, f"arxiv-{case['arxiv_id']}" if "arxiv_id" in case else path.stem, title)
    started = time.monotonic()
    state = audit.run(paper, WorldOutside(world_path), model)
    checks = grade(case["expect"], state, paper)
    return {"case": case["id"], "new": case.get("new", False), "passed": all(checks.values()),
            "failed_checks": [k for k, ok in checks.items() if not ok], "verdict": decide(state).label,
            "seconds": round(time.monotonic() - started, 1), "usage": state.usage.model_dump(),
            "state": state.model_dump()}


def main() -> None:
    config = load_config()
    parser = argparse.ArgumentParser()
    parser.add_argument("--reader", default=config.reader_model)
    parser.add_argument("--reader-effort", default=config.reader_effort)
    parser.add_argument("--verifier", default=config.verifier_model)
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--only", default="", help="run cases whose id contains this")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    config = replace(config, reader_model=args.reader, reader_effort=args.reader_effort, verifier_model=args.verifier)
    if args.offline:
        model, label = OfflineModel(), "offline"
    elif not config.api_key:
        raise SystemExit("Set ANTHROPIC_API_KEY in .env, or use --offline.")
    else:
        model = ClaudeModel(config.api_key, config.reader_model, config.reader_effort, config.verifier_model,
                            config.verifier_effort)
        label = f"{args.reader}-{args.reader_effort}"

    cases = [c for c in json.loads((HERE / "cases.json").read_text()) if args.only in c["id"]]
    jobs = [case for case in cases for _ in range(args.trials)]
    with ThreadPoolExecutor(max_workers=1 if args.offline else 6) as pool:
        results = [r for r in pool.map(lambda case: run_case(case, model), jobs) if r]
    skipped = len(jobs) - len(results)

    by_case: dict[str, list[dict]] = {}
    for result in results:
        by_case.setdefault(result["case"], []).append(result)
    for name, trials in by_case.items():
        failed = sorted({check for t in trials for check in t["failed_checks"]})
        print(f"{sum(t['passed'] for t in trials)}/{len(trials)}  {name:34} {trials[0]['verdict']:17} {' '.join(failed)}")

    def share(groups) -> str:
        groups = list(groups)
        return (f"any trial {sum(any(t['passed'] for t in g) for g in groups)}/{len(groups)}, "
                f"every trial {sum(all(t['passed'] for t in g) for g in groups)}/{len(groups)}")
    print(f"\n{label}\nall cases: {share(by_case.values())}")
    print(f"new cases: {share(g for g in by_case.values() if g[0]['new'])}")
    print("false accusations:", sum("no_false_accusation" in r["failed_checks"] for r in results),
          " wrongly clean:", sum("not_wrongly_clean" in r["failed_checks"] for r in results), f" of {len(results)} runs")
    cost = [r["usage"]["cost_usd"] for r in results]
    print(f"cost per paper: mean ${sum(cost) / len(cost):.4f}, highest ${max(cost):.4f}")
    if skipped:
        print(f"{skipped} runs skipped: real papers missing, run tools/fetch_real_papers.py")
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    (out / f"{label}-{time.strftime('%Y%m%d-%H%M%S')}.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
