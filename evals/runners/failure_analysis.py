"""Every wrong decision on all 600 dev jobs, by type, and one fix chosen on the tune half and tested on the holdout half.

    python -m evals.runners.failure_analysis PERSONA     (one process per persona, writes var/failures_PERSONA.json)
    python -m evals.runners.failure_analysis             (combines the three into evals/results/failure_analysis.json)
"""
import asyncio
import json
import sys

from langgraph.checkpoint.memory import InMemorySaver

from agent.graphs.bid_graph import Deps, build_bid_graph
from evals.common import PERSONAS, ROOT, dev, save, use_inprocess_gigsim
from evals.runners.decision_eval import prf, run_job, why_failed

KEEP = ("job_id", "action", "reason", "fit", "missing", "flags", "price")


async def collect(persona: str) -> None:
    sim, rows = use_inprocess_gigsim(), []
    graph = build_bid_graph(Deps(), InMemorySaver())
    for split in ("tune", "holdout"):
        for job, gold in dev(split, persona=persona):
            r = await run_job(graph, sim, job, gold)
            rows.append({**{k: r.get(k) for k in KEEP}, "type": why_failed(r), "title": job["title"],
                         **{k: gold[k] for k in ("split", "persona", "kind", "bid", "true_skills", "price_low", "price_high")}})
    (ROOT / "var" / f"failures_{persona}.json").write_text(json.dumps(rows), encoding="utf-8")
    print(persona, len(rows), "jobs,", sum(bool(r["type"]) for r in rows), "failed", flush=True)


def with_fix(rows: list[dict], min_fit: float) -> dict:
    """The fix only turns bids into skips, so its effect can be computed exactly from the recorded runs."""
    return prf([(r["action"] == "bid" and (not r["missing"] or r["fit"] >= min_fit), r["bid"]) for r in rows])


def combine() -> None:
    rows = [r for p in PERSONAS for r in json.loads((ROOT / "var" / f"failures_{p}.json").read_text("utf-8"))]
    tune, hold = ([r for r in rows if r["split"] == s] for s in ("tune", "holdout"))
    grid = [0.0, .65, .7, .75, .8, .85, .9, 1.01]
    best = max(grid, key=lambda t: (with_fix(tune, t)["f1"], -t))
    fails = [r for r in rows if r["type"]]
    count = lambda rs, key: {k: sum(r[key] == k for r in rs) for k in sorted({r[key] for r in rs})}  # noqa: E731
    save("failure_analysis", {
        "jobs": len(rows), "failed": len(fails), "by_type": count(fails, "type"), "by_kind": count(fails, "kind"), "by_split": count(fails, "split"),
        "fix": {"rule": "when a requirement has no evidence, bid only if the fit score reaches the higher limit", "limit": best, "chosen_on": "tune",
                "tune_by_limit": {str(t): with_fix(tune, t) for t in grid}, "holdout_before": with_fix(hold, 0.0), "holdout_after": with_fix(hold, best)},
        "failures": fails})
    print(len(fails), "failed;", count(fails, "type"), "limit", best, with_fix(hold, 0.0), "->", with_fix(hold, best))


if __name__ == "__main__":
    asyncio.run(collect(sys.argv[1])) if len(sys.argv) > 1 else combine()
