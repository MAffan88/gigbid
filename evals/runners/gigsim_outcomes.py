"""Does better retrieval win more replies? Same jobs, V0 against the shipped variant, through the whole graph.

    python -m evals.runners.gigsim_outcomes VARIANT [jobs per persona]    writes var/outcomes_VARIANT.json
    python -m evals.runners.gigsim_outcomes                               combines them into evals/results/outcomes.json
"""
import asyncio
import json
import sys

from langgraph.checkpoint.memory import InMemorySaver

from agent.config import load_config
from agent.graphs.bid_graph import Deps, build_bid_graph
from evals.common import PERSONAS, ROOT, dev, percentile, save, use_inprocess_gigsim
from evals.runners.decision_eval import run_job
from evals.runners.experiment import mcnemar

PAIR = ("v0_naive", "v9_skill_graph")


async def collect(variant: str, n: int) -> None:
    load_config()["rag"]["variant"] = variant  # before the Portfolio server builds its retriever
    sim, rows = use_inprocess_gigsim(), []
    graph = build_bid_graph(Deps(), InMemorySaver())
    for p in PERSONAS:
        for job, gold in dev("holdout", persona=p, n=n, where=lambda g: g["bid"]):
            r = await run_job(graph, sim, job, gold)
            rows.append({"job_id": r["job_id"], "bid": "claims" in r, "replied": bool(r["replied"]), "seconds": r["seconds"], "cost": r["cost"],
                         "unsupported": r["claims"]["after"] if "claims" in r else None})
    (ROOT / "var" / f"outcomes_{variant}.json").write_text(json.dumps(rows), encoding="utf-8")
    print(variant, len(rows), "jobs", flush=True)


def combine() -> None:
    data = {v: json.loads((ROOT / "var" / f"outcomes_{v}.json").read_text("utf-8")) for v in PAIR}
    out = []
    for v, rows in data.items():
        bids = [r for r in rows if r["bid"]]
        out.append({"variant": v, "jobs": len(rows), "bids": len(bids), "replies": sum(r["replied"] for r in rows), "replies_per_good_job": round(sum(r["replied"] for r in rows) / len(rows), 3),
                    "reply_rate_of_bids": round(sum(r["replied"] for r in bids) / len(bids), 3) if bids else None, "unsupported_after": round(sum(r["unsupported"] for r in bids) / len(bids), 4) if bids else None,
                    "p95_s": round(percentile([r["seconds"] for r in rows], .95), 2), "cost_usd": round(sum(r["cost"] for r in bids) / max(1, len(bids)), 5)})
    a, b = ({r["job_id"]: r["replied"] for r in data[v]} for v in PAIR)
    only_a, only_b = sum(a[j] and not b[j] for j in a), sum(b[j] and not a[j] for j in a)
    save("outcomes", {"split": "holdout", "rows": out, "only_v0_replied": only_a, "only_shipped_replied": only_b, "mcnemar_p": round(mcnemar(only_a, only_b), 4)})
    print(out, only_a, only_b)


if __name__ == "__main__":
    asyncio.run(collect(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 20)) if len(sys.argv) > 1 else combine()
