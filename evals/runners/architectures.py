"""Question C: one ReAct agent, a prebuilt supervisor and the hand-built graph on the same jobs with the same model.

    python -m evals.runners.architectures MODEL a|b [graph]   (half a or b of 16 mixed holdout jobs; writes var/arch_*.json)
    python -m evals.runners.architectures                     (combines them into evals/results/architectures.json)
"""
import asyncio
import json
import sys
import time

import httpx
from langgraph.checkpoint.memory import InMemorySaver

from agent import mcp_client
from agent.config import load_prompt
from agent.graphs.bid_graph import Deps, build_bid_graph
from agent.guardrails import untrusted
from agent.handoffs import ProposalDraft, RiskReport
from agent.llm import parse_json
from agent.nodes import analyst, compliance, pricing
from evals.common import PERSONAS, ROOT, dev, profile, save, use_inprocess_gigsim
from evals.hosted import URL, connect
from rag.verify import unsupported_rate, verify_claims


def jobs(half: str) -> list[tuple[dict, dict]]:
    """16 jobs spread evenly over the type-sorted holdout file, personas in turn; halves interleave."""
    pools = {p: dev("holdout", persona=p) for p in PERSONAS}
    picked = [pools[PERSONAS[i % 3]][int((i + .5) * 100 / 16)] for i in range(16)][0 if half == "a" else 1::2]
    return [picked[i] for i in (0, 6, 2, 4, 7, 1, 5, 3)]  # mixed types first, in case the daily limit ends the run early


def tools(found: list[dict], fid: str) -> list:
    from langchain_core.tools import tool

    market, folio = mcp_client.McpMarketplace("pricing_strategist"), mcp_client.McpPortfolio()

    @tool
    async def search_evidence(requirement: str) -> str:
        """Find portfolio evidence for one requirement."""
        hits = await folio.search(requirement, k=3, freelancer_id=fid)
        found.extend(hits)
        return json.dumps([{"id": h["evidence_id"], "title": h["title"], "skills": h["skills"], "text": h["text"][:300], "outcome": h["outcome"]} for h in hits])

    @tool
    async def get_client_history(client_id: str) -> str:
        """Get a client's rating, spend, hire rate and payment status."""
        return json.dumps(await mcp_client.McpMarketplace("risk_assessor").get_client_history(client_id))

    @tool
    async def get_price_stats(category: str, duration_days: int) -> str:
        """Get usual prices. category is ai, web or data."""
        return json.dumps(await market.get_price_stats(category, duration_days))

    @tool
    async def get_connects_balance() -> str:
        """Get how many Connects are left."""
        return json.dumps(await market.get_connects_balance())

    return [search_evidence, get_client_history, get_price_stats, get_connects_balance]


def decide_tool():
    from langchain_core.tools import tool

    @tool(return_direct=True)
    def decide(action: str, cover_letter: str = "") -> str:
        """Finish. action is bid or skip. For a bid, cover_letter is the full letter."""
        return json.dumps({"action": action, "cover_letter": cover_letter})

    return decide


async def baseline(kind: str, model: str, net, job: dict, fid: str) -> dict:
    from langchain_openai import ChatOpenAI
    from langgraph.prebuilt import create_react_agent

    found: list[dict] = []
    import os

    llm = ChatOpenAI(model=model, temperature=0, max_tokens=1500, base_url=URL, api_key=os.environ["OPEN_MODEL_API_KEY"], max_retries=0, http_async_client=httpx.AsyncClient(transport=net, timeout=900),
                     reasoning_effort="none" if "qwen" in model else "low")
    if kind == "react":
        app = create_react_agent(llm, [*tools(found, fid), decide_tool()], prompt=load_prompt("react_baseline"))
    else:
        from langgraph_supervisor import create_supervisor

        research = create_react_agent(llm, tools(found, fid), name="researcher", prompt="Check the client and find evidence for each requirement. Call several tools at once. Report the facts briefly, with evidence ids.")
        writer = create_react_agent(llm, [], name="writer", prompt="Write a proposal of under 120 words using only facts from the reported evidence.")
        app = create_supervisor([research, writer], model=llm, tools=[decide_tool()], prompt=load_prompt("supervisor_baseline")).compile()
    b = job.get("budget") or {}
    ask = f"Client id: {job.get('client_id')}. Category: {job.get('category')}. Duration: {job.get('duration_days')} days. Budget: {b.get('min')} to {b.get('max')} USD.\n{untrusted(job['title'] + '. ' + job['description'])}"
    out = await app.ainvoke({"messages": [{"role": "user", "content": ask}]}, {"recursion_limit": 24})
    text = out["messages"][-1].content
    d = parse_json(text if isinstance(text, str) else json.dumps(text)) or {}
    if d.get("action") not in ("bid", "skip"):
        raise ValueError(f"no decision in: {str(text)[:120]!r}")
    return {"action": d["action"], "letter": str(d.get("cover_letter") or ""), "evidence": found, "caught": None}


async def graph_run(app, model: str, job: dict, fid: str) -> dict:
    s = await app.ainvoke({"job": job, "freelancer": {**profile(fid), "freelancer_id": fid}, "strategy": "evidence_first", "trace": [], "errors": [], "steps": 0, "tokens": 0, "cost": 0.0},
                          {"configurable": {"thread_id": job["job_id"] + model}})
    bid = s["status"] == "awaiting_approval"
    return {"action": "bid" if bid else "skip", "letter": s["proposal_draft"]["cover_letter"] if bid else "", "evidence": s.get("evidence") or [], "status": s["status"],
            "caught": len((s.get("compliance_verdict") or {}).get("violations", [])), "before": (s.get("claim_stats") or {}).get("before"), "revisions": s.get("revisions")}


async def main(model: str, half: str, only: str | None) -> None:
    sim, net = use_inprocess_gigsim(), connect(model)
    app, rows, tag = build_bid_graph(Deps(), InMemorySaver()), [], f"{model.split('/')[-1]}_{half}"
    for job, gold in jobs(half):
        fid = gold["persona"]
        for kind in ([only] if only else ["react", "supervisor", "graph"]):
            mcp_client.current_user.set(f"{fid}:{kind}")
            net.reset()
            t = time.perf_counter()
            try:
                r = await (graph_run(app, model, job, fid) if kind == "graph" else baseline(kind, model, net, job, fid))
                err = None
            except Exception as e:  # noqa: BLE001 - a failed run is a result
                if "daily limit" in repr(e) + repr(e.__cause__):
                    print("STOPPED: daily limit", flush=True)
                    return
                r, err = {"action": "error", "letter": "", "evidence": [], "caught": None}, repr(e)[:200]
            row = {"job_id": job["job_id"], "kind": gold["kind"], "gold_bid": gold["bid"], "system": kind, "model": model, "action": r["action"], "error": err, "seconds": round(time.perf_counter() - t - net.waited, 2),
                   "requests": net.requests, "tokens": net.tokens, "caught": r["caught"], "before": r.get("before"), "revisions": r.get("revisions"), "letter": r["letter"]}
            if r["action"] == "bid" and r["letter"]:
                spec = analyst.analyze(job)
                claims = verify_claims(r["letter"], r["evidence"])
                price = pricing.price(spec, profile(fid), job, None).amount  # the same price rule for all, so only decision and letter differ
                row |= {"claims": len(claims), "unsupported": round(unsupported_rate(claims), 3),
                        "violations": len(compliance.enforce(ProposalDraft(job_id=job["job_id"], cover_letter=r["letter"]), RiskReport(score=0, explanation="")).violations),
                        "replied": bool(sim.prefs[job["job_id"]]["luck"][0] < sim.reply_probability(job["job_id"], {"cover_letter": r["letter"], "bid_amount": price}))}
            rows.append(row)
            (ROOT / "var" / f"arch_{tag}{'_' + only if only else ''}.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
            print({k: row.get(k) for k in ("job_id", "kind", "system", "action", "requests", "tokens", "seconds", "unsupported", "violations", "replied", "error")}, flush=True)


def table(rows: list[dict], key: str) -> list[dict]:
    out = []
    for name in dict.fromkeys(r[key] for r in rows):
        g = [r for r in rows if r[key] == name]
        bids = [r for r in g if r.get("unsupported") is not None]
        avg = lambda xs: round(sum(xs) / len(xs), 3) if xs else None  # noqa: E731
        out.append({key: name, "jobs": len(g), "correct": sum((r["action"] == "bid") == r["gold_bid"] and r["action"] != "error" for r in g), "errors": sum(r["action"] == "error" for r in g), "letters": len(bids),
                    "unsupported": avg([r["unsupported"] for r in bids]), "violations": sum(r["violations"] for r in bids), "caught": sum(r["caught"] or 0 for r in g) if name == "graph" or key == "model" else None,
                    "replies": sum(r["replied"] for r in bids if r["gold_bid"]), "requests": avg([r["requests"] for r in g]), "tokens": round(sum(r["tokens"] for r in g) / len(g)), "seconds": avg([r["seconds"] for r in g])})
    return out


def rescore(rows: list[dict]) -> None:
    """Check every saved letter against the freelancer's whole portfolio, so all systems face the same evidence, whatever each one happened to retrieve."""
    from rag.ingest.loaders import load_items

    items = load_items()
    gold = {j["job_id"]: g["persona"] for j, g in dev("holdout")}
    for r in rows:
        if r["letter"]:
            claims = verify_claims(r["letter"], [i for i in items if i["freelancer_id"] == gold[r["job_id"]]])
            r |= {"claims": len(claims), "unsupported": round(unsupported_rate(claims), 3), "flagged": [c.text for c in claims if c.label == "unsupported"]}


def combine() -> None:
    rows = [r for f in sorted((ROOT / "var").glob("arch_*.json")) for r in json.loads(f.read_text("utf-8"))]
    rescore(rows)
    main_rows = [r for r in rows if not r["model"].endswith("-20b")]  # "20b" alone also matches 120b
    done = {j for j in {r["job_id"] for r in main_rows} if len({r["system"] for r in main_rows if r["job_id"] == j}) == 3}  # only jobs that all three systems finished
    main_rows = [r for r in main_rows if r["job_id"] in done]
    pair = [r for r in rows if r["system"] == "graph" and "gpt-oss" in r["model"]]
    shared = {j for j in {r["job_id"] for r in pair} if len({r["model"] for r in pair if r["job_id"] == j}) == 2}  # only jobs that both models finished
    pair = [r for r in pair if r["job_id"] in shared]
    save("architectures", {"jobs": len(done), "good_jobs": len({r["job_id"] for r in main_rows if r["gold_bid"]}), "systems": table(main_rows, "system"), "models": table(pair, "model"),
                           "job_kinds": {k: len({r["job_id"] for r in main_rows if r["kind"] == k}) for k in sorted({r["kind"] for r in main_rows})}, "rows": rows})
    print(json.dumps({"systems": table(main_rows, "system"), "models": table(pair, "model")}, indent=1))


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)) if len(sys.argv) > 1 else combine()
