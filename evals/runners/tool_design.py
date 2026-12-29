"""Question A: does tool design change how well a model picks tools? python -m evals.runners.tool_design [model]

40 requests with known calls (evals/datasets/tool_tasks.json) against three tool sets. Four requests share one call to
stay inside the free daily limit. The rewritten descriptions were fixed before the first run and never tuned.
"""
import asyncio
import sys

from agent.config import load_prompt
from agent.llm import chat, parse_json
from evals.common import load, save
from evals.hosted import URL, connect

COARSE = {
    "marketplace_read": ("Read marketplace data. action is one of: jobs, job, client, prices, connects, messages, events.",
                         "action, query, category, limit, job_id, client_id, duration_days, conversation_id, after"),
    "marketplace_write": ("Change marketplace data. action is one of: draft, submit, message.", "action, proposal, proposal_id, conversation_id, text, idempotency_key, dry_run"),
    "portfolio": ("Read the portfolio. action is one of: search, item, skills.", "action, requirement, k, type, id, freelancer_id"),
    "workspace": ("Calendar and email. action is one of: slots, hold, email.", "action, days, start, title, idempotency_key, to, subject, body")}
TO_COARSE = {"search_jobs": ("marketplace_read", "jobs"), "get_job": ("marketplace_read", "job"), "get_client_history": ("marketplace_read", "client"), "get_price_stats": ("marketplace_read", "prices"),
             "get_connects_balance": ("marketplace_read", "connects"), "list_messages": ("marketplace_read", "messages"), "list_events": ("marketplace_read", "events"),
             "create_proposal_draft": ("marketplace_write", "draft"), "submit_proposal": ("marketplace_write", "submit"), "send_message": ("marketplace_write", "message"),
             "search_evidence": ("portfolio", "search"), "get_case_study": ("portfolio", "item"), "list_skills": ("portfolio", "skills"),
             "find_free_slots": ("workspace", "slots"), "create_interview_hold": ("workspace", "hold"), "create_email_draft": ("workspace", "email")}
REWRITTEN = {
    "search_jobs": "Use to look for NEW open jobs by topic. Put the topic in query. category is ai, web or data. Not for one known job id.",
    "get_job": "Use when a job id is given and its text is wanted.",
    "get_client_history": "Use for any question about a client: trust, rating, spending, hire rate, payment status. Needs client_id.",
    "get_price_stats": "Use for what a kind of project usually costs. category is ai, web or data. Convert weeks to duration_days.",
    "get_connects_balance": "Use for how many Connects are left or whether bidding is affordable. No arguments.",
    "list_messages": "Use to READ client messages: one chat by conversation_id, or everything after a message id.",
    "list_events": "Use for proposal status changes (viewed, replied, hired, lost) after an event id. Not for message text.",
    "create_proposal_draft": "Use to create a new draft from a full proposal. Does not send it.",
    "submit_proposal": "Use to send an EXISTING approved draft by proposal_id. Spends Connects.",
    "send_message": "Use to WRITE to a client in a conversation. For a preview set dry_run to true.",
    "search_evidence": "Use to prove a skill or topic from the portfolio. requirement is the skill. type is case_study, repo_readme, past_proposal, review or cv when the request names one. k is how many.",
    "get_case_study": "Use when a portfolio item id is given and its full text is wanted.",
    "list_skills": "Use for the overall list of skills in the portfolio. Not for one named skill.",
    "find_free_slots": "Use for free calendar times. days is how many days ahead; a week is 7.",
    "create_interview_hold": "Use to reserve a given time. start is ISO time.",
    "create_email_draft": "Use to prepare an email. It is not sent."}


async def shipped() -> dict[str, tuple[str, str]]:
    from importlib import import_module

    from mcp.shared.memory import create_connected_server_and_client_session as session

    out = {}
    for n in ("marketplace", "portfolio", "workspace"):
        async with session(import_module(f"mcp_servers.{n}.server").mcp) as c:
            for t in (await c.list_tools()).tools:
                out[t.name] = (" ".join((t.description or "").split()), ", ".join(t.inputSchema.get("properties", {})))
    return out


def same(want, got) -> bool:
    if isinstance(want, str):
        return want.lower() in str(got).lower()
    return str(got).lower() == str(want).lower()


def score(task: dict, ans: dict, coarse: bool) -> tuple[bool, bool]:
    args = ans.get("args") if isinstance(ans.get("args"), dict) else {}
    tool = (ans.get("tool"), args.get("action")) if coarse else ans.get("tool")
    picked = tool == (TO_COARSE[task["tool"]] if coarse else task["tool"])
    return picked, picked and all(k in args and same(v, args[k]) for k, v in task["args"].items())


async def main(model: str) -> None:
    net, tasks, fine = connect(model), load("evals/datasets/tool_tasks.json"), await shipped()
    sets = {"shipped (16 tools)": fine, "merged (4 tools)": COARSE, "rewritten descriptions (16 tools)": {k: (REWRITTEN[k], a) for k, (_, a) in fine.items()}}
    rows, wrong = [], []
    for name, tools in sets.items():
        system = load_prompt("tool_choice", tools="\n".join(f"- {t}({a}): {d}" for t, (d, a) in tools.items()))
        ok_tool = ok_args = tokens = 0
        for i in range(0, 40, 4):
            batch = tasks[i:i + 4]
            r = await chat(model, system, "\n".join(f"{n}. {t['request']}" for n, t in enumerate(batch, 1)), json_mode=True, max_tokens=500, base_url=URL)
            answers = {a.get("n"): a for a in (parse_json(r.text) or {}).get("answers", []) if isinstance(a, dict)}
            tokens += r.tokens
            for n, t in enumerate(batch, 1):
                p, a = score(t, answers.get(n, {}), len(tools) == 4)
                ok_tool, ok_args = ok_tool + p, ok_args + a
                if not a:
                    wrong.append({"set": name, "request": t["request"], "expected": [t["tool"], t["args"]], "got": answers.get(n)})
        rows.append({"set": name, "tool_accuracy": ok_tool / 40, "argument_accuracy": ok_args / 40, "tokens_per_task": round(tokens / 40)})
        print(rows[-1], flush=True)
    save("tool_design_" + model.split("/")[-1], {"model": model, "tasks": 40, "requests_per_call": 4, "rows": rows, "wrong": wrong, "requests": net.requests})


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "openai/gpt-oss-20b"))
