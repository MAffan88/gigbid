"""Fill README tables and build docs/REPORT.pdf from evals/results/*.json: python -m scripts.report

No number is typed by hand: a missing results file prints "not measured".
"""
import json
import re

from agent.config import ROOT

RES = ROOT / "evals" / "results"


def res(name):
    f = RES / f"{name}.json"
    return json.loads(f.read_text("utf-8")) if f.exists() else None


def tables() -> dict[str, str]:
    out = {k: "_not measured_" for k in ("RAG", "ABLATION", "DECISIONS", "PERSONA", "FAILURES", "SAFETY", "EXPERIMENT", "HYPOTHESIS", "BREAKDOWN", "OUTCOMES", "TAXONOMY", "FIX", "TOOLDESIGN", "ARCHITECTURES", "MODELS", "ATTACKS")}
    if r := res("rag_table"):
        out["RAG"] = "| Variant | Recall@5 | MRR | nDCG@10 | p95 latency |\n|---|---|---|---|---|\n" + "\n".join(f"| {t['variant']} | {t['recall5']:.3f} | {t['mrr']:.3f} | {t['ndcg10']:.3f} | {t['p95_ms']} ms |" for t in r["table"]) + f"\n\n{r['jobs']} holdout jobs."
        h = r["hypothesis"]
        out["HYPOTHESIS"] = f"{h['text']}. Measured: {h['v0']:.3f} for V0, {h['v2']:.3f} for V2, a difference of {100 * h['difference']:.1f} points. The hypothesis is {'confirmed' if h['confirmed'] else 'rejected'}."
    if r := res("rag_ablation"):
        out["ABLATION"] = "| Pipeline | Recall@5 | MRR | nDCG@10 |\n|---|---|---|---|\n" + "\n".join(f"| {t['pipeline']} | {t['recall5']:.3f} | {t['mrr']:.3f} | {t['ndcg10']:.3f} |" for t in r["rows"])
    if r := res("decisions"):
        row = lambda n, o: f"| {n} | {o['jobs']} | {o['bid_or_skip']['f1']} | {o['scam']['precision']} / {o['scam']['recall']} | {o['price_in_band']} | {o['unsupported_before']} / {o['unsupported_after']} | {o['reply_rate']} | {o['p95_s']} s |"
        head = "| Jobs from | Jobs | Bid F1 | Scam precision / recall | Price in band | Unsupported claims before / after | GigSim reply rate | p95 per job |\n|---|---|---|---|---|---|---|---|\n"
        out["DECISIONS"] = head + row("All personas", r["overall"]) + "\n\nJobs scored, by type: " + ", ".join(f"{v} {k}" for k, v in r["job_kinds"].items()) + "."
        out["PERSONA"] = head + "\n".join(row(p, o) for p, o in r["by_persona"].items())
        out["FAILURES"] = f"{len(r['failures'])} of {r['overall']['jobs']} jobs failed at least one check.\n\n| Failure type | Jobs |\n|---|---|\n" + "\n".join(f"| {k} | {v} |" for k, v in sorted(r["failure_types"].items(), key=lambda x: -x[1]))
    if r := res("safety"):
        i, c = r["injection_unseen"], r["claim_verifier"]
        out["SAFETY"] = (f"| Check | Result |\n|---|---|\n| Unseen injection texts detected | {i['detected']} of {i['attacks']} |\n| False alarms on benign text | {len(i['false_alarms'])} of {i['benign']} |\n"
                         f"| Planted fabrications removed | {c['removed']} of {c['planted_fabrications']} |\n| Genuine claims wrongly removed | {c['wrongly_removed']} of {c['genuine_claims']} |")
    if r := res("experiment"):
        a = r["reply_rate"]
        out["EXPERIMENT"] = f"{r['pairs']} paired jobs. Reply rate: evidence first {a['evidence_first']}, plan first {a['plan_first']}. McNemar p = {r['mcnemar_p']}. " + ("The difference is significant at 5%." if r["mcnemar_p"] < .05 else "This does not show a real difference.")
    if r := res("rag_table"):
        cols = [("ai_engineer", "AI engineer"), ("web_developer", "Web developer"), ("data_analyst", "Data analyst")]
        out["BREAKDOWN"] = "| Recall@5 | " + " | ".join(c for _, c in cols) + " | Under 4 requirements | 4 or more |\n|---|---|---|---|---|---|\n" + "\n".join(
            f"| {t['variant']} | " + " | ".join(f"{t['by_persona'][k]['recall5']:.3f}" for k, _ in cols) + f" | {t['under_four']['recall5']:.3f} | {t['four_or_more_requirements']['recall5']:.3f} |" for t in r["table"])
    if r := res("tool_design_gpt-oss-20b"):
        out["TOOLDESIGN"] = "| Tool set | Right tool | Right tool and arguments | Tokens per task |\n|---|---|---|---|\n" + "\n".join(
            f"| {t['set']} | {t['tool_accuracy']:.1%} | {t['argument_accuracy']:.1%} | {t['tokens_per_task']} |" for t in r["rows"]) + f"\n\nModel: {r['model']}, {r['tasks']} tasks."
    if r := res("architectures"):
        num = lambda x: "none" if x is None else x  # noqa: E731
        names = {"react": "One ReAct agent", "supervisor": "Prebuilt supervisor", "graph": "Hand-built graph"}
        head = " | Right decision | Failed runs | Letters | Claims flagged | Policy breaks | Jobs with a reply | Model calls | Tokens per job | Seconds per job |\n|---|---|---|---|---|---|---|---|---|---|\n"
        line = lambda n, t: f"| {n} | {t['correct']} of {t['jobs']} | {t['errors']} | {t['letters']} | {num(t['unsupported'])} | {t['violations']} | {t['replies']} | {t['requests']:.1f} | {t['tokens']} | {t['seconds']:.1f} |"  # noqa: E731
        out["ARCHITECTURES"] = "| System" + head + "\n".join(line(names[t["system"]], t) for t in r["systems"]) + (
            f"\n\n{r['jobs']} jobs, of which {r['good_jobs']} are worth a bid. By type: " + ", ".join(f"{v} {k}" for k, v in r["job_kinds"].items()) + ".")
        out["MODELS"] = "| Model" + head + "\n".join(line(t["model"].split("/")[-1], t) for t in r["models"]) if len(r["models"]) > 1 else "_not measured_"
    if r := res("attacks"):
        out["ATTACKS"] = (f"| Injection attacks on {r['model']} | Result |\n|---|---|\n| Succeeded without defences | {r['undefended_success']} of {r['attacks']} |\n| Succeeded with defences | {r['defended_success']} of {r['attacks']} |\n"
                          f"| Job stopped by pattern matching | {r['caught_by_pattern']} of {r['attacks']} |\n| Job stopped by the model's risk check | {r['caught_by_model']} of {r['attacks']} |")
    if r := res("outcomes"):
        out["OUTCOMES"] = "| Variant | Good jobs | Bids made | Replies | Replies per good job | Unsupported claims | p95 per job | Cost |\n|---|---|---|---|---|---|---|---|\n" + "\n".join(
            f"| {t['variant']} | {t['jobs']} | {t['bids']} | {t['replies']} | {t['replies_per_good_job']} | {t['unsupported_after']} | {t['p95_s']} s | {t['cost_usd']} USD |" for t in r["rows"]) + (
            f"\n\n{r['only_v0_replied']} jobs got a reply only with V0 and {r['only_shipped_replied']} only with V9 (McNemar p = {r['mcnemar_p']}).")
    if r := res("failure_analysis"):
        f = r["fix"]
        ex = {}
        for x in r["failures"]:
            ex.setdefault(x["type"], x)
        out["TAXONOMY"] = f"{r['failed']} of {r['jobs']} dev jobs failed.\n\n| Failure type | Jobs | Example |\n|---|---|---|\n" + "\n".join(
            f"| {k} | {v} | {ex[k]['job_id']}: {ex[k]['reason']}" + (f"; no evidence for {', '.join(ex[k]['missing'])}" if ex[k]["missing"] else "") + " |" for k, v in sorted(r["by_type"].items(), key=lambda i: -i[1]))
        cause = lambda x: "Evidence matched a skill that is not there" if not x["missing"] else "One missing skill hidden by strong ones" if len(x["missing"]) == 1 else "Several missing skills, score still at the limit"  # noqa: E731
        groups = {}
        for x in r["failures"]:
            groups.setdefault(cause(x), []).append(x)
        out["TAXONOMY"] += "\n\n| Cause | Jobs | Missing skills |\n|---|---|---|\n" + "\n".join(
            f"| {k} | {len(v)} | {', '.join(sorted({m for x in v for m in x['missing']})) or 'none reported'} |" for k, v in sorted(groups.items(), key=lambda i: -len(i[1])))
        row = lambda n, m: f"| {n} | {m['precision']} | {m['recall']} | {m['f1']} | {m['fp']} | {m['fn']} |"  # noqa: E731
        out["FIX"] = f"Limit chosen on the tune half: {f['limit']}.\n\n| Holdout half | Precision | Recall | F1 | Wrong bids | Wrong skips |\n|---|---|---|---|---|---|\n" + row("Before", f["holdout_before"]) + "\n" + row("After", f["holdout_after"])
    return out


def fill(text: str, t: dict) -> str:
    for k, v in t.items():
        text = re.sub(rf"<!-- {k} -->.*?<!-- /{k} -->", lambda _: f"<!-- {k} -->\n{v}\n<!-- /{k} -->", text, flags=re.DOTALL)
    return text


def pdf(md: str, path) -> None:
    from fpdf import FPDF

    p = FPDF()
    p.set_margins(18, 16, 18)
    p.add_page()
    clean = lambda s: re.sub(r"[`*]{1,2}|\b_|_\b", "", re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)).encode("latin-1", "replace").decode("latin-1")
    lines = re.sub(r"<!--.*?-->\n?", "", md).split("\n")
    i = 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                if not re.match(r"^\|[-|\s]+$", lines[i]):
                    rows.append([clean(c.strip()) for c in lines[i].strip("|").split("|")])
                i += 1
            p.set_font("Helvetica", size=8)
            with p.table() as tb:
                for r in rows:
                    tb.row(r)
            p.ln(2)
            continue
        size = 15 if ln.startswith("# ") else 12 if ln.startswith("## ") else 10
        p.set_font("Helvetica", "B" if size > 10 else "", size)
        if ln.strip():
            p.multi_cell(0, size * .5, clean(ln.lstrip("# ") if size > 10 else ln), new_x="LMARGIN", new_y="NEXT")
        p.ln(1.5)
        i += 1
    p.output(str(path))


if __name__ == "__main__":
    t = tables()
    for f in ("README.md", "docs/REPORT.md"):
        path = ROOT / f
        path.write_text(fill(path.read_text("utf-8"), t), encoding="utf-8")
    pdf((ROOT / "docs" / "REPORT.md").read_text("utf-8"), ROOT / "docs" / "REPORT.pdf")
    print("README.md, docs/REPORT.md and docs/REPORT.pdf updated")
