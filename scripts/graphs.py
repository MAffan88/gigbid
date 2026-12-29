"""Draw both graphs from the code into docs/images/*.mmd: python -m scripts.graphs   (GitHub renders them in ARCHITECTURE.md)"""
import re

from agent.config import ROOT
from agent.graphs.bid_graph import Deps, build_bid_graph
from agent.graphs.conversation_graph import build_conversation_graph

if __name__ == "__main__":
    out, doc = ROOT / "docs" / "images", ROOT / "docs" / "ARCHITECTURE.md"
    out.mkdir(exist_ok=True)
    text = doc.read_text("utf-8")
    for name, build in (("bid_graph", build_bid_graph), ("conversation_graph", build_conversation_graph)):
        code = build(Deps()).get_graph().draw_mermaid().strip()
        (out / f"{name}.mmd").write_text(code + "\n", encoding="utf-8")
        block = f"<!-- {name} -->\n```mermaid\n{code}\n```\n<!-- /{name} -->"
        if f"<!-- {name} -->" not in text:
            text += f"\n## {name.replace('_', ' ').capitalize()}, drawn from the code\n{block}\n"
        text = re.sub(rf"<!-- {name} -->.*?<!-- /{name} -->", lambda _, b=block: b, text, flags=re.S)
    doc.write_text(text, encoding="utf-8")
    print("docs/images and docs/ARCHITECTURE.md updated")
