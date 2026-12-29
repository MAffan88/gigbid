"""Letters written by a language model use special characters and cite evidence ids."""
from rag.verify import verify_claims

EV = [{"evidence_id": "ai_engineer-p01-case", "title": "Real-time claims tool", "text": "Built a real-time claims tool with FastAPI.", "skills": ["FastAPI"], "outcome": "won"},
      {"evidence_id": "ai_engineer-prop041", "title": "Search service", "text": "Delivered a search service with Docker.", "skills": ["Docker"], "outcome": "won"}]


def label(text):
    return [c.label for c in verify_claims(text, EV)]


def test_special_hyphens_and_ids_do_not_break_true_claims():
    assert label("I built a real\u2011time claims tool with FastAPI (ai_engineer\u2011p01\u2011case).") == ["supported"]
    assert label("I built a real-time claims tool with FastAPI and a search service with Docker [ai_engineer-p01-case, ai_engineer-prop041].") == ["supported"]


def test_citing_an_id_does_not_make_a_false_claim_true():
    assert label("I migrated 40 Kubernetes clusters for a bank [ai_engineer-prop041].") == ["unsupported"]


def test_plans_with_curly_quotes_and_list_numbers_are_not_claims():
    assert label("We\u2019ll build a Flask service in 7 days.\n1. Export tickets.\n2.\n") == []
