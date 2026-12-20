import json

from src.utils import ROOT, load_prompts


def test_prompt_count():
    assert len(load_prompts()) == 40


def test_prompts_unique_and_not_empty():
    prompts = load_prompts()
    assert len(set(prompts)) == len(prompts)
    assert all(p.strip() for p in prompts)


def test_categories_balanced():
    with open(ROOT / "prompts" / "prompts.json", encoding="utf-8") as f:
        items = json.load(f)
    cats = {it["category"] for it in items}
    assert len(cats) == 6


def test_load_prompts_n():
    assert len(load_prompts(n=10)) == 10
