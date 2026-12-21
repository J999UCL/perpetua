"""Contracts for the dense-root free-motion prompt catalog."""

import re
from pathlib import Path

from perpetua.pipelines.indoor.actor import prompt_bank

PROMPT_BANK = prompt_bank.PROMPT_BANK


def _normalize(prompt: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", prompt.lower()).strip()


def test_free_prompt_bank_has_exactly_one_thousand_unique_prompts() -> None:
    prompts = PROMPT_BANK["free"]
    normalized = tuple(_normalize(prompt) for prompt in prompts)

    assert len(prompts) == 1000
    assert len(set(normalized)) == len(normalized)


def test_free_prompt_bank_is_literal_and_has_no_recipe_expansion() -> None:
    source = Path(prompt_bank.__file__).read_text()

    assert "_FREE_RECIPES" not in source
    assert "product(" not in source
    assert "weaving" not in source
    assert "linking" not in source
    assert "centered on" not in source
    assert "folding a" not in source
    assert "letting a" not in source
    assert "_FREE_PROMPTS: tuple[str, ...] = (" in source


def test_free_prompts_have_unique_independent_motion_clauses() -> None:
    clauses = []
    for prompt in PROMPT_BANK["free"]:
        _, motion = re.split(
            r"\s(?:performs|sustains|embodies)\s", prompt, maxsplit=1
        )
        clauses.append(re.split(r"\b(?:with|through)\b", motion, maxsplit=1)[0])

        assert ";" not in prompt

    assert len(set(clauses)) == len(clauses)


def test_free_prompts_do_not_encode_root_translation_or_idle_behavior() -> None:
    forbidden = (
        "forward",
        "backward",
        "sideways",
        "travelling",
        "traveling",
        "across",
        "advancing",
        "retreating",
        "reposition",
        "stationary",
        "idle",
        "in place",
        "remain",
        "staying",
        "stay",
        "room",
        "pace",
        "speed",
        "direction",
        "walking",
        "walk",
        "walks",
        "running",
        "jogging",
        "marching",
        "moving",
    )

    for prompt in PROMPT_BANK["free"]:
        normalized = _normalize(prompt)
        assert not any(
            re.search(rf"\b{re.escape(term)}\b", normalized)
            for term in forbidden
        ), prompt
