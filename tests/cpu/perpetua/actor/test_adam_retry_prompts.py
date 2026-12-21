from perpetua.pipelines.indoor.actor import prompt_bank
from perpetua.pipelines.indoor.actor.prompt_bank import prompt_for


def test_collision_retry_has_a_restricted_prompt() -> None:
    prompt = prompt_for(
        "restricted",
        seed=7,
        block_index=0,
        retry_index=1,
    )

    assert prompt


def test_actor_prompts_are_a_seeded_random_permutation(monkeypatch) -> None:
    prompts = tuple(f"prompt {index}" for index in range(8))
    monkeypatch.setitem(prompt_bank.PROMPT_BANK, "free", prompts)

    selected = tuple(
        prompt_for(
            "free",
            seed=447672102,
            block_index=0,
            retry_index=0,
            actor_index=actor_index,
        )
        for actor_index in range(len(prompts))
    )

    assert set(selected) == set(prompts)
    assert selected != prompts
    assert selected == tuple(
        prompt_for(
            "free",
            seed=447672102,
            block_index=0,
            retry_index=0,
            actor_index=actor_index,
        )
        for actor_index in range(len(prompts))
    )


def test_prompt_shuffle_changes_with_retry(monkeypatch) -> None:
    prompts = tuple(f"prompt {index}" for index in range(8))
    monkeypatch.setitem(prompt_bank.PROMPT_BANK, "restricted", prompts)

    first = tuple(
        prompt_for(
            "restricted",
            seed=7,
            block_index=0,
            retry_index=0,
            actor_index=actor_index,
        )
        for actor_index in range(len(prompts))
    )
    retry = tuple(
        prompt_for(
            "restricted",
            seed=7,
            block_index=0,
            retry_index=1,
            actor_index=actor_index,
        )
        for actor_index in range(len(prompts))
    )

    assert first != retry
