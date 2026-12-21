import pytest

from tools.perpetua_deploy.huggingface import (
    PINNED_HUGGINGFACE_MODELS,
    HuggingFaceModelSpec,
    HuggingFaceRepoFile,
    HuggingFaceSpecError,
    validate_pinned_models,
    validate_repo_file_selection,
    validate_snapshot_paths,
)

EXPECTED_PINS = (
    (
        "nvidia/Kimodo-SMPLX-RP-v1",
        "1419ba56b734c48bbafb41fefa84088ca94583b5",
        1_131_248_849,
        (),
    ),
    (
        "McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp",
        "31474e395ada192e8ed1586db6be79fb3b70c9c0",
        176_986_997,
        (),
    ),
    (
        "McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised",
        "baa8ebf04a1c2500e61288e7dad65e8ae42601a7",
        167_894_567,
        (),
    ),
    (
        "meta-llama/Meta-Llama-3-8B-Instruct",
        "8afb486c1db24fe5011ec46dfbe5b5dccdb575c2",
        16_069_770_785,
        ("original/**",),
    ),
)


def test_model_specs_are_the_exact_audited_revisions_sizes_and_exclusions() -> None:
    assert (
        tuple(
            (model.repo_id, model.revision, model.selected_bytes, model.exclude)
            for model in PINNED_HUGGINGFACE_MODELS
        )
        == EXPECTED_PINS
    )
    assert (
        sum(model.selected_bytes for model in PINNED_HUGGINGFACE_MODELS)
        == 17_545_901_198
    )
    assert (
        validate_pinned_models(PINNED_HUGGINGFACE_MODELS) == PINNED_HUGGINGFACE_MODELS
    )


def test_meta_llama_snapshot_excludes_original_tree() -> None:
    model = PINNED_HUGGINGFACE_MODELS[-1]
    assert model.selects("config.json")
    assert model.selects("model-00001-of-00004.safetensors")
    assert not model.selects("original/model-00001-of-00004.safetensors")
    assert not model.selects("original/nested/tokenizer.json")

    with pytest.raises(HuggingFaceSpecError, match="excluded by the lock"):
        validate_snapshot_paths(model, ["config.json", "original/weights.bin"])


def test_snapshot_download_kwargs_are_always_revision_pinned() -> None:
    model = PINNED_HUGGINGFACE_MODELS[-1]
    assert model.snapshot_download_kwargs(local_files_only=True) == {
        "repo_id": model.repo_id,
        "revision": model.revision,
        "local_files_only": True,
        "ignore_patterns": ["original/**"],
    }


def test_remote_file_selection_enforces_exclusions_and_audited_total() -> None:
    model = PINNED_HUGGINGFACE_MODELS[-1]
    selected = validate_repo_file_selection(
        model,
        [
            HuggingFaceRepoFile("model.safetensors", model.selected_bytes),
            HuggingFaceRepoFile("original/model.safetensors", 99_999_999_999),
        ],
    )
    assert selected == (HuggingFaceRepoFile("model.safetensors", model.selected_bytes),)

    with pytest.raises(HuggingFaceSpecError, match="selected byte total differs"):
        validate_repo_file_selection(
            model, [HuggingFaceRepoFile("model.safetensors", model.selected_bytes - 1)]
        )


def test_model_specs_reject_floating_revisions_and_unsafe_patterns() -> None:
    with pytest.raises(HuggingFaceSpecError, match="full lowercase"):
        HuggingFaceModelSpec("owner/model", "main", 1)
    with pytest.raises(HuggingFaceSpecError, match="unsafe"):
        HuggingFaceModelSpec("owner/model", "a" * 40, 1, exclude=("../secret",))
    with pytest.raises(HuggingFaceSpecError, match="differ"):
        validate_pinned_models(PINNED_HUGGINGFACE_MODELS[:-1])


def test_snapshot_paths_reject_traversal_duplicates_and_empty_selections() -> None:
    model = PINNED_HUGGINGFACE_MODELS[0]
    with pytest.raises(HuggingFaceSpecError, match="unsafe"):
        validate_snapshot_paths(model, ["../weights.bin"])
    with pytest.raises(HuggingFaceSpecError, match="duplicate"):
        validate_snapshot_paths(model, ["config.json", "config.json"])
    with pytest.raises(HuggingFaceSpecError, match="empty"):
        validate_snapshot_paths(model, [])
