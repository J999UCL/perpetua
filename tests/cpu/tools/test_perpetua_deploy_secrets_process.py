import json

import pytest

from tools.perpetua_deploy.process import DeploymentError, strict_json
from tools.perpetua_deploy.secrets import load_dotenv, require_dotenv_secret


def _private_dotenv(tmp_path, source: str):
    path = tmp_path / ".env"
    path.write_text(source, encoding="utf-8")
    path.chmod(0o600)
    return path


def test_dotenv_is_private_allowlisted_and_strictly_parsed(tmp_path) -> None:
    path = _private_dotenv(
        tmp_path,
        """# controller-only credentials
export HF_TOKEN='hf_token#literal'
WANDB_PROJECT=point-tracking # trailing comment
UNRELATED=ignored
""",
    )

    assert load_dotenv(path, allowed=("HF_TOKEN", "WANDB_PROJECT")) == {
        "HF_TOKEN": "hf_token#literal",
        "WANDB_PROJECT": "point-tracking",
    }
    assert require_dotenv_secret(path, "HF_TOKEN") == "hf_token#literal"


@pytest.mark.parametrize("mode", [0o604, 0o640, 0o666])
def test_dotenv_rejects_any_group_or_other_access(tmp_path, mode: int) -> None:
    path = _private_dotenv(tmp_path, "HF_TOKEN=secret\n")
    path.chmod(mode)

    with pytest.raises(DeploymentError, match="must be private"):
        load_dotenv(path, allowed=("HF_TOKEN",))


def test_dotenv_rejects_symlinks_and_duplicate_keys_even_when_unrequested(
    tmp_path,
) -> None:
    target = _private_dotenv(tmp_path, "IGNORED=one\nIGNORED=two\n")
    link = tmp_path / "linked.env"
    link.symlink_to(target)

    with pytest.raises(DeploymentError, match="symbolic link"):
        load_dotenv(link, allowed=("HF_TOKEN",))
    with pytest.raises(DeploymentError, match="duplicate dotenv key"):
        load_dotenv(target, allowed=("HF_TOKEN",))


def test_strict_json_rejects_duplicate_keys_at_every_depth() -> None:
    assert strict_json('{"outer":{"value":1}}', label="test") == {"outer": {"value": 1}}
    with pytest.raises(DeploymentError, match="duplicate JSON key 'value'"):
        strict_json('{"outer":{"value":1,"value":2}}', label="test")
    with pytest.raises(DeploymentError, match="invalid JSON"):
        strict_json(json.dumps({"valid": True}) + " trailing", label="test")
