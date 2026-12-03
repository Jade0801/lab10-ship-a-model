from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_gitignore_hides_secrets_but_keeps_registry_and_reports():
    lines = (ROOT / ".gitignore").read_text().splitlines()
    assert ".env" in lines and "runs/" in lines
    assert not any(line.strip("/") in ("registry", "reports") for line in lines)


def test_env_example_has_settings_but_no_values_that_look_like_secrets():
    text = (ROOT / ".env.example").read_text().lower()
    assert "model_root" in text and "model_version" in text
    for word in ("token", "password", "secret_key", "api_key"):
        assert word not in text.replace("no secrets", "")
