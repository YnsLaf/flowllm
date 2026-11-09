from flowllm.cli import main, parse_bytes
from flowllm.prepare import prepare
from flowllm.ui import banner

from .helpers import save_tiny_qwen


def test_parse_bytes():
    assert parse_bytes("512MB") == 512 * 1024**2
    assert parse_bytes("1.5GB") == int(1.5 * 1024**3)
    assert parse_bytes("128") == 128


def test_banner_states_the_contract():
    from rich.console import Console

    out = Console(record=True, width=100)
    out.print(banner(0.6))
    text = out.export_text()
    assert "stream layers" in text
    assert "flowllm" in text


def test_info_and_welcome_commands():
    assert main(["--no-banner"]) == 0
    assert main(["info", "--no-banner"]) == 0


def test_version_exits_cleanly():
    import pytest

    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0


def test_plan_command_on_a_prepared_model(tmp_path, capsys):
    source = tmp_path / "hf"
    prepared = tmp_path / "flow"
    save_tiny_qwen(source)
    prepare(source, prepared, storage_dtype=__import__("torch").float32)
    assert main(["--no-banner", "plan", str(prepared), "--dtype", "float32", "--max-ram", "0"]) == 0
    captured = capsys.readouterr().out
    assert "layer_000" in captured
    assert "disk" in captured
    assert "embed" in captured
