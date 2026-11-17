from flowllm.cli import main, parse_bytes, suggest_command
from flowllm.prepare import prepare
from flowllm.ui import banner

from .helpers import save_tiny_qwen


def test_tokenizer_load_sets_the_regex_fix(tmp_path):
    from flowllm.download import load_tokenizer
    from tests.helpers import make_tokenizer

    make_tokenizer(32).save_pretrained(tmp_path)
    loaded = load_tokenizer(tmp_path)
    assert loaded is not None
    assert loaded("hello", return_tensors="pt").input_ids.shape[-1] >= 1


def test_slash_command_suggests_chat():
    assert suggest_command(["chat/qwen"]) == "flowllm chat models/qwen"
    assert suggest_command(["prepare/org/model"]) == "flowllm prepare org/model"
    assert suggest_command(["caht"]).startswith("flowllm chat")


def test_unknown_command_prints_the_hint(capsys):
    import pytest

    with pytest.raises(SystemExit) as caught:
        main(["chat/qwen"])
    assert caught.value.code == 2
    err = capsys.readouterr().err
    assert "did you mean: flowllm chat models/qwen" in err


def test_selftest_decode_flag_is_the_mac_check():
    from flowllm.cli import build_parser

    args = build_parser().parse_args(["selftest", "--decode", "--no-banner"])
    assert args.decode is True
    assert args.command == "selftest"


def test_parse_bytes():
    assert parse_bytes("512MB") == 512 * 1024**2
    assert parse_bytes("1.5GB") == int(1.5 * 1024**3)
    assert parse_bytes("128") == 128


def test_banner_states_the_contract():
    from rich.console import Console

    out = Console(record=True, width=100)
    out.print(banner())
    text = out.export_text()
    assert "stream layers" in text
    assert "open models, ordinary hardware" in text


def _plain(group) -> str:
    from rich.console import Console

    out = Console(record=True, width=100, color_system=None)
    out.print(group)
    return out.export_text()


def test_the_intro_settles_into_the_still_banner():
    from flowllm import ui

    still = _plain(ui.banner())
    # The block letters are there, with their shadow edges.
    assert "███████╗██╗" in still and "╚═╝" in still
    assert _plain(ui.banner_settle(ui.INTRO_SECONDS + 0.2)) == still
    assert _plain(ui.banner_settle(0.0)).count("█") < still.count("█")
    assert ui.banner_at(ui.INTRO_SECONDS + 5) is not None


def test_the_light_changes_colours_only():
    from flowllm import ui

    still = _plain(ui.banner())
    for step in range(40):
        assert _plain(ui.banner_stream(step * 0.07)) == still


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
