"""Image models are found, listed, and drawn with through mflux's interpreter."""

from __future__ import annotations

import sys
from pathlib import Path

from flowllm import images, shell


def _qwen_image(hub: Path, repo: str = "mflux-community--qwen-image-2512-mflux-q4") -> Path:
    snapshot = hub / f"models--{repo}" / "snapshots" / "abc123"
    for part, size in (("transformer", 300), ("text_encoder", 200), ("vae", 10)):
        (snapshot / part).mkdir(parents=True)
        (snapshot / part / "0.safetensors").write_bytes(b"\0" * size)
    (snapshot / "tokenizer").mkdir()
    return snapshot


def test_a_qwen_image_snapshot_is_found_and_counted(tmp_path):
    snapshot = _qwen_image(tmp_path)
    assert images.scan_images([], hub=tmp_path) == [snapshot]
    assert images.image_bytes(snapshot) == 510
    assert images.display_name(snapshot) == "qwen-image-2512-mflux-q4"


def test_other_folders_are_not_image_models(tmp_path):
    flux = _qwen_image(tmp_path, "black-forest-labs--FLUX.1-schnell")
    assert not images.is_qwen_image(flux)
    half = tmp_path / "models--x--qwen-image-half" / "snapshots" / "a"
    (half / "transformer").mkdir(parents=True)
    assert images.scan_images([], hub=tmp_path) == []


def test_the_menu_lists_the_image_model(tmp_path, monkeypatch):
    snapshot = _qwen_image(tmp_path)
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setattr("flowllm.models.MODEL_DIRS", [])
    found = [m for m in shell.find_models() if m.kind == "image"]
    assert found == [shell.Model("qwen-image-2512-mflux-q4", "image", f"image:{snapshot}", 510)]
    assert shell.expand(["image", "1", "a", "fox"], found) == ["image", f"image:{snapshot}", "a", "fox"]


def test_resolve_takes_the_prefix_a_folder_or_the_repo(tmp_path, monkeypatch):
    snapshot = _qwen_image(tmp_path)
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    assert images.resolve(f"image:{snapshot}") == snapshot
    assert images.resolve(str(snapshot)) == snapshot
    assert images.resolve("mflux-community/qwen-image-2512-mflux-q4", []) == snapshot


def test_default_out_names_the_picture_after_the_prompt():
    out = images.default_out('A neon sign that says "flowllm", at night', now=0)
    assert out.parent == images.OUT_DIR
    assert out.name.endswith("-a-neon-sign-that-says.png")


FAKE_MFLUX = '''
import argparse, json
parser = argparse.ArgumentParser()
for flag in ("--model", "--prompt", "--out", "--width", "--height", "--steps", "--seed", "--reserve-gb"):
    parser.add_argument(flag)
args = parser.parse_args()
print("prompt encoded in 0.1 s, 0.0 GB read", flush=True)
open(args.out, "wb").write(b"png")
print(json.dumps({"seconds": 1.0, "resident_blocks": 2, "streamed_blocks": 58, "peak_mlx_gb": 0.1,
                  "args": [args.prompt, args.width, args.steps]}), flush=True)
'''


def test_the_image_command_runs_the_script_and_reports(tmp_path, monkeypatch, capsys):
    from flowllm.cli import main

    snapshot = _qwen_image(tmp_path / "hub")
    script = tmp_path / "fake_image_stream.py"
    script.write_text(FAKE_MFLUX)
    monkeypatch.setattr(images, "SCRIPT", script)
    monkeypatch.setenv("FLOWLLM_MFLUX_PYTHON", sys.executable)
    out = tmp_path / "pictures" / "fox.png"
    code = main(["--no-banner", "image", f"image:{snapshot}", "a", "red", "fox", "--out", str(out),
                 "--width", "512", "--steps", "2", "--no-open"])
    assert code == 0
    assert out.read_bytes() == b"png"
    printed = capsys.readouterr().out
    assert "prompt encoded" in printed
    assert "2 of 60 blocks in memory" in printed
    # The result line is read, not echoed.
    assert '"streamed_blocks"' not in printed


def test_the_image_command_says_how_to_install_mflux(tmp_path, monkeypatch, capsys):
    from flowllm.cli import main

    snapshot = _qwen_image(tmp_path / "hub")
    monkeypatch.setenv("FLOWLLM_MFLUX_PYTHON", str(tmp_path / "missing" / "python"))
    assert main(["--no-banner", "image", str(snapshot), "a", "fox", "--no-open"]) == 1
    assert "uv tool install mflux" in capsys.readouterr().out
