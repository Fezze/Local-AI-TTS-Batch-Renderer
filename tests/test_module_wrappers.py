from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import local_tts_renderer as root_mod
from local_tts_renderer import chunking, render


def test_root_entrypoints_delegate(monkeypatch) -> None:
    monkeypatch.setattr("local_tts_renderer.cli.main", lambda *a, **k: ("single", a, k))
    monkeypatch.setattr("local_tts_renderer.scheduler.main", lambda *a, **k: ("batch", a, k))
    assert root_mod.tts_main("doc", voice="v") == ("single", ("doc",), {"voice": "v"})
    assert root_mod.batch_main("doc", workers=2) == ("batch", ("doc",), {"workers": 2})


def test_chunking_and_render_exports() -> None:
    from local_tts_renderer import cli_audio_utils, cli_chunking_utils, cli_render_flow
    for name in ("build_chunks", "chunk_section", "split_paragraphs", "split_sentences", "split_text_for_retry"):
        assert getattr(chunking, name) is getattr(cli_chunking_utils, name)
    assert render.render_audio is cli_render_flow.render_audio
    assert render.write_mp3_from_audio is cli_audio_utils.write_mp3_from_audio
    assert render.write_mp3_from_wav is cli_audio_utils.write_mp3_from_wav


def test_top_level_scripts_bootstrap_src_path() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    for script_name in ("md_to_audio.py", "run_tts_batch.py"):
        result = subprocess.run(
            [sys.executable, script_name, "--help"],
            env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert result.returncode == 0, result.stderr
        assert "usage:" in result.stdout.lower()
