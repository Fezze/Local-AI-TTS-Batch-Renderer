from __future__ import annotations

import argparse
import json
import importlib.util
import os
import py_compile
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from local_tts_renderer.providers import runtime_providers, parse_provider_priority, build_worker_provider_list
from local_tts_renderer.execution_options import devices
from local_tts_renderer.scheduler_args import worker_count
from local_tts_renderer.model_bootstrap import MODEL_ARTIFACTS, validate_model_file


def check_python() -> tuple[bool, str]:
    major, minor = os.sys.version_info[:2]
    if major == 3 and minor >= 11:
        return True, f"python={major}.{minor}"
    return False, f"python={major}.{minor} (expected >=3.11)"


def check_paths(output_dir: Path, model_dir: Path) -> tuple[bool, list[str]]:
    messages: list[str] = []
    ok = True
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=output_dir, prefix=".doctor-") as probe:
            probe.write(b"ok")
            probe.flush()
        messages.append(f"output_writable={output_dir}")
    except Exception as exc:
        ok = False
        messages.append(f"output_not_writable={output_dir} error={exc!r}")
    try:
        model_dir.mkdir(parents=True, exist_ok=True)
        messages.append(f"model_dir={model_dir}")
    except Exception as exc:
        ok = False
        messages.append(f"model_dir_unavailable={model_dir} error={exc!r}")
    return ok, messages


def check_models(model_dir: Path) -> tuple[bool, list[str]]:
    ok = True
    messages: list[str] = []
    for artifact in MODEL_ARTIFACTS:
        path = model_dir / artifact.filename
        try:
            validate_model_file(path, artifact, verify_checksum=True)
            messages.append(f"{artifact.filename}=ok path={path}")
        except Exception as exc:
            ok = False
            messages.append(f"{artifact.filename}=invalid path={path} error={exc}")
    return ok, messages


def check_onnx(provider_order: str | None, strict=False, gpu_workers=None, device_ids=(0,)) -> tuple[bool, list[str]]:
    try:
        import onnxruntime as ort
        available = list(runtime_providers(ort.get_available_providers))
    except Exception as exc:
        return False, [f"onnxruntime_probe=failed error={exc!r}"]
    preferred = parse_provider_priority(provider_order)
    selected = next((p for p in preferred if p in available), None)
    if gpu_workers is not None and available:
        selected = build_worker_provider_list(available, gpu_workers, 0 if gpu_workers else 1, preferred)[0]
    ok = selected in available and (not strict or gpu_workers == 0 or selected == preferred[0])
    payload = {
        "available_providers": available,
        "runtime_path": getattr(ort, "__file__", None),
        "runtime_version": getattr(ort, "__version__", None),
        "device_readiness": "not tested",
        "requested_cuda_devices": device_ids,
        "strict": strict,
        "preferred": preferred,
        "selected": selected,
    }
    return ok, [f"onnx={json.dumps(payload, ensure_ascii=False)}"]


def check_temp_dir() -> tuple[bool, str]:
    try:
        base = Path(tempfile.gettempdir())
        with tempfile.NamedTemporaryFile(dir=base, prefix=".doctor-") as probe:
            probe.write(b"ok")
            probe.flush()
        return True, f"temp_writable={base}"
    except Exception as exc:
        return False, f"temp_not_writable={base} error={exc!r}"


def check_py_compile(root: Path) -> tuple[bool, list[str]]:
    targets = [
        root / "md_to_audio.py",
        root / "run_tts_batch.py",
    ]
    targets.extend(sorted((root / "src" / "local_tts_renderer").rglob("*.py")))
    failures: list[str] = []
    for path in targets:
        if not path.exists():
            continue
        try:
            cache = Path(importlib.util.cache_from_source(str(path)))
            try:
                with cache.open("rb") as compiled:
                    header = compiled.read(16)
                if (header[:4] == importlib.util.MAGIC_NUMBER and header[4:8] == (3).to_bytes(4, "little")
                        and header[8:] == importlib.util.source_hash(path.read_bytes())):
                    continue
            except OSError:
                pass
            py_compile.compile(str(path), doraise=True, invalidation_mode=py_compile.PycInvalidationMode.CHECKED_HASH)
        except py_compile.PyCompileError as exc:
            failures.append(f"{path}: {exc.msg}")
    ok = not failures
    messages = failures if failures else [f"compiled={len(targets)}"]
    return ok, messages


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(allow_abbrev=False, description="Preflight checks for Local AI TTS Batch Renderer.")
    parser.add_argument("--output-dir", "--out", default="out")
    parser.add_argument("--model-dir", default="models")
    parser.add_argument("--providers", default=None, help="Comma-separated provider order.")
    parser.add_argument("--gpu-device-ids", type=devices, default=(0,))
    parser.add_argument("--gpu-fallback-policy", choices=("strict", "auto", "retry"), default="auto")
    parser.add_argument("--gpu-workers", type=worker_count)
    args, _ = parser.parse_known_args(argv)

    checks: list[tuple[str, bool, list[str]]] = []
    py_ok, py_msg = check_python()
    checks.append(("python", py_ok, [py_msg]))

    path_ok, path_msgs = check_paths(Path(args.output_dir).resolve(), Path(args.model_dir).resolve())
    checks.append(("paths", path_ok, path_msgs))

    model_ok, model_msgs = check_models(Path(args.model_dir).resolve())
    checks.append(("models", model_ok, model_msgs))

    ort_ok, ort_msgs = check_onnx(args.providers, args.gpu_fallback_policy == "strict", args.gpu_workers, args.gpu_device_ids)
    checks.append(("onnxruntime", ort_ok, ort_msgs))

    tmp_ok, tmp_msg = check_temp_dir()
    checks.append(("temp", tmp_ok, [tmp_msg]))

    compile_ok, compile_msgs = check_py_compile(Path(__file__).resolve().parents[1])
    checks.append(("py_compile", compile_ok, compile_msgs))

    overall_ok = all(item[1] for item in checks)
    for name, ok, msgs in checks:
        print(f"[doctor] {name}={'ok' if ok else 'fail'}")
        for msg in msgs:
            print(f"  - {msg}")

    print(f"[doctor] status={'ok' if overall_ok else 'fail'}")
    return 0 if overall_ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
