"""Verify the imported GPU wheel after the resolver installs both ORT distributions."""
from importlib.metadata import version
from pathlib import Path
import sys


def main():
    import onnxruntime as ort
    expected = version("onnxruntime-gpu")
    providers = ort.get_available_providers()
    print(f"ONNX Runtime {ort.__version__} from {ort.__file__}, providers={providers}")
    if not Path(ort.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()):
        raise RuntimeError("ONNX Runtime was imported from outside the environment")
    if ort.__version__ != expected or "CUDAExecutionProvider" not in providers:
        print(f"Expected GPU wheel {expected}. Repair the overlapping ONNX Runtime installation.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
