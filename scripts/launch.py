"""Run the ordered preflight and the selected entry point in one interpreter."""
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    mode, doctor, *arguments = sys.argv[1:]
    entry = {"single": "md_to_audio.py", "batch": "run_tts_batch.py"}[mode]
    stages = ["scripts/bootstrap_models.py"]
    if doctor == "check":
        stages.append("scripts/doctor.py")
    stages.append(entry)
    for stage in stages:
        path = str(ROOT / stage)
        sys.argv = [path, *arguments]
        try:
            runpy.run_path(path, run_name="__main__")
        except SystemExit as exc:
            if exc.code not in (None, 0):
                raise


if __name__ == "__main__":
    main()
