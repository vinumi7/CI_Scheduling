"""Record direct dependencies from the actual working final-experiment environment.

Run from the existing project environment, not a new venv. Does not install
anything or change the frozen data, code or experiment results.
"""
from importlib.metadata import version
from pathlib import Path
import json
import platform

ROOT = Path(__file__).resolve().parents[1]
DIRECT = ("numpy", "scipy", "scikit-learn", "openpyxl",
          "pandas", "matplotlib", "streamlit")


def pinned_requirements(frozen, installed, python_version):
    expected = frozen["environment"]["packages"]
    if frozen["status"] != "frozen" or frozen["schema_version"] != 2:
        raise ValueError("Expected the original version 2 frozen configuration")
    if python_version != frozen["environment"]["python"].split()[0]:
        raise ValueError("Python version differs from the frozen experiment")
    mismatched = [p for p, v in expected.items() if installed.get(p) != v]
    if mismatched:
        raise ValueError("Installed versions differ from freeze: " + ", ".join(mismatched))
    return ("# Direct dependencies recorded from the working experiment/dashboard environment.\n"
            f"# Python {python_version}; see README for clean-install verification.\n"
            + "".join(f"{p}=={installed[p]}\n" for p in DIRECT))


def main():
    folder = ROOT / "results/v2/validation/jobs10_b2000"
    frozen = json.loads((folder / "frozen_config.json").read_text(encoding="utf-8"))
    final = json.loads((ROOT / "results/v2/final/jobs10_b2000/final_summary.json").read_text(encoding="utf-8"))
    if final["settings"] != frozen:
        raise ValueError("Final summary settings differ from the validation freeze")
    installed = {package: version(package) for package in DIRECT}
    content = pinned_requirements(frozen, installed, platform.python_version())
    destination = ROOT / "requirements.txt"
    destination.write_text(content, encoding="utf-8")
    print(content, end="")
    print("Saved requirements.txt. No packages installed or experiment files changed.")


if __name__ == "__main__":
    main()
