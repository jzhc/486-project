"""Build the single course-submission zip: code + docs + results + dataset.

    python development/tools/build_submission_zip.py                  # core data, audiobook as a link
    python development/tools/build_submission_zip.py --with-audiobook # also pack the 1.7 GB speech file

Contents (paths inside the zip match the repo, so the code runs unchanged
after unzipping, with DATA_ROOT = the unzipped folder):
  * every file git tracks or would track (code, README, CHANGELOG, results
    CSV/JSON, checkpoints, report .tex/.bib/figures, presentation),
  * dataset/noise/*.wav, dataset/real_world/*.wav,
    dataset/original_sources/plane_ambiance.mp3, MANIFEST.csv, README.md,
  * deliverables/report/final_report.pdf, deliverables/screenshots/*.png
    and deliverables/demo/*.wav when they exist.
Left out: dataset/external/ (public data, re-downloaded by
tools/data_prep/fetch_external.py), dataset/legacy_week4/ (superseded,
regenerable), the 573 MB audiobook mp3, the venv and caches.

Before writing, it prints a checklist (missing PDF/screenshots, TODO markers
left in the report or READMEs). Audio is stored uncompressed (WAV does not
deflate well); text is deflated.
"""
import argparse
import glob
import os
import subprocess
import sys
import zipfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import DATA_ROOT, REPO_ROOT, SPEECH_FILE  # noqa: E402

DATA_GLOBS = [
    "dataset/MANIFEST.csv",
    "dataset/README.md",
    "dataset/noise/*.wav",
    "dataset/real_world/*.wav",
    "dataset/original_sources/plane_ambiance.mp3",
]
OPTIONAL_GLOBS = [  # generated or user-made files that are gitignored
    "deliverables/report/final_report.pdf",
    "deliverables/screenshots/*.png",
    "deliverables/demo/*.wav",
    "deliverables/demo/*_routes.json",
]
SCREENSHOTS = ["01_setup", "02_cli_moe", "03_benchmark", "04_figures", "05_ab_player", "06_live"]
TODO_FILES = ["deliverables/report/final_report.tex", "README.md", "dataset/README.md"]
STORE_EXT = (".wav", ".mp3", ".zip", ".png", ".pdf", ".pth", ".npy", ".npz", ".joblib", ".pptx")


def git_files():
    out = subprocess.run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
                         cwd=REPO_ROOT, check=True, capture_output=True).stdout
    return [f for f in out.decode().split("\0") if f and os.path.isfile(os.path.join(REPO_ROOT, f))]


def expand(root, patterns):
    found = []
    for pat in patterns:
        for p in sorted(glob.glob(os.path.join(root, pat))):
            found.append(os.path.relpath(p, root))
    return found


def checklist(data_root, with_audiobook):
    problems = []
    if not os.path.isfile(os.path.join(REPO_ROOT, "deliverables/report/final_report.pdf")):
        problems.append("deliverables/report/final_report.pdf missing (export it from Overleaf)")
    miss = [s for s in SCREENSHOTS
            if not os.path.isfile(os.path.join(REPO_ROOT, "deliverables/screenshots", s + ".png"))]
    if miss:
        problems.append("README screenshots missing: " + ", ".join(miss))
    for f in TODO_FILES:
        path = os.path.join(REPO_ROOT, f)
        if os.path.isfile(path):
            for i, line in enumerate(open(path, encoding="utf-8"), 1):
                if "TODO" in line:
                    problems.append(f"{f}:{i}: {line.strip()[:90]}")
    if with_audiobook and not os.path.isfile(os.path.join(data_root, SPEECH_FILE)):
        problems.append(f"{SPEECH_FILE} not found under {data_root}")
    return problems


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default=DATA_ROOT, help="folder that holds dataset/ (default: $MOE_DATA_ROOT or repo root)")
    ap.add_argument("--with-audiobook", action="store_true", help="include dataset/speech/audiobook_48k.wav (1.7 GB)")
    ap.add_argument("--out", default=os.path.join(REPO_ROOT, "dist", "MoE_RNNoise_submission.zip"))
    ap.add_argument("--name", default="MoE_RNNoise", help="top-level folder name inside the zip")
    ap.add_argument("--dry-run", action="store_true", help="print the checklist and sizes, write nothing")
    a = ap.parse_args()

    code = [f for f in git_files() if not f.startswith("dist/")]
    data_globs = DATA_GLOBS + ([SPEECH_FILE] if a.with_audiobook else [])
    data = expand(a.data_root, data_globs)
    extra = expand(REPO_ROOT, OPTIONAL_GLOBS)

    entries = {}  # arcname -> source path; data wins over a tracked copy of the same path
    for f in code + extra:
        entries[f] = os.path.join(REPO_ROOT, f)
    for f in data:
        entries[f] = os.path.join(a.data_root, f)

    expected_audio = [p for p in DATA_GLOBS if p.endswith(".wav")]
    for pat in expected_audio:
        if not expand(a.data_root, [pat]):
            sys.exit(f"No files match {pat} under {a.data_root}: set --data-root or MOE_DATA_ROOT.")

    size = sum(os.path.getsize(p) for p in entries.values())
    audio = sum(os.path.getsize(p) for k, p in entries.items() if k.startswith("dataset/"))
    print(f"{len(entries)} files, {size / 1e6:.0f} MB before compression ({audio / 1e6:.0f} MB dataset)")
    print("Audiobook:", "included" if a.with_audiobook else "NOT included (give the download link in README.md)")

    problems = checklist(a.data_root, a.with_audiobook)
    print("\nChecklist:" if problems else "\nChecklist: all clear")
    for p in problems:
        print("  - " + p)
    if a.dry_run:
        return

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with zipfile.ZipFile(a.out, "w", allowZip64=True) as z:
        for arc, src in sorted(entries.items()):
            comp = zipfile.ZIP_STORED if arc.lower().endswith(STORE_EXT) else zipfile.ZIP_DEFLATED
            z.write(src, os.path.join(a.name, arc), compress_type=comp)
    print(f"\nWrote {a.out} ({os.path.getsize(a.out) / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
