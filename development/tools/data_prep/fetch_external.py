"""
fetch_external.py
-----------------
Downloads the public datasets used for the v2 (multi-source) data into
$DATA_ROOT/dataset/external/ (gitignored). Reproducible: fixed file lists.

  VCTK 0.92  (Univ. Edinburgh, CC BY 4.0): only mic1 FLAC of SPEAKERS x UTTS
             utterances, read straight out of the 11.7 GB zip with HTTP range
             requests (remotezip), ~0.4 GB transferred.
  ESC-50     (K. Piczak, CC BY-NC 3.0): whole archive, 646 MB.
  DEMAND     (Thiemann et al., CC BY-SA 3.0), 48 kHz: TBUS, TCAR, OOFFICE, PCAFETER.

  python development/tools/data_prep/fetch_external.py [vctk|esc50|demand ...]
"""
import os
import sys
import urllib.request
import zipfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from paths import DATA_ROOT, EXTERNAL_DIR  # noqa: E402

EXT = os.path.join(DATA_ROOT, EXTERNAL_DIR)
VCTK_URL = "https://datashare.ed.ac.uk/bitstream/handle/10283/3443/VCTK-Corpus-0.92.zip"
ESC_URL = "https://github.com/karoldvl/ESC-50/archive/master.zip"
DEMAND = ["TBUS", "TCAR", "OOFFICE", "PCAFETER"]
DEMAND_URL = "https://zenodo.org/records/1227121/files/{}_48k.zip?download=1"
N_SPEAKERS, UTTS = 30, 80
VCTK_THREADS = 8   # one RemoteZip per thread; the server answers ~0.5 files/s per connection


def _get(url, dst):
    if os.path.exists(dst):
        return
    print("downloading", url, flush=True)
    urllib.request.urlretrieve(url, dst + ".part")
    os.replace(dst + ".part", dst)


def _vctk_speaker(args):
    from remotezip import RemoteZip
    s, files, out = args
    d = os.path.join(out, s)
    os.makedirs(d, exist_ok=True)
    todo = [n for n in files if not os.path.exists(os.path.join(d, os.path.basename(n)))]
    for attempt in range(5):           # connections occasionally hang: time out and reopen
        try:
            with RemoteZip(VCTK_URL, timeout=60) as z:
                while todo:
                    n = todo[0]
                    dst = os.path.join(d, os.path.basename(n))
                    with open(dst + ".part", "wb") as f:
                        f.write(z.read(n))
                    os.replace(dst + ".part", dst)
                    todo.pop(0)
            break
        except Exception as e:  # noqa: BLE001
            print("retry", s, attempt, type(e).__name__, flush=True)
    print("vctk", s, len(files), flush=True)


def vctk():
    from concurrent.futures import ThreadPoolExecutor
    from remotezip import RemoteZip
    out = os.path.join(EXT, "vctk")
    os.makedirs(out, exist_ok=True)
    with RemoteZip(VCTK_URL) as z:
        names = [n for n in z.namelist() if n.endswith("_mic1.flac") and "wav48_silence_trimmed" in n]
    spk = sorted({n.split("/")[-2] for n in names})[:N_SPEAKERS]
    # utterances 001-024 are read texts shared by all speakers; skip them
    jobs = [(s, sorted(n for n in names if n.split("/")[-2] == s and int(n.split("_")[-2]) > 24)[:UTTS], out)
            for s in spk]
    with ThreadPoolExecutor(VCTK_THREADS) as ex:
        list(ex.map(_vctk_speaker, jobs))


def esc50():
    dst = os.path.join(EXT, "esc50.zip")
    _get(ESC_URL, dst)
    with zipfile.ZipFile(dst) as z:
        z.extractall(os.path.join(EXT, "esc50"))
    print("esc50 done", flush=True)


def demand(envs=DEMAND):
    for e in envs:
        dst = os.path.join(EXT, f"DEMAND_{e}_48k.zip")
        _get(DEMAND_URL.format(e), dst)
        with zipfile.ZipFile(dst) as z:
            z.extractall(os.path.join(EXT, "demand"))
        print("demand", e, flush=True)


if __name__ == "__main__":
    os.makedirs(EXT, exist_ok=True)
    args = sys.argv[1:] or ["esc50", "demand", "vctk"]
    if args[0] == "demand" and len(args) > 1:      # e.g. demand TCAR (run several in parallel)
        demand(args[1:])
    else:
        for job in args:
            globals()[job]()
