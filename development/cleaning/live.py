"""
live.py
-------
Live microphone demo of the streaming MoE denoiser (cleaning/streaming.py).

    python cleaning/live.py                 # MoE, mic -> speakers (use headphones!)
    python cleaning/live.py --mode rnnoise  # plain RNNoise for comparison
    python cleaning/live.py --mode bypass   # unprocessed (hear the raw mic)
    python cleaning/live.py --record out.wav --seconds 20   # also save output
    python cleaning/live.py --list-devices

Press Ctrl+C to stop. The current route is printed about twice a second.
Total delay is about 41 ms of algorithm plus the audio device's buffering.
Use headphones; with speakers the output feeds back into the mic.
"""

import argparse
import ctypes
import os
import queue
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

SR, FRAME = 48000, 480
NAMES = {-1: "fallback (RNNoise)", 0: "clean speech", 1: "plane", 2: "EMF static", 3: "keyboard", 4: "fan"}


def main():
    import sounddevice as sd
    import soundfile as sf
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["moe", "rnnoise", "bypass"], default="moe")
    ap.add_argument("--input-device", default=None)
    ap.add_argument("--output-device", default=None)
    ap.add_argument("--record", default=None, help="also write the output to this WAV")
    ap.add_argument("--seconds", type=float, default=None, help="stop after this many seconds")
    ap.add_argument("--list-devices", action="store_true")
    a = ap.parse_args()
    if a.list_devices:
        print(sd.query_devices())
        return

    if a.mode == "moe":
        from cleaning.streaming import StreamingMoE
        moe = StreamingMoE(background=True)
        process = moe.process
    elif a.mode == "rnnoise":
        from pyrnnoise.rnnoise import lib
        st = lib.rnnoise_create(None)

        def process(f):
            b = (np.clip(f, -1, 1) * 32767).astype(np.float32)
            p = b.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            lib.rnnoise_process_frame(st, p, p)
            return b / 32767.0
        moe = None
    else:
        process, moe = (lambda f: f.astype(np.float32)), None

    rec = queue.Queue() if a.record else None
    timing = []

    def callback(indata, outdata, frames, t, status):
        if status:
            print(status, file=sys.stderr)
        t0 = time.perf_counter()
        y = process(indata[:, 0].astype(np.float32))
        timing.append(time.perf_counter() - t0)
        outdata[:, 0] = y
        if rec is not None:
            rec.put(y.copy())

    dev = (a.input_device, a.output_device)
    print(f"mode={a.mode}  48 kHz mono, 10 ms blocks. Ctrl+C to stop. Use headphones.")
    start = time.time()
    try:
        with sd.Stream(samplerate=SR, blocksize=FRAME, channels=1, dtype="float32",
                       device=dev, callback=callback, latency="low"):
            while a.seconds is None or time.time() - start < a.seconds:
                time.sleep(0.5)
                if moe is not None and moe.route_log:
                    load = 100 * np.mean(timing[-50:]) / (FRAME / SR) if timing else 0
                    print(f"\rroute: {NAMES[moe.route]:<20} CPU per block: {load:4.0f}%", end="")
    except KeyboardInterrupt:
        pass
    print()
    if rec is not None:
        chunks = []
        while not rec.empty():
            chunks.append(rec.get())
        if chunks:
            sf.write(a.record, np.concatenate(chunks), SR)
            print("saved", a.record)


if __name__ == "__main__":
    main()
