"""
demo_player.py
--------------
Multi-track demo player for the presentation recording. It plays one scenario
(clips from development/eval/make_demo_clips.py) and switches instantly
between all versions at the same playback position:

    1 Noisy input   2 RNNoise   3 Spectral gating   4 Learned GRU experts
    5 MoE (ours)    6 MoE streaming   7 Clean reference

The screen shows the spectrogram (0-8 kHz) of the track you are hearing, with
a playhead. All tracks use the same dB reference (the noisy input's peak), so
a darker picture really means less energy. Below it, a strip shows the
manager's route for each second (from <scenario>_routes.json).

Usage (from the repo root):
    python deliverables/demo/demo_player.py emf_0dB
    python deliverables/demo/demo_player.py switching --tracks noisy rnnoise moe

Controls:
    1-7          switch track (same position)
    SPACE        toggle between the last two tracks
    P            pause / resume
    R            restart from 0 s
    Left/Right   seek 2 s
    ESC          quit
Ends of the clip loop back to 0 s. If the window and audio drift on your
machine, restart with R before recording.
"""

import argparse
import json
import os
import sys

import numpy as np
import pygame
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
SR = 48000

TRACKS = [  # (file suffix, label, colour)
    ("noisy", "Noisy input", (235, 110, 110)),
    ("rnnoise", "RNNoise (baseline)", (80, 160, 240)),
    ("gating", "Spectral gating", (170, 178, 186)),
    ("learned", "Learned GRU experts", (0, 200, 160)),
    ("moe", "MoE (ours)", (244, 130, 60)),
    ("moe_stream", "MoE streaming (causal)", (250, 175, 110)),
    ("clean", "Clean reference", (225, 225, 225)),
]
ROUTE_NAMES = {-1: "unsure: RNNoise", 0: "clean", 1: "plane", 2: "EMF", 3: "keyboard", 4: "fan"}
ROUTE_COLS = {-1: (110, 115, 125), 0: (225, 225, 225), 1: (80, 160, 240), 2: (244, 130, 60),
              3: (0, 200, 160), 4: (150, 120, 235)}
SCENARIO_TITLES = {
    "emf_0dB": "Power-supply (EMF) buzz, 0 dB SNR",
    "emf_10dB": "Power-supply (EMF) buzz, 10 dB SNR",
    "keyboard_5dB": "Mechanical keyboard, 5 dB SNR",
    "switching": "Noise type changes every 5 s",
    "clean_speech": "Clean speech (no noise)",
}

W, H = 1280, 720
PANEL = 300           # left track list
TOP = 56              # header height
SPEC_H = 520
ROUTE_Y = TOP + SPEC_H + 16
FMAX = 8000


def spectrogram_db(x, n_fft=2048, hop=480):
    """Magnitude STFT in dB, bins 0..FMAX. Returns (freq, time)."""
    win = np.hanning(n_fft).astype(np.float32)
    pad = np.pad(x, (n_fft // 2, n_fft // 2))
    n = 1 + (len(pad) - n_fft) // hop
    frames = np.lib.stride_tricks.as_strided(pad, (n, n_fft), (pad.strides[0] * hop, pad.strides[0]))
    S = np.abs(np.fft.rfft(frames * win, axis=1)).T
    kmax = int(FMAX / (SR / n_fft)) + 1
    return 20 * np.log10(S[:kmax] + 1e-9)


def to_surface(db, ref, size, floor=-80.0):
    from matplotlib import colormaps
    v = np.clip((db - ref - floor) / -floor, 0, 1)          # 0 = floor, 1 = ref
    rgb = (colormaps["magma"](v[::-1])[..., :3] * 255).astype(np.uint8)  # low freq at bottom
    surf = pygame.surfarray.make_surface(rgb.transpose(1, 0, 2))
    return pygame.transform.smoothscale(surf, size)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenario", nargs="?", default="emf_0dB")
    ap.add_argument("--dir", default=HERE)
    ap.add_argument("--tracks", nargs="+", default=None, help="subset of suffixes, in key order")
    a = ap.parse_args()

    tracks = [t for t in TRACKS if a.tracks is None or t[0] in a.tracks]
    if a.tracks:
        tracks.sort(key=lambda t: a.tracks.index(t[0]))
    audio = []
    for suf, label, col in tracks:
        f = os.path.join(a.dir, f"{a.scenario}_{suf}.wav")
        if not os.path.exists(f):
            continue
        x, sr = sf.read(f, dtype="float32")
        assert sr == SR, f"{f}: {sr} Hz, expected 48 kHz"
        audio.append((suf, label, col, x if x.ndim == 1 else x[:, 0]))
    if not audio:
        sys.exit(f"no clips for '{a.scenario}' in {a.dir}; run development/eval/make_demo_clips.py")
    n = min(len(x) for *_, x in audio)
    dur = n / SR
    routes = None
    rf = os.path.join(a.dir, f"{a.scenario}_routes.json")
    if os.path.exists(rf):
        routes = json.load(open(rf))["routes"]

    pygame.mixer.pre_init(frequency=SR, size=-16, channels=2, buffer=1024)
    pygame.init()
    mix_sr = pygame.mixer.get_init()[0]
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption(f"MoE RNNoise demo: {a.scenario}")
    f_big = pygame.font.SysFont("Helvetica,Arial", 24, bold=True)
    f_mid = pygame.font.SysFont("Helvetica,Arial", 19, bold=True)
    f_sm = pygame.font.SysFont("Helvetica,Arial", 15)
    clock = pygame.time.Clock()

    spec_w = W - PANEL - 70
    spec_rect = pygame.Rect(PANEL + 50, TOP + 10, spec_w, SPEC_H)
    print("computing spectrograms ...")
    specs = [spectrogram_db(x[:n]) for *_, x in audio]
    ref = specs[0].max()  # noisy input peak: one reference for every track
    surfs = [to_surface(s, ref, spec_rect.size) for s in specs]

    pcm = []
    for *_, x in audio:
        y = x[:n]
        if mix_sr != SR:
            import librosa
            y = librosa.resample(y, orig_sr=SR, target_sr=mix_sr)
        i16 = (np.clip(y, -1, 1) * 32767).astype(np.int16)
        pcm.append(np.ascontiguousarray(np.column_stack([i16, i16])))
    total = min(len(p) for p in pcm)
    CH = int(0.05 * mix_sr)
    ch = pygame.mixer.Channel(0)

    active, previous, paused, head = 0, 1 % len(audio), False, 0

    def start_at(pos):
        nonlocal head
        ch.stop()
        head = int(max(0, min(total - 2 * CH, pos)))
        for k in range(2):
            snd = pygame.sndarray.make_sound(np.ascontiguousarray(pcm[active][head:head + CH]))
            ch.play(snd) if k == 0 else ch.queue(snd)
            head += CH
        if paused:
            ch.pause()

    def playpos():
        return max(0, head - 2 * CH)

    start_at(0)
    running = True
    while running:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                running = False
            elif ev.type == pygame.KEYDOWN:
                k = ev.key
                if pygame.K_1 <= k <= pygame.K_9 and k - pygame.K_1 < len(audio) and k - pygame.K_1 != active:
                    previous, active = active, k - pygame.K_1
                    start_at(playpos())
                elif k == pygame.K_SPACE:
                    previous, active = active, previous
                    start_at(playpos())
                elif k == pygame.K_p:
                    paused = not paused
                    ch.pause() if paused else ch.unpause()
                elif k == pygame.K_r:
                    start_at(0)
                elif k == pygame.K_LEFT:
                    start_at(playpos() - 2 * mix_sr)
                elif k == pygame.K_RIGHT:
                    start_at(playpos() + 2 * mix_sr)

        if not paused and not ch.get_queue():
            if head + CH <= total:
                ch.queue(pygame.sndarray.make_sound(np.ascontiguousarray(pcm[active][head:head + CH])))
                head += CH
            else:
                start_at(0)

        t = playpos() / mix_sr
        suf, label, col, _ = audio[active]
        screen.fill((18, 20, 24))

        # header
        title = SCENARIO_TITLES.get(a.scenario, a.scenario)
        screen.blit(f_big.render(title, True, (240, 240, 240)), (20, 14))
        st = f"{'PAUSED  ' if paused else ''}{t:4.1f} / {dur:4.1f} s"
        s = f_mid.render(st, True, (240, 180, 60) if paused else (170, 175, 185))
        screen.blit(s, (W - s.get_width() - 20, 18))

        # track list
        y = TOP + 14
        screen.blit(f_sm.render("PRESS A NUMBER TO SWITCH", True, (120, 126, 136)), (20, y))
        y += 30
        for i, (_, lab, c, _) in enumerate(audio):
            on = i == active
            box = pygame.Rect(14, y - 6, PANEL - 20, 40)
            if on:
                pygame.draw.rect(screen, (40, 44, 52), box, border_radius=6)
                pygame.draw.rect(screen, c, box, 2, border_radius=6)
            screen.blit(f_mid.render(f"{i + 1}", True, c if on else (110, 115, 125)), (28, y + 3))
            screen.blit(f_mid.render(lab, True, (245, 245, 245) if on else (140, 145, 155)), (56, y + 3))
            y += 48
        screen.blit(f_sm.render("SPACE: last two   P: pause", True, (110, 115, 125)), (20, H - 58))
        screen.blit(f_sm.render("R: restart   Left/Right: seek 2 s", True, (110, 115, 125)), (20, H - 34))

        # spectrogram of the active track
        screen.blit(surfs[active], spec_rect.topleft)
        pygame.draw.rect(screen, col, spec_rect.inflate(4, 4), 2)
        lab_s = f_mid.render(f"Hearing: {label}", True, col)
        bg = pygame.Rect(spec_rect.x + 8, spec_rect.y + 8, lab_s.get_width() + 16, lab_s.get_height() + 8)
        pygame.draw.rect(screen, (18, 20, 24), bg, border_radius=4)
        screen.blit(lab_s, (bg.x + 8, bg.y + 4))
        for khz in range(0, 9, 2):
            yy = spec_rect.bottom - khz * 1000 / FMAX * spec_rect.h
            screen.blit(f_sm.render(f"{khz}k", True, (140, 145, 155)), (spec_rect.x - 34, yy - 9))
        px = spec_rect.x + t / dur * spec_rect.w
        pygame.draw.line(screen, (255, 255, 255), (px, spec_rect.top), (px, spec_rect.bottom), 2)

        # manager routes, one block per second
        if routes:
            screen.blit(f_sm.render("route", True, (140, 145, 155)), (spec_rect.x - 46, ROUTE_Y + 12))
            bw = spec_rect.w / dur
            run0 = 0  # one block per run of equal routes, labelled in its centre
            for sec in range(1, len(routes) + 1):
                if sec == len(routes) or routes[sec] != routes[run0]:
                    x0 = spec_rect.x + run0 * bw
                    x1 = min(spec_rect.x + sec * bw, spec_rect.right)
                    if x0 < spec_rect.right:
                        r = routes[run0]
                        rect = pygame.Rect(int(x0) + 1, ROUTE_Y, int(x1 - x0) - 2, 40)
                        pygame.draw.rect(screen, ROUTE_COLS.get(r, (90, 90, 90)), rect, border_radius=3)
                        txt = f_sm.render(ROUTE_NAMES.get(r, str(r)), True, (20, 20, 24))
                        if txt.get_width() < rect.w - 4:
                            screen.blit(txt, (rect.centerx - txt.get_width() // 2, ROUTE_Y + 11))
                    run0 = sec
            pygame.draw.line(screen, (255, 255, 255), (px, ROUTE_Y - 4), (px, ROUTE_Y + 44), 2)
            screen.blit(f_sm.render("manager decision per second (used by MoE and learned experts)", True,
                                    (120, 126, 136)), (spec_rect.x, ROUTE_Y + 50))

        pygame.display.flip()
        clock.tick(60)
    pygame.quit()


if __name__ == "__main__":
    main()
