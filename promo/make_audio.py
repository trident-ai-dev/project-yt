#!/usr/bin/env python3
"""Code-synthesized original music, SFX and final audio mix for the Project YT promo."""
import json
import os
import subprocess
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, fftconvolve, sosfilt

SR = 48000
DUR = 40.0
N = int(SR * DUR)
OUT = Path(__file__).resolve().parent / "audio"
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(20270101)

BPM = 112.0
BEAT = 60.0 / BPM
BAR = 4.0 * BEAT
TRANSITIONS = [4.42, 9.72, 13.82, 19.16, 21.24, 22.84, 25.90, 27.18, 29.06, 31.46]
DRUM_SECTIONS = [(4.42, 19.10, 1.0), (22.88, 29.02, 0.95), (31.50, 37.0, 1.0)]

CHORDS = [
    ("F", [53, 57, 60, 64, 67], 41),   # Fmaj9-ish, F2 bass
    ("Am", [57, 60, 64, 67, 72], 45),  # Am7, A2 bass
    ("C", [48, 52, 55, 59, 62], 36),   # Cmaj9, C2 bass
    ("G", [55, 59, 62, 66, 69], 43),   # Gmaj9-ish, G2 bass
]


def midi(m):
    return 440.0 * 2.0 ** ((m - 69) / 12.0)


def tsec(n):
    return np.arange(n, dtype=np.float64) / SR


def add(buf, start, sig, gain=1.0, pan=0.0):
    """Add a mono or stereo signal into a stereo buffer at start seconds."""
    i0 = int(round(start * SR))
    if i0 >= N:
        return
    if sig.ndim == 1:
        n = min(len(sig), N - i0)
        l = np.cos((pan + 1) * np.pi / 4)
        r = np.sin((pan + 1) * np.pi / 4)
        buf[0, i0:i0 + n] += sig[:n] * gain * l
        buf[1, i0:i0 + n] += sig[:n] * gain * r
    else:
        n = min(sig.shape[1], N - i0)
        buf[0, i0:i0 + n] += sig[0, :n] * gain
        buf[1, i0:i0 + n] += sig[1, :n] * gain


def lowpass(sig, cutoff, order=2):
    sos = butter(order, cutoff, btype="low", fs=SR, output="sos")
    return sosfilt(sos, sig, axis=-1)


def highpass(sig, cutoff, order=2):
    sos = butter(order, cutoff, btype="high", fs=SR, output="sos")
    return sosfilt(sos, sig, axis=-1)


def bandpass(sig, lo, hi, order=2):
    sos = butter(order, [lo, hi], btype="band", fs=SR, output="sos")
    return sosfilt(sos, sig, axis=-1)


def make_reverb_ir(seconds=1.6, decay=3.2):
    n = int(seconds * SR)
    t = tsec(n)
    noise = rng.standard_normal((2, n))
    env = np.exp(-decay * t) * np.minimum(1.0, t / 0.012)
    ir = lowpass(noise * env, 5200, 1)
    return ir / (np.max(np.abs(ir)) + 1e-9)


IR = make_reverb_ir()


def reverb(sig, wet=0.18):
    out = np.zeros((2, sig.shape[1] if sig.ndim == 2 else len(sig)))
    if sig.ndim == 1:
        mono = sig
        for c in range(2):
            con = fftconvolve(mono, IR[c], mode="full")[: len(mono)]
            out[c] = con
    else:
        for c in range(2):
            con = fftconvolve(sig[c], IR[c], mode="full")[: sig.shape[1]]
            out[c] = con
    return wet * out


def pad_tone(freq, dur, attack=0.28, release=0.45, detune=0.0025):
    n = int(dur * SR)
    t = tsec(n)
    sig = np.zeros(n)
    for d in (-detune, 0.0, detune):
        f = freq * (1 + d)
        ph = 2 * np.pi * f * t
        sig += np.sin(ph) + 0.42 * np.sin(2 * ph) + 0.2 * np.sin(3 * ph) + 0.08 * np.sin(4 * ph)
    a = int(attack * SR)
    r = int(release * SR)
    env = np.ones(n)
    env[:a] = np.linspace(0, 1, a) ** 1.4
    env[-r:] *= np.linspace(1, 0, r) ** 1.6
    return sig * env / 3.0


def pluck(freq, dur=0.34, bright=1.0):
    n = int(dur * SR)
    t = tsec(n)
    ph = 2 * np.pi * freq * t
    sig = np.sin(ph) + 0.36 * bright * np.sin(2 * ph) + 0.16 * bright * np.sin(3 * ph)
    env = np.exp(-t * (10.0 + 6.0 / max(0.1, freq / 440.0))) * np.minimum(1.0, t / 0.004)
    return sig * env


def bell(freq, dur=1.3):
    n = int(dur * SR)
    t = tsec(n)
    ph = 2 * np.pi * freq * t
    sig = (
        np.sin(ph)
        + 0.42 * np.sin(2.0 * ph)
        + 0.2 * np.sin(3.01 * ph)
        + 0.13 * np.sin(4.2 * ph)
    )
    env = np.exp(-t * 3.0) * np.minimum(1.0, t / 0.008)
    return sig * env


def build_music():
    pad = np.zeros((2, N))
    bass = np.zeros((2, N))
    arp = np.zeros((2, N))
    bells = np.zeros((2, N))
    drums = np.zeros((2, N))
    fx = np.zeros((2, N))

    n_bars = int(np.ceil(DUR / BAR))
    for b in range(n_bars):
        start = b * BAR
        name, notes, root = CHORDS[b % 4]
        if start > DUR - 0.4:
            break
        # Pad chord
        seg_start = max(0.0, start - 0.12)
        seg_len = BAR + 0.52
        for i, m in enumerate(notes):
            sig = pad_tone(midi(m), seg_len)
            pan = -0.45 + 0.22 * i
            gain = 0.16 if b >= 2 else 0.12
            if 29.06 <= start < 31.46:
                gain *= 1.25
            add(pad, seg_start, sig, gain=gain, pan=pan)
        # Bass groove: eighth notes with a syncopated pattern
        pattern = [1, 0, 1, 1, 0, 1, 1, 0]
        b_sec = BEAT / 2.0
        for k, on in enumerate(pattern):
            ts = start + k * b_sec
            if not on or ts < 4.4 or ts > 37.2:
                continue
            if 19.16 <= ts < 22.86:
                gain = 0.14
            elif ts < 4.4:
                gain = 0.0
            else:
                gain = 0.24
            dur = b_sec * 1.75
            n = int(dur * SR)
            t = tsec(n)
            f = midi(root)
            ph = 2 * np.pi * f * t
            sig = np.sin(ph) + 0.28 * np.sin(2 * ph) + 0.1 * np.sin(3 * ph)
            env = np.exp(-t * 4.5) * np.minimum(1.0, t / 0.006)
            add(bass, ts, sig * env, gain=gain, pan=0.0)

    # Arpeggio pattern in 16ths, shimmering stereo plucks.
    arp_idx = [0, 2, 4, 2, 1, 3, 4, 3, 0, 2, 4, 1, 2, 3, 4, 2]
    for b in range(n_bars):
        start = b * BAR
        if start >= 37.6:
            break
        name, notes, root = CHORDS[b % 4]
        for k, idx in enumerate(arp_idx):
            ts = start + k * (BEAT / 4.0)
            if ts < 0.75 or ts > 37.4:
                continue
            if ts < 4.42:
                gain = 0.05 + 0.03 * (ts / 4.42)
            elif 19.16 <= ts < 22.86:
                gain = 0.055
            elif 29.06 <= ts < 31.5:
                gain = 0.06 + 0.04 * ((ts - 29.06) / 2.44)
            elif ts >= 36.9:
                gain = 0.04 * max(0.0, (37.5 - ts) / 0.6)
            else:
                gain = 0.095
            note = notes[idx % len(notes)] + 12
            sig = pluck(midi(note), dur=0.38, bright=0.9)
            pan = 0.55 * np.sin((k + b * 3) * 1.7)
            add(arp, ts, sig, gain=gain, pan=pan)
            # Ping-pong echo
            add(arp, ts + BEAT * 0.75, sig, gain=gain * 0.3, pan=-pan)
            add(arp, ts + BEAT * 1.5, sig, gain=gain * 0.12, pan=pan)

    # Soft bell melody accents in intro and outro/finale.
    bell_notes = [
        (0.9, 72, 0.085, -0.2), (2.1, 76, 0.085, 0.25), (3.2, 79, 0.08, -0.1),
        (31.5, 84, 0.11, 0.1), (32.4, 79, 0.09, -0.25), (33.45, 76, 0.09, 0.25),
        (34.55, 79, 0.085, -0.1), (35.6, 84, 0.1, 0.2), (36.95, 88, 0.09, 0.0),
    ]
    for ts, m, gain, pan in bell_notes:
        add(bells, ts, bell(midi(m), 1.5), gain=gain, pan=pan)
        add(bells, ts + 0.42, bell(midi(m), 1.3), gain=gain * 0.28, pan=-pan)

    # Drums
    def kick_sig():
        n = int(0.34 * SR)
        t = tsec(n)
        f = 46.0 + 82.0 * np.exp(-t * 34.0)
        ph = 2 * np.pi * np.cumsum(f) / SR
        body = np.sin(ph) * np.exp(-t * 9.5) * np.minimum(1.0, t / 0.002)
        click = rng.standard_normal(n) * np.exp(-t * 420.0) * 0.18
        return body + click

    def snare_sig():
        n = int(0.24 * SR)
        t = tsec(n)
        noise = bandpass(rng.standard_normal(n), 900, 6500, 2)
        env = np.exp(-t * 19.0) * np.minimum(1.0, t / 0.003)
        tone = np.sin(2 * np.pi * 185.0 * t) * np.exp(-t * 23.0) * 0.35
        return noise * env * 0.85 + tone

    def clap_sig():
        n = int(0.22 * SR)
        t = tsec(n)
        noise = bandpass(rng.standard_normal(n), 1100, 4200, 2)
        env = np.zeros(n)
        for d in (0.0, 0.012, 0.026):
            k = int(d * SR)
            env[k:] += np.exp(-(t[: n - k]) * 38.0) * (0.55 if d else 0.8)
        return noise * env * 0.55

    def hat_sig(open_hat=False):
        n = int((0.16 if open_hat else 0.055) * SR)
        t = tsec(n)
        noise = highpass(rng.standard_normal(n), 7200, 2)
        env = np.exp(-t * (28.0 if open_hat else 95.0)) * np.minimum(1.0, t / 0.001)
        return noise * env

    for start, end, inten in DRUM_SECTIONS:
        first_beat = int(np.ceil(start / BEAT - 1e-6))
        last_beat = int(np.floor(end / BEAT))
        for bi in range(first_beat, last_beat + 1):
            bt = bi * BEAT
            if bt < start - 0.001 or bt > end:
                continue
            add(drums, bt, kick_sig(), gain=0.66 * inten, pan=0.0)
            in_bar = bi % 4
            if in_bar in (1, 3):  # beats 2 and 4
                add(drums, bt, snare_sig(), gain=0.25 * inten, pan=0.05)
                add(drums, bt, clap_sig(), gain=0.30 * inten, pan=-0.08)
            # Hats: eighth and sixteenth pattern
            for sub, hg in ((0.0, 0.17), (0.5, 0.22), (0.25, 0.08), (0.75, 0.1)):
                ts = bt + sub * BEAT
                if ts > end:
                    continue
                add(drums, ts, hat_sig(open_hat=(sub == 0.5)),
                    gain=hg * inten, pan=0.25 if sub in (0.25, 0.75) else -0.15)

    # Sidechain duck from kick grid.
    duck = np.ones(N)
    for start, end, inten in DRUM_SECTIONS:
        first_beat = int(np.ceil(start / BEAT - 1e-6))
        last_beat = int(np.floor(end / BEAT))
        for bi in range(first_beat, last_beat + 1):
            bt = bi * BEAT
            i0 = int(bt * SR)
            n = int(0.26 * SR)
            if i0 >= N:
                continue
            k = min(n, N - i0)
            shape = 1.0 - 0.34 * np.exp(-tsec(k) * 16.0)
            duck[i0:i0 + k] = np.minimum(duck[i0:i0 + k], shape)

    # Risers into key transitions.
    def riser(dur, gain):
        n = int(dur * SR)
        t = tsec(n)
        noise = rng.standard_normal(n)
        lo_band = bandpass(noise, 300, 1500, 1)
        hi_band = bandpass(noise, 1500, 9000, 1)
        mix = (1 - t / dur) * lo_band + (t / dur) * hi_band
        env = (t / dur) ** 2.2
        f = 180 + 780 * (t / dur) ** 2
        tone = 0.22 * np.sin(2 * np.pi * np.cumsum(f) / SR)
        sig = (mix * 0.55 + tone * 0.25) * env * gain
        return sig

    for ts, gain in ((3.3, 0.24), (18.1, 0.18), (28.1, 0.2), (30.5, 0.22), (36.2, 0.12)):
        dur = 1.1 if ts != 36.2 else 0.8
        add(fx, ts, riser(dur, gain), gain=1.0, pan=0.0)

    # Filter and smooth pads; add lush reverb.
    pad = lowpass(pad, 2400, 2)
    pad *= duck
    bass *= duck
    arp *= (0.55 + 0.45 * duck)
    pad = pad + reverb(pad, wet=0.30)
    arp = arp + reverb(arp, wet=0.20)
    bells = bells + reverb(bells, wet=0.35)
    drums = drums + reverb(drums, wet=0.055)
    fx = fx + reverb(fx, wet=0.15)

    # Section dynamics and final fade.
    t = tsec(N)
    dyn = np.ones(N)
    dyn *= np.clip(t / 0.6, 0, 1)
    # lift during bridge/finale and calm during intro/outro
    dyn[t < 4.42] *= 0.80
    dyn[(t >= 19.16) & (t < 22.86)] *= 0.86
    dyn[(t >= 29.06) & (t < 31.46)] *= 0.88
    late = t >= 36.8
    dyn[late] *= np.clip((39.4 - t[late]) / 2.6, 0, 1) ** 1.3
    end_fade = np.clip((DUR - t) / 1.6, 0, 1) ** 1.4
    dyn *= end_fade
    mix = (pad * 1.0 + bass * 1.0 + arp * 1.0 + bells * 1.0 + drums * 1.0 + fx * 1.0) * dyn
    # Gentle stereo widening on arp already panned; keep center clean.
    mix = highpass(mix, 28, 2)
    return mix


def make_sfx():
    sfx = {}

    # Whoosh: crossfading noise bands sweep upward then down, stereo pan.
    dur = 1.15
    n = int(dur * SR)
    t = tsec(n)
    noise = rng.standard_normal(n)
    bands = [bandpass(noise, lo, hi, 1) for lo, hi in ((250, 700), (600, 1500), (1300, 3200), (2800, 7000))]
    u = t / dur
    env = np.sin(np.pi * np.clip(u * 1.05, 0, 1)) ** 1.6
    gain_curve = [np.exp(-((u - c) / 0.26) ** 2) for c in (0.18, 0.42, 0.66, 0.86)]
    sweep = sum(b * g for b, g in zip(bands, gain_curve))
    sig = sweep * env
    pan = np.clip(u * 2 - 1, -1, 1) * 0.65
    L = sig * np.cos((pan + 1) * np.pi / 4)
    R = sig * np.sin((pan + 1) * np.pi / 4)
    sfx["whoosh"] = np.stack([L, R]) / (np.max(np.abs(sig)) + 1e-9) * 0.85

    # Impact: warm sub drop with thump tail.
    dur = 1.9
    n = int(dur * SR)
    t = tsec(n)
    f = 34 + 62 * np.exp(-t * 9.0)
    ph = 2 * np.pi * np.cumsum(f) / SR
    sub = np.sin(ph) * np.exp(-t * 3.2) * np.minimum(1.0, t / 0.004)
    thump = lowpass(rng.standard_normal(n), 240, 2) * np.exp(-t * 22.0) * 0.55
    sig = sub + thump
    wet = reverb(sig, wet=0.22)
    out = np.stack([sig, sig]) + wet
    sfx["impact"] = out / (np.max(np.abs(out)) + 1e-9) * 0.9

    # Click: short clean pop.
    dur = 0.12
    n = int(dur * SR)
    t = tsec(n)
    sig = np.sin(2 * np.pi * 1700 * t) * np.exp(-t * 55) + 0.35 * rng.standard_normal(n) * np.exp(-t * 220)
    sig *= np.minimum(1.0, t / 0.0015)
    sfx["click"] = np.stack([sig, sig]) / (np.max(np.abs(sig)) + 1e-9) * 0.7

    # Chime: bright four-note bell sparkle.
    dur = 2.2
    n = int(dur * SR)
    out = np.zeros((2, n))
    for i, m in enumerate([84, 88, 91, 96]):
        b = bell(midi(m), 1.6)
        i0 = int(i * 0.085 * SR)
        k = min(len(b), n - i0)
        pan = -0.4 + 0.27 * i
        out[0, i0:i0 + k] += b[:k] * np.cos((pan + 1) * np.pi / 4)
        out[1, i0:i0 + k] += b[:k] * np.sin((pan + 1) * np.pi / 4)
    out += reverb(out, wet=0.4)
    sfx["chime"] = out / (np.max(np.abs(out)) + 1e-9) * 0.82

    # Riser: airy upward swell.
    dur = 1.4
    n = int(dur * SR)
    t = tsec(n)
    noise = rng.standard_normal(n)
    sig = highpass(noise, 700, 1) * (t / dur) ** 2.4
    f = 220 * 2 ** (2.4 * t / dur)
    sig += 0.28 * np.sin(2 * np.pi * np.cumsum(f) / SR) * (t / dur) ** 2.0
    sfx["riser"] = np.stack([sig, sig]) / (np.max(np.abs(sig)) + 1e-9) * 0.7
    return sfx


def write_wav(name, data):
    path = OUT / name
    if data.ndim == 2:
        arr = data.T  # (n, 2)
    else:
        arr = data
    arr = np.clip(arr, -0.999, 0.999)
    wavfile.write(path, SR, (arr * 32767.0).astype(np.int16))
    return path


def load_voice():
    mp3 = OUT / "voiceover.mp3"
    wav = OUT / "voice48.wav"
    subprocess.run([
        "ffmpeg", "-y", "-v", "error", "-i", str(mp3),
        "-ar", str(SR), "-ac", "2", "-c:a", "pcm_s16le", str(wav)
    ], check=True)
    sr, data = wavfile.read(wav)
    data = data.astype(np.float64) / 32768.0
    if data.ndim == 1:
        data = np.stack([data, data], axis=1)
    if data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)
    return data.T  # channels x samples


def load_existing_music():
    sr, data = wavfile.read(OUT / "music.wav")
    data = data.astype(np.float64) / 32768.0
    if data.ndim == 1:
        data = np.stack([data, data])
    data = data.T
    data = data[:, :N]
    if data.shape[1] < N:
        data = np.pad(data, ((0, 0), (0, N - data.shape[1])))
    return data / 0.9


def load_existing_sfx():
    out = {}
    for k in ("whoosh", "impact", "click", "chime", "riser"):
        sr, data = wavfile.read(OUT / f"{k}.wav")
        data = data.astype(np.float64) / 32768.0
        out[k] = data.T
    return out


def main():
    import sys
    reuse = "--reuse" in sys.argv and all(
        (OUT / f).exists() for f in ("music.wav", "whoosh.wav", "impact.wav", "click.wav", "chime.wav", "riser.wav")
    )
    if reuse:
        print("Reuse music and sfx...", flush=True)
        music = load_existing_music()
        sfx = load_existing_sfx()
    else:
        print("Synth music...", flush=True)
        music = build_music()
        # normalise music peak
        music = music / (np.max(np.abs(music)) + 1e-9)
        write_wav("music.wav", music * 0.9)

        print("Synth sfx...", flush=True)
        sfx = make_sfx()
        for k, v in sfx.items():
            write_wav(f"{k}.wav", v)
    print("Mix...", flush=True)
    import time as _time
    _t0 = _time.time()
    voice = load_voice()
    print("loaded voice", round(_time.time()-_t0, 2), flush=True); _t0=_time.time()
    voice = voice[:, :N]
    if voice.shape[1] < N:
        voice = np.pad(voice, ((0, 0), (0, N - voice.shape[1])))
    # normalize voice RMS and peak for a strong clear read
    v_rms = np.sqrt(np.mean(voice ** 2) + 1e-12)
    voice = voice * (0.115 / v_rms)
    if np.max(np.abs(voice)) > 0.94:
        voice *= 0.94 / np.max(np.abs(voice))

    # Voice activity envelope for gentle ducking.
    mono = np.mean(np.abs(voice), axis=0)
    def box_smooth(x, width):
        width = max(1, int(width))
        cs = np.concatenate(([0.0], np.cumsum(x, dtype=np.float64)))
        half = width // 2
        idx = np.arange(len(x))
        lo = np.clip(idx - half, 0, len(x))
        hi = np.clip(idx + half + 1, 0, len(x))
        return (cs[hi] - cs[lo]) / np.maximum(1, hi - lo)

    win = max(1, int(0.12 * SR))
    env = box_smooth(mono, win)
    print("env done", round(_time.time()-_t0, 2), flush=True); _t0=_time.time()
    env = np.clip(env / (np.percentile(env, 92) + 1e-9), 0, 1)
    duck = 1.0 - 0.42 * env
    # smooth duck transitions with a fast running mean
    duck = box_smooth(duck, max(1, int(0.09 * SR)))
    print("duck done", round(_time.time()-_t0, 2), flush=True); _t0=_time.time()
    music_mix = music * (0.37 * duck)
    print("music mix done", round(_time.time()-_t0, 2), flush=True); _t0=_time.time()

    sfx_mix = np.zeros((2, N))
    # Transition whooshes at scene cuts.
    for ts in TRANSITIONS:
        add(sfx_mix, max(0.0, ts - 0.52), sfx["whoosh"], gain=0.36, pan=0.0)
    # Soft click cues on UI card entrances.
    for ts in (4.45, 8.28, 10.20, 15.86, 16.56, 17.52, 18.10, 19.20, 21.28, 22.88, 24.20):
        add(sfx_mix, ts, sfx["click"], gain=0.28)
    # Impacts on opening and big scene hits.
    for ts, gain in ((0.05, 0.52), (31.48, 0.60), (34.72, 0.34)):
        add(sfx_mix, ts, sfx["impact"], gain=gain)
    # Risers before final scenes.
    for ts, gain in ((3.25, 0.26), (21.6, 0.18), (28.0, 0.24), (30.45, 0.28), (36.1, 0.16)):
        add(sfx_mix, ts, sfx["riser"], gain=gain)
    # Chimes on success moments and outro.
    for ts, gain in ((22.85, 0.32), (36.75, 0.30), (38.25, 0.24)):
        add(sfx_mix, ts, sfx["chime"], gain=gain)

    print("sfx done", round(_time.time()-_t0, 2), flush=True); _t0=_time.time()
    mix = voice + music_mix + sfx_mix
    print("sum done", round(_time.time()-_t0, 2), flush=True); _t0=_time.time()
    # gentle glue and peak safety
    mix = np.tanh(mix * 1.06) / 1.06
    print("tanh done", round(_time.time()-_t0, 2), flush=True); _t0=_time.time()
    peak = np.max(np.abs(mix)) + 1e-9
    if peak > 0.95:
        mix *= 0.95 / peak
    # fade the very end
    t = tsec(N)
    mix *= np.clip((DUR - t) / 0.8, 0, 1)[None, :]
    write_wav("mix.wav", mix)
    print("write done", round(_time.time()-_t0, 2), flush=True)
    print("Wrote mix.wav", mix.shape, "peak", float(np.max(np.abs(mix))))


if __name__ == "__main__":
    main()
