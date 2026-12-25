# Rift Prism Engine
# Copyright (c) 2026 Yokai Nine-tailed fox
# Licensed under the MIT License. See LICENSE for details.

import math
import os
import shutil
import subprocess
import wave
import numpy as np

try:
    import pygame
except ImportError:
    pygame = None

from config import SOUNDS_DIR, GRAPHICS_SETTINGS, RUNTIME_STATE


def _find_ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _write_wav(path, samples_f32, sr=44100):
    pcm = np.clip(samples_f32 * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def _convert_wav_to_ogg(ffmpeg_exe, wav_path, ogg_path):
    try:
        res = subprocess.run(
            [ffmpeg_exe, "-y", "-loglevel", "error", "-i", wav_path, "-c:a", "libvorbis", "-q:a", "4", ogg_path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
        )
        return res.returncode == 0 and os.path.exists(ogg_path)
    except Exception:
        return False


def _synth_default_sounds():
    sr = 44100
    rng = np.random.default_rng(42)

    def env(n, attack=0.005, decay=0.05):
        t = np.linspace(0.0, n / sr, n, dtype=np.float32)
        a = np.minimum(1.0, t / max(1e-4, attack))
        d = np.exp(-t / max(1e-4, decay))
        return a * d

    def chirp(dur, f0, f1, amp=0.30, noise=0.0):
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, dtype=np.float32)
        freq = np.linspace(f0, f1, n, dtype=np.float32)
        phase = 2.0 * np.pi * np.cumsum(freq) / sr
        sig = np.sin(phase)
        if noise > 0.0:
            sig = sig * (1.0 - noise) + rng.normal(0.0, 0.5, n).astype(np.float32) * noise
        return sig * env(n, attack=0.003, decay=dur * 0.42) * amp

    n_st = int(sr * 0.065)
    st_n = rng.normal(0.0, 0.4, n_st).astype(np.float32)
    for _ in range(3):
        st_n = np.convolve(st_n, [0.25, 0.5, 0.25], mode="same")
    step_s = (st_n + np.sin(2.0 * np.pi * np.linspace(95, 55, n_st) * np.linspace(0, 0.065, n_st)) * 0.5) * env(n_st, 0.004, 0.025) * 0.25

    n_br = int(sr * 0.19)
    br_n = rng.normal(0.0, 0.7, n_br).astype(np.float32)
    br_thump = np.sin(2.0 * np.pi * np.cumsum(np.linspace(180, 55, n_br)) / sr)
    break_s = (br_n * 0.65 + br_thump * 0.45) * env(n_br, 0.002, 0.075) * 0.34

    w1 = chirp(0.045, 760, 920, amp=0.22)
    w2 = chirp(0.055, 1020, 1180, amp=0.22)
    wrench_s = np.concatenate([w1, np.zeros(int(sr * 0.015), dtype=np.float32), w2])

    return {
        "step": step_s,
        "jump": chirp(0.11, 180, 340, amp=0.22),
        "land": chirp(0.10, 115, 52, amp=0.28, noise=0.25),
        "shoot": chirp(0.12, 640, 185, amp=0.26, noise=0.10),
        "hit": chirp(0.06, 330, 130, amp=0.24, noise=0.35),
        "break": break_s,
        "place": chirp(0.08, 230, 125, amp=0.26, noise=0.15),
        "wrench": wrench_s,
        "pickup": chirp(0.11, 520, 920, amp=0.22),
        "hurt": chirp(0.17, 150, 62, amp=0.36, noise=0.30),
        "ui_click": chirp(0.035, 620, 480, amp=0.16),
    }


class AudioManager:
    NUM_CHANNELS = 20

    def __init__(self, sounds_dir=SOUNDS_DIR):
        self.sounds_dir = sounds_dir
        self.ready = False
        self.sounds = {}
        self.ffmpeg = _find_ffmpeg()
        self._init_mixer()
        self._ensure_default_sounds()
        self.reload()

    def _init_mixer(self):
        if pygame is None:
            RUNTIME_STATE["audio_status"] = "Звук отключён (нет pygame)"
            return
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=512)
            pygame.mixer.set_num_channels(self.NUM_CHANNELS)
            self.ready = True
            ff_tag = " + FFmpeg/OGG" if self.ffmpeg else " (OGG/WAV)"
            RUNTIME_STATE["audio_status"] = f"Звук: {self.NUM_CHANNELS} кан.{ff_tag}"
        except Exception as exc:
            self.ready = False
            RUNTIME_STATE["audio_status"] = f"Звук недоступен: {exc}"

    def _ensure_default_sounds(self):
        os.makedirs(self.sounds_dir, exist_ok=True)
        defaults = _synth_default_sounds()
        for name, samples in defaults.items():
            ogg_path = os.path.join(self.sounds_dir, f"{name}.ogg")
            wav_path = os.path.join(self.sounds_dir, f"{name}.wav")
            if os.path.exists(ogg_path) or os.path.exists(wav_path):
                continue
            try:
                _write_wav(wav_path, samples)
                if self.ffmpeg and _convert_wav_to_ogg(self.ffmpeg, wav_path, ogg_path):
                    try:
                        os.remove(wav_path)
                    except Exception:
                        pass
            except Exception:
                pass

    def convert_custom_to_ogg(self):
        """Конвертирует сторонние .mp3/.wav/.flac в .ogg (Vorbis), если доступен ffmpeg."""
        if not self.ffmpeg or not os.path.isdir(self.sounds_dir):
            return 0
        count = 0
        for fname in os.listdir(self.sounds_dir):
            base, ext = os.path.splitext(fname)
            if ext.lower() in (".wav", ".mp3", ".flac", ".m4a"):
                src = os.path.join(self.sounds_dir, fname)
                dst = os.path.join(self.sounds_dir, f"{base}.ogg")
                if not os.path.exists(dst) and _convert_wav_to_ogg(self.ffmpeg, src, dst):
                    count += 1
        return count

    def reload(self):
        self.sounds = {}
        if not self.ready:
            self._init_mixer()
        if not self.ready or not os.path.isdir(self.sounds_dir):
            return
        self.convert_custom_to_ogg()
        for ext_pass in (".wav", ".ogg"):
            for fname in sorted(os.listdir(self.sounds_dir)):
                base, ext = os.path.splitext(fname)
                if ext.lower() != ext_pass:
                    continue
                fpath = os.path.join(self.sounds_dir, fname)
                try:
                    self.sounds[base] = pygame.mixer.Sound(fpath)
                except Exception:
                    pass

    def play(self, name, pos=None, listener_pos=None, listener_yaw=0.0, volume=1.0, max_dist=28.0, pitch_jitter=False):
        if not self.ready or not GRAPHICS_SETTINGS.get("sound_enabled", True):
            return False
        snd = self.sounds.get(name)
        if snd is None:
            return False
        master = float(GRAPHICS_SETTINGS.get("master_volume", 0.7))
        vol = max(0.0, min(1.0, float(volume) * master))
        if vol <= 0.01:
            return False

        pan = 0.0
        if pos is not None and listener_pos is not None:
            dx = float(pos[0]) - float(listener_pos[0])
            dy = float(pos[1]) - float(listener_pos[1])
            dz = (float(pos[2]) - float(listener_pos[2])) if len(pos) > 2 and len(listener_pos) > 2 else 0.0
            dist = math.sqrt(dx * dx + dy * dy + dz * dz)
            if dist >= max_dist:
                return False
            atten = (1.0 - dist / max_dist) ** 1.6
            vol *= atten
            if vol <= 0.01:
                return False
            rx, ry = -math.sin(listener_yaw), math.cos(listener_yaw)
            pan = max(-1.0, min(1.0, (dx * rx + dy * ry) / max(1.0, dist)))

        ch = pygame.mixer.find_channel(True)
        if ch is None:
            return False
        angle = (pan + 1.0) * 0.25 * math.pi
        vol_l = vol * math.cos(angle) * 1.4142
        vol_r = vol * math.sin(angle) * 1.4142
        ch.set_volume(min(1.0, vol_l), min(1.0, vol_r))
        ch.play(snd)
        return True


_GLOBAL_AUDIO = None


def get_audio_manager():
    global _GLOBAL_AUDIO
    if _GLOBAL_AUDIO is None:
        _GLOBAL_AUDIO = AudioManager()
    return _GLOBAL_AUDIO