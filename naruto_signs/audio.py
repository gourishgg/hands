"""Procedural sound synthesizer for Naruto hand seals and Jutsu effects."""

from typing import Dict
import numpy as np
import pygame


class SoundEngine:
    """Generates and plays crisp procedural audio without external asset files."""

    SAMPLE_RATE = 22050

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self.muted = False
        self._sounds: Dict[str, pygame.mixer.Sound] = {}
        self._available = False

        if not enabled:
            return
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=self.SAMPLE_RATE, size=-16, channels=2, buffer=512)
            self._build_sounds()
            self._available = True
        except pygame.error:
            self._available = False

    def _to_sound(self, mono: np.ndarray) -> pygame.mixer.Sound:
        clipped = np.clip(mono, -1.0, 1.0)
        pcm = (clipped * 26000.0).astype(np.int16)
        stereo = np.column_stack((pcm, pcm))
        return pygame.sndarray.make_sound(stereo)

    def _time_axis(self, duration: float) -> np.ndarray:
        return np.linspace(0.0, duration, int(self.SAMPLE_RATE * duration), endpoint=False)

    def _build_sounds(self) -> None:
        rng = np.random.default_rng(42)

        # Crisp shinobi seal lock-in chime + subtle percussive snap
        t = self._time_axis(0.22)
        env = np.exp(-16.0 * t)
        tone = 0.55 * np.sin(2 * np.pi * 660 * t) + 0.35 * np.sin(2 * np.pi * 990 * t)
        snap = 0.35 * rng.normal(0, 1, t.shape) * np.exp(-65.0 * t)
        self._sounds["seal"] = self._to_sound((tone + snap) * env * 0.7)

        # Fireball: deep whoosh + roaring low-passed flame noise
        t = self._time_axis(1.15)
        env = np.sin(np.pi * np.clip(t / 1.15, 0, 1)) ** 0.7 * np.exp(-1.4 * t)
        noise = rng.normal(0, 1, t.shape)
        roar = np.convolve(noise, np.ones(18) / 18.0, mode="same")
        bass = np.sin(2 * np.pi * (95 - 35 * t) * t)
        self._sounds["fire"] = self._to_sound((0.8 * roar + 0.45 * bass) * env * 0.95)

        # Chidori: high-voltage crackling chirps + buzz sweep
        t = self._time_axis(1.0)
        env = np.exp(-1.8 * t)
        crackle = (rng.random(t.shape) > 0.93).astype(np.float32) * rng.normal(0, 1.3, t.shape)
        chirp = np.sin(2 * np.pi * (1400 + 600 * np.sin(2 * np.pi * 18 * t)) * t)
        buzz = 0.4 * np.sign(np.sin(2 * np.pi * 190 * t))
        self._sounds["lightning"] = self._to_sound((0.4 * chirp + 0.35 * buzz + 0.65 * crackle) * env * 0.75)

        # Shadow Clone: ninja smoke pop + airy burst
        t = self._time_axis(0.55)
        pop = np.sin(2 * np.pi * (240 * np.exp(-9 * t)) * t) * np.exp(-12 * t)
        puff = np.convolve(rng.normal(0, 1, t.shape), np.ones(8) / 8.0, mode="same") * np.exp(-7 * t)
        self._sounds["smoke"] = self._to_sound((0.6 * pop + 0.7 * puff) * 0.85)

        # Water Dragon: sweeping rushing wave
        t = self._time_axis(1.1)
        env = np.sin(np.pi * t / 1.1) ** 0.8
        rush = np.convolve(rng.normal(0, 1, t.shape), np.ones(12) / 12.0, mode="same")
        mod = 0.5 + 0.5 * np.sin(2 * np.pi * 4.5 * t)
        self._sounds["water"] = self._to_sound(rush * (0.45 + 0.55 * mod) * env * 0.9)

        # Earth Wall: heavy sub-bass rumble + stone impact
        t = self._time_axis(0.95)
        env = np.exp(-2.2 * t)
        rumble = np.sin(2 * np.pi * 58 * t) + 0.5 * np.sin(2 * np.pi * 87 * t)
        gravel = np.convolve(rng.normal(0, 1, t.shape), np.ones(14) / 14.0, mode="same")
        self._sounds["earth"] = self._to_sound((0.65 * rumble + 0.55 * gravel) * env * 0.9)

        # Summoning Jutsu: deep shinobi gong + mystic harmonic ring
        t = self._time_axis(1.25)
        env = np.exp(-2.0 * t)
        gong = (
            0.55 * np.sin(2 * np.pi * 165 * t)
            + 0.35 * np.sin(2 * np.pi * 330 * t)
            + 0.25 * np.sin(2 * np.pi * 495 * t)
        )
        slam = rng.normal(0, 1, t.shape) * np.exp(-40 * t) * 0.5
        self._sounds["summon"] = self._to_sound((gong + slam) * env * 0.85)

        # Rasengan: spiraling rising chakra hum
        t = self._time_axis(1.0)
        env = np.sin(np.pi * t / 1.0) ** 0.65
        freq = 320 + 280 * t + 35 * np.sin(2 * np.pi * 14 * t)
        phase = np.cumsum(2 * np.pi * freq / self.SAMPLE_RATE)
        hum = 0.55 * np.sin(phase) + 0.3 * np.sin(2 * phase)
        self._sounds["chakra"] = self._to_sound(hum * env * 0.75)

        # Wind / Rasenshuriken: high-speed slicing gale + shrill turbine whine
        t = self._time_axis(1.15)
        env = np.sin(np.pi * t / 1.15) ** 0.6
        gale = np.convolve(rng.normal(0, 1, t.shape), np.ones(6) / 6.0, mode="same")
        whine = np.sin(2 * np.pi * (620 + 480 * t) * t) * 0.35
        self._sounds["wind"] = self._to_sound((0.7 * gale + whine) * env * 0.85)

        # Amaterasu: ominous dark sub-roar + sizzling black flame
        t = self._time_axis(1.25)
        env = np.sin(np.pi * t / 1.25) ** 0.75
        sub = np.sin(2 * np.pi * 52 * t) * 0.55 + np.sin(2 * np.pi * 78 * t) * 0.35
        sizzle = np.convolve(rng.normal(0, 1, t.shape), np.ones(5) / 5.0, mode="same") * 0.55
        self._sounds["amaterasu"] = self._to_sound((sub + sizzle) * env * 0.9)

        # Eight Gates: heavy heartbeat thump + explosive steam roar
        t = self._time_axis(1.1)
        beat = np.exp(-18 * t) * np.sin(2 * np.pi * 65 * t) + np.exp(-18 * np.maximum(0, t - 0.22)) * np.sin(2 * np.pi * 65 * t)
        steam = np.convolve(rng.normal(0, 1, t.shape), np.ones(10) / 10.0, mode="same") * np.exp(-1.9 * t)
        self._sounds["gates"] = self._to_sound((0.8 * beat + 0.65 * steam) * 0.9)

        # Flying Raijin: crisp teleportation snap + golden chime
        t = self._time_axis(0.65)
        snap = rng.normal(0, 1, t.shape) * np.exp(-32 * t) * 0.6
        chime = (np.sin(2 * np.pi * 1175 * t) + 0.5 * np.sin(2 * np.pi * 1760 * t)) * np.exp(-5.5 * t)
        self._sounds["flash"] = self._to_sound((snap + 0.6 * chime) * 0.85)

        # Tsukuyomi / Genjutsu: eerie detuned harmonic warble
        t = self._time_axis(1.3)
        env = np.sin(np.pi * t / 1.3) ** 0.7
        lfo = 1.0 + 0.02 * np.sin(2 * np.pi * 7 * t)
        tone = 0.5 * np.sin(2 * np.pi * 220 * lfo * t) + 0.4 * np.sin(2 * np.pi * 311 * t)
        self._sounds["genjutsu"] = self._to_sound(tone * env * 0.75)

    def play(self, name: str) -> None:
        if not self._available or self.muted:
            return
        snd = self._sounds.get(name)
        if snd is not None:
            snd.play()

    def toggle_mute(self) -> bool:
        self.muted = not self.muted
        return self.muted
