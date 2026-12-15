# Naruto Shinobi Hand Sign & Jutsu Studio

A real-time Python desktop application that recognizes Naruto hand seals (`印`) via webcam using MediaPipe HandLandmarker and triggers 60 FPS particle Jutsu animations with synthesized sound effects.

## Features

- **All 12 Shinobi Hand Seals**: Rat (`子`), Ox (`丑`), Tiger (`寅`), Hare (`卯`), Dragon (`辰`), Snake (`巳`), Horse (`午`), Ram (`未`), Monkey (`申`), Bird (`酉`), Dog (`戌`), and Boar (`亥`).
- **Two Modes**:
  - **Combo Mode (`M`)**: Chain hand seals in order to unleash 15 iconic Jutsus (*Shadow Clone*, *Chidori*, *Lightning Blade*, *Water Dragon*, *Rasengan*, *Rasenshuriken*, *Amaterasu*, *Wood Style: Deep Forest*, *Eight Gates Release*, *Flying Raijin*, *Tsukuyomi*, *Reaper Death Seal*, *Earth Style: Mud Wall*, *Summoning Jutsu*, *Fireball Jutsu*).
  - **Instant Sign Mode (`M`)**: Every individual hand seal immediately triggers its elemental animation.
- **Custom Calibration (`C`)**: Record 25 landmark samples per seal from your own hands/camera for personalized ~99% k-NN recognition (`data/custom_signs.json`).
- **Built-in Sign Pad & Hotkeys (`1-9`, `0`, `-`, `=`)**: Test seals, combos, and animations even without a webcam.
- **Procedural Audio (`S`)**: Synthesized seal chimes, fire roars, lightning crackles, water surges, and summoning gongs.

## Running

```powershell
.\.venv\Scripts\python.exe main.py
```

Optional flags:
- `--no-camera` — launch with webcam disabled (Sign Pad / keyboard mode)
- `--mute` — launch with sound effects muted
