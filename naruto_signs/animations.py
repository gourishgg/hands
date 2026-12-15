"""60 FPS Pygame particle and shader-style Jutsu animation engine."""

from dataclasses import dataclass, field
import math
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import pygame


@dataclass
class Particle:
    """Single animated particle with velocity, drag, and alpha fade."""

    x: float
    y: float
    vx: float
    vy: float
    life: float
    max_life: float
    size: float
    color: Tuple[int, int, int]
    kind: str = "circle"
    drag: float = 0.96
    gravity: float = 0.0
    additive: bool = True

    @property
    def progress(self) -> float:
        return max(0.0, min(1.0, 1.0 - (self.life / max(self.max_life, 1e-4))))


@dataclass
class ActiveEffect:
    """A running Jutsu or seal-lock animation sequence."""

    kind: str
    title: str
    kanji: str
    color: Tuple[int, int, int]
    anchor: Tuple[float, float]  # normalized (0..1, 0..1) within stage
    elapsed: float = 0.0
    duration: float = 2.4
    particles: List[Particle] = field(default_factory=list)
    shake_strength: float = 0.0


class AnimationEngine:
    """Updates and renders Naruto Jutsu animations and chakra auras onto a Pygame surface."""

    def __init__(self, rng_seed: int = 1234) -> None:
        self._rng = random.Random(rng_seed)
        self.effects: List[ActiveEffect] = []
        self.aura_particles: List[Particle] = []
        self._aura_accum = 0.0
        self._glow_cache: Dict[Tuple[Tuple[int, int, int], int], pygame.Surface] = {}

    def _get_glow_sprite(self, color: Tuple[int, int, int], radius: int) -> pygame.Surface:
        """Return a cached soft radial falloff RGBA sprite for additive bloom."""
        q_rad = max(8, ((radius + 3) // 4) * 4)
        key = (color, q_rad)
        cached = self._glow_cache.get(key)
        if cached is not None:
            return cached

        size = q_rad * 2 + 1
        coords = np.linspace(-1.0, 1.0, size, dtype=np.float32)
        xx, yy = np.meshgrid(coords, coords)
        dist = np.sqrt(xx * xx + yy * yy)
        falloff = np.clip(1.0 - dist, 0.0, 1.0) ** 2.2

        rgba = np.zeros((size, size, 4), dtype=np.uint8)
        rgba[..., 0] = color[0]
        rgba[..., 1] = color[1]
        rgba[..., 2] = color[2]
        rgba[..., 3] = (falloff * 255.0).astype(np.uint8)

        surf = pygame.image.frombuffer(rgba.tobytes(), (size, size), "RGBA").convert_alpha()
        if len(self._glow_cache) > 160:
            self._glow_cache.clear()
        self._glow_cache[key] = surf
        return surf

    def _blit_glow(
        self,
        target: pygame.Surface,
        color: Tuple[int, int, int],
        cx: int,
        cy: int,
        radius: int,
        alpha: int = 200,
    ) -> None:
        if radius <= 2 or alpha <= 2:
            return
        sprite = self._get_glow_sprite(color, radius)
        if sprite.get_width() != radius * 2 + 1:
            sprite = pygame.transform.smoothscale(sprite, (radius * 2 + 1, radius * 2 + 1))
        else:
            sprite = sprite.copy()
        sprite.set_alpha(max(0, min(255, alpha)))
        target.blit(sprite, (cx - radius, cy - radius))

    def trigger_seal_pulse(
        self,
        kanji: str,
        name: str,
        color: Tuple[int, int, int],
        anchor: Tuple[float, float] = (0.5, 0.52),
    ) -> None:
        """Spawn a crisp seal-lock chakra ring and spark burst."""
        eff = ActiveEffect(
            kind="seal_pulse",
            title=name,
            kanji=kanji,
            color=color,
            anchor=anchor,
            duration=0.75,
            shake_strength=2.0,
        )
        for _ in range(18):
            ang = self._rng.uniform(0, math.tau)
            spd = self._rng.uniform(90, 260)
            eff.particles.append(
                Particle(
                    x=0.0,
                    y=0.0,
                    vx=math.cos(ang) * spd,
                    vy=math.sin(ang) * spd,
                    life=self._rng.uniform(0.35, 0.65),
                    max_life=0.65,
                    size=self._rng.uniform(3, 6),
                    color=color,
                    drag=0.92,
                )
            )
        self.effects.append(eff)

    def trigger_jutsu(
        self,
        animation_kind: str,
        title: str,
        kanji: str,
        color: Tuple[int, int, int],
        anchor: Tuple[float, float] = (0.5, 0.55),
    ) -> None:
        """Launch a full Jutsu animation sequence."""
        durations = {
            "fireball": 2.6,
            "chidori": 2.3,
            "shadow_clone": 2.4,
            "water_dragon": 2.7,
            "earth_wall": 2.6,
            "summoning": 2.8,
            "rasengan": 2.4,
            "raikiri": 2.3,
            "rasenshuriken": 2.6,
            "amaterasu": 2.8,
            "wood_style": 2.7,
            "eight_gates": 2.6,
            "flying_raijin": 2.1,
            "tsukuyomi": 2.9,
            "reaper_seal": 2.8,
        }
        shakes = {
            "fireball": 9.0,
            "chidori": 7.5,
            "shadow_clone": 4.5,
            "water_dragon": 6.0,
            "earth_wall": 11.0,
            "summoning": 8.0,
            "rasengan": 5.5,
            "raikiri": 9.5,
            "rasenshuriken": 8.5,
            "amaterasu": 6.5,
            "wood_style": 7.5,
            "eight_gates": 12.0,
            "flying_raijin": 6.0,
            "tsukuyomi": 3.5,
            "reaper_seal": 7.0,
        }
        eff = ActiveEffect(
            kind=animation_kind,
            title=title,
            kanji=kanji,
            color=color,
            anchor=anchor,
            duration=durations.get(animation_kind, 2.4),
            shake_strength=shakes.get(animation_kind, 5.0),
        )
        self._seed_initial_particles(eff)
        self.effects.append(eff)

    def _seed_initial_particles(self, eff: ActiveEffect) -> None:
        if eff.kind == "shadow_clone":
            for _ in range(55):
                ang = self._rng.uniform(0, math.tau)
                spd = self._rng.uniform(40, 260)
                shade = self._rng.randint(205, 250)
                eff.particles.append(
                    Particle(
                        x=self._rng.uniform(-40, 40),
                        y=self._rng.uniform(-35, 35),
                        vx=math.cos(ang) * spd,
                        vy=math.sin(ang) * spd - 35,
                        life=self._rng.uniform(0.8, 1.8),
                        max_life=1.8,
                        size=self._rng.uniform(18, 44),
                        color=(shade, shade, min(255, shade + 10)),
                        kind="smoke",
                        drag=0.94,
                        gravity=-12.0,
                        additive=False,
                    )
                )
        elif eff.kind == "earth_wall":
            for _ in range(45):
                eff.particles.append(
                    Particle(
                        x=self._rng.uniform(-240, 240),
                        y=self._rng.uniform(140, 220),
                        vx=self._rng.uniform(-90, 90),
                        vy=self._rng.uniform(-340, -140),
                        life=self._rng.uniform(0.9, 1.9),
                        max_life=1.9,
                        size=self._rng.uniform(5, 13),
                        color=(
                            self._rng.randint(150, 200),
                            self._rng.randint(115, 155),
                            self._rng.randint(70, 105),
                        ),
                        kind="rock",
                        drag=0.985,
                        gravity=420.0,
                        additive=False,
                    )
                )
        elif eff.kind == "summoning":
            for _ in range(48):
                ang = self._rng.uniform(0, math.tau)
                spd = self._rng.uniform(120, 340)
                eff.particles.append(
                    Particle(
                        x=0.0,
                        y=0.0,
                        vx=math.cos(ang) * spd,
                        vy=math.sin(ang) * spd,
                        life=self._rng.uniform(0.7, 1.6),
                        max_life=1.6,
                        size=self._rng.uniform(4, 9),
                        color=(255, 90, 135),
                        drag=0.94,
                    )
                )
        elif eff.kind == "flying_raijin":
            for _ in range(52):
                ang = self._rng.uniform(0, math.tau)
                spd = self._rng.uniform(180, 480)
                eff.particles.append(
                    Particle(
                        x=0.0,
                        y=0.0,
                        vx=math.cos(ang) * spd,
                        vy=math.sin(ang) * spd,
                        life=self._rng.uniform(0.4, 1.1),
                        max_life=1.1,
                        size=self._rng.uniform(3, 8),
                        color=self._rng.choice(((255, 220, 80), (255, 245, 175), (255, 175, 45))),
                        drag=0.93,
                    )
                )
        elif eff.kind == "wood_style":
            for _ in range(40):
                eff.particles.append(
                    Particle(
                        x=self._rng.uniform(-220, 220),
                        y=self._rng.uniform(-60, 120),
                        vx=self._rng.uniform(-45, 45),
                        vy=self._rng.uniform(-90, -25),
                        life=self._rng.uniform(1.1, 2.2),
                        max_life=2.2,
                        size=self._rng.uniform(4, 9),
                        color=self._rng.choice(((85, 225, 125), (145, 245, 155), (65, 180, 95))),
                        drag=0.98,
                        gravity=18.0,
                    )
                )

    def emit_hand_aura(
        self,
        dt: float,
        anchor: Optional[Tuple[float, float]],
        color: Tuple[int, int, int],
        intensity: float = 0.5,
    ) -> None:
        """Emit subtle rising chakra wisps around detected hands."""
        if anchor is None:
            return
        self._aura_accum += dt * (14.0 + 26.0 * intensity)
        while self._aura_accum >= 1.0:
            self._aura_accum -= 1.0
            self.aura_particles.append(
                Particle(
                    x=anchor[0] + self._rng.uniform(-0.07, 0.07),
                    y=anchor[1] + self._rng.uniform(-0.05, 0.05),
                    vx=self._rng.uniform(-0.04, 0.04),
                    vy=self._rng.uniform(-0.18, -0.06),
                    life=self._rng.uniform(0.45, 0.85),
                    max_life=0.85,
                    size=self._rng.uniform(3.0, 6.5),
                    color=color,
                    drag=0.98,
                )
            )

    def update(self, dt: float) -> Tuple[int, int]:
        """Advance all active animations and return `(shake_dx, shake_dy)`."""
        dt = min(max(dt, 0.0), 0.05)

        # Update normalized hand-aura particles
        alive_aura: List[Particle] = []
        for p in self.aura_particles:
            p.life -= dt
            if p.life > 0:
                p.x += p.vx * dt
                p.y += p.vy * dt
                alive_aura.append(p)
        self.aura_particles = alive_aura

        shake_x = 0.0
        shake_y = 0.0
        alive_effects: List[ActiveEffect] = []
        for eff in self.effects:
            eff.elapsed += dt
            if eff.elapsed >= eff.duration:
                continue

            self._spawn_continuous_particles(eff, dt)
            alive_parts: List[Particle] = []
            for p in eff.particles:
                p.life -= dt
                if p.life <= 0:
                    continue
                damp = p.drag ** (dt * 60.0)
                p.vx *= damp
                p.vy = p.vy * damp + p.gravity * dt
                p.x += p.vx * dt
                p.y += p.vy * dt
                alive_parts.append(p)
            eff.particles = alive_parts

            # Decay screen shake over the first 0.7s
            if eff.elapsed < 0.7 and eff.shake_strength > 0:
                decay = 1.0 - (eff.elapsed / 0.7)
                amp = eff.shake_strength * decay * decay
                shake_x += self._rng.uniform(-amp, amp)
                shake_y += self._rng.uniform(-amp, amp)

            alive_effects.append(eff)

        self.effects = alive_effects
        return int(round(shake_x)), int(round(shake_y))

    def _spawn_continuous_particles(self, eff: ActiveEffect, dt: float) -> None:
        progress = eff.elapsed / max(eff.duration, 1e-4)
        if progress > 0.82:
            return

        if eff.kind == "fireball":
            count = int(6 + 18 * math.sin(math.pi * min(1.0, progress / 0.82)))
            for _ in range(max(2, count // 2)):
                ang = self._rng.uniform(0, math.tau)
                spd = self._rng.uniform(70, 290)
                palette = ((255, 95, 25), (255, 165, 45), (255, 230, 120))
                eff.particles.append(
                    Particle(
                        x=self._rng.uniform(-16, 16),
                        y=self._rng.uniform(-16, 16),
                        vx=math.cos(ang) * spd,
                        vy=math.sin(ang) * spd - 65,
                        life=self._rng.uniform(0.35, 0.85),
                        max_life=0.85,
                        size=self._rng.uniform(7, 20),
                        color=self._rng.choice(palette),
                        drag=0.95,
                        gravity=-90.0,
                    )
                )
        elif eff.kind == "chidori":
            for _ in range(4):
                ang = self._rng.uniform(0, math.tau)
                spd = self._rng.uniform(180, 460)
                eff.particles.append(
                    Particle(
                        x=0.0,
                        y=0.0,
                        vx=math.cos(ang) * spd,
                        vy=math.sin(ang) * spd,
                        life=self._rng.uniform(0.18, 0.42),
                        max_life=0.42,
                        size=self._rng.uniform(2.5, 5.5),
                        color=self._rng.choice(((110, 235, 255), (210, 250, 255), (90, 175, 255))),
                        drag=0.91,
                    )
                )
        elif eff.kind == "water_dragon":
            for _ in range(5):
                t = eff.elapsed * 5.0
                sx = math.cos(t) * 140
                sy = math.sin(t * 1.4) * 70
                eff.particles.append(
                    Particle(
                        x=sx + self._rng.uniform(-22, 22),
                        y=sy + self._rng.uniform(-22, 22),
                        vx=self._rng.uniform(-75, 75),
                        vy=self._rng.uniform(-90, 60),
                        life=self._rng.uniform(0.45, 0.95),
                        max_life=0.95,
                        size=self._rng.uniform(5, 14),
                        color=self._rng.choice(((55, 165, 255), (120, 225, 255), (205, 245, 255))),
                        drag=0.96,
                        gravity=110.0,
                    )
                )
        elif eff.kind == "rasengan":
            for _ in range(5):
                ang = eff.elapsed * 10.0 + self._rng.uniform(0, math.tau)
                rad = self._rng.uniform(20, 78)
                tang = ang + math.pi * 0.5
                eff.particles.append(
                    Particle(
                        x=math.cos(ang) * rad,
                        y=math.sin(ang) * rad,
                        vx=math.cos(tang) * 160,
                        vy=math.sin(tang) * 160,
                        life=self._rng.uniform(0.25, 0.55),
                        max_life=0.55,
                        size=self._rng.uniform(3, 7),
                        color=self._rng.choice(((95, 215, 255), (180, 245, 255), (255, 255, 255))),
                        drag=0.93,
                    )
                )
        elif eff.kind == "raikiri":
            for _ in range(5):
                ang = self._rng.uniform(0, math.tau)
                spd = self._rng.uniform(220, 520)
                eff.particles.append(
                    Particle(
                        x=self._rng.uniform(-25, 25),
                        y=self._rng.uniform(-25, 25),
                        vx=math.cos(ang) * spd,
                        vy=math.sin(ang) * spd,
                        life=self._rng.uniform(0.15, 0.36),
                        max_life=0.36,
                        size=self._rng.uniform(3, 6),
                        color=self._rng.choice(((165, 245, 255), (255, 255, 255), (85, 200, 255))),
                        drag=0.90,
                    )
                )
        elif eff.kind == "rasenshuriken":
            for _ in range(6):
                ang = eff.elapsed * 16.0 + self._rng.uniform(0, math.tau)
                rad = self._rng.uniform(35, 135)
                tang = ang + math.pi * 0.5
                eff.particles.append(
                    Particle(
                        x=math.cos(ang) * rad,
                        y=math.sin(ang) * rad,
                        vx=math.cos(tang) * 230,
                        vy=math.sin(tang) * 230,
                        life=self._rng.uniform(0.22, 0.48),
                        max_life=0.48,
                        size=self._rng.uniform(3, 6),
                        color=self._rng.choice(((140, 255, 245), (220, 255, 255), (85, 225, 235))),
                        drag=0.94,
                    )
                )
        elif eff.kind == "amaterasu":
            for _ in range(6):
                eff.particles.append(
                    Particle(
                        x=self._rng.uniform(-110, 110),
                        y=self._rng.uniform(-25, 55),
                        vx=self._rng.uniform(-35, 35),
                        vy=self._rng.uniform(-160, -65),
                        life=self._rng.uniform(0.45, 1.0),
                        max_life=1.0,
                        size=self._rng.uniform(9, 22),
                        color=self._rng.choice(((18, 12, 24), (40, 15, 35), (210, 45, 70))),
                        drag=0.96,
                        gravity=-40.0,
                        additive=False,
                    )
                )
        elif eff.kind == "eight_gates":
            for _ in range(7):
                eff.particles.append(
                    Particle(
                        x=self._rng.uniform(-85, 85),
                        y=self._rng.uniform(80, 160),
                        vx=self._rng.uniform(-55, 55),
                        vy=self._rng.uniform(-340, -170),
                        life=self._rng.uniform(0.4, 0.9),
                        max_life=0.9,
                        size=self._rng.uniform(7, 17),
                        color=self._rng.choice(((255, 75, 75), (255, 145, 90), (110, 255, 165))),
                        drag=0.96,
                        gravity=-80.0,
                    )
                )
        elif eff.kind == "reaper_seal":
            for _ in range(4):
                ang = eff.elapsed * 4.5 + self._rng.uniform(0, math.tau)
                r = self._rng.uniform(70, 170)
                eff.particles.append(
                    Particle(
                        x=math.cos(ang) * r,
                        y=math.sin(ang) * r,
                        vx=-math.cos(ang) * 75,
                        vy=-math.sin(ang) * 75 - 20,
                        life=self._rng.uniform(0.45, 0.9),
                        max_life=0.9,
                        size=self._rng.uniform(4, 9),
                        color=self._rng.choice(((185, 115, 255), (225, 185, 255), (125, 75, 215))),
                        drag=0.96,
                    )
                )

    def render(
        self,
        surface: pygame.Surface,
        stage_rect: pygame.Rect,
        title_font: pygame.font.Font,
        kanji_font: pygame.font.Font,
    ) -> None:
        """Render aura particles, active Jutsus, additive bloom, and Jutsu title banners onto `surface`."""
        overlay = pygame.Surface(stage_rect.size, pygame.SRCALPHA)
        bloom = pygame.Surface(stage_rect.size, pygame.SRCALPHA)
        w, h = stage_rect.size
        s = max(0.75, min(w / 780.0, h / 540.0))

        # 1. Hand aura wisps with luminous bloom
        for p in self.aura_particles:
            fade = p.life / max(p.max_life, 1e-4)
            alpha = int(195 * fade)
            px, py = int(p.x * w), int(p.y * h)
            rad = max(2, int(p.size * s * fade))
            self._blit_glow(bloom, p.color, px, py, rad * 3, alpha // 2)
            pygame.draw.circle(overlay, (*p.color, alpha), (px, py), rad)

        # 2. Active Jutsu effects
        banner_effect: Optional[ActiveEffect] = None
        for eff in self.effects:
            cx = int(eff.anchor[0] * w)
            cy = int(eff.anchor[1] * h)
            t = eff.elapsed / max(eff.duration, 1e-4)

            if eff.kind == "seal_pulse":
                self._draw_seal_pulse(overlay, bloom, cx, cy, t, eff, s)
            else:
                self._draw_anime_impact(overlay, bloom, w, h, cx, cy, t, eff, s)
                banner_effect = eff

            if eff.kind == "fireball":
                self._draw_fireball(overlay, bloom, cx, cy, t, eff, s)
            elif eff.kind == "chidori":
                self._draw_chidori(overlay, bloom, cx, cy, t, eff, s)
            elif eff.kind == "shadow_clone":
                self._draw_shadow_clone(overlay, bloom, w, h, cx, cy, t, eff, s)
            elif eff.kind == "water_dragon":
                self._draw_water_dragon(overlay, bloom, w, h, cx, cy, t, eff, s)
            elif eff.kind == "earth_wall":
                self._draw_earth_wall(overlay, bloom, w, h, t, eff, s)
            elif eff.kind == "summoning":
                self._draw_summoning(overlay, bloom, cx, cy, t, eff, kanji_font, s)
            elif eff.kind == "rasengan":
                self._draw_rasengan(overlay, bloom, cx, cy, t, eff, s)
            elif eff.kind == "raikiri":
                self._draw_raikiri(overlay, bloom, w, h, cx, cy, t, eff, s)
            elif eff.kind == "rasenshuriken":
                self._draw_rasenshuriken(overlay, bloom, cx, cy, t, eff, s)
            elif eff.kind == "amaterasu":
                self._draw_amaterasu(overlay, bloom, cx, cy, t, eff, s)
            elif eff.kind == "wood_style":
                self._draw_wood_style(overlay, bloom, w, h, t, eff, s)
            elif eff.kind == "eight_gates":
                self._draw_eight_gates(overlay, bloom, w, h, cx, cy, t, eff, s)
            elif eff.kind == "flying_raijin":
                self._draw_flying_raijin(overlay, bloom, w, h, cx, cy, t, eff, kanji_font, s)
            elif eff.kind == "tsukuyomi":
                self._draw_tsukuyomi(overlay, bloom, w, h, cx, cy, t, eff, s)
            elif eff.kind == "reaper_seal":
                self._draw_reaper_seal(overlay, bloom, cx, cy, t, eff, kanji_font, s)

            # Render particles belonging to this effect
            for p in eff.particles:
                fade = max(0.0, min(1.0, p.life / max(p.max_life, 1e-4)))
                alpha = int(235 * fade)
                px = int(cx + p.x * s)
                py = int(cy + p.y * s)
                rad = max(1, int(p.size * s * (0.5 + 0.5 * fade)))
                if p.kind == "rock":
                    pts = [
                        (px - rad, py + rad // 2),
                        (px, py - rad),
                        (px + rad, py),
                        (px + rad // 3, py + rad),
                    ]
                    pygame.draw.polygon(overlay, (*p.color, alpha), pts)
                elif p.additive:
                    self._blit_glow(bloom, p.color, px, py, rad * 2 + 4, int(alpha * 0.72))
                    pygame.draw.circle(overlay, (255, 255, 255, int(alpha * 0.55)), (px, py), max(1, rad // 2))
                else:
                    pygame.draw.circle(overlay, (*p.color, alpha), (px, py), rad)

        surface.blit(overlay, stage_rect.topleft)
        surface.blit(bloom, stage_rect.topleft, special_flags=pygame.BLEND_RGBA_ADD)

        # 3. Top banner for the newest major Jutsu
        if banner_effect is not None:
            self._draw_jutsu_banner(surface, stage_rect, banner_effect, title_font, kanji_font)

    def _draw_anime_impact(
        self,
        overlay: pygame.Surface,
        bloom: pygame.Surface,
        w: int,
        h: int,
        cx: int,
        cy: int,
        t: float,
        eff: ActiveEffect,
        s: float,
    ) -> None:
        # Brief opening shockwave + radial anime speed lines
        if t < 0.38:
            st = t / 0.38
            ring_a = int(195 * (1.0 - st))
            r1 = int((35 + 360 * st) * s)
            r2 = int((18 + 250 * st) * s)
            pygame.draw.circle(bloom, (*eff.color, ring_a), (cx, cy), r1, width=max(2, int(4 * s)))
            pygame.draw.circle(overlay, (255, 255, 255, ring_a // 2), (cx, cy), r2, width=2)

            line_a = int(140 * (1.0 - st))
            outer = max(w, h) * 0.82
            inner = max(w, h) * (0.28 + 0.35 * st)
            for i in range(28):
                ang = i * (math.tau / 28.0) + eff.elapsed * 0.4
                x1, y1 = int(cx + math.cos(ang) * inner), int(cy + math.sin(ang) * inner)
                x2, y2 = int(cx + math.cos(ang) * outer), int(cy + math.sin(ang) * outer)
                pygame.draw.line(overlay, (*eff.color, line_a), (x1, y1), (x2, y2), width=2)

    def _draw_seal_pulse(
        self,
        overlay: pygame.Surface,
        bloom: pygame.Surface,
        cx: int,
        cy: int,
        t: float,
        eff: ActiveEffect,
        s: float,
    ) -> None:
        alpha = int(225 * (1.0 - t))
        rad = int((28 + 100 * math.sin(min(1.0, t) * math.pi * 0.5)) * s)
        self._blit_glow(bloom, eff.color, cx, cy, int(rad * 0.9), alpha // 2)
        pygame.draw.circle(overlay, (*eff.color, alpha), (cx, cy), rad, width=max(2, int(3 * s)))
        pygame.draw.circle(overlay, (255, 255, 255, alpha // 2), (cx, cy), max(4, rad // 2), width=2)

    def _draw_fireball(
        self,
        overlay: pygame.Surface,
        bloom: pygame.Surface,
        cx: int,
        cy: int,
        t: float,
        eff: ActiveEffect,
        s: float,
    ) -> None:
        pulse = math.sin(min(1.0, t) * math.pi)
        base_r = int((42 + 160 * pulse + 14 * math.sin(eff.elapsed * 22)) * s)
        self._blit_glow(bloom, (255, 85, 20), cx, cy, int(base_r * 1.9), int(205 * pulse))
        self._blit_glow(bloom, (255, 195, 75), cx, cy, int(base_r * 1.15), int(225 * pulse))

        # Flickering flame corona petals
        petals = []
        for i in range(24):
            ang = i * (math.tau / 24.0) + eff.elapsed * 2.5
            flicker = 1.0 + 0.24 * math.sin(i * 3.1 + eff.elapsed * 19.0)
            r = base_r * flicker
            petals.append((int(cx + math.cos(ang) * r), int(cy + math.sin(ang) * r)))
        if len(petals) >= 3:
            pygame.draw.polygon(overlay, (255, 105, 30, int(175 * pulse)), petals)
        pygame.draw.circle(overlay, (255, 225, 120, int(215 * pulse)), (cx, cy), int(base_r * 0.58))
        pygame.draw.circle(overlay, (255, 252, 230, int(245 * pulse)), (cx, cy), int(base_r * 0.28))

    def _draw_chidori(
        self,
        overlay: pygame.Surface,
        bloom: pygame.Surface,
        cx: int,
        cy: int,
        t: float,
        eff: ActiveEffect,
        s: float,
    ) -> None:
        env = math.sin(min(1.0, t) * math.pi)
        core_r = int((28 + 32 * env + 7 * math.sin(eff.elapsed * 45)) * s)
        self._blit_glow(bloom, (60, 195, 255), cx, cy, int(core_r * 3.4), int(220 * env))
        pygame.draw.circle(overlay, (175, 245, 255, int(220 * env)), (cx, cy), core_r)
        pygame.draw.circle(overlay, (255, 255, 255, int(250 * env)), (cx, cy), max(5, core_r // 2))

        for _ in range(14):
            ang = self._rng.uniform(0, math.tau)
            length = self._rng.uniform(135, 310) * s * (0.5 + 0.6 * env)
            self._draw_lightning_bolt(
                overlay,
                bloom,
                (cx, cy),
                (cx + math.cos(ang) * length, cy + math.sin(ang) * length),
                int(240 * env),
                branches=2,
            )

    def _draw_lightning_bolt(
        self,
        overlay: pygame.Surface,
        bloom: pygame.Surface,
        start: Tuple[float, float],
        end: Tuple[float, float],
        alpha: int,
        branches: int = 1,
    ) -> None:
        segments = 8
        pts: List[Tuple[int, int]] = [(int(start[0]), int(start[1]))]
        dx = end[0] - start[0]
        dy = end[1] - start[1]
        for i in range(1, segments):
            frac = i / segments
            jitter = 28.0 * (1.0 - abs(frac - 0.5))
            px = start[0] + dx * frac + self._rng.uniform(-jitter, jitter)
            py = start[1] + dy * frac + self._rng.uniform(-jitter, jitter)
            pts.append((int(px), int(py)))
        pts.append((int(end[0]), int(end[1])))

        pygame.draw.lines(bloom, (70, 200, 255, max(20, int(alpha * 0.75))), False, pts, width=8)
        pygame.draw.lines(overlay, (240, 252, 255, alpha), False, pts, width=2)

        if branches > 0:
            mid = pts[len(pts) // 2]
            b_ang = math.atan2(dy, dx) + self._rng.choice((-0.65, 0.65))
            b_len = math.hypot(dx, dy) * 0.45
            self._draw_lightning_bolt(
                overlay,
                bloom,
                mid,
                (mid[0] + math.cos(b_ang) * b_len, mid[1] + math.sin(b_ang) * b_len),
                int(alpha * 0.75),
                branches=branches - 1,
            )

    def _draw_shadow_clone(
        self,
        overlay: pygame.Surface,
        bloom: pygame.Surface,
        w: int,
        h: int,
        cx: int,
        cy: int,
        t: float,
        eff: ActiveEffect,
        s: float,
    ) -> None:
        env = math.sin(min(1.0, t) * math.pi)
        offsets = (-245, -125, 125, 245)
        spread = min(1.0, t * 2.1)
        for idx, dx in enumerate(offsets):
            px = int(cx + dx * s * spread)
            py = int(cy + (16 if idx in (0, 3) else -10) * s)
            alpha = int(190 * env)
            self._blit_glow(bloom, (95, 175, 255), px, py, int(85 * s), int(140 * env))
            r_head = int(22 * s)
            pygame.draw.circle(overlay, (215, 235, 255, alpha), (px, py - int(45 * s)), r_head)
            pygame.draw.polygon(
                overlay,
                (195, 225, 255, alpha),
                [
                    (px - int(36 * s), py + int(68 * s)),
                    (px - int(24 * s), py - int(18 * s)),
                    (px + int(24 * s), py - int(18 * s)),
                    (px + int(36 * s), py + int(68 * s)),
                ],
            )
            pygame.draw.line(
                overlay,
                (255, 215, 95, alpha),
                (px - int(19 * s), py - int(51 * s)),
                (px + int(19 * s), py - int(51 * s)),
                max(2, int(4 * s)),
            )

    def _draw_water_dragon(
        self,
        overlay: pygame.Surface,
        bloom: pygame.Surface,
        w: int,
        h: int,
        cx: int,
        cy: int,
        t: float,
        eff: ActiveEffect,
        s: float,
    ) -> None:
        env = math.sin(min(1.0, t) * math.pi)
        for ribbon in range(2):
            pts: List[Tuple[int, int]] = []
            phase = ribbon * math.pi + eff.elapsed * 6.5
            for i in range(46):
                u = i / 45.0
                ang = u * math.tau * 1.45 - phase
                rad = (38 + 215 * u) * s * (0.45 + 0.55 * env)
                px = int(cx + math.cos(ang) * rad)
                py = int(cy + math.sin(ang) * rad * 0.62 - u * 60 * s * env)
                pts.append((px, py))
            if len(pts) >= 2:
                pygame.draw.lines(bloom, (45, 165, 255, int(175 * env)), False, pts, width=max(8, int(22 * s)))
                pygame.draw.lines(overlay, (175, 240, 255, int(230 * env)), False, pts, width=max(3, int(6 * s)))
                # Dragon head with horns & glowing eyes
                hx, hy = pts[-1]
                prev_x, prev_y = pts[-2]
                head_ang = math.atan2(hy - prev_y, hx - prev_x)
                self._blit_glow(bloom, (95, 225, 255), hx, hy, int(48 * s), int(200 * env))
                snout = (int(hx + math.cos(head_ang) * 28 * s), int(hy + math.sin(head_ang) * 28 * s))
                horn_l = (int(hx + math.cos(head_ang + 2.4) * 24 * s), int(hy + math.sin(head_ang + 2.4) * 24 * s))
                horn_r = (int(hx + math.cos(head_ang - 2.4) * 24 * s), int(hy + math.sin(head_ang - 2.4) * 24 * s))
                pygame.draw.polygon(overlay, (190, 245, 255, int(235 * env)), [snout, horn_l, (hx, hy), horn_r])
                pygame.draw.circle(overlay, (255, 255, 255, int(250 * env)), (hx, hy), max(3, int(5 * s)))

    def _draw_earth_wall(
        self,
        overlay: pygame.Surface,
        bloom: pygame.Surface,
        w: int,
        h: int,
        t: float,
        eff: ActiveEffect,
        s: float,
    ) -> None:
        rise = min(1.0, t / 0.30)
        fade = 1.0 if t < 0.72 else max(0.0, (1.0 - t) / 0.28)
        alpha = int(240 * fade)
        pillars = [
            (0.14, 220, 92),
            (0.31, 290, 104),
            (0.50, 340, 122),
            (0.69, 280, 104),
            (0.86, 215, 92),
        ]
        for x_frac, max_h, pw in pillars:
            px = int(w * x_frac)
            cur_h = int(max_h * s * rise)
            pw_s = int(pw * s)
            top_y = h - cur_h
            poly = [
                (px - pw_s // 2, h),
                (px - pw_s // 2 + int(10 * s), top_y + int(24 * s)),
                (px, top_y),
                (px + pw_s // 2 - int(10 * s), top_y + int(20 * s)),
                (px + pw_s // 2, h),
            ]
            pygame.draw.polygon(overlay, (118, 86, 56, alpha), poly)
            pygame.draw.polygon(overlay, (220, 170, 100, alpha), poly, width=max(2, int(3 * s)))
            pygame.draw.line(
                bloom,
                (255, 165, 70, int(195 * fade)),
                (px, top_y + int(20 * s)),
                (px - int(12 * s), h - cur_h // 3),
                width=max(2, int(4 * s)),
            )

    def _draw_summoning(
        self,
        overlay: pygame.Surface,
        bloom: pygame.Surface,
        cx: int,
        cy: int,
        t: float,
        eff: ActiveEffect,
        kanji_font: pygame.font.Font,
        s: float,
    ) -> None:
        grow = min(1.0, t / 0.26)
        fade = 1.0 if t < 0.75 else max(0.0, (1.0 - t) / 0.25)
        alpha = int(235 * fade)
        rad = int(215 * s * grow)
        rot = eff.elapsed * 1.6

        self._blit_glow(bloom, (240, 75, 120), cx, cy, int(rad * 1.25), int(145 * fade))
        pygame.draw.circle(overlay, (255, 95, 130, alpha), (cx, cy), rad, width=max(2, int(4 * s)))
        pygame.draw.circle(overlay, (255, 225, 235, alpha), (cx, cy), int(rad * 0.76), width=2)

        for offset in (0.0, math.pi / 3.0):
            tri = [
                (
                    int(cx + math.cos(rot + offset + i * math.tau / 3.0) * rad * 0.75),
                    int(cy + math.sin(rot + offset + i * math.tau / 3.0) * rad * 0.75),
                )
                for i in range(3)
            ]
            pygame.draw.polygon(overlay, (255, 130, 165, alpha), tri, width=2)

        glyphs = ("子", "丑", "寅", "卯", "辰", "巳", "午", "未", "申", "酉", "戌", "亥")
        for idx, g in enumerate(glyphs):
            ang = -rot * 0.8 + idx * (math.tau / len(glyphs))
            gx = int(cx + math.cos(ang) * rad * 0.88)
            gy = int(cy + math.sin(ang) * rad * 0.88)
            surf = kanji_font.render(g, True, (255, 225, 235))
            surf.set_alpha(alpha)
            overlay.blit(surf, surf.get_rect(center=(gx, gy)))

    def _draw_rasengan(
        self,
        overlay: pygame.Surface,
        bloom: pygame.Surface,
        cx: int,
        cy: int,
        t: float,
        eff: ActiveEffect,
        s: float,
    ) -> None:
        env = math.sin(min(1.0, t) * math.pi)
        rad = int((28 + 75 * env) * s)
        self._blit_glow(bloom, (70, 200, 255), cx, cy, int(rad * 2.1), int(215 * env))
        pygame.draw.circle(overlay, (145, 235, 255, int(215 * env)), (cx, cy), rad)
        pygame.draw.circle(overlay, (245, 252, 255, int(250 * env)), (cx, cy), max(6, int(rad * 0.48)))

        for arm in range(4):
            pts: List[Tuple[int, int]] = []
            base_ang = eff.elapsed * 13.0 + arm * (math.tau / 4.0)
            for i in range(20):
                u = i / 19.0
                ang = base_ang + u * 3.6
                r = rad * (0.2 + 0.98 * u)
                pts.append((int(cx + math.cos(ang) * r), int(cy + math.sin(ang) * r)))
            pygame.draw.lines(bloom, (195, 248, 255, int(225 * env)), False, pts, width=max(2, int(4 * s)))

    def _draw_raikiri(
        self,
        overlay: pygame.Surface,
        bloom: pygame.Surface,
        w: int,
        h: int,
        cx: int,
        cy: int,
        t: float,
        eff: ActiveEffect,
        s: float,
    ) -> None:
        env = math.sin(min(1.0, t) * math.pi)
        slash_prog = min(1.0, t / 0.24)
        sx0, sy0 = int(40 * s), int(h * 0.80)
        sx1 = int(40 * s + (w - 80 * s) * slash_prog)
        sy1 = int(h * 0.80 - (h * 0.60) * slash_prog)
        self._draw_lightning_bolt(overlay, bloom, (sx0, sy0), (sx1, sy1), int(255 * env), branches=2)
        self._draw_chidori(overlay, bloom, cx, cy, t, eff, s)

    def _draw_rasenshuriken(
        self,
        overlay: pygame.Surface,
        bloom: pygame.Surface,
        cx: int,
        cy: int,
        t: float,
        eff: ActiveEffect,
        s: float,
    ) -> None:
        env = math.sin(min(1.0, t) * math.pi)
        blade_r = int((125 + 65 * env) * s)
        spin = eff.elapsed * 18.0
        self._blit_glow(bloom, (110, 255, 240), cx, cy, int(blade_r * 1.3), int(150 * env))
        for i in range(4):
            ang = spin + i * (math.pi * 0.5)
            tip = (int(cx + math.cos(ang) * blade_r), int(cy + math.sin(ang) * blade_r))
            left = (
                int(cx + math.cos(ang - 0.36) * blade_r * 0.44),
                int(cy + math.sin(ang - 0.36) * blade_r * 0.44),
            )
            right = (
                int(cx + math.cos(ang + 0.16) * blade_r * 0.32),
                int(cy + math.sin(ang + 0.16) * blade_r * 0.32),
            )
            pygame.draw.polygon(overlay, (145, 250, 245, int(195 * env)), [(cx, cy), left, tip, right])
            pygame.draw.polygon(bloom, (245, 255, 255, int(235 * env)), [(cx, cy), left, tip, right], width=2)
        pygame.draw.circle(bloom, (175, 255, 250, int(165 * env)), (cx, cy), int(blade_r * 0.94), width=3)
        self._draw_rasengan(overlay, bloom, cx, cy, t, eff, s)

    def _draw_amaterasu(
        self,
        overlay: pygame.Surface,
        bloom: pygame.Surface,
        cx: int,
        cy: int,
        t: float,
        eff: ActiveEffect,
        s: float,
    ) -> None:
        env = math.sin(min(1.0, t) * math.pi)
        rad = int((65 + 105 * env + 10 * math.sin(eff.elapsed * 18)) * s)
        self._blit_glow(bloom, (225, 35, 65), cx, cy, int(rad * 1.6), int(185 * env))
        pygame.draw.circle(overlay, (12, 8, 16, int(242 * env)), (cx, cy), rad)
        rot = eff.elapsed * 3.2
        for i in range(3):
            a = rot + i * (math.tau / 3.0)
            p1 = (int(cx + math.cos(a) * rad * 0.68), int(cy + math.sin(a) * rad * 0.68))
            p2 = (int(cx + math.cos(a + 0.55) * rad * 0.32), int(cy + math.sin(a + 0.55) * rad * 0.32))
            pygame.draw.polygon(overlay, (235, 45, 75, int(230 * env)), [(cx, cy), p1, p2])

    def _draw_wood_style(
        self,
        overlay: pygame.Surface,
        bloom: pygame.Surface,
        w: int,
        h: int,
        t: float,
        eff: ActiveEffect,
        s: float,
    ) -> None:
        grow = min(1.0, t / 0.35)
        fade = 1.0 if t < 0.75 else max(0.0, (1.0 - t) / 0.25)
        alpha = int(235 * fade)
        roots = (0.16, 0.36, 0.52, 0.68, 0.84)
        for idx, xf in enumerate(roots):
            bx = int(w * xf)
            pts: List[Tuple[int, int]] = []
            height = (250 + (idx % 2) * 95) * s * grow
            for step_i in range(14):
                u = step_i / 13.0
                sway = math.sin(u * 4.5 + idx + eff.elapsed * 2.5) * 26 * s * u
                pts.append((int(bx + sway), int(h - height * u)))
            if len(pts) >= 2:
                pygame.draw.lines(overlay, (92, 62, 38, alpha), False, pts, width=max(6, int(18 * s)))
                pygame.draw.lines(bloom, (95, 225, 130, int(195 * fade)), False, pts, width=max(2, int(5 * s)))
                self._blit_glow(bloom, (105, 235, 135), pts[-1][0], pts[-1][1], int(34 * s), int(170 * fade))

    def _draw_eight_gates(
        self,
        overlay: pygame.Surface,
        bloom: pygame.Surface,
        w: int,
        h: int,
        cx: int,
        cy: int,
        t: float,
        eff: ActiveEffect,
        s: float,
    ) -> None:
        env = math.sin(min(1.0, t) * math.pi)
        beam_w = int((125 + 105 * env + 18 * math.sin(eff.elapsed * 28)) * s)
        pygame.draw.rect(bloom, (255, 55, 65, int(145 * env)), (cx - beam_w // 2, 0, beam_w, h))
        pygame.draw.rect(bloom, (110, 255, 165, int(155 * env)), (cx - beam_w // 4, 0, beam_w // 2, h))
        self._blit_glow(bloom, (255, 85, 85), cx, h - int(35 * s), int(180 * s), int(190 * env))
        for ring in range(3):
            prog = (t * 2.2 + ring * 0.33) % 1.0
            ry = int(h - prog * h)
            pygame.draw.ellipse(
                overlay,
                (255, 155, 120, int(215 * (1.0 - prog) * env)),
                (cx - int(155 * s), ry - int(18 * s), int(310 * s), int(36 * s)),
                width=max(2, int(3 * s)),
            )

    def _draw_flying_raijin(
        self,
        overlay: pygame.Surface,
        bloom: pygame.Surface,
        w: int,
        h: int,
        cx: int,
        cy: int,
        t: float,
        eff: ActiveEffect,
        kanji_font: pygame.font.Font,
        s: float,
    ) -> None:
        env = math.sin(min(1.0, t) * math.pi)
        if t < 0.22:
            flash_a = int(145 * (1.0 - t / 0.22))
            bloom.fill((255, 235, 140, flash_a))
        self._blit_glow(bloom, (255, 215, 75), cx, cy, int(160 * s), int(200 * env))
        for i in range(8):
            ang = i * (math.tau / 8.0) + eff.elapsed * 2.5
            x1 = int(cx + math.cos(ang) * 48 * s)
            y1 = int(cy + math.sin(ang) * 48 * s)
            x2 = int(cx + math.cos(ang) * (250 + 95 * env) * s)
            y2 = int(cy + math.sin(ang) * (250 + 95 * env) * s)
            pygame.draw.line(bloom, (255, 215, 75, int(235 * env)), (x1, y1), (x2, y2), width=max(2, int(4 * s)))
        rad = int((76 + 28 * env) * s)
        pygame.draw.circle(overlay, (255, 225, 100, int(225 * env)), (cx, cy), rad, width=max(2, int(3 * s)))
        g = kanji_font.render("飛", True, (255, 242, 185))
        g.set_alpha(int(240 * env))
        overlay.blit(g, g.get_rect(center=(cx, cy)))

    def _draw_tsukuyomi(
        self,
        overlay: pygame.Surface,
        bloom: pygame.Surface,
        w: int,
        h: int,
        cx: int,
        cy: int,
        t: float,
        eff: ActiveEffect,
        s: float,
    ) -> None:
        env = math.sin(min(1.0, t) * math.pi)
        tint = pygame.Surface((w, h), pygame.SRCALPHA)
        tint.fill((110, 12, 28, int(105 * env)))
        overlay.blit(tint, (0, 0))

        rad = int(145 * s * (0.6 + 0.4 * env))
        self._blit_glow(bloom, (220, 35, 65), cx, cy, int(rad * 1.6), int(165 * env))
        pygame.draw.circle(overlay, (215, 35, 65, int(215 * env)), (cx, cy), rad)
        pygame.draw.circle(overlay, (20, 8, 14, int(230 * env)), (cx, cy), int(rad * 0.22))
        pygame.draw.circle(overlay, (15, 6, 10, int(220 * env)), (cx, cy), int(rad * 0.62), width=max(2, int(3 * s)))
        rot = eff.elapsed * 2.4
        for i in range(3):
            a = rot + i * (math.tau / 3.0)
            tx = int(cx + math.cos(a) * rad * 0.62)
            ty = int(cy + math.sin(a) * rad * 0.62)
            pygame.draw.circle(overlay, (15, 6, 10, int(240 * env)), (tx, ty), max(6, int(13 * s)))

    def _draw_reaper_seal(
        self,
        overlay: pygame.Surface,
        bloom: pygame.Surface,
        cx: int,
        cy: int,
        t: float,
        eff: ActiveEffect,
        kanji_font: pygame.font.Font,
        s: float,
    ) -> None:
        env = math.sin(min(1.0, t) * math.pi)
        rad = int(165 * s * (0.4 + 0.6 * env))
        rot = -eff.elapsed * 2.2
        self._blit_glow(bloom, (165, 95, 245), cx, cy, int(rad * 1.4), int(155 * env))
        pygame.draw.circle(overlay, (205, 145, 255, int(230 * env)), (cx, cy), rad, width=max(2, int(3 * s)))
        for i in range(10):
            a = rot + i * (math.tau / 10.0)
            bx = int(cx + math.cos(a) * rad)
            by = int(cy + math.sin(a) * rad)
            self._blit_glow(bloom, (220, 175, 255), bx, by, int(22 * s), int(165 * env))
            pygame.draw.circle(overlay, (240, 215, 255, int(235 * env)), (bx, by), max(4, int(8 * s)))
        g = kanji_font.render("封", True, (240, 215, 255))
        g.set_alpha(int(235 * env))
        overlay.blit(g, g.get_rect(center=(cx, cy)))

    def _draw_jutsu_banner(
        self,
        surface: pygame.Surface,
        stage_rect: pygame.Rect,
        eff: ActiveEffect,
        title_font: pygame.font.Font,
        kanji_font: pygame.font.Font,
    ) -> None:
        t = eff.elapsed / max(eff.duration, 1e-4)
        fade = min(1.0, t / 0.14) * (1.0 if t < 0.78 else max(0.0, (1.0 - t) / 0.22))
        alpha = int(235 * fade)
        if alpha <= 5:
            return

        banner_w = min(stage_rect.width - 40, 560)
        banner_h = 68
        banner = pygame.Surface((banner_w, banner_h), pygame.SRCALPHA)
        pygame.draw.rect(banner, (14, 18, 28, int(205 * fade)), (0, 0, banner_w, banner_h), border_radius=14)
        pygame.draw.rect(banner, (*eff.color, alpha), (0, 0, banner_w, banner_h), width=2, border_radius=14)

        k_surf = kanji_font.render(eff.kanji, True, eff.color)
        t_surf = title_font.render(eff.title.upper(), True, (245, 248, 255))
        k_surf.set_alpha(alpha)
        t_surf.set_alpha(alpha)

        banner.blit(k_surf, k_surf.get_rect(midtop=(banner_w // 2, 6)))
        banner.blit(t_surf, t_surf.get_rect(midbottom=(banner_w // 2, banner_h - 8)))
        surface.blit(banner, banner.get_rect(midtop=(stage_rect.centerx, stage_rect.top + 16)))
