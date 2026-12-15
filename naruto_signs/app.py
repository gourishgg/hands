"""Pygame desktop UI for Naruto Hand Sign Recognition & Jutsu Animations."""

import ctypes
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pygame

from .animations import AnimationEngine
from .audio import SoundEngine
from .catalog import (
    HAND_SIGNS,
    JUTSU_CATALOG,
    JutsuSpec,
    SIGN_BY_ID,
    match_jutsu_sequence,
    prefix_matches,
)
from .features import (
    CustomSignClassifier,
    HybridSignClassifier,
    RecognitionPrediction,
    SignStabilizer,
)
from .tracker import HAND_CONNECTIONS, HandTracker, TrackedFrame

WINDOW_W = 1600
WINDOW_H = 960
MIN_WINDOW_W = 1200
MIN_WINDOW_H = 720
BG_COLOR = (13, 16, 24)
PANEL_BG = (22, 27, 39)
CARD_BG = (30, 36, 52)
CARD_HOVER = (42, 50, 72)
BORDER_COLOR = (55, 66, 92)
TEXT_PRIMARY = (240, 244, 255)
TEXT_MUTED = (155, 168, 196)
ACCENT_ORANGE = (255, 130, 50)
ACCENT_CYAN = (80, 215, 255)
ACCENT_GREEN = (95, 225, 155)
ACCENT_RED = (245, 95, 115)

HOTKEY_TO_SIGN: Dict[int, str] = {
    pygame.K_1: "rat",
    pygame.K_2: "ox",
    pygame.K_3: "tiger",
    pygame.K_4: "hare",
    pygame.K_5: "dragon",
    pygame.K_6: "snake",
    pygame.K_7: "horse",
    pygame.K_8: "ram",
    pygame.K_9: "monkey",
    pygame.K_0: "bird",
    pygame.K_MINUS: "dog",
    pygame.K_EQUALS: "boar",
}


class NarutoApp:
    """Main interactive application tying webcam tracking, recognition, audio, and animations."""

    CALIBRATION_TARGET_SAMPLES = 25

    def __init__(
        self,
        base_dir: Optional[Path] = None,
        enable_camera: bool = True,
        enable_audio: bool = True,
    ) -> None:
        self.base_dir = base_dir or Path(__file__).resolve().parent.parent
        self.model_path = self.base_dir / "models" / "hand_landmarker.task"
        self.custom_data_path = self.base_dir / "data" / "custom_signs.json"

        if sys.platform == "win32":
            try:
                ctypes.windll.shcore.SetProcessDpiAwareness(1)
            except Exception:
                try:
                    ctypes.windll.user32.SetProcessDPIAware()
                except Exception:
                    pass

        pygame.init()
        pygame.display.set_caption("Naruto Shinobi Hand Sign & Jutsu Studio")
        self.win_w = WINDOW_W
        self.win_h = WINDOW_H
        self.fullscreen = False
        self.screen = pygame.display.set_mode((self.win_w, self.win_h), pygame.RESIZABLE)
        self.clock = pygame.time.Clock()

        font_stack = "yugothicui,meiryo,msgothic,segoeui"
        self.font_xs = pygame.font.SysFont(font_stack, 14)
        self.font_sm = pygame.font.SysFont(font_stack, 16)
        self.font_md = pygame.font.SysFont(font_stack, 20, bold=True)
        self.font_lg = pygame.font.SysFont(font_stack, 28, bold=True)
        self.font_kanji_md = pygame.font.SysFont(font_stack, 28, bold=True)
        self.font_kanji_lg = pygame.font.SysFont(font_stack, 48, bold=True)

        self.custom_classifier = CustomSignClassifier(self.custom_data_path)
        self.classifier = HybridSignClassifier(self.custom_classifier)
        self.stabilizer = SignStabilizer(window_size=8, min_confidence=0.56, hold_seconds=0.35)
        self.tracker = HandTracker(self.model_path, enable_camera=enable_camera)
        self.audio = SoundEngine(enabled=enable_audio)
        self.animations = AnimationEngine()

        # App state
        self.running = True
        self.instant_mode = False  # False = Combo Mode, True = Instant Sign Mode
        self.calibrate_mode = False
        self.show_guide = False
        self.recording_sign_id: Optional[str] = None
        self.recording_count = 0

        self.chain: List[str] = []
        self.last_chain_time = 0.0
        self.chain_timeout = 8.0

        self.current_prediction = RecognitionPrediction(None, 0.0, "none", ())
        self.stable_sign_id: Optional[str] = None
        self.hold_progress = 0.0
        self.last_manual_sign_id: Optional[str] = None
        self.last_manual_time = -10.0
        self.status_toast = ""
        self.toast_until = 0.0
        self.last_anchor: Tuple[float, float] = (0.5, 0.54)

        # Layout rects (recomputed dynamically on resize)
        self.stage_rect = pygame.Rect(0, 0, 0, 0)
        self.sidebar_rect = pygame.Rect(0, 0, 0, 0)
        self.pad_rect = pygame.Rect(0, 0, 0, 0)

        self.header_buttons: Dict[str, pygame.Rect] = {}
        self.sign_buttons: Dict[str, pygame.Rect] = {}
        self.jutsu_buttons: Dict[str, pygame.Rect] = {}
        self.jutsu_list_rect = pygame.Rect(0, 0, 0, 0)
        self.jutsu_scroll = 0
        self.jutsu_max_scroll = 0
        self.clear_chain_rect = pygame.Rect(0, 0, 0, 0)
        self._compute_static_rects()

    def _compute_static_rects(self) -> None:
        w, h = self.win_w, self.win_h
        header_h = 58
        pad_h = 142
        gap = 14
        sidebar_w = max(430, min(500, int(w * 0.30)))
        main_h = max(320, h - header_h - pad_h - gap * 3)

        self.stage_rect = pygame.Rect(16, header_h + 10, w - sidebar_w - 46, main_h)
        self.sidebar_rect = pygame.Rect(self.stage_rect.right + 14, header_h + 10, sidebar_w, main_h)
        self.pad_rect = pygame.Rect(16, self.stage_rect.bottom + 12, w - 32, pad_h)

        # Header action buttons aligned right
        btn_specs = [
            ("mode", 172),
            ("camera", 114),
            ("sound", 106),
            ("calibrate", 128),
            ("guide", 104),
        ]
        x = w - 16
        for key, bw in reversed(btn_specs):
            x -= bw
            self.header_buttons[key] = pygame.Rect(x, 11, bw, 36)
            x -= 10

        # 12 sign pad cards at bottom
        cols = 12
        card_gap = 8
        card_w = (self.pad_rect.width - card_gap * (cols - 1)) // cols
        for idx, sign in enumerate(HAND_SIGNS):
            sx = self.pad_rect.left + idx * (card_w + card_gap)
            self.sign_buttons[sign.id] = pygame.Rect(sx, self.pad_rect.top + 28, card_w, pad_h - 36)

        # Jutsu move list viewport and card rects inside sidebar
        jutsu_top = self.sidebar_rect.top + 258
        list_h = max(80, self.sidebar_rect.bottom - jutsu_top - 10)
        self.jutsu_list_rect = pygame.Rect(
            self.sidebar_rect.left + 12,
            jutsu_top,
            self.sidebar_rect.width - 24,
            list_h,
        )
        row_h = 41
        row_step = row_h + 5
        for idx, jutsu in enumerate(JUTSU_CATALOG):
            self.jutsu_buttons[jutsu.id] = pygame.Rect(
                self.jutsu_list_rect.left,
                jutsu_top + idx * row_step,
                self.jutsu_list_rect.width - 10,
                row_h,
            )
        total_h = len(JUTSU_CATALOG) * row_step - 5
        self.jutsu_max_scroll = max(0, total_h - list_h)
        self.jutsu_scroll = min(self.jutsu_scroll, self.jutsu_max_scroll)

    def show_toast(self, message: str, duration: float = 2.6) -> None:
        self.status_toast = message
        self.toast_until = time.monotonic() + duration

    def trigger_sign(
        self,
        sign_id: str,
        source: str = "manual",
        anchor: Optional[Tuple[float, float]] = None,
    ) -> Optional[JutsuSpec]:
        """Lock in a Naruto hand seal, update combo chain, and fire any matching Jutsu."""
        sign = SIGN_BY_ID.get(sign_id)
        if sign is None:
            return None

        now = time.monotonic()
        eff_anchor = anchor or self.last_anchor
        self.last_manual_sign_id = sign_id
        self.last_manual_time = now
        self.animations.trigger_seal_pulse(sign.kanji, sign.name, sign.color, eff_anchor)
        self.audio.play("seal")

        if self.instant_mode:
            self.chain = [sign_id]
            self.last_chain_time = now
            self.animations.trigger_jutsu(
                sign.single_animation,
                f"{sign.name} Seal: {sign.element}",
                sign.kanji,
                sign.color,
                eff_anchor,
            )
            sound_map = {
                "fireball": "fire",
                "chidori": "lightning",
                "shadow_clone": "smoke",
                "water_dragon": "water",
                "earth_wall": "earth",
                "summoning": "summon",
                "rasengan": "chakra",
                "raikiri": "lightning",
                "rasenshuriken": "wind",
                "amaterasu": "amaterasu",
                "wood_style": "earth",
                "eight_gates": "gates",
                "flying_raijin": "flash",
                "tsukuyomi": "genjutsu",
                "reaper_seal": "summon",
            }
            self.audio.play(sound_map.get(sign.single_animation, "chakra"))
            return None

        # Combo mode: append seal to chain (avoid spamming duplicate unless sequence needs it)
        if now - self.last_chain_time > self.chain_timeout:
            self.chain.clear()
        self.chain.append(sign_id)
        if len(self.chain) > 10:
            self.chain = self.chain[-10:]
        self.last_chain_time = now

        matched = match_jutsu_sequence(self.chain)
        if matched is not None:
            self.trigger_jutsu(matched, eff_anchor)
            self.chain.clear()
        return matched

    def trigger_jutsu(
        self,
        jutsu: JutsuSpec,
        anchor: Optional[Tuple[float, float]] = None,
    ) -> None:
        """Play a Jutsu's animation and synthesized sound effect."""
        self.animations.trigger_jutsu(
            jutsu.animation,
            jutsu.name,
            jutsu.kanji,
            jutsu.color,
            anchor or self.last_anchor,
        )
        self.audio.play(jutsu.sound)
        self.show_toast(f"Jutsu Unleashed: {jutsu.name} ({jutsu.kanji})", duration=3.0)

    def start_calibration(self, sign_id: str) -> None:
        if not self.tracker.camera_enabled or self.tracker.cap is None:
            self.show_toast("Enable webcam first to calibrate custom poses!", duration=2.5)
            return
        sign = SIGN_BY_ID[sign_id]
        self.recording_sign_id = sign_id
        self.recording_count = 0
        self.show_toast(f"Hold '{sign.name} ({sign.kanji})' in front of camera...", duration=3.5)

    def handle_event(self, event: pygame.event.Event) -> None:
        if event.type == pygame.QUIT:
            self.running = False
            return

        if event.type == pygame.VIDEORESIZE:
            self.win_w = max(MIN_WINDOW_W, event.w)
            self.win_h = max(MIN_WINDOW_H, event.h)
            if not self.fullscreen:
                self.screen = pygame.display.set_mode((self.win_w, self.win_h), pygame.RESIZABLE)
            self._compute_static_rects()
            return

        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_F11:
                self.fullscreen = not self.fullscreen
                if self.fullscreen:
                    self.screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
                else:
                    self.screen = pygame.display.set_mode((WINDOW_W, WINDOW_H), pygame.RESIZABLE)
                self.win_w, self.win_h = self.screen.get_size()
                self._compute_static_rects()
                return
            if event.key == pygame.K_ESCAPE:
                if self.show_guide:
                    self.show_guide = False
                elif self.recording_sign_id:
                    self.recording_sign_id = None
                else:
                    self.running = False
            elif event.key == pygame.K_m:
                self.instant_mode = not self.instant_mode
                self.chain.clear()
            elif event.key == pygame.K_v:
                active = self.tracker.toggle_camera()
                self.show_toast("Webcam enabled" if active else "Webcam paused")
            elif event.key == pygame.K_s:
                muted = self.audio.toggle_mute()
                self.show_toast("Sound muted" if muted else "Sound unmuted")
            elif event.key == pygame.K_c:
                self.calibrate_mode = not self.calibrate_mode
                self.recording_sign_id = None
                self.show_toast(
                    "Calibrate Mode ON: click any seal below to record 25 samples"
                    if self.calibrate_mode
                    else "Calibrate Mode OFF"
                )
            elif event.key == pygame.K_g:
                self.show_guide = not self.show_guide
            elif event.key == pygame.K_BACKSPACE:
                self.chain.clear()
            elif event.key == pygame.K_DOWN:
                self.jutsu_scroll = min(self.jutsu_max_scroll, self.jutsu_scroll + 43)
            elif event.key == pygame.K_UP:
                self.jutsu_scroll = max(0, self.jutsu_scroll - 43)
            elif event.key in HOTKEY_TO_SIGN and not self.show_guide:
                self.trigger_sign(HOTKEY_TO_SIGN[event.key], source="manual")

        elif event.type == pygame.MOUSEWHEEL:
            if not self.show_guide and self.sidebar_rect.collidepoint(pygame.mouse.get_pos()):
                self.jutsu_scroll = max(
                    0,
                    min(self.jutsu_max_scroll, self.jutsu_scroll - event.y * 36),
                )

        elif event.type == pygame.MOUSEBUTTONDOWN:
            pos = event.pos
            if self.show_guide:
                self.show_guide = False
                return

            if event.button == 1:
                if self._handle_header_click(pos):
                    return
                if self.clear_chain_rect.collidepoint(pos):
                    self.chain.clear()
                    return
                if self.jutsu_list_rect.collidepoint(pos):
                    for jid, base_rect in self.jutsu_buttons.items():
                        rect = base_rect.move(0, -self.jutsu_scroll)
                        if rect.collidepoint(pos):
                            jutsu = next(j for j in JUTSU_CATALOG if j.id == jid)
                            self.trigger_jutsu(jutsu)
                            return
                for sid, rect in self.sign_buttons.items():
                    if rect.collidepoint(pos):
                        if self.calibrate_mode:
                            self.start_calibration(sid)
                        else:
                            self.trigger_sign(sid, source="manual")
                        return

            elif event.button == 3 and self.calibrate_mode:
                for sid, rect in self.sign_buttons.items():
                    if rect.collidepoint(pos):
                        self.custom_classifier.clear_sign(sid)
                        self.show_toast(f"Cleared custom samples for {SIGN_BY_ID[sid].name}")
                        return

    def _handle_header_click(self, pos: Tuple[int, int]) -> bool:
        if self.header_buttons["mode"].collidepoint(pos):
            self.instant_mode = not self.instant_mode
            self.chain.clear()
            return True
        if self.header_buttons["camera"].collidepoint(pos):
            active = self.tracker.toggle_camera()
            self.show_toast("Webcam enabled" if active else "Webcam paused")
            return True
        if self.header_buttons["sound"].collidepoint(pos):
            muted = self.audio.toggle_mute()
            self.show_toast("Sound muted" if muted else "Sound unmuted")
            return True
        if self.header_buttons["calibrate"].collidepoint(pos):
            self.calibrate_mode = not self.calibrate_mode
            self.recording_sign_id = None
            return True
        if self.header_buttons["guide"].collidepoint(pos):
            self.show_guide = not self.show_guide
            return True
        return False

    def step(self, dt: float) -> TrackedFrame:
        """Advance tracking, recognition, combo timers, and particle animations by `dt` seconds."""
        now = time.monotonic()
        if self.chain and (now - self.last_chain_time > self.chain_timeout):
            self.chain.clear()

        tracked = self.tracker.read_and_detect()

        if tracked.hands:
            # Compute mean hand anchor in normalized [0, 1] coordinates
            xs = [pt[0] for hand in tracked.hands for pt in hand]
            ys = [pt[1] for hand in tracked.hands for pt in hand]
            self.last_anchor = (float(sum(xs) / len(xs)), float(sum(ys) / len(ys)))

            if self.recording_sign_id is not None:
                if self.custom_classifier.add_sample(self.recording_sign_id, tracked.hands):
                    self.recording_count += 1
                    if self.recording_count >= self.CALIBRATION_TARGET_SAMPLES:
                        self.custom_classifier.save()
                        done_name = SIGN_BY_ID[self.recording_sign_id].name
                        self.recording_sign_id = None
                        self.recording_count = 0
                        self.show_toast(f"Calibrated {done_name} ({self.CALIBRATION_TARGET_SAMPLES} samples saved)!")
            else:
                pred = self.classifier.classify(tracked.hands)
                self.current_prediction = pred
                stable, progress, newly_locked = self.stabilizer.update(pred, now)
                self.stable_sign_id = stable
                self.hold_progress = progress

                aura_color = SIGN_BY_ID[stable].color if stable in SIGN_BY_ID else ACCENT_CYAN
                self.animations.emit_hand_aura(dt, self.last_anchor, aura_color, intensity=0.4 + 0.6 * progress)
                if newly_locked is not None:
                    self.trigger_sign(newly_locked, source=pred.source, anchor=self.last_anchor)
        else:
            self.current_prediction = RecognitionPrediction(None, 0.0, "none", ())
            self.stable_sign_id, self.hold_progress, _ = self.stabilizer.update(self.current_prediction, now)

        self.shake_offset = self.animations.update(dt)
        return tracked

    def render(self, tracked: TrackedFrame) -> None:
        self.screen.fill(BG_COLOR)
        self._draw_header()
        self._draw_stage(tracked)
        self._draw_sidebar()
        self._draw_sign_pad()
        if self.show_guide:
            self._draw_guide_modal()
        pygame.display.flip()

    def _draw_header(self) -> None:
        pygame.draw.rect(self.screen, PANEL_BG, (0, 0, self.win_w, 56))
        pygame.draw.line(self.screen, BORDER_COLOR, (0, 56), (self.win_w, 56), 1)

        badge = self.font_kanji_md.render("忍", True, ACCENT_ORANGE)
        title = self.font_lg.render("SHINOBI HAND SIGN STUDIO", True, TEXT_PRIMARY)
        sub = self.font_xs.render("Naruto Seal Recognition & Jutsu VFX  •  F11 Fullscreen", True, TEXT_MUTED)
        self.screen.blit(badge, (18, 10))
        self.screen.blit(title, (56, 6))
        self.screen.blit(sub, (58, 34))

        mouse = pygame.mouse.get_pos()
        labels = {
            "mode": ("INSTANT SIGN" if self.instant_mode else "COMBO MODE", ACCENT_ORANGE if not self.instant_mode else ACCENT_CYAN),
            "camera": ("CAM: ON" if self.tracker.camera_enabled and self.tracker.cap else "CAM: OFF", ACCENT_GREEN if self.tracker.cap else TEXT_MUTED),
            "sound": ("SFX: OFF" if self.audio.muted else "SFX: ON", TEXT_MUTED if self.audio.muted else ACCENT_CYAN),
            "calibrate": ("CALIBRATING" if self.calibrate_mode else "CALIBRATE", ACCENT_RED if self.calibrate_mode else TEXT_PRIMARY),
            "guide": ("GUIDE (G)", TEXT_PRIMARY),
        }
        for key, rect in self.header_buttons.items():
            text, col = labels[key]
            hovered = rect.collidepoint(mouse)
            fill = CARD_HOVER if hovered else CARD_BG
            pygame.draw.rect(self.screen, fill, rect, border_radius=8)
            pygame.draw.rect(self.screen, col if (key == "calibrate" and self.calibrate_mode) or hovered else BORDER_COLOR, rect, width=1, border_radius=8)
            lbl = self.font_sm.render(text, True, col)
            self.screen.blit(lbl, lbl.get_rect(center=rect.center))

    def _draw_stage(self, tracked: TrackedFrame) -> None:
        pygame.draw.rect(self.screen, PANEL_BG, self.stage_rect, border_radius=14)
        shake_dx, shake_dy = getattr(self, "shake_offset", (0, 0))
        inner_rect = self.stage_rect.inflate(-6, -6)
        render_rect = inner_rect.move(shake_dx, shake_dy)

        self.screen.set_clip(inner_rect)
        cam_dest_rect = render_rect
        if tracked.rgb_frame is not None:
            fh, fw = tracked.rgb_frame.shape[:2]
            surf = pygame.image.frombuffer(tracked.rgb_frame.tobytes(), (fw, fh), "RGB")
            # Aspect-preserving cover fill so hands are never stretched
            scale = max(render_rect.width / float(fw), render_rect.height / float(fh))
            sw, sh = int(round(fw * scale)), int(round(fh * scale))
            cam_dest_rect = pygame.Rect(0, 0, sw, sh)
            cam_dest_rect.center = render_rect.center
            scaled = pygame.transform.smoothscale(surf, (sw, sh))
            self.screen.blit(scaled, cam_dest_rect.topleft)
        else:
            self._draw_dojo_backdrop(render_rect, tracked.status_message)

        # Draw glowing MediaPipe hand skeletons aligned to camera projection
        if tracked.hands:
            skel_color = (
                SIGN_BY_ID[self.stable_sign_id].color
                if self.stable_sign_id in SIGN_BY_ID
                else ACCENT_CYAN
            )
            glow_surf = pygame.Surface(render_rect.size, pygame.SRCALPHA)
            for hand in tracked.hands:
                pts = [
                    (
                        int(cam_dest_rect.left + lm[0] * cam_dest_rect.width - render_rect.left),
                        int(cam_dest_rect.top + lm[1] * cam_dest_rect.height - render_rect.top),
                    )
                    for lm in hand
                ]
                for a, b in HAND_CONNECTIONS:
                    pygame.draw.line(glow_surf, (*skel_color, 95), pts[a], pts[b], 8)
                    pygame.draw.line(glow_surf, (*skel_color, 230), pts[a], pts[b], 3)
                for px, py in pts:
                    pygame.draw.circle(glow_surf, (*skel_color, 110), (px, py), 9)
                    pygame.draw.circle(glow_surf, (255, 255, 255, 245), (px, py), 4)
            self.screen.blit(glow_surf, render_rect.topleft)

        # Render active Jutsu animations & aura
        self.animations.render(self.screen, render_rect, self.font_lg, self.font_kanji_lg)
        self.screen.set_clip(None)

        pygame.draw.rect(self.screen, BORDER_COLOR, self.stage_rect, width=2, border_radius=14)

        # Bottom-left guidance or calibration progress pill
        now = time.monotonic()
        if self.recording_sign_id is not None:
            sign = SIGN_BY_ID[self.recording_sign_id]
            pct = self.recording_count / float(self.CALIBRATION_TARGET_SAMPLES)
            bar_rect = pygame.Rect(self.stage_rect.left + 18, self.stage_rect.bottom - 52, 420, 36)
            pygame.draw.rect(self.screen, (18, 22, 34), bar_rect, border_radius=10)
            fill_w = int((bar_rect.width - 4) * pct)
            pygame.draw.rect(self.screen, ACCENT_RED, (bar_rect.left + 2, bar_rect.top + 2, fill_w, bar_rect.height - 4), border_radius=8)
            pygame.draw.rect(self.screen, ACCENT_RED, bar_rect, width=1, border_radius=10)
            msg = self.font_sm.render(
                f"Calibrating {sign.name} ({sign.kanji}): {self.recording_count}/{self.CALIBRATION_TARGET_SAMPLES}",
                True,
                TEXT_PRIMARY,
            )
            self.screen.blit(msg, msg.get_rect(center=bar_rect.center))
        elif now < self.toast_until and self.status_toast:
            pill = pygame.Rect(self.stage_rect.left + 18, self.stage_rect.bottom - 44, 520, 30)
            pygame.draw.rect(self.screen, (18, 24, 38), pill, border_radius=8)
            pygame.draw.rect(self.screen, ACCENT_ORANGE, pill, width=1, border_radius=8)
            lbl = self.font_sm.render(self.status_toast, True, TEXT_PRIMARY)
            self.screen.blit(lbl, (pill.left + 12, pill.top + 5))
        elif tracked.camera_active and len(tracked.hands) < 2:
            hint = self.font_xs.render(
                "Show both hands for camera seal detection, or click / press 1-9, 0, -, = below",
                True,
                TEXT_MUTED,
            )
            self.screen.blit(hint, (self.stage_rect.left + 18, self.stage_rect.bottom - 28))

    def _draw_dojo_backdrop(self, rect: pygame.Rect, message: str) -> None:
        pygame.draw.rect(self.screen, (17, 21, 32), rect)
        cx, cy = rect.center
        for rad in (95, 165, 235):
            pygame.draw.circle(self.screen, (30, 38, 56), (cx, cy), rad, width=2)
        kanji = self.font_kanji_lg.render("忍", True, (42, 52, 76))
        self.screen.blit(kanji, kanji.get_rect(center=(cx, cy - 12)))
        msg = self.font_sm.render(message, True, TEXT_MUTED)
        self.screen.blit(msg, msg.get_rect(center=(cx, rect.bottom - 48)))

    def _draw_sidebar(self) -> None:
        pygame.draw.rect(self.screen, PANEL_BG, self.sidebar_rect, border_radius=14)
        pygame.draw.rect(self.screen, BORDER_COLOR, self.sidebar_rect, width=1, border_radius=14)

        x = self.sidebar_rect.left + 12
        y = self.sidebar_rect.top + 12
        w = self.sidebar_rect.width - 24

        # 1. Detected Sign Card
        card = pygame.Rect(x, y, w, 108)
        pygame.draw.rect(self.screen, CARD_BG, card, border_radius=10)
        pygame.draw.rect(self.screen, BORDER_COLOR, card, width=1, border_radius=10)

        active_id = self.stable_sign_id or self.current_prediction.sign_id
        if active_id is None and (time.monotonic() - self.last_manual_time) < 2.2:
            active_id = self.last_manual_sign_id

        if active_id in SIGN_BY_ID:
            sign = SIGN_BY_ID[active_id]
            k_surf = self.font_kanji_lg.render(sign.kanji, True, sign.color)
            self.screen.blit(k_surf, (card.left + 16, card.top + 14))
            title = self.font_lg.render(f"{sign.name} ({sign.romaji})", True, TEXT_PRIMARY)
            elem = self.font_xs.render(
                f"{sign.element}  •  {self.current_prediction.source.title() if self.current_prediction.sign_id else 'Manual'}",
                True,
                TEXT_MUTED,
            )
            self.screen.blit(title, (card.left + 78, card.top + 14))
            self.screen.blit(elem, (card.left + 78, card.top + 44))
        else:
            title = self.font_md.render("Waiting for Hand Seal...", True, TEXT_MUTED)
            sub = self.font_xs.render("Form a two-handed seal or click a seal below", True, TEXT_MUTED)
            self.screen.blit(title, (card.left + 16, card.top + 22))
            self.screen.blit(sub, (card.left + 16, card.top + 48))

        # Confidence + Lock progress bars
        conf = self.current_prediction.confidence
        bar_bg = pygame.Rect(card.left + 16, card.bottom - 26, w - 32, 10)
        pygame.draw.rect(self.screen, (18, 22, 34), bar_bg, border_radius=5)
        if conf > 0.02:
            pygame.draw.rect(
                self.screen,
                ACCENT_CYAN,
                (bar_bg.left, bar_bg.top, int(bar_bg.width * conf), bar_bg.height),
                border_radius=5,
            )
        if self.hold_progress > 0.02:
            pygame.draw.rect(
                self.screen,
                ACCENT_ORANGE,
                (bar_bg.left, bar_bg.top + 6, int(bar_bg.width * self.hold_progress), 4),
                border_radius=2,
            )

        # 2. Active Combo Chain Strip
        chain_card = pygame.Rect(x, y + 118, w, 102)
        pygame.draw.rect(self.screen, CARD_BG, chain_card, border_radius=10)
        pygame.draw.rect(self.screen, BORDER_COLOR, chain_card, width=1, border_radius=10)

        hdr = self.font_sm.render(
            "SEAL SEQUENCE (INSTANT MODE)" if self.instant_mode else "ACTIVE JUTSU CHAIN",
            True,
            TEXT_MUTED,
        )
        self.screen.blit(hdr, (chain_card.left + 12, chain_card.top + 8))

        self.clear_chain_rect = pygame.Rect(chain_card.right - 70, chain_card.top + 6, 58, 22)
        pygame.draw.rect(self.screen, (42, 48, 68), self.clear_chain_rect, border_radius=6)
        clr_lbl = self.font_xs.render("Clear", True, TEXT_PRIMARY)
        self.screen.blit(clr_lbl, clr_lbl.get_rect(center=self.clear_chain_rect.center))

        if self.chain:
            px = chain_card.left + 12
            for sid in self.chain[-6:]:
                s = SIGN_BY_ID[sid]
                pill = pygame.Rect(px, chain_card.top + 34, 62, 32)
                pygame.draw.rect(self.screen, (20, 26, 40), pill, border_radius=6)
                pygame.draw.rect(self.screen, s.color, pill, width=1, border_radius=6)
                txt = self.font_sm.render(f"{s.kanji} {s.name[:3]}", True, TEXT_PRIMARY)
                self.screen.blit(txt, txt.get_rect(center=pill.center))
                px += 68
        else:
            empty = self.font_xs.render("Chain seals together to unleash a Jutsu!", True, TEXT_MUTED)
            self.screen.blit(empty, (chain_card.left + 12, chain_card.top + 40))

        hints = prefix_matches(self.chain)
        if hints and not self.instant_mode:
            top_j, matched_len = hints[0]
            next_s = SIGN_BY_ID[top_j.sequence[matched_len]]
            hint_txt = self.font_xs.render(
                f"Next for {top_j.name}: {next_s.kanji} {next_s.name} ({matched_len}/{len(top_j.sequence)})",
                True,
                ACCENT_ORANGE,
            )
            self.screen.blit(hint_txt, (chain_card.left + 12, chain_card.bottom - 24))

        # 3. Scrollable Jutsu Move List Header & Cards
        list_hdr = self.font_xs.render(
            f"JUTSU MOVESET ({len(JUTSU_CATALOG)} — CLICK TO PREVIEW, SCROLL)",
            True,
            TEXT_MUTED,
        )
        self.screen.blit(list_hdr, (x + 2, y + 225))
        mouse = pygame.mouse.get_pos()
        in_list = self.jutsu_list_rect.collidepoint(mouse)

        self.screen.set_clip(self.jutsu_list_rect)
        for jutsu in JUTSU_CATALOG:
            rect = self.jutsu_buttons[jutsu.id].move(0, -self.jutsu_scroll)
            if rect.bottom < self.jutsu_list_rect.top or rect.top > self.jutsu_list_rect.bottom:
                continue
            hovered = in_list and rect.collidepoint(mouse)
            pygame.draw.rect(self.screen, CARD_HOVER if hovered else CARD_BG, rect, border_radius=8)
            pygame.draw.rect(self.screen, jutsu.color if hovered else BORDER_COLOR, rect, width=1, border_radius=8)

            j_name = self.font_sm.render(jutsu.name, True, TEXT_PRIMARY)
            seq_str = " → ".join(SIGN_BY_ID[s].kanji for s in jutsu.sequence)
            j_seq = self.font_sm.render(seq_str, True, jutsu.color)
            self.screen.blit(j_name, (rect.left + 10, rect.top + 9))
            self.screen.blit(j_seq, j_seq.get_rect(midright=(rect.right - 10, rect.centery)))
        self.screen.set_clip(None)

        if self.jutsu_max_scroll > 0:
            track = pygame.Rect(self.jutsu_list_rect.right - 5, self.jutsu_list_rect.top, 4, self.jutsu_list_rect.height)
            pygame.draw.rect(self.screen, (28, 34, 48), track, border_radius=2)
            thumb_h = max(28, int(track.height * (self.jutsu_list_rect.height / (self.jutsu_list_rect.height + self.jutsu_max_scroll))))
            thumb_y = track.top + int((track.height - thumb_h) * (self.jutsu_scroll / self.jutsu_max_scroll))
            pygame.draw.rect(self.screen, BORDER_COLOR, (track.left, thumb_y, 4, thumb_h), border_radius=2)

    def _draw_sign_pad(self) -> None:
        pygame.draw.rect(self.screen, PANEL_BG, self.pad_rect, border_radius=14)
        pygame.draw.rect(self.screen, BORDER_COLOR, self.pad_rect, width=1, border_radius=14)

        title = (
            "CALIBRATE MODE: LEFT-CLICK A SEAL TO RECORD (RIGHT-CLICK TO CLEAR)"
            if self.calibrate_mode
            else "12 SHINOBI HAND SEALS (CLICK OR PRESS KEYS 1-9, 0, -, =)"
        )
        hdr = self.font_xs.render(title, True, ACCENT_RED if self.calibrate_mode else TEXT_MUTED)
        self.screen.blit(hdr, (self.pad_rect.left + 14, self.pad_rect.top + 6))

        counts = self.custom_classifier.sample_counts()
        mouse = pygame.mouse.get_pos()
        for sign in HAND_SIGNS:
            rect = self.sign_buttons[sign.id]
            hovered = rect.collidepoint(mouse)
            active = sign.id == self.stable_sign_id or (
                sign.id == self.last_manual_sign_id and time.monotonic() - self.last_manual_time < 0.6
            )
            fill = CARD_HOVER if hovered else CARD_BG
            border = sign.color if (active or hovered) else BORDER_COLOR
            pygame.draw.rect(self.screen, fill, rect, border_radius=10)
            pygame.draw.rect(self.screen, border, rect, width=2 if active else 1, border_radius=10)

            k_lbl = self.font_kanji_md.render(sign.kanji, True, sign.color)
            n_lbl = self.font_sm.render(sign.name, True, TEXT_PRIMARY)
            r_lbl = self.font_xs.render(f"[{sign.hotkey}] {sign.romaji}", True, TEXT_MUTED)

            self.screen.blit(k_lbl, k_lbl.get_rect(midtop=(rect.centerx, rect.top + 8)))
            self.screen.blit(n_lbl, n_lbl.get_rect(midtop=(rect.centerx, rect.top + 44)))
            self.screen.blit(r_lbl, r_lbl.get_rect(midbottom=(rect.centerx, rect.bottom - 8)))

            if counts.get(sign.id, 0) > 0:
                dot = self.font_xs.render(f"★{counts[sign.id]}", True, ACCENT_GREEN)
                self.screen.blit(dot, (rect.left + 5, rect.top + 4))

    def _draw_guide_modal(self) -> None:
        dim = pygame.Surface((self.win_w, self.win_h), pygame.SRCALPHA)
        dim.fill((6, 8, 14, 215))
        self.screen.blit(dim, (0, 0))

        modal = pygame.Rect(90, 56, self.win_w - 180, self.win_h - 112)
        pygame.draw.rect(self.screen, PANEL_BG, modal, border_radius=16)
        pygame.draw.rect(self.screen, ACCENT_ORANGE, modal, width=2, border_radius=16)

        hdr = self.font_lg.render("Shinobi Hand Seal Guide (Click anywhere or press Esc to close)", True, TEXT_PRIMARY)
        self.screen.blit(hdr, (modal.left + 24, modal.top + 18))

        cols = 2
        col_w = (modal.width - 64) // cols
        row_step = max(84, (modal.height - 84) // 6)
        for idx, sign in enumerate(HAND_SIGNS):
            col = idx // 6
            row = idx % 6
            rx = modal.left + 24 + col * (col_w + 16)
            ry = modal.top + 68 + row * row_step
            box = pygame.Rect(rx, ry, col_w, row_step - 10)
            pygame.draw.rect(self.screen, CARD_BG, box, border_radius=10)
            pygame.draw.rect(self.screen, BORDER_COLOR, box, width=1, border_radius=10)

            k = self.font_kanji_md.render(sign.kanji, True, sign.color)
            name = self.font_md.render(f"{sign.name} ({sign.romaji})  •  Key [{sign.hotkey}]", True, TEXT_PRIMARY)
            self.screen.blit(k, (box.left + 12, box.top + 10))
            self.screen.blit(name, (box.left + 52, box.top + 8))

            # Word-wrap `how_to_form` into 2 clean lines
            words = sign.how_to_form.split()
            lines: List[str] = []
            cur = ""
            for word in words:
                cand = f"{cur} {word}".strip()
                if self.font_xs.size(cand)[0] <= col_w - 68:
                    cur = cand
                else:
                    lines.append(cur)
                    cur = word
            if cur:
                lines.append(cur)
            for l_idx, line in enumerate(lines[:2]):
                l_surf = self.font_xs.render(line, True, TEXT_MUTED)
                self.screen.blit(l_surf, (box.left + 52, box.top + 36 + l_idx * 18))

    def run(self, max_frames: Optional[int] = None) -> None:
        frame_count = 0
        try:
            while self.running:
                dt = self.clock.tick(60) / 1000.0
                for event in pygame.event.get():
                    self.handle_event(event)
                tracked = self.step(dt)
                self.render(tracked)
                frame_count += 1
                if max_frames is not None and frame_count >= max_frames:
                    break
        finally:
            self.close()

    def close(self) -> None:
        self.tracker.close()
        pygame.quit()
