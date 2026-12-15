"""Automated tests for catalog, geometric recognition, calibration, animations, and UI."""

import os
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pytest

from naruto_signs.animations import AnimationEngine
from naruto_signs.catalog import (
    HAND_SIGNS,
    JUTSU_CATALOG,
    match_jutsu_sequence,
    prefix_matches,
)
from naruto_signs.features import (
    CustomSignClassifier,
    HybridSignClassifier,
    RecognitionPrediction,
    SignStabilizer,
    classify_geometric,
    compute_hand_metrics,
)


def make_synthetic_hand(
    wrist: Tuple[float, float, float] = (0.5, 0.7, 0.0),
    axis: Tuple[float, float, float] = (0.0, -1.0, 0.0),
    palm_right: Tuple[float, float, float] = (1.0, 0.0, 0.0),
    scale: float = 0.12,
    extended: Dict[str, bool] | None = None,
) -> List[Tuple[float, float, float]]:
    """Build a realistic 21-landmark 3D hand pose for unit testing."""
    ext = extended or {
        "thumb": True,
        "index": True,
        "middle": True,
        "ring": True,
        "pinky": True,
    }
    w = np.asarray(wrist, dtype=np.float32)
    ax = np.asarray(axis, dtype=np.float32)
    ax /= np.linalg.norm(ax)
    right = np.asarray(palm_right, dtype=np.float32)
    right /= np.linalg.norm(right)

    pts = np.zeros((21, 3), dtype=np.float32)
    pts[0] = w

    # Thumb: cmc(1), mcp(2), ip(3), tip(4)
    pts[1] = w + (-0.32 * right + 0.28 * ax) * scale
    pts[2] = w + (-0.52 * right + 0.55 * ax) * scale
    if ext.get("thumb", True):
        pts[3] = pts[2] + (-0.30 * right + 0.30 * ax) * scale
        pts[4] = pts[3] + (-0.28 * right + 0.28 * ax) * scale
    else:
        pts[3] = pts[2] + (0.28 * right + 0.15 * ax) * scale
        pts[4] = pts[3] + (0.35 * right - 0.05 * ax) * scale

    finger_offsets = [
        ("index", 5, -0.34),
        ("middle", 9, -0.10),
        ("ring", 13, 0.14),
        ("pinky", 17, 0.36),
    ]
    for name, mcp_idx, lat in finger_offsets:
        mcp = w + (ax * 1.0 + right * lat) * scale
        pts[mcp_idx] = mcp
        if ext.get(name, True):
            pts[mcp_idx + 1] = mcp + ax * (0.42 * scale)
            pts[mcp_idx + 2] = mcp + ax * (0.72 * scale)
            pts[mcp_idx + 3] = mcp + ax * (0.98 * scale)
        else:
            # Curl forward (+Z) and back toward palm center
            curl_dir = np.array([0.0, 0.0, -0.35], dtype=np.float32) - ax * 0.45
            pts[mcp_idx + 1] = mcp + ax * (0.22 * scale) + np.array([0.0, 0.0, -0.18 * scale])
            pts[mcp_idx + 2] = pts[mcp_idx + 1] + curl_dir * (0.32 * scale)
            pts[mcp_idx + 3] = mcp - ax * (0.12 * scale) + np.array([0.0, 0.0, -0.10 * scale])

    return [(float(p[0]), float(p[1]), float(p[2])) for p in pts]


def test_catalog_completeness_and_combos() -> None:
    assert len(HAND_SIGNS) == 12
    assert len({s.id for s in HAND_SIGNS}) == 12
    assert len({s.hotkey for s in HAND_SIGNS}) == 12
    assert len(JUTSU_CATALOG) == 15
    assert len({j.id for j in JUTSU_CATALOG}) == 15

    # Ensure every Jutsu sequence is reachable without another Jutsu firing as a substring
    for a in JUTSU_CATALOG:
        for b in JUTSU_CATALOG:
            if a.id == b.id or len(a.sequence) > len(b.sequence):
                continue
            for i in range(len(b.sequence) - len(a.sequence) + 1):
                assert b.sequence[i : i + len(a.sequence)] != a.sequence, (
                    f"{a.id} collides inside {b.id}"
                )

    # Exact tail matching for Fireball Jutsu and newly added Rasenshuriken
    fireball_seq = ["tiger", "snake", "ram", "monkey", "boar", "horse", "tiger"]
    matched = match_jutsu_sequence(fireball_seq)
    assert matched is not None
    assert matched.id == "fireball"

    shuriken = match_jutsu_sequence(["ram", "bird", "rat"])
    assert shuriken is not None
    assert shuriken.id == "rasenshuriken"

    # Partial prefix detection
    partial = prefix_matches(["snake", "ram"])
    assert any(j.id == "fireball" and count == 2 for j, count in partial)


def test_hand_metrics_open_vs_fist() -> None:
    open_hand = make_synthetic_hand(extended={"thumb": True, "index": True, "middle": True, "ring": True, "pinky": True})
    fist_hand = make_synthetic_hand(extended={"thumb": False, "index": False, "middle": False, "ring": False, "pinky": False})

    m_open = compute_hand_metrics(open_hand)
    m_fist = compute_hand_metrics(fist_hand)
    assert m_open is not None and m_fist is not None
    assert float(np.mean(m_open.extensions[1:])) > 0.75
    assert float(np.mean(m_fist.extensions[1:])) < 0.35


def test_geometric_classifier_distinct_naruto_seals() -> None:
    # Single hand should not trigger false positives
    single = [make_synthetic_hand()]
    assert classify_geometric(single).sign_id is None

    # Tiger: both hands upright, index+middle extended, palms close
    tiger_pose = [
        make_synthetic_hand(
            wrist=(0.47, 0.72, 0.0),
            axis=(0.0, -1.0, 0.0),
            palm_right=(0.0, 0.0, 1.0),
            extended={"thumb": True, "index": True, "middle": True, "ring": False, "pinky": False},
        ),
        make_synthetic_hand(
            wrist=(0.53, 0.72, 0.0),
            axis=(0.0, -1.0, 0.0),
            palm_right=(0.0, 0.0, -1.0),
            extended={"thumb": True, "index": True, "middle": True, "ring": False, "pinky": False},
        ),
    ]
    res_tiger = classify_geometric(tiger_pose)
    assert res_tiger.sign_id == "tiger"
    assert res_tiger.confidence > 0.65

    # Snake: both hands tightly clasped fists
    snake_pose = [
        make_synthetic_hand(
            wrist=(0.48, 0.68, 0.0),
            extended={"thumb": False, "index": False, "middle": False, "ring": False, "pinky": False},
        ),
        make_synthetic_hand(
            wrist=(0.52, 0.68, 0.0),
            extended={"thumb": False, "index": False, "middle": False, "ring": False, "pinky": False},
        ),
    ]
    res_snake = classify_geometric(snake_pose)
    assert res_snake.sign_id == "snake"
    assert res_snake.confidence > 0.65

    # Dog: one hand flat open, one hand closed fist
    dog_pose = [
        make_synthetic_hand(
            wrist=(0.46, 0.70, 0.0),
            extended={"thumb": True, "index": True, "middle": True, "ring": True, "pinky": True},
        ),
        make_synthetic_hand(
            wrist=(0.54, 0.66, 0.0),
            extended={"thumb": False, "index": False, "middle": False, "ring": False, "pinky": False},
        ),
    ]
    res_dog = classify_geometric(dog_pose)
    assert res_dog.sign_id == "dog"
    assert res_dog.confidence > 0.65

    # Boar: both hands open pointing downward
    boar_pose = [
        make_synthetic_hand(
            wrist=(0.46, 0.45, 0.0),
            axis=(0.0, 1.0, 0.0),
            palm_right=(1.0, 0.0, 0.0),
            extended={"thumb": True, "index": True, "middle": True, "ring": True, "pinky": True},
        ),
        make_synthetic_hand(
            wrist=(0.54, 0.45, 0.0),
            axis=(0.0, 1.0, 0.0),
            palm_right=(1.0, 0.0, 0.0),
            extended={"thumb": True, "index": True, "middle": True, "ring": True, "pinky": True},
        ),
    ]
    res_boar = classify_geometric(boar_pose)
    assert res_boar.sign_id == "boar"


def test_custom_calibration_persistence_and_swap_invariance(tmp_path: Path) -> None:
    store = tmp_path / "custom.json"
    calib = CustomSignClassifier(store)

    ox_pose = [
        make_synthetic_hand(wrist=(0.46, 0.68, 0.0), axis=(1.0, 0.0, 0.0), palm_right=(0.0, 1.0, 0.0)),
        make_synthetic_hand(wrist=(0.54, 0.68, 0.0), axis=(0.0, -1.0, 0.0), palm_right=(1.0, 0.0, 0.0)),
    ]
    for _ in range(5):
        assert calib.add_sample("ox", ox_pose)
    calib.save()

    reloaded = CustomSignClassifier(store)
    assert reloaded.sample_counts()["ox"] == 5

    # Swap hand 0 and hand 1 — prediction must still match "ox"
    swapped_pose = [ox_pose[1], ox_pose[0]]
    hybrid = HybridSignClassifier(reloaded)
    pred = hybrid.classify(swapped_pose)
    assert pred.sign_id == "ox"
    assert pred.source == "calibrated"
    assert pred.confidence > 0.85


def test_sign_stabilizer_debouncing_and_locking() -> None:
    stab = SignStabilizer(window_size=6, min_confidence=0.60, hold_seconds=0.30)
    pred_tiger = RecognitionPrediction("tiger", 0.88, "geometric", (("tiger", 0.88),))

    # Build up majority and hold across 0.35s
    locked = None
    for i in range(6):
        _, _, locked = stab.update(pred_tiger, now=1.0 + i * 0.08)
    assert locked == "tiger"

    # Holding same sign immediately again shouldn't double-fire within cooldown
    _, _, locked_again = stab.update(pred_tiger, now=1.5)
    assert locked_again is None


def test_animation_engine_all_jutsus() -> None:
    engine = AnimationEngine(rng_seed=7)
    for jutsu in JUTSU_CATALOG:
        engine.trigger_jutsu(jutsu.animation, jutsu.name, jutsu.kanji, jutsu.color)
    engine.trigger_seal_pulse("寅", "Tiger", (255, 115, 45))
    engine.emit_hand_aura(0.05, (0.5, 0.5), (80, 215, 255), intensity=1.0)

    dx, dy = engine.update(0.03)
    assert isinstance(dx, int) and isinstance(dy, int)
    assert len(engine.effects) == len(JUTSU_CATALOG) + 1

    # Advance past duration so effects clean up properly
    for _ in range(120):
        engine.update(0.04)
    assert len(engine.effects) == 0


def test_app_headless_smoke_and_combo_trigger(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    from naruto_signs.app import NarutoApp

    app = NarutoApp(base_dir=tmp_path, enable_camera=False, enable_audio=False)
    try:
        # Trigger Shadow Clone combo: Tiger -> Ram
        assert app.trigger_sign("tiger") is None
        matched = app.trigger_sign("ram")
        assert matched is not None
        assert matched.id == "shadow_clone"
        assert app.chain == []
        assert len(app.animations.effects) >= 2

        # Trigger all 15 Jutsus and verify scroll + rendering works cleanly
        for jutsu in JUTSU_CATALOG:
            app.trigger_jutsu(jutsu)
        app.jutsu_scroll = app.jutsu_max_scroll

        # Toggle instant mode and trigger a sign
        app.instant_mode = True
        app.trigger_sign("dog")
        assert len(app.animations.effects) >= len(JUTSU_CATALOG) + 2

        # Render several frames cleanly
        app.run(max_frames=3)
    finally:
        # run() closes pygame on exit
        pass
