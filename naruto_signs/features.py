"""Geometric feature extraction, zero-shot Naruto seal classification, custom KNN calibration, and temporal smoothing."""

from collections import Counter, deque
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .catalog import SIGN_ORDER

# MediaPipe 21-landmark finger joint tuples: (mcp, pip, dip, tip)
FINGER_JOINTS: Dict[str, Tuple[int, int, int, int]] = {
    "thumb": (1, 2, 3, 4),
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}
FINGER_NAMES: Tuple[str, ...] = ("thumb", "index", "middle", "ring", "pinky")


@dataclass(frozen=True)
class HandMetrics:
    """Normalized single-hand geometry extracted from 21 3D landmarks."""

    wrist: np.ndarray
    palm_center: np.ndarray
    palm_scale: float
    axis: np.ndarray  # unit vector wrist -> middle_mcp
    palm_normal: np.ndarray  # unit normal of palm triangle
    extensions: np.ndarray  # shape (5,) in [0, 1] for thumb..pinky
    tips: np.ndarray  # shape (5, 3) tip positions


@dataclass(frozen=True)
class TwoHandSummary:
    """Translation- and scale-invariant relational metrics for a pair of hands."""

    mean_scale: float
    wrist_dist: float
    palm_dist: float
    tip_dists: np.ndarray  # shape (5,) corresponding tip distances normalized
    cross_index_dist: float
    axis_dot: float  # dot(axis_a, axis_b) in [-1, 1]
    normal_dot: float  # dot(normal_a, normal_b) in [-1, 1]
    mean_axis_y: float  # negative = pointing up, positive = pointing down
    hand_a: HandMetrics
    hand_b: HandMetrics


@dataclass(frozen=True)
class RecognitionPrediction:
    """Ranked prediction returned by the classifier."""

    sign_id: Optional[str]
    confidence: float
    source: str  # "geometric", "calibrated", or "none"
    top_candidates: Tuple[Tuple[str, float], ...]


def _safe_norm(vec: np.ndarray) -> float:
    return float(np.linalg.norm(vec))


def _unit(vec: np.ndarray) -> np.ndarray:
    n = _safe_norm(vec)
    if n < 1e-6:
        return np.zeros_like(vec, dtype=np.float32)
    return (vec / n).astype(np.float32)


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _gaussian_score(value: float, target: float, sigma: float) -> float:
    diff = (value - target) / max(sigma, 1e-6)
    return math.exp(-0.5 * diff * diff)


def _range_score(value: float, low: float, high: float, softness: float = 0.2) -> float:
    """Return 1.0 inside [low, high] and fall off smoothly outside."""
    if low <= value <= high:
        return 1.0
    dist = low - value if value < low else value - high
    return math.exp(-0.5 * (dist / max(softness, 1e-6)) ** 2)


def compute_hand_metrics(landmarks: Sequence[Sequence[float]]) -> Optional[HandMetrics]:
    """Compute normalized single-hand metrics from 21 (x, y, z) landmarks."""
    pts = np.asarray(landmarks, dtype=np.float32)
    if pts.shape != (21, 3):
        if pts.ndim == 2 and pts.shape[0] == 21 and pts.shape[1] >= 2:
            padded = np.zeros((21, 3), dtype=np.float32)
            padded[:, :2] = pts[:, :2]
            pts = padded
        else:
            return None

    wrist = pts[0]
    index_mcp = pts[5]
    middle_mcp = pts[9]
    pinky_mcp = pts[17]

    palm_scale = max(_safe_norm(middle_mcp - wrist), _safe_norm(index_mcp - pinky_mcp) * 0.85, 1e-4)
    palm_center = (wrist + index_mcp + middle_mcp + pinky_mcp) * 0.25
    axis = _unit(middle_mcp - wrist)
    palm_normal = _unit(np.cross(index_mcp - wrist, pinky_mcp - wrist))

    extensions = np.zeros(5, dtype=np.float32)
    tips = np.zeros((5, 3), dtype=np.float32)

    for idx, name in enumerate(FINGER_NAMES):
        mcp_i, pip_i, dip_i, tip_i = FINGER_JOINTS[name]
        tips[idx] = pts[tip_i]

        if name == "thumb":
            # Thumb extension: distance from thumb tip to pinky MCP and index MCP vs palm scale.
            tip_to_pinky = _safe_norm(pts[tip_i] - pinky_mcp) / palm_scale
            tip_to_cmc = _safe_norm(pts[tip_i] - pts[mcp_i]) / palm_scale
            raw = 0.65 * ((tip_to_pinky - 0.55) / 0.85) + 0.35 * ((tip_to_cmc - 0.50) / 0.65)
            extensions[idx] = _clamp01(raw)
        else:
            tip_dist = _safe_norm(pts[tip_i] - wrist) / palm_scale
            pip_dist = _safe_norm(pts[pip_i] - wrist) / palm_scale
            # Joint straightness via cosine of (mcp->pip, pip->tip)
            v1 = _unit(pts[pip_i] - pts[mcp_i])
            v2 = _unit(pts[tip_i] - pts[pip_i])
            straight = 0.5 * (float(np.dot(v1, v2)) + 1.0)
            ratio_score = _clamp01((tip_dist - pip_dist * 0.92) / 0.95)
            extensions[idx] = _clamp01(0.55 * ratio_score + 0.45 * straight)

    return HandMetrics(
        wrist=wrist,
        palm_center=palm_center,
        palm_scale=palm_scale,
        axis=axis,
        palm_normal=palm_normal,
        extensions=extensions,
        tips=tips,
    )


def summarize_two_hands(hand_a: HandMetrics, hand_b: HandMetrics) -> TwoHandSummary:
    """Summarize relational geometry between two hands (order-consistent by palm X)."""
    if hand_a.palm_center[0] > hand_b.palm_center[0]:
        hand_a, hand_b = hand_b, hand_a

    mean_scale = max(0.5 * (hand_a.palm_scale + hand_b.palm_scale), 1e-4)
    wrist_dist = _safe_norm(hand_a.wrist - hand_b.wrist) / mean_scale
    palm_dist = _safe_norm(hand_a.palm_center - hand_b.palm_center) / mean_scale

    tip_dists = np.array(
        [_safe_norm(hand_a.tips[i] - hand_b.tips[i]) / mean_scale for i in range(5)],
        dtype=np.float32,
    )
    cross_index_dist = _safe_norm(hand_a.tips[1] - hand_b.palm_center) / mean_scale
    axis_dot = float(np.clip(np.dot(hand_a.axis, hand_b.axis), -1.0, 1.0))
    normal_dot = float(np.clip(np.dot(hand_a.palm_normal, hand_b.palm_normal), -1.0, 1.0))
    mean_axis_y = 0.5 * float(hand_a.axis[1] + hand_b.axis[1])

    return TwoHandSummary(
        mean_scale=mean_scale,
        wrist_dist=wrist_dist,
        palm_dist=palm_dist,
        tip_dists=tip_dists,
        cross_index_dist=cross_index_dist,
        axis_dot=axis_dot,
        normal_dot=normal_dot,
        mean_axis_y=mean_axis_y,
        hand_a=hand_a,
        hand_b=hand_b,
    )


def extract_feature_pair(
    hands: Sequence[Sequence[Sequence[float]]],
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Return `(vec_ab, vec_ba)` normalized 29-dim feature vectors for 1 or 2 hands.

    Using both orderings makes calibrated k-NN matching invariant to hand-slot swaps
    while still preserving asymmetric two-hand configurations (like Dog or Ox).
    """
    metrics = [m for m in (compute_hand_metrics(h) for h in hands[:2]) if m is not None]
    if not metrics:
        return None

    if len(metrics) == 1:
        m = metrics[0]
        # Encode single hand in slot A and zero-padded slot B with flag=0.0
        vec = np.concatenate(
            [
                np.array([0.0], dtype=np.float32),
                m.extensions,
                m.axis,
                m.palm_normal,
                np.zeros(17, dtype=np.float32),
            ]
        )
        return vec, vec

    a, b = metrics[0], metrics[1]
    return _pair_vector(a, b), _pair_vector(b, a)


def _pair_vector(a: HandMetrics, b: HandMetrics) -> np.ndarray:
    summary = summarize_two_hands(a, b)
    # Use explicit (a, b) directional features plus symmetric distances -> 29 dims
    mean_scale = summary.mean_scale
    rel_palm = (b.palm_center - a.palm_center) / mean_scale
    tip_dists = np.array(
        [_safe_norm(a.tips[i] - b.tips[i]) / mean_scale for i in range(5)],
        dtype=np.float32,
    )
    return np.concatenate(
        [
            np.array([1.0], dtype=np.float32),
            a.extensions,
            b.extensions,
            a.axis,
            b.axis,
            np.array(
                [
                    summary.wrist_dist,
                    summary.palm_dist,
                    summary.axis_dot,
                    summary.normal_dot,
                    summary.mean_axis_y,
                ],
                dtype=np.float32,
            ),
            tip_dists,
            rel_palm,
        ]
    ).astype(np.float32)


def classify_geometric(
    hands: Sequence[Sequence[Sequence[float]]],
) -> RecognitionPrediction:
    """Zero-shot geometric scoring for the 12 Naruto hand seals.

    Requires 2 visible hands so casual single-hand movements do not misfire.
    """
    metrics = [m for m in (compute_hand_metrics(h) for h in hands[:2]) if m is not None]
    if len(metrics) < 2:
        return RecognitionPrediction(
            sign_id=None,
            confidence=0.0,
            source="none",
            top_candidates=(),
        )

    s = summarize_two_hands(metrics[0], metrics[1])
    ext_a = s.hand_a.extensions
    ext_b = s.hand_b.extensions
    mean_ext = 0.5 * (ext_a + ext_b)
    max_ext = np.maximum(ext_a, ext_b)
    min_ext = np.minimum(ext_a, ext_b)
    mean_all_a = float(np.mean(ext_a[1:]))
    mean_all_b = float(np.mean(ext_b[1:]))
    hi_hand = max(mean_all_a, mean_all_b)
    lo_hand = min(mean_all_a, mean_all_b)
    perp_score = _gaussian_score(abs(s.axis_dot), 0.0, 0.35)
    close_palms = _range_score(s.palm_dist, 0.1, 1.45, 0.45)

    scores: Dict[str, float] = {}

    # 1. Tiger (寅): palms pressed, index & middle straight up, ring & pinky curled, tips close
    scores["tiger"] = (
        0.24 * _range_score(float(mean_ext[1]), 0.65, 1.0, 0.22)
        + 0.24 * _range_score(float(mean_ext[2]), 0.65, 1.0, 0.22)
        + 0.16 * _range_score(float(mean_ext[3]), 0.0, 0.45, 0.22)
        + 0.14 * _range_score(float(mean_ext[4]), 0.0, 0.45, 0.22)
        + 0.12 * _range_score(float(s.tip_dists[1]), 0.0, 0.75, 0.35)
        + 0.10 * _range_score(s.mean_axis_y, -1.0, -0.35, 0.30)
    ) * close_palms

    # 2. Ram (未): similar upright index+middle, but one hand wraps over / palms not mirrored opposite
    scores["ram"] = (
        0.22 * _range_score(float(mean_ext[1]), 0.60, 1.0, 0.22)
        + 0.22 * _range_score(float(mean_ext[2]), 0.55, 1.0, 0.25)
        + 0.16 * _range_score(float(mean_ext[3]), 0.0, 0.45, 0.22)
        + 0.14 * _range_score(float(mean_ext[4]), 0.0, 0.45, 0.22)
        + 0.14 * _range_score(s.normal_dot, -0.1, 1.0, 0.35)
        + 0.12 * _range_score(s.mean_axis_y, -1.0, -0.25, 0.35)
    ) * close_palms

    # 3. Rat (子): index & middle up, thumbs tucked inward, hands slightly angled/split
    scores["rat"] = (
        0.22 * _range_score(float(mean_ext[1]), 0.60, 1.0, 0.24)
        + 0.20 * _range_score(float(mean_ext[2]), 0.55, 1.0, 0.24)
        + 0.18 * _range_score(float(mean_ext[0]), 0.0, 0.42, 0.20)
        + 0.16 * _range_score(float(mean_ext[3]), 0.0, 0.45, 0.22)
        + 0.12 * _range_score(float(s.tip_dists[1]), 0.35, 1.15, 0.30)
        + 0.12 * _range_score(s.axis_dot, 0.15, 0.85, 0.30)
    ) * close_palms

    # 4. Snake (巳): both hands tightly clasped into interlocking fist
    scores["snake"] = (
        0.24 * _range_score(float(mean_ext[1]), 0.0, 0.42, 0.20)
        + 0.24 * _range_score(float(mean_ext[2]), 0.0, 0.42, 0.20)
        + 0.20 * _range_score(float(mean_ext[3]), 0.0, 0.42, 0.20)
        + 0.16 * _range_score(float(mean_ext[4]), 0.0, 0.42, 0.20)
        + 0.16 * _range_score(s.palm_dist, 0.05, 1.15, 0.35)
    )

    # 5. Horse (午): index tips touching like a tent/triangle, middle/ring/pinky curled
    scores["horse"] = (
        0.28 * _range_score(float(mean_ext[1]), 0.65, 1.0, 0.22)
        + 0.18 * _range_score(float(mean_ext[2]), 0.0, 0.45, 0.22)
        + 0.16 * _range_score(float(mean_ext[3]), 0.0, 0.45, 0.22)
        + 0.14 * _range_score(float(s.tip_dists[1]), 0.0, 0.60, 0.30)
        + 0.14 * _range_score(s.wrist_dist, 0.8, 2.2, 0.45)
        + 0.10 * _range_score(s.axis_dot, -0.5, 0.65, 0.35)
    )

    # 6. Bird (酉): index tips + thumb tips touching in diamond/beak, lower fingers curled
    scores["bird"] = (
        0.22 * _range_score(float(mean_ext[1]), 0.55, 1.0, 0.24)
        + 0.20 * _range_score(float(mean_ext[0]), 0.50, 1.0, 0.25)
        + 0.18 * _range_score(float(s.tip_dists[1]), 0.0, 0.68, 0.32)
        + 0.18 * _range_score(float(s.tip_dists[0]), 0.0, 0.72, 0.32)
        + 0.12 * _range_score(float(mean_ext[3]), 0.0, 0.50, 0.24)
        + 0.10 * _range_score(float(mean_ext[4]), 0.0, 0.50, 0.24)
    ) * _range_score(s.palm_dist, 0.35, 1.85, 0.50)

    # 7. Dog (戌): one hand flat open, other hand closed fist resting on top
    scores["dog"] = (
        0.30 * _range_score(hi_hand, 0.68, 1.0, 0.20)
        + 0.30 * _range_score(lo_hand, 0.0, 0.42, 0.20)
        + 0.22 * _range_score(hi_hand - lo_hand, 0.35, 1.0, 0.18)
        + 0.18 * _range_score(s.palm_dist, 0.15, 1.50, 0.45)
    )

    # 8. Boar (亥): both hands flat open, wrists together, pointing downward/forward
    scores["boar"] = (
        0.20 * _range_score(float(mean_ext[1]), 0.65, 1.0, 0.22)
        + 0.20 * _range_score(float(mean_ext[2]), 0.65, 1.0, 0.22)
        + 0.18 * _range_score(float(mean_ext[3]), 0.60, 1.0, 0.22)
        + 0.14 * _range_score(float(mean_ext[4]), 0.58, 1.0, 0.24)
        + 0.16 * _range_score(s.mean_axis_y, 0.05, 1.0, 0.30)
        + 0.12 * _range_score(s.wrist_dist, 0.15, 1.35, 0.40)
    )

    # 9. Ox (丑): hands perpendicular (one horizontal, one vertical), fingers extended
    scores["ox"] = (
        0.34 * perp_score
        + 0.22 * _range_score(float(mean_ext[1]), 0.58, 1.0, 0.25)
        + 0.22 * _range_score(float(mean_ext[2]), 0.55, 1.0, 0.25)
        + 0.22 * close_palms
    )

    # 10. Monkey (申): both hands open & flat, crossed/perpendicular, palms flat together
    scores["monkey"] = (
        0.24 * perp_score
        + 0.22 * _range_score(lo_hand, 0.62, 1.0, 0.22)
        + 0.22 * _range_score(hi_hand, 0.65, 1.0, 0.22)
        + 0.16 * _range_score(s.normal_dot, -0.35, 1.0, 0.35)
        + 0.16 * _range_score(s.palm_dist, 0.25, 1.75, 0.45)
    )

    # 11. Dragon (辰): loosely interlocked/curled fingers with crossed thumbs
    scores["dragon"] = (
        0.24 * _range_score(float(mean_ext[1]), 0.25, 0.65, 0.22)
        + 0.24 * _range_score(float(mean_ext[2]), 0.25, 0.65, 0.22)
        + 0.18 * _range_score(float(mean_ext[3]), 0.20, 0.65, 0.22)
        + 0.18 * _range_score(float(s.tip_dists[0]), 0.0, 0.85, 0.35)
        + 0.16 * _range_score(s.palm_dist, 0.15, 1.35, 0.40)
    )

    # 12. Hare (卯): pinky extended on one hand while other hand wraps/curls
    scores["hare"] = (
        0.30 * _range_score(float(max_ext[4]), 0.62, 1.0, 0.22)
        + 0.24 * _range_score(float(min_ext[1]), 0.0, 0.52, 0.24)
        + 0.24 * _range_score(float(min_ext[2]), 0.0, 0.52, 0.24)
        + 0.22 * close_palms
    )

    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    best_id, best_score = ranked[0]
    return RecognitionPrediction(
        sign_id=best_id if best_score >= 0.45 else None,
        confidence=float(np.clip(best_score, 0.0, 1.0)),
        source="geometric",
        top_candidates=tuple((sid, float(sc)) for sid, sc in ranked[:4]),
    )


class CustomSignClassifier:
    """Persistently stores user-calibrated landmark samples and runs weighted k-NN."""

    def __init__(self, storage_path: Path) -> None:
        self.storage_path = storage_path
        self.samples: Dict[str, List[List[float]]] = {}
        self.load()

    def load(self) -> None:
        if not self.storage_path.exists():
            self.samples = {}
            return
        try:
            data = json.loads(self.storage_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                self.samples = {
                    k: v
                    for k, v in data.items()
                    if k in SIGN_ORDER and isinstance(v, list)
                }
        except (OSError, json.JSONDecodeError):
            self.samples = {}

    def save(self) -> None:
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        self.storage_path.write_text(
            json.dumps(self.samples, indent=2),
            encoding="utf-8",
        )

    def sample_counts(self) -> Dict[str, int]:
        return {sid: len(self.samples.get(sid, [])) for sid in SIGN_ORDER}

    def add_sample(self, sign_id: str, hands: Sequence[Sequence[Sequence[float]]]) -> bool:
        if sign_id not in SIGN_ORDER:
            return False
        pair = extract_feature_pair(hands)
        if pair is None:
            return False
        vec_ab, _ = pair
        bucket = self.samples.setdefault(sign_id, [])
        bucket.append([round(float(x), 5) for x in vec_ab])
        # Cap samples per sign so JSON stays compact and fast.
        if len(bucket) > 80:
            del bucket[:-80]
        return True

    def clear_sign(self, sign_id: str) -> None:
        if sign_id in self.samples:
            del self.samples[sign_id]
            self.save()

    def predict(
        self,
        hands: Sequence[Sequence[Sequence[float]]],
        k: int = 5,
    ) -> Optional[RecognitionPrediction]:
        if not self.samples:
            return None
        pair = extract_feature_pair(hands)
        if pair is None:
            return None
        vec_ab, vec_ba = pair

        distances: List[Tuple[float, str]] = []
        for sign_id, vecs in self.samples.items():
            for raw in vecs:
                if len(raw) != len(vec_ab):
                    continue
                target = np.asarray(raw, dtype=np.float32)
                # Require matching hand-count flag (1 hand vs 2 hands)
                if abs(float(target[0]) - float(vec_ab[0])) > 0.5:
                    continue
                d = min(
                    float(np.linalg.norm(vec_ab - target)),
                    float(np.linalg.norm(vec_ba - target)),
                )
                distances.append((d, sign_id))

        if not distances:
            return None

        distances.sort(key=lambda item: item[0])
        top = distances[: max(1, min(k, len(distances)))]

        weighted: Dict[str, float] = {}
        for d, sid in top:
            w = math.exp(-0.5 * (d / 0.85) ** 2)
            weighted[sid] = weighted.get(sid, 0.0) + w

        total_w = sum(weighted.values())
        if total_w <= 1e-6:
            return None

        # Convert nearest distance + vote share into a calibrated [0, 1] confidence.
        nearest_dist = top[0][0]
        proximity_conf = math.exp(-0.5 * (nearest_dist / 1.10) ** 2)
        ranked = sorted(
            ((sid, (w / total_w) * proximity_conf) for sid, w in weighted.items()),
            key=lambda item: item[1],
            reverse=True,
        )
        best_id, best_conf = ranked[0]
        return RecognitionPrediction(
            sign_id=best_id if best_conf >= 0.45 else None,
            confidence=float(np.clip(best_conf, 0.0, 1.0)),
            source="calibrated",
            top_candidates=tuple(ranked[:4]),
        )


class HybridSignClassifier:
    """Combines user-calibrated k-NN predictions with zero-shot geometric scoring."""

    def __init__(self, custom_classifier: CustomSignClassifier) -> None:
        self.custom = custom_classifier

    def classify(
        self,
        hands: Sequence[Sequence[Sequence[float]]],
    ) -> RecognitionPrediction:
        geom = classify_geometric(hands)
        calib = self.custom.predict(hands)

        if calib is not None and calib.sign_id is not None:
            if calib.confidence >= 0.62 or calib.confidence >= geom.confidence + 0.05:
                return calib
        return geom


class SignStabilizer:
    """Debounces frame-by-frame predictions into stable locked hand-seal events."""

    def __init__(
        self,
        window_size: int = 8,
        min_confidence: float = 0.56,
        hold_seconds: float = 0.35,
    ) -> None:
        self.window_size = window_size
        self.min_confidence = min_confidence
        self.hold_seconds = hold_seconds
        self._recent: Deque[Optional[str]] = deque(maxlen=window_size)
        self._candidate_id: Optional[str] = None
        self._candidate_since: float = 0.0
        self._last_locked_id: Optional[str] = None
        self._last_lock_time: float = -10.0

    def reset(self) -> None:
        self._recent.clear()
        self._candidate_id = None
        self._candidate_since = 0.0
        self._last_locked_id = None

    def update(
        self,
        prediction: RecognitionPrediction,
        now: float,
    ) -> Tuple[Optional[str], float, Optional[str]]:
        """Process one frame's prediction.

        Returns `(current_stable_sign, hold_progress_0_to_1, newly_locked_sign)`.
        """
        valid_id = (
            prediction.sign_id
            if prediction.sign_id is not None and prediction.confidence >= self.min_confidence
            else None
        )
        self._recent.append(valid_id)

        counts = Counter(x for x in self._recent if x is not None)
        if not counts:
            self._candidate_id = None
            self._last_locked_id = None
            return None, 0.0, None

        top_id, top_count = counts.most_common(1)[0]
        majority_needed = max(2, len(self._recent) // 2)
        if top_count < majority_needed:
            self._candidate_id = None
            return None, 0.0, None

        if top_id != self._candidate_id:
            self._candidate_id = top_id
            self._candidate_since = now

        elapsed = max(0.0, now - self._candidate_since)
        progress = _clamp01(elapsed / max(self.hold_seconds, 1e-4))

        newly_locked: Optional[str] = None
        if progress >= 1.0 and (
            top_id != self._last_locked_id or (now - self._last_lock_time) >= 1.2
        ):
            newly_locked = top_id
            self._last_locked_id = top_id
            self._last_lock_time = now

        return top_id, progress, newly_locked
