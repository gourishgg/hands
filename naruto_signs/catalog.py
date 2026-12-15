"""Catalog of the 12 Naruto Shinobi hand seals and Jutsu combinations."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class HandSignSpec:
    """Metadata and visual instructions for a single Naruto hand seal."""

    id: str
    name: str
    romaji: str
    kanji: str
    hotkey: str
    element: str
    color: Tuple[int, int, int]
    single_animation: str
    how_to_form: str


@dataclass(frozen=True)
class JutsuSpec:
    """A named Naruto Jutsu triggered by a sequence of hand seals."""

    id: str
    name: str
    japanese: str
    kanji: str
    sequence: Tuple[str, ...]
    animation: str
    sound: str
    color: Tuple[int, int, int]
    description: str


HAND_SIGNS: Tuple[HandSignSpec, ...] = (
    HandSignSpec(
        id="rat",
        name="Rat",
        romaji="Ne",
        kanji="子",
        hotkey="1",
        element="Shadow / Yang",
        color=(140, 175, 255),
        single_animation="rasengan",
        how_to_form="Clasp hands with index & middle fingers pointing straight up together; thumbs tucked, ring & pinky interlaced.",
    ),
    HandSignSpec(
        id="ox",
        name="Ox",
        romaji="Ushi",
        kanji="丑",
        hotkey="2",
        element="Lightning",
        color=(90, 220, 255),
        single_animation="chidori",
        how_to_form="Hold right hand horizontal with fingers extended; place left hand vertical over it, fingers resting across.",
    ),
    HandSignSpec(
        id="tiger",
        name="Tiger",
        romaji="Tora",
        kanji="寅",
        hotkey="3",
        element="Fire",
        color=(255, 115, 45),
        single_animation="fireball",
        how_to_form="Press palms together with both index & middle fingers raised straight together and thumbs pressed parallel.",
    ),
    HandSignSpec(
        id="hare",
        name="Hare",
        romaji="U",
        kanji="卯",
        hotkey="4",
        element="Lightning / Earth",
        color=(135, 240, 195),
        single_animation="raikiri",
        how_to_form="Extend right pinky & ring slightly while clasping left fingers around the right fist/palm.",
    ),
    HandSignSpec(
        id="dragon",
        name="Dragon",
        romaji="Tatsu",
        kanji="辰",
        hotkey="5",
        element="Water / Chakra",
        color=(70, 170, 255),
        single_animation="wood_style",
        how_to_form="Interlock both hands loosely with left thumb crossing over right thumb and fingers folded inward.",
    ),
    HandSignSpec(
        id="snake",
        name="Snake",
        romaji="Mi",
        kanji="巳",
        hotkey="6",
        element="Earth / Summon",
        color=(210, 140, 255),
        single_animation="summoning",
        how_to_form="Clasp both hands together into a tight interlocking fist with all fingers curled and thumbs side-by-side.",
    ),
    HandSignSpec(
        id="horse",
        name="Horse",
        romaji="Uma",
        kanji="午",
        hotkey="7",
        element="Fire",
        color=(255, 155, 65),
        single_animation="eight_gates",
        how_to_form="Touch both index fingertips to form a pointed tent/triangle while remaining fingers interlace below.",
    ),
    HandSignSpec(
        id="ram",
        name="Ram",
        romaji="Hitsuji",
        kanji="未",
        hotkey="8",
        element="Clone / Chakra",
        color=(230, 235, 255),
        single_animation="shadow_clone",
        how_to_form="Index & middle fingers upright together, left hand wrapping over right with thumbs overlapping.",
    ),
    HandSignSpec(
        id="monkey",
        name="Monkey",
        romaji="Saru",
        kanji="申",
        hotkey="9",
        element="Wind / Lightning",
        color=(120, 235, 255),
        single_animation="rasenshuriken",
        how_to_form="Hold both hands flat and perpendicular (one flat palm down/across the other hand's back), thumbs tucked.",
    ),
    HandSignSpec(
        id="bird",
        name="Bird",
        romaji="Tori",
        kanji="酉",
        hotkey="0",
        element="Wind / Summon",
        color=(190, 255, 140),
        single_animation="flying_raijin",
        how_to_form="Angle both index fingertips and thumbs together to form a beak/diamond; interlock lower fingers.",
    ),
    HandSignSpec(
        id="dog",
        name="Dog",
        romaji="Inu",
        kanji="戌",
        hotkey="-",
        element="Earth",
        color=(215, 165, 95),
        single_animation="earth_wall",
        how_to_form="Hold left hand open flat (palm facing inward/down) and rest a closed right fist on top of it.",
    ),
    HandSignSpec(
        id="boar",
        name="Boar",
        romaji="I",
        kanji="亥",
        hotkey="=",
        element="Earth / Summon",
        color=(255, 110, 150),
        single_animation="earth_wall",
        how_to_form="Press wrists together with both flat palms facing downward and fingers angled toward the floor/camera.",
    ),
)

SIGN_BY_ID: Dict[str, HandSignSpec] = {sign.id: sign for sign in HAND_SIGNS}
SIGN_ORDER: Tuple[str, ...] = tuple(sign.id for sign in HAND_SIGNS)


JUTSU_CATALOG: Tuple[JutsuSpec, ...] = (
    JutsuSpec(
        id="shadow_clone",
        name="Shadow Clone Jutsu",
        japanese="Kage Bunshin no Jutsu",
        kanji="影分身の術",
        sequence=("tiger", "ram"),
        animation="shadow_clone",
        sound="smoke",
        color=(220, 235, 255),
        description="Creates multiple chakra clones amidst a burst of ninja smoke.",
    ),
    JutsuSpec(
        id="chidori",
        name="Chidori",
        japanese="Chidori (One Thousand Birds)",
        kanji="千鳥",
        sequence=("ox", "hare", "monkey"),
        animation="chidori",
        sound="lightning",
        color=(80, 225, 255),
        description="Concentrates crackling lightning chakra into your palm.",
    ),
    JutsuSpec(
        id="water_dragon",
        name="Water Style: Water Dragon",
        japanese="Suiton: Suiryūdan no Jutsu",
        kanji="水遁・水龍弾の術",
        sequence=("tiger", "snake", "tiger"),
        animation="water_dragon",
        sound="water",
        color=(65, 175, 255),
        description="Unleashes a surging spiral dragon torrent of water chakra.",
    ),
    JutsuSpec(
        id="rasengan",
        name="Rasengan Chakra Surge",
        japanese="Rasengan",
        kanji="螺旋丸",
        sequence=("dragon", "rat", "tiger"),
        animation="rasengan",
        sound="chakra",
        color=(100, 210, 255),
        description="Spins compressed chakra ribbons into a glowing vortex sphere.",
    ),
    JutsuSpec(
        id="earth_wall",
        name="Earth Style: Mud Wall",
        japanese="Doton: Doryūheki",
        kanji="土遁・土流壁",
        sequence=("tiger", "hare", "boar", "dog"),
        animation="earth_wall",
        sound="earth",
        color=(215, 160, 85),
        description="Raises formidable jagged stone pillars from the earth.",
    ),
    JutsuSpec(
        id="summoning",
        name="Summoning Jutsu",
        japanese="Kuchiyose no Jutsu",
        kanji="口寄せの術",
        sequence=("boar", "dog", "bird", "monkey", "ram"),
        animation="summoning",
        sound="summon",
        color=(235, 75, 115),
        description="Inscribes a rotating space-time sealing circle across the dojo.",
    ),
    JutsuSpec(
        id="fireball",
        name="Fire Style: Fireball Jutsu",
        japanese="Katon: Gōkakyū no Jutsu",
        kanji="火遁・豪火球の術",
        sequence=("snake", "ram", "monkey", "boar", "horse", "tiger"),
        animation="fireball",
        sound="fire",
        color=(255, 110, 40),
        description="Breathes a colossal blazing sphere of roaring flames.",
    ),
    JutsuSpec(
        id="raikiri",
        name="Lightning Blade (Raikiri)",
        japanese="Raikiri",
        kanji="雷切",
        sequence=("ox", "dog", "tiger"),
        animation="raikiri",
        sound="lightning",
        color=(130, 240, 255),
        description="Channels concentrated lightning capable of slicing through a bolt.",
    ),
    JutsuSpec(
        id="rasenshuriken",
        name="Wind Style: Rasenshuriken",
        japanese="Fūton: Rasenshuriken",
        kanji="風遁・螺旋手裏剣",
        sequence=("ram", "bird", "rat"),
        animation="rasenshuriken",
        sound="wind",
        color=(120, 255, 240),
        description="Surrounds a spinning Rasengan with four razor-sharp wind blades.",
    ),
    JutsuSpec(
        id="amaterasu",
        name="Amaterasu",
        japanese="Amaterasu",
        kanji="天照",
        sequence=("bird", "snake", "tiger"),
        animation="amaterasu",
        sound="amaterasu",
        color=(235, 55, 75),
        description="Ignites inextinguishable jet-black flames from Mangekyō chakra.",
    ),
    JutsuSpec(
        id="wood_style",
        name="Wood Style: Deep Forest",
        japanese="Mokuton: Jukai Kōtan",
        kanji="木遁・樹界降誕",
        sequence=("snake", "dragon", "ram"),
        animation="wood_style",
        sound="earth",
        color=(95, 225, 130),
        description="Sprouts living chakra trees and vines across the battlefield.",
    ),
    JutsuSpec(
        id="eight_gates",
        name="Eight Gates Release",
        japanese="Hachimon Tonkō",
        kanji="八門遁甲",
        sequence=("horse", "tiger", "dragon"),
        animation="eight_gates",
        sound="gates",
        color=(255, 85, 85),
        description="Unleashes explosive crimson steam and physical chakra shockwaves.",
    ),
    JutsuSpec(
        id="flying_raijin",
        name="Flying Raijin",
        japanese="Hiraishin no Jutsu",
        kanji="飛雷神の術",
        sequence=("rat", "bird", "dog"),
        animation="flying_raijin",
        sound="flash",
        color=(255, 215, 75),
        description="Warps instantaneously in a golden flash of space-time kunai runes.",
    ),
    JutsuSpec(
        id="tsukuyomi",
        name="Tsukuyomi",
        japanese="Tsukuyomi",
        kanji="月読",
        sequence=("ram", "horse", "bird"),
        animation="tsukuyomi",
        sound="genjutsu",
        color=(215, 45, 95),
        description="Casts an eerie crimson blood-moon genjutsu with Sharingan rings.",
    ),
    JutsuSpec(
        id="reaper_seal",
        name="Reaper Death Seal",
        japanese="Shiki Fūjin",
        kanji="屍鬼封尽",
        sequence=("snake", "boar", "ram", "hare"),
        animation="reaper_seal",
        sound="summon",
        color=(180, 110, 255),
        description="Summons a spectral sealing vortex of soul-binding chakra.",
    ),
)

JUTSU_BY_ID: Dict[str, JutsuSpec] = {jutsu.id: jutsu for jutsu in JUTSU_CATALOG}


def match_jutsu_sequence(history: List[str]) -> Optional[JutsuSpec]:
    """Return the matching JutsuSpec if the tail of `history` completes a combo."""
    if not history:
        return None
    # Prefer the longest matching sequence if multiple tails match.
    for jutsu in sorted(JUTSU_CATALOG, key=lambda j: len(j.sequence), reverse=True):
        seq_len = len(jutsu.sequence)
        if len(history) >= seq_len and tuple(history[-seq_len:]) == jutsu.sequence:
            return jutsu
    return None


def prefix_matches(history: List[str]) -> List[Tuple[JutsuSpec, int]]:
    """Return list of `(JutsuSpec, matched_prefix_length)` for partial combos in progress."""
    if not history:
        return []
    matches: List[Tuple[JutsuSpec, int]] = []
    for jutsu in JUTSU_CATALOG:
        max_k = min(len(history), len(jutsu.sequence) - 1)
        for k in range(max_k, 0, -1):
            if tuple(history[-k:]) == jutsu.sequence[:k]:
                matches.append((jutsu, k))
                break
    return sorted(matches, key=lambda item: (-item[1], len(item[0].sequence)))
