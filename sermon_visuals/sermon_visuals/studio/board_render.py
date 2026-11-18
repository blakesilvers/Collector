"""Filling-board rendering: the timeline solver, just-in-time clearing between boards and the board renderer.

Inputs are the resolved plan (`board_plan`), one layout per board (`board_layout`) and a picture per picture element
(`library`). Nothing here decides what is drawn or where; it decides when, and draws it.

1. `solve_timeline` (pure) gives every element a draw window that finishes on its anchor word: a picture is within
   10% of finished 0.10 s after its word starts (the moment calibrated per picture), a code-drawn stroke ends 0.10 s
   after its word starts, lettering starts writing 0.12 s before its first word, a puffed object appears 0.15 s
   before its word. At most two things draw on at once (a label and the picture it names count as one). A picture
   that a label, arrow or counter points at starts drawing no later than that element finishes. Between boards the
   old board fades to blank paper over 0.4 s, ending exactly when the next board's first element starts drawing,
   and starting at least 0.5 s after the old board's last element finished; but a reading that begins in a board's
   last seconds after everything on it has landed belongs to what follows (`band_windows`), and the board has
   cleared before that reading starts (the last board too). Nothing is ever under the scripture band: what is on
   screen while a band is up was laid out above it, and an element laid out in the band's room starts drawing only
   once the band has gone (`band_conflicts` checks the finished schedule). Conflicts are resolved in the order of
   design section 7: shorten draw lengths, latest first; shorten the hold to 0.2 s; drop a connector or free label
   that ends the old board; drop the lower-priority element of the pair. A drop is returned as a
   `board_plan.ChangeRequest` (the plan owner applies it with its dependency closure), never made here, unless the
   caller asks for a final pass that may not ask (`allow_changes=False`).
2. `BoardRenderer` subclasses `render.Renderer` without changing it: `_base` returns the board at time t and `frame`
   adds the inherited scripture band (`_draw_verse`, the same overlays as `verses.build_overlays` makes for every
   other mode), the optional chapter card and the progress bar. Pictures are drawn on with `drawon.ShotBuild`
   time-scaled to their window; connectors, brackets, braces, tallies and strikes are drawn in code with a slight
   hand wobble; lettering is written on stroke by stroke (left to right) when the pen-stroke packages are present,
   otherwise wiped on left to right; the one puff uses `drawon.draw_puff`.
3. `render_board` is a copy of `render.render`'s ffmpeg loop (same encoder settings and audio mapping) that renders
   any stretch of the clip and writes `<name>.partial.mp4`, renamed only when ffmpeg exits cleanly.
"""

from __future__ import annotations

import json
import logging
import math
import subprocess
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .. import compose, verses
from . import board_plan as bp
from . import drawon, render
from .board_layout import UNDERLINE, Layout, Mark, Placed, band_top_of, fit_board
from .theme import INK, Theme

log = logging.getLogger(__name__)

# ---------------------------------------------------------------- timing (seconds)
LAND = bp.LAND                  # a drawn element is within 10% of finished this long after its word starts
LABEL_LEAD = bp.LABEL_LEAD      # lettering starts this long before its first word
LINK_LEAD = bp.LINK_LEAD        # how far a pointing element may land before the picture it points at
TOLERANCE = 0.15                # each element lands on its word within this
MIN_LEN = {"picture": 0.8, "stroke": 0.35, "counter": 0.35, "label": 0.3}
FLOOR = 0.3                     # the least any element draws in (at the clip's start)
PICTURE_LEN = (0.8, 3.2)        # clamp of 0.9 x sqrt(ink area / 40,000 px at 1080p)
PICTURE_K, PICTURE_AREA = 0.9, 40000.0
STROKE_LEN = (0.5, 0.7)         # by length along the path
LABEL_LEN = (0.45, 1.1)         # the spoken length of its words, clamped
UNDERLINE_LEN = 0.3
CLEAR = 0.4                     # a board fades to blank paper over this
HOLD, HOLD_MIN = 0.5, 0.2       # the old board's last element is seen complete this long before the fade starts
MAX_AT_ONCE = 2
PUFF_EARLY = 0.15               # the puffed object appears this long before its word...
PUFF_LEAD = 0.14                # ...and the puff starts this long before that
PUFF_IN = 0.06                  # the object comes in over this under the puff
FINISHED = 0.10                 # "landed": within this share of the finished picture (as the mock's measure.py)
DEFAULT_F90 = 0.8               # share of a picture's draw at which it is within 10% of finished, uncalibrated
FADE_IN = 0.4                   # a picture whose drawing analysis failed fades in over this instead
STEP = 0.05                     # shortening step of the solver
PAPER = (255, 255, 255)
CONNECTOR_KINDS = ("arrow", "line")
STROKE_KINDS = ("arrow", "line", "bracket", "brace", "timeline", "strike")


# ================================================================ the schedule

@dataclass
class Slot:
    """When one element draws. `start` its first change, `end` finished (baked from then on), `land` the moment it
    reads as landed (picture: within 10% of finished; stroke: its end; label: its first word, writing having started
    LABEL_LEAD before; puff: the object fully in), `target` where `land` should be."""
    id: str
    board: str
    kind: str                   # picture | puff | stroke | counter | label
    anchor: float               # the anchor word's start
    target: float
    start: float = 0.0
    end: float = 0.0
    land: float = 0.0
    length: float = 0.0         # the drawing (label: the writing, without the underline)
    preferred: float = 0.0
    min_len: float = 0.0
    extra: float = 0.0          # label: the underline after the writing
    f: float = 1.0              # picture: share of `length` at which it lands
    unit: str = ""              # draw-on unit: a label naming a picture shares the picture's
    points_at: tuple[str, ...] = ()   # pictures it refers to (they must start drawing before this ends)
    priority: float = 0.0
    connector: bool = False     # arrow or line
    free_label: bool = False
    not_before: float = -1e9    # it may not start before this (laid out in the band's area: after the band)

    @property
    def error(self) -> float:
        return self.land - self.target


@dataclass
class Clear:
    board: str                  # the board that fades out
    start: float
    end: float                  # the next board's first element starts drawing here, or a reading handed to
                                # the next board starts
    next_board: str             # "" after the last board
    hold: float


@dataclass
class Schedule:
    slots: dict[str, Slot]
    clears: list[Clear]
    boards: list[str]                            # boards with anything to draw, in order
    shown: dict[str, tuple[float, float]]        # board -> (from, until): its canvas is the base in [from, until)
    notes: list[str] = field(default_factory=list)
    dropped: list[tuple[str, str]] = field(default_factory=list)   # (element id, reason), allow_changes=False only

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Schedule":
        slots = {k: Slot(**{**v, "points_at": tuple(v.get("points_at", ()))}) for k, v in d["slots"].items()}
        return cls(slots, [Clear(**c) for c in d["clears"]], list(d["boards"]),
                   {k: tuple(v) for k, v in d["shown"].items()}, list(d.get("notes", [])),
                   [tuple(x) for x in d.get("dropped", [])])

    def board_slots(self, board: str) -> list[Slot]:
        return sorted((s for s in self.slots.values() if s.board == board), key=lambda s: (s.start, s.id))

    def max_error(self) -> float:
        return max((abs(s.error) for s in self.slots.values()), default=0.0)


def _g(o: Any, name: str, default: Any = None) -> Any:
    v = getattr(o, name, default)
    return default if v is None else v


def _priority(e: Any) -> float:
    kind = str(_g(e, "kind", ""))
    if kind == "label":
        return bp.PRIORITY["label"] if _g(e, "names", "") else bp.PRIORITY["free_label"]
    if kind == "picture" and _g(e, "shows", "") == "aesthetic":
        return bp.PRIORITY["picture"] - 0.5
    return bp.PRIORITY.get(kind, 2)


def _path_len(paths: Sequence[Sequence[Sequence[float]]]) -> float:
    total = 0.0
    for p in paths:
        a = np.asarray(p, np.float64)
        if len(a) > 1:
            total += float(np.hypot(*np.diff(a, axis=0).T).sum())
    return total


def picture_length(box: Sequence[int], H: int) -> float:
    """Preferred draw length of a picture shown in `box` (frame pixels of a frame H tall): longer for bigger items."""
    area = max(box[2] - box[0], 1) * max(box[3] - box[1], 1) * (1080.0 / max(H, 1)) ** 2
    return float(np.clip(PICTURE_K * math.sqrt(area / PICTURE_AREA), *PICTURE_LEN))


def stroke_length(paths: Sequence[Sequence[Sequence[float]]], H: int) -> float:
    return STROKE_LEN[0] + (STROKE_LEN[1] - STROKE_LEN[0]) * min(1.0, _path_len(paths) / (0.6 * max(H, 1)))


def _windows(readings: Iterable[Any]) -> list[tuple[float, float]]:
    out = []
    for r in readings or ():
        if isinstance(r, Mapping):
            out.append((float(r["start"]), float(r["end"])))
        elif isinstance(r, (tuple, list)):
            out.append((float(r[0]), float(r[1])))
        else:
            out.append((float(r.start), float(r.end)))
    return out


def _boards(plan: Any) -> list[Any]:
    return list(_g(plan, "boards", plan))


# ---------------------------------------------------------------- which band each board shows under

HANDOVER = 4.0          # a reading that begins in a board's last this-many seconds (or after its last sentence)...
HANDOVER_GAP = 1.0      # ...and at least this long after the board's last element's word belongs to the next board:
                        # the board clears before it, so a reading at its very end does not cost it the band's room
LEAD_MAX = PICTURE_LEN[1]   # the earliest any element starts drawing before its word (a long picture)
AFTER_BAND = 0.05       # an element laid out in the band's area starts drawing this long after the band has gone


@dataclass
class BoardBands:
    """The scripture bands one board is seen under. `windows`: the (start, end) band windows that can be up while
    something of the board is on screen; everything on screen during one of them stays above the band zone.
    `clear_by`: when the board must have cleared, because the next reading belongs to the next board (None: it
    clears just in time for the next board, or stays to the end of the clip)."""
    windows: list[tuple[float, float]]
    clear_by: float | None = None

    @property
    def last_end(self) -> float | None:
        return max((z for _, z in self.windows), default=None)


def _earliest_draw(board: Any, words: Sequence[Any] | None) -> float:
    """The earliest moment anything of the board can start drawing: a picture up to LEAD_MAX before its word, a
    label LABEL_LEAD before its first word."""
    t = math.inf
    for e in _g(board, "elements", []):
        a = float(e.anchor_time)
        t = min(t, a - LEAD_MAX)
        first = _g(e, "word_first", None)
        if e.kind == "label" and words is not None and first is not None and 0 <= first < len(words):
            t = min(t, float(words[first].s) - LABEL_LEAD)
    return t


def band_windows(boards: Sequence[Any], windows: Sequence[tuple[float, float]], words: Sequence[Any] | None = None,
                 duration: float | None = None) -> dict[str, BoardBands]:
    """Which band windows each board is seen under, from the plan alone (anchors and readings), so layout and the
    timeline agree. A board is on screen from its first element's drawing to the next board's first element (just
    in time clearing), or to the end of the clip. A reading that begins after the board's last element has landed
    (HANDOVER_GAP) and in its last HANDOVER seconds, or after its last sentence, is handed to the next board: the
    board clears before that reading starts, and does not keep its bottom strip clear for it. Boards with nothing
    on them are left out."""
    live = [b for b in boards if _g(b, "elements", [])]
    ws = sorted((float(a), float(z)) for a, z in windows)
    out: dict[str, BoardBands] = {}
    for k, b in enumerate(live):
        nxt = live[k + 1] if k + 1 < len(live) else None
        end = (min(float(e.anchor_time) for e in nxt.elements) if nxt is not None
               else (float(duration) if duration is not None else math.inf))
        last = max(float(e.anchor_time) for e in b.elements)
        clear_by = next((a for a, _ in ws if last + HANDOVER_GAP <= a < end and a >= float(b.end) - HANDOVER), None)
        if clear_by is not None:
            end = clear_by
        first = _earliest_draw(b, words)
        out[b.id] = BoardBands([(a, z) for a, z in ws if a < end and z > first], clear_by)
    return out


def _layout_for(layouts: Any, board: Any) -> Layout | None:
    if isinstance(layouts, Mapping):
        return layouts.get(board.id)
    for b, lay in layouts:
        if (b is board) or getattr(b, "id", b) == board.id:
            return lay
    return None


def _place(s: Slot, clip_start: float, duration: float) -> None:
    """Start, end and landing moment from the slot's length, kept inside the clip (and, for an element laid out in
    the band's area, after the band has gone: `not_before`)."""
    clip_start = max(clip_start, s.not_before)
    if s.kind == "puff":
        appear = s.target - PUFF_IN
        s.start, s.end = appear - PUFF_LEAD, appear - PUFF_LEAD + drawon.PUFF_SECONDS
        if s.start < clip_start:
            s.start, s.end = clip_start, clip_start + drawon.PUFF_SECONDS
        s.land = s.start + PUFF_LEAD + PUFF_IN
    elif s.kind == "picture":
        s.start = s.target - s.f * s.length
        if s.start < clip_start:      # the word is in the clip's first moments: draw in whatever time there is
            s.start = clip_start
            s.length = s.min_len = max(FLOOR, (s.target - clip_start) / max(s.f, 1e-6))
        s.end = s.start + s.length
        if s.end > duration:          # keep the landing if it can, finish on the last frame
            room = (duration - s.target) / (1.0 - s.f) if s.f < 1.0 else s.length
            s.length = s.min_len = max(FLOOR, min(s.length, room))
            s.end = duration
            s.start = max(clip_start, s.end - s.length)
            s.length = s.end - s.start
        s.land = s.start + s.f * s.length
    elif s.kind in ("stroke", "counter"):
        s.end = min(s.target, duration)
        s.start = s.end - s.length
        if s.start < clip_start:
            s.start = clip_start
            s.end = min(max(s.end, clip_start + FLOOR), duration)
            s.length = s.min_len = s.end - s.start
        s.land = s.end
    else:   # label
        s.start = max(s.target - LABEL_LEAD, clip_start)
        s.end = s.start + s.length + s.extra
        if s.end > duration:
            k = max(duration - s.start, FLOOR) / max(s.length + s.extra, 1e-6)
            s.length, s.extra = s.length * k, s.extra * k
            s.end = s.start + s.length + s.extra
        s.land = s.target


def _in_band_zone(lay: Layout, placed: Placed | None, mark: Mark | None) -> bool:
    """Whether a late element (one the layout let use the band's area) reaches into the band zone."""
    z = lay.band_zone_top
    if z is None:
        return False
    if placed is not None:
        return not placed.early and placed.box[3] > z
    if mark is not None:
        return not mark.early and any(pt[1] > z - 2 * lay.stroke_px for path in mark.paths for pt in path)
    return False


def solve_timeline(plan: Any, layouts: Any, readings: Iterable[Any] = (), duration: float | None = None, *,
                   words: Sequence[Any] | None = None, f90: Mapping[str, float] | None = None, clip_start: float = 0.0,
                   H: int = 1080, allow_changes: bool = True) -> Schedule | bp.ChangeRequest:
    """Draw windows for every laid-out element of every board, and the clears between boards.

    plan: a ResolvedPlan (or a list of resolved boards), in board order. layouts: {board id: Layout} or (board,
    Layout) pairs as `fit_board` returns them; elements the layout dropped are not drawn. readings: the scripture
    band windows (`ResolvedPlan.readings` dicts with start/end, or (start, end) pairs). duration: the clip's length
    (seconds); nothing starts before `clip_start` or ends after `duration`. words: the clip's word timings (labels
    write for the spoken length of their words). f90: picture element id -> share of its draw at which it is within
    10% of finished (`prepare_pictures` calibrates it). Returns a Schedule, or a ChangeRequest asking the plan owner
    to drop one element when the rules cannot all hold (with allow_changes=False the element is left out here and
    listed in `Schedule.dropped`)."""
    boards = _boards(plan)
    bands = _windows(readings)
    f90 = dict(f90 or {})
    end_of_clip = float(duration) if duration is not None else max((b.end for b in boards), default=0.0) + 5.0
    seen_under = band_windows([b for b in boards if _layout_for(layouts, b) is not None], bands, words, end_of_clip)

    def clear_by(bid: str) -> float | None:
        """When the board must have cleared: before a reading handed to the next board, and before any band it was
        not laid out for (one that starts once its first element is drawing: the next board's first element was
        dropped, say, and this board would otherwise stay on screen into it)."""
        u = seen_under.get(bid)
        if u is None:
            return None
        mine = [s.start for s in slots.values() if s.board == bid]
        if not mine:
            return u.clear_by
        t0 = min(mine)
        later = [a for a, z in bands if (a, z) not in u.windows and a >= t0]
        return min(later + ([u.clear_by] if u.clear_by is not None else []), default=None)
    slots: dict[str, Slot] = {}
    notes: list[str] = []
    order: list[str] = []
    gone: list[tuple[str, str]] = []
    for b in boards:
        lay = _layout_for(layouts, b)
        if lay is None:
            continue
        by_id = {e.id: e for e in b.elements}
        for e in sorted(b.elements, key=lambda e: (e.anchor_time, _g(e, "anchor_index", 0), e.id)):
            placed: Placed | None = lay.elements.get(e.id)
            mark: Mark | None = lay.marks.get(e.id)
            if placed is None and mark is None:
                continue
            kind = placed.kind if placed is not None else "stroke"
            s = Slot(e.id, b.id, kind, float(e.anchor_time), float(e.anchor_time) + LAND, priority=_priority(e),
                     connector=e.kind in CONNECTOR_KINDS, free_label=(e.kind == "label" and not _g(e, "names", "")))
            if kind == "picture":
                if _g(e, "puff", False) and placed.puff_radius > 0:
                    s.kind = "puff"
                    s.target = s.anchor - PUFF_EARLY + PUFF_IN
                    s.length = s.preferred = s.min_len = drawon.PUFF_SECONDS
                    if any(a - bp.NO_PUFF_NEAR_READING <= s.anchor <= z + bp.NO_PUFF_NEAR_READING for a, z in bands):
                        s.kind, s.target = "picture", s.anchor + LAND
                        notes.append(f"{e.id}: drawn on instead of puffed (a puff never comes near a reading).")
                if s.kind == "picture":
                    s.f = float(np.clip(f90.get(e.id, DEFAULT_F90), 0.3, 1.0))
                    s.length = s.preferred = picture_length(placed.box, H)
                    s.min_len = MIN_LEN["picture"]
            elif kind == "label":
                first, last = _g(e, "word_first", None), _g(e, "word_last", None)
                if words is not None and first is not None and last is not None:
                    t0, t1 = float(words[first].s), float(words[last].e)
                else:
                    t0 = t1 = float(e.anchor_time)
                s.target = t0
                s.length = s.preferred = float(np.clip(t1 - t0, *LABEL_LEN))
                s.min_len = MIN_LEN["label"]
                s.extra = UNDERLINE_LEN if placed.underline else 0.0
            elif kind == "counter":
                s.length = s.preferred = stroke_length(placed.paths, H)
                s.min_len = MIN_LEN["counter"]
            else:
                s.length = s.preferred = stroke_length(mark.paths, H)
                s.min_len = MIN_LEN["stroke"]
            refs = [_g(e, k, "") for k in ("names", "said_of", "source", "target", "counts", "strikes")] + list(_g(e, "spans", []))
            s.points_at = tuple(r for r in refs if r and r in by_id and by_id[r].kind == "picture" and r != e.id
                                and r in lay.elements)
            s.unit = _g(e, "names", "") if (kind == "label" and _g(e, "names", "") in lay.elements) else e.id
            under = seen_under.get(b.id)
            if under is not None and under.last_end is not None and _in_band_zone(lay, placed, mark):
                # laid out in the band's area: it starts drawing only once the band has gone
                s.not_before = under.last_end + AFTER_BAND
            _place(s, clip_start, end_of_clip)
            slots[s.id] = s
        if any(s.board == b.id for s in slots.values()):
            order.append(b.id)

    def drop(s: Slot, reason: str) -> bp.ChangeRequest | None:
        if allow_changes:
            return bp.ChangeRequest("drop", s.board, s.id, reason)
        gone.append((s.id, reason))
        slots.pop(s.id, None)
        for o in list(slots.values()):    # a mark that points at a dropped picture goes with it
            if o.id not in slots or s.id not in o.points_at:
                continue
            if o.kind in ("stroke", "counter"):
                gone.append((o.id, f"it points at {s.id}, which was dropped"))
                slots.pop(o.id, None)
            else:
                o.points_at = tuple(x for x in o.points_at if x != s.id)
                if o.unit == s.id:
                    o.unit = o.id
        return None

    # 1. a picture pointed at starts drawing no later than the pointing element finishes (it may only lengthen)
    for s in sorted(slots.values(), key=lambda s: (s.start, s.id)):
        for pid in s.points_at:
            p = slots.get(pid)
            if s.id not in slots or p is None or p.start <= s.end + 1e-9:
                continue
            if p.kind == "puff":       # pointed at before it could appear: drawn on instead, so it can start early
                p.kind, p.target, p.min_len = "picture", p.anchor + LAND, MIN_LEN["picture"]
                p.f = float(np.clip(f90.get(pid, DEFAULT_F90), 0.3, 1.0))
                p.length = p.preferred = picture_length(_layout_for(layouts, next(
                    b for b in boards if b.id == p.board)).elements[pid].box, H)
                notes.append(f"{pid}: drawn on instead of puffed ({s.id} points at it before it would appear).")
                _place(p, clip_start, end_of_clip)
                if p.start <= s.end + 1e-9:
                    continue
            need = (p.target - s.end) / p.f
            if need <= PICTURE_LEN[1] + 1e-9:
                p.length = p.preferred = max(p.length, need)
                p.min_len = max(p.min_len, need)
                _place(p, clip_start, end_of_clip)
            if p.start > s.end + 1e-6:
                req = drop(s, f"its picture {pid} cannot start drawing before it finishes")
                if req:
                    return req

    def live_units(t: float) -> dict[str, list[Slot]]:
        u: dict[str, list[Slot]] = {}
        for s in slots.values():
            if s.start <= t < s.end:
                u.setdefault(s.unit, []).append(s)
        return u

    def shorten(s: Slot) -> bool:
        floor = max(s.min_len, FLOOR)
        if s.kind == "puff" or s.length <= floor + 1e-9:
            return False
        s.length = max(floor, s.length - STEP)
        _place(s, clip_start, end_of_clip)
        return True

    holds: dict[tuple[str, str], float] = {}
    for _ in range(5000):
        changed = False
        # 2. at most two draw-ons at once
        for t in sorted({s.start for s in slots.values()}):
            units = live_units(t)
            if len(units) <= MAX_AT_ONCE:
                continue
            live = sorted((x for us in units.values() for x in us), key=lambda x: (x.anchor, x.id), reverse=True)
            if any(shorten(x) for x in live):          # latest element first
                changed = True
                break
            lose = min(live, key=lambda x: (x.priority, -x.anchor))
            req = drop(lose, "no room to draw it on its word: too many items draw at once")
            if req:
                return req
            changed = True
            break
        if changed:
            continue
        # 3. clears between boards: just in time (or before a reading handed to the next board), after a hold
        for a, z in zip(order, order[1:] + [""]):
            sa = [s for s in slots.values() if s.board == a]
            sz = [s for s in slots.values() if s.board == z]
            by = clear_by(a)
            if not sa or (not sz and by is None):
                continue
            last = max(sa, key=lambda s: (s.end, s.anchor))
            first = min(sz, key=lambda s: (s.start, s.anchor)) if sz else None
            hold = holds.get((a, z), HOLD)
            deadline = min(first.start if first is not None else math.inf, by if by is not None else math.inf)
            if deadline - CLEAR - last.end >= hold - 1e-9:
                continue
            pushed_by_next = first is not None and (by is None or first.start <= by)
            if (pushed_by_next and first.kind in ("picture", "stroke", "counter") and shorten(first)) or \
                    (last.kind in ("picture", "label") and shorten(last)):
                changed = True
                break
            if hold > HOLD_MIN:
                holds[(a, z)] = HOLD_MIN
                changed = True
                break
            if last.connector or last.free_label or not pushed_by_next:
                lose = last
            else:
                lose = min((last, first), key=lambda x: (x.priority, -x.anchor))
            req = drop(lose, "no time to clear the board before the next one starts" if pushed_by_next else
                       "no time to clear the board before the reading that opens the next one")
            if req:
                return req
            changed = True
            break
        if not changed:
            break
    else:
        raise RuntimeError("the board timeline did not settle")   # cannot happen: every pass shortens or drops

    order = [b for b in order if any(s.board == b for s in slots.values())]
    clears: list[Clear] = []
    shown: dict[str, tuple[float, float]] = {}
    begin = clip_start
    for a, z in zip(order, order[1:] + [""]):
        by = clear_by(a)
        first = min((s.start for s in slots.values() if s.board == z), default=None) if z else None
        if first is None and by is None:
            shown[a] = (begin, max(end_of_clip, begin))
            break
        end = min(first if first is not None else math.inf, by if by is not None else math.inf)
        clears.append(Clear(a, end - CLEAR, end, z, holds.get((a, z), HOLD)))
        shown[a] = (begin, end)
        begin = end
    for s in slots.values():
        if abs(s.error) > TOLERANCE + 1e-6:
            notes.append(f"{s.id}: lands {s.error:+.2f} s from its word (the clip's start or end left no room).")
    return Schedule(slots, clears, order, shown, notes, gone)


# ================================================================ drawing helpers

def wobble_path(pts: Sequence[Sequence[float]], seed: int, amp: float = 2.2, step: float = 6.0) -> np.ndarray:
    """Densify a polyline and add a slow sideways wobble (a pen in the hand); deterministic. Ends stay put; short
    strokes wobble less."""
    pts = np.asarray(pts, np.float64)
    if len(pts) < 2:
        return pts.reshape(-1, 2)
    seg = np.diff(pts, axis=0)
    L = np.r_[0, np.cumsum(np.hypot(seg[:, 0], seg[:, 1]))]
    if L[-1] <= 1e-6:
        return pts
    n = max(int(L[-1] / step), 2)
    s = np.linspace(0, L[-1], n)
    x, y = np.interp(s, L, pts[:, 0]), np.interp(s, L, pts[:, 1])
    dx, dy = np.gradient(x), np.gradient(y)
    nrm = np.hypot(dx, dy) + 1e-9
    rng = np.random.default_rng(seed)
    ph = rng.uniform(0, 6.28, 3)
    u = s / L[-1]
    amp = amp * min(1.0, L[-1] / (350.0 * step / 6.0)) ** 0.7
    off = amp * (np.sin(2 * math.pi * 1.3 * u + ph[0]) + 0.5 * np.sin(2 * math.pi * 3.1 * u + ph[1])
                 + 0.25 * np.sin(2 * math.pi * 7.3 * u + ph[2]))
    off *= np.sin(math.pi * np.clip(u, 0, 1)) ** 0.3
    return np.c_[x - dy / nrm * off, y + dx / nrm * off]


def _seed(text: str) -> int:
    return zlib.crc32(text.encode("utf-8")) % 100003


def _multiply(dst: np.ndarray, patch: np.ndarray, box: tuple[int, int, int, int]) -> None:
    x0, y0, x1, y1 = box
    dst[y0:y1, x0:x1] = (dst[y0:y1, x0:x1].astype(np.uint16) * patch // 255).astype(np.uint8)


def _clip_box(box: Sequence[float], W: int, H: int) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = (int(math.floor(box[0])), int(math.floor(box[1])), int(math.ceil(box[2])), int(math.ceil(box[3])))
    return max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)


def _lum(a: np.ndarray) -> np.ndarray:
    return a[..., 0] * 0.2126 + a[..., 1] * 0.7152 + a[..., 2] * 0.0722


class _Drawable:
    id: str
    box: tuple[int, int, int, int]
    start: float
    end: float
    final: np.ndarray

    def patch(self, t: float) -> np.ndarray | None:
        raise NotImplementedError

    def overlay(self, img: Image.Image, t: float) -> bool:
        return False


class _Strokes(_Drawable):
    """Code-drawn marker lines drawn on along their length, one path after another."""

    def __init__(self, id_: str, paths: Sequence[Sequence[Sequence[float]]], colour, width: float, W: int, H: int,
                 start: float, end: float, head: bool = False, head_len: float = 26.0, wobble: float = 1.0):
        self.id, self.start, self.end = id_, start, end
        self.colour, self.width = tuple(colour), float(width)
        k = H / 1080.0
        seed = _seed(id_)
        self.paths = [wobble_path(p, seed + j, amp=2.2 * k * wobble, step=6.0 * k) for j, p in enumerate(paths)
                      if len(p) >= 2]
        if head and self.paths:
            p = self.paths[-1]
            tip, back = p[-1], p[max(len(p) - 6, 0)]
            ang = math.atan2(tip[1] - back[1], tip[0] - back[0])
            for da in (2.55, -2.55):
                q = [tip, (tip[0] + head_len * math.cos(ang + da), tip[1] + head_len * math.sin(ang + da))]
                self.paths.append(wobble_path(q, seed + 9, amp=0.8 * k * wobble, step=3.0 * k))
        pts = np.vstack(self.paths) if self.paths else np.zeros((1, 2))
        pad = self.width + 6
        self.box = _clip_box((pts[:, 0].min() - pad, pts[:, 1].min() - pad, pts[:, 0].max() + pad + 1,
                              pts[:, 1].max() + pad + 1), W, H)
        self.lens = np.array([float(np.hypot(*np.diff(p, axis=0).T).sum()) for p in self.paths])
        self.total = float(self.lens.sum())
        self.final = self.render(1.0)

    def coverage(self, p: float) -> np.ndarray:
        x0, y0, x1, y1 = self.box
        SS = 3
        lay = Image.new("L", (max(x1 - x0, 1) * SS, max(y1 - y0, 1) * SS), 0)
        d = ImageDraw.Draw(lay)
        left = p * self.total
        wpx = max(1, int(round(self.width * SS)))
        for path, L in zip(self.paths, self.lens):
            if left <= 0:
                break
            seg = np.hypot(*np.diff(path, axis=0).T)
            cum = np.r_[0, np.cumsum(seg)]
            k = int(np.searchsorted(cum, min(left, L), side="right"))
            pts = path[:max(k, 1)]
            if left < L and 0 < k < len(path):
                f = (left - cum[k - 1]) / max(seg[k - 1], 1e-6)
                pts = np.vstack([pts, path[k - 1] + f * (path[k] - path[k - 1])])
            q = [((x - x0) * SS, (y - y0) * SS) for x, y in pts]
            if len(q) >= 2:
                d.line(q, fill=235, width=wpx, joint="curve")
            r = wpx / 2
            for cx, cy in (q[0], q[-1]):
                d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=235)
            left -= L
        return np.asarray(lay.resize((max(x1 - x0, 1), max(y1 - y0, 1)), Image.LANCZOS), np.float32) / 255.0

    def render(self, p: float) -> np.ndarray:
        a = self.coverage(p)
        col = np.array(self.colour, np.float32)
        return (255 - (255 - col) * a[..., None] + 0.5).astype(np.uint8)

    def patch(self, t: float) -> np.ndarray | None:
        if t < self.start:
            return None
        if t >= self.end:
            return self.final
        return self.render(render.ease((t - self.start) / max(self.end - self.start, 1e-6)))


def _write_order(cov: np.ndarray, lines: list[tuple[float, float]]) -> np.ndarray | None:
    """Pen order of lettering: for every ink pixel, how far through the writing the pen is when it gets there
    (0..1), strokes taken line by line and left to right. None without the pen-stroke packages or strokes."""
    if not drawon.strokes_available():
        return None
    try:
        import cv2
        from scipy import ndimage

        S = np.repeat((255 - cov * 223 + 0.5).astype(np.uint8)[..., None], 3, axis=2)
        strokes = drawon.extract_strokes(S)
        if not strokes:
            return None

        def line_of(y: float) -> int:
            return min(range(len(lines)), key=lambda k: 0 if lines[k][0] <= y <= lines[k][1]
                       else min(abs(y - lines[k][0]), abs(y - lines[k][1])))

        keyed = []
        for pts, r in strokes:
            if pts[-1, 0] < pts[0, 0] - 2 or (abs(pts[-1, 0] - pts[0, 0]) <= 2 and pts[-1, 1] < pts[0, 1]):
                pts, r = pts[::-1], r[::-1]     # a hand writes left to right, top down
            keyed.append(((line_of(float(pts[:, 1].mean())), float(pts[:, 0].min())), pts, r))
        keyed.sort(key=lambda k: k[0])
        lengths = [np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))] for _, p, _ in keyed]
        total = max(float(sum(c[-1] for c in lengths)), 1e-6)
        before = np.cumsum([0.0] + [c[-1] for c in lengths[:-1]])
        out = np.full(cov.shape, -1.0, np.float32)
        for k in range(len(keyed) - 1, -1, -1):
            _, pts, r = keyed[k]
            prog = (before[k] + lengths[k]) / total
            ip = np.round(pts).astype(np.int32)
            for j in range(len(ip) - 2, -1, -1):
                cv2.line(out, (int(ip[j, 0]), int(ip[j, 1])), (int(ip[j + 1, 0]), int(ip[j + 1, 1])), float(prog[j]),
                         thickness=max(2, int(round(2 * r[j] + 3))))
        covered = out >= 0
        if not covered.any():
            return None
        if not covered.all():
            idx = ndimage.distance_transform_edt(~covered, return_distances=False, return_indices=True)
            out = out[idx[0], idx[1]]
        return out
    except Exception as exc:   # never fail a render over the nicer order
        log.debug("Lettering pen order failed (%s); wiping it on instead.", exc)
        return None


class _Label(_Drawable):
    """His words, hand lettered, written on while he says them; the optional orange underline follows."""
    SOFT = 0.05

    def __init__(self, p: Placed, font_path: str, ink, accent, W: int, H: int, scale: float, stroke_px: int,
                 start: float, write_end: float, end: float, pen_order: bool = True):
        self.id, self.start, self.write_end, self.end = p.id, start, write_end, end
        pad = max(4, round(0.012 * H))
        x0, y0, x1, y1 = p.box
        self.box = _clip_box((x0 - pad, y0 - pad, x1 + pad, y1 + pad), W, H)
        bx0, by0, bx1, by1 = self.box
        size = (max(bx1 - bx0, 1), max(by1 - by0, 1))
        font = ImageFont.truetype(font_path, max(p.font_px, 6)) if font_path else ImageFont.load_default(max(p.font_px, 6))
        cov = Image.new("L", size, 0)
        d = ImageDraw.Draw(cov)
        n = max(len(p.lines), 1)
        ul_room = UNDERLINE * H * scale if p.underline else 0.0
        lh = (y1 - y0 - ul_room) / n
        spans: list[tuple[float, float]] = []
        ink_x0, ink_x1, ink_y1 = 1e9, -1e9, 0.0
        for k, line in enumerate(p.lines):
            l, t, r, b = font.getbbox(line)
            cx = (x0 + x1) / 2
            tx = cx - (r - l) / 2 - l - bx0
            ty = y0 + k * lh + (lh - (b - t)) / 2 - t - by0
            d.text((tx, ty), line, font=font, fill=255)
            spans.append((ty + t - 2, ty + b + 2))
            ink_x0, ink_x1, ink_y1 = min(ink_x0, tx + l), max(ink_x1, tx + r), max(ink_y1, ty + b)
        self.cov = np.asarray(cov, np.float32) / 255.0
        self.ink = np.array(ink, np.float32)
        order = _write_order(self.cov, spans) if pen_order else None
        self.pen = order is not None
        if order is None:   # left-to-right wipe, line after line
            xs = np.arange(size[0], dtype=np.float32)[None, :]
            ys = np.arange(size[1], dtype=np.float32)[:, None]
            line_k = np.zeros((size[1], 1), np.float32)
            for k, (a, _) in enumerate(spans):
                line_k[ys[:, 0] >= a - 2] = k
            span_w = max(ink_x1 - ink_x0, 1.0)
            order = (line_k + np.clip((xs - ink_x0) / span_w, 0, 1)) / max(len(spans), 1)
        self.order = np.broadcast_to(order, self.cov.shape).astype(np.float32)
        self.ul: _Strokes | None = None
        if p.underline and ink_x1 > ink_x0:
            y = min(ink_y1 + 8 * H / 1080, size[1] - stroke_px)
            path = [(bx0 + ink_x0 - 4, by0 + y), (bx0 + ink_x1 + 6, by0 + y - 3 * H / 1080)]
            self.ul = _Strokes(p.id + "#underline", [path], accent, max(stroke_px, 1), W, H, write_end, end)
            self.ul.box = self.box   # draw it in the label's own box
            self.ul.final = self.ul.render(1.0)
        self.final = self.compose(1.0, 1.0)

    def compose(self, pw: float, pu: float) -> np.ndarray:
        m = np.clip((pw * (1 + self.SOFT) - self.order) / self.SOFT, 0.0, 1.0) * self.cov
        out = 255.0 - (255.0 - self.ink) * m[..., None]
        if self.ul is not None and pu > 0:
            out = out * self.ul.render(pu).astype(np.float32) / 255.0
        return (out + 0.5).astype(np.uint8)

    def patch(self, t: float) -> np.ndarray | None:
        if t < self.start:
            return None
        if t >= self.end:
            return self.final
        pw = render.ease((t - self.start) / max(self.write_end - self.start, 1e-6))
        pu = render.ease((t - self.write_end) / max(self.end - self.write_end, 1e-6)) if self.ul is not None else 0.0
        return self.compose(pw, pu)


class _Picture(_Drawable):
    """A picture drawn on by drawon.ShotBuild, time-scaled to its window; without an analysis it fades in."""

    def __init__(self, prep: "PreparedPicture", box: tuple[int, int, int, int], start: float, end: float, ink, accent):
        self.id, self.box, self.start, self.end = prep.id, box, start, end
        self.final = prep.rgb
        self.build = (drawon.ShotBuild(prep.rgb, prep.analysis, duration=7.0, index=prep.index, ink=ink, accent=accent)
                      if prep.analysis is not None else None)

    def patch(self, t: float) -> np.ndarray | None:
        if t < self.start:
            return None
        if t >= self.end:
            return self.final
        u = (t - self.start) / max(self.end - self.start, 1e-6)
        if self.build is None:
            return (255 - (255 - self.final.astype(np.float32)) * render.ease(u) + 0.5).astype(np.uint8)
        return np.asarray(self.build.image(u * self.build.end).convert("RGB"))


class _Puff(_Drawable):
    """The one puff: the object appears under a hand-drawn puff instead of being drawn."""

    def __init__(self, prep: "PreparedPicture", box: tuple[int, int, int, int], start: float, end: float, radius: float,
                 W: int, ink, accent):
        self.id, self.box, self.start, self.end = prep.id, box, start, end
        self.final = prep.rgb
        self.appear = start + PUFF_LEAD
        ys, xs = np.nonzero(_lum(prep.rgb.astype(np.float32)) < 200)
        x0, y0 = box[:2]
        if len(xs):
            self.c = (x0 + float(xs.mean()), y0 + float(ys.mean()))
        else:
            self.c = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
        self.R, self.W, self.ink, self.accent = float(radius), W, tuple(ink), tuple(accent)
        self.seed = _seed(prep.id) % 997

    def patch(self, t: float) -> np.ndarray | None:
        if t < self.appear:
            return None
        if t >= self.appear + PUFF_IN:
            return self.final
        k = (t - self.appear) / PUFF_IN
        return (255 - (255 - self.final.astype(np.float32)) * k + 0.5).astype(np.uint8)

    def overlay(self, img: Image.Image, t: float) -> bool:
        u = (t - self.start) / drawon.PUFF_SECONDS
        if 0 < u < 1:
            drawon.draw_puff(img, self.c[0], self.c[1], self.R, u, seed=self.seed, ink=self.ink, accent=self.accent,
                             scale=self.W / 2150)
            return True
        return False


# ================================================================ pictures

@dataclass
class PreparedPicture:
    id: str
    rgb: np.ndarray              # the item cropped to its ink box and sized to its layout box, paper cleaned to white
    analysis: drawon.Analysis | None
    f90: float
    index: int
    note: str = ""


def _rgb_of(item: Any) -> np.ndarray | None:
    if item is None:
        return None
    if isinstance(item, np.ndarray):
        return item[..., :3].astype(np.uint8) if item.ndim == 3 else np.repeat(item[..., None], 3, axis=2)
    if isinstance(item, (str, Path)):
        with Image.open(item) as im:
            return np.asarray(im.convert("RGB")).copy()
    if hasattr(item, "convert") and hasattr(item, "size"):
        return np.asarray(item.convert("RGB")).copy()
    for attr in ("image", "path"):
        if getattr(item, attr, None) is not None:
            return _rgb_of(getattr(item, attr))
    raise TypeError(f"cannot read a picture from {type(item).__name__}")


def _placeholder(w: int, h: int, ink) -> np.ndarray:
    img = Image.new("RGB", (max(w, 1), max(h, 1)), PAPER)
    d = ImageDraw.Draw(img)
    d.rectangle((2, 2, w - 3, h - 3), outline=tuple(ink), width=3)
    d.line((2, 2, w - 3, h - 3), fill=(190, 190, 190), width=2)
    d.line((2, h - 3, w - 3, 2), fill=(190, 190, 190), width=2)
    return np.asarray(img).copy()


def item_patch(src: np.ndarray, placed: Placed) -> np.ndarray:
    """The item as it is drawn: cropped to the ink box the layout placed (`Placed.crop`), resized to its box,
    near-white paper set to white so multiplying it onto the board leaves the board white."""
    x0, y0, x1, y1 = placed.box
    if placed.crop:
        cx0, cy0, cx1, cy1 = placed.crop
        src = src[max(cy0, 0):max(cy1, cy0 + 1), max(cx0, 0):max(cx1, cx0 + 1)]
    im = Image.fromarray(np.ascontiguousarray(src)).resize((max(x1 - x0, 1), max(y1 - y0, 1)), Image.LANCZOS)
    a = np.asarray(im).copy()
    a[_lum(a.astype(np.float32)) > 247] = 255
    return a


def calibrate_f90(rgb: np.ndarray, analysis: drawon.Analysis, index: int, cache_dir: Path | None = None,
                  ink=INK.ink, accent=INK.accent) -> float:
    """The share of a picture's build from which it stays within 10% of finished (the measure of the mock's
    measure.py): the moment put on the word. Cached beside the drawing analysis."""
    key = f"f90_{drawon.cache_key(rgb, analysis.strokes)}_{index}.json"
    if cache_dir is not None:
        try:
            return float(json.loads((Path(cache_dir) / key).read_text(encoding="utf-8"))["f90"])
        except Exception:
            pass
    build = drawon.ShotBuild(rgb, analysis, duration=7.0, index=index, ink=ink, accent=accent)
    fin = rgb.astype(np.float32)
    dark = max(float((255 - fin).sum()), 1.0)
    bs = np.linspace(0, build.end, 61)
    errs = np.array([np.abs(np.asarray(build.image(b).convert("RGB"), np.float32) - fin).sum() / dark for b in bs])
    k = len(errs) - int(np.argmax(errs[::-1] >= FINISHED)) if (errs >= FINISHED).any() else 0
    f = float(bs[min(k, len(bs) - 1)] / build.end)
    if cache_dir is not None:
        try:
            Path(cache_dir).mkdir(parents=True, exist_ok=True)
            (Path(cache_dir) / key).write_text(json.dumps({"f90": f}), encoding="utf-8")
        except OSError:
            pass
    return f


def prepare_pictures(boards_layouts: Iterable[tuple[Any, Layout]], items: Mapping[str, Any],
                     cache_dir: Path | None = None, ink=INK.ink, accent=INK.accent) -> dict[str, PreparedPicture]:
    """Every placed picture as it will be drawn, with its drawing analysis (cached by content) and its calibrated
    landing share. A picture with no item is drawn as a placeholder box (drafts); a picture whose analysis fails
    fades in instead of being drawn on (a note, not a failure)."""
    out: dict[str, PreparedPicture] = {}
    for _, lay in boards_layouts:
        for pid, p in lay.elements.items():
            if p.kind != "picture":
                continue
            x0, y0, x1, y1 = p.box
            src = _rgb_of(items.get(pid))
            rgb = _placeholder(x1 - x0, y1 - y0, ink) if src is None else item_patch(src, p)
            index = _seed(pid) % 997
            note = "no picture yet: drawn as a placeholder box" if src is None else ""
            try:
                analysis = drawon.analyse(rgb, cache_dir=cache_dir)
                f = calibrate_f90(rgb, analysis, index, cache_dir, ink, accent)
            except Exception as exc:
                analysis, f = None, 1.0
                note = f"the drawing analysis failed ({exc}); it fades in on its word instead"
                log.warning("%s: %s", pid, note)
            out[pid] = PreparedPicture(pid, rgb, analysis, f, index, note)
    return out


# ================================================================ the timeline and the renderer

@dataclass
class BoardTimeline:
    """Everything the board renderer needs: the boards with their layouts, the schedule, the scripture band
    overlays (made by the unchanged `verses` code), the prepared pictures, and the look."""
    boards: list[tuple[Any, Layout]]
    schedule: Schedule
    duration: float
    overlays: list[verses.Overlay] = field(default_factory=list)
    pictures: dict[str, PreparedPicture] = field(default_factory=dict)
    theme: Theme = INK
    chapters: list[render.ChapterMark] = field(default_factory=list)
    chapter_cards: bool = False
    progress: bool = True
    lettering_font: str = ""
    pen_lettering: bool = True
    notes: list[str] = field(default_factory=list)


class BoardRenderer(render.Renderer):
    """`render.Renderer` with the board as its base picture. The scripture band, chapter card and progress bar
    are the inherited methods, unchanged. `frame(t)` is fast for increasing t and still correct for any order."""

    def __init__(self, btl: BoardTimeline, W: int = 1920, H: int = 1080, fps: int = 24):
        tl = render.Timeline(duration=btl.duration, shots=[], chapters=list(btl.chapters), verses=list(btl.overlays),
                             progress=btl.progress, show_chapters=btl.chapter_cards, theme=btl.theme,
                             lettering_font=btl.lettering_font)
        super().__init__(tl, W, H, fps)
        self.btl = btl
        self.paper = np.full((H, W, 3), PAPER, np.uint8)
        ink, accent = btl.theme.ink, btl.theme.accent
        sched = btl.schedule
        self.drawables: dict[str, list[_Drawable]] = {}
        for board, lay in btl.boards:
            if board.id not in sched.shown:
                continue
            stated = {r.id for r in _g(board, "relations", []) if _g(r, "stated", False)}
            accent_used = False
            ds: list[_Drawable] = []
            for e in sorted(board.elements, key=lambda e: (e.anchor_time, e.id)):
                s = sched.slots.get(e.id)
                if s is None:
                    continue
                p, m = lay.elements.get(e.id), lay.marks.get(e.id)
                if s.kind == "picture":
                    ds.append(_Picture(btl.pictures[e.id], p.box, s.start, s.end, ink, accent))
                elif s.kind == "puff":
                    ds.append(_Puff(btl.pictures[e.id], p.box, s.start, s.end, p.puff_radius, W, ink, accent))
                elif s.kind == "label":
                    ds.append(_Label(p, self.type.hand, ink, accent, W, H, lay.scale, lay.stroke_px, s.start,
                                     s.start + s.length, s.end, pen_order=btl.pen_lettering))
                elif s.kind == "counter":
                    ds.append(_Strokes(e.id, p.paths, ink, lay.stroke_px, W, H, s.start, s.end))
                elif m is not None:
                    colour = ink
                    if m.kind in CONNECTOR_KINDS and e.shows in stated and not accent_used:
                        colour, accent_used = accent, True   # the one stated link on the board
                    width = lay.stroke_px * (1.2 if colour == accent else 1.0)
                    ds.append(_Strokes(e.id, m.paths, colour, width, W, H, s.start, s.end, head=m.head,
                                       head_len=26.0 * H / 1080 * lay.scale))
            ds.sort(key=lambda d: (d.end, d.id))
            self.drawables[board.id] = ds
        self._canvas_board: str | None = None
        self._canvas_t = -math.inf
        self._canvas: np.ndarray | None = None
        self._baked: set[str] = set()

    # ----- the board -----

    def board_at(self, t: float) -> str | None:
        for b, (a, z) in self.btl.schedule.shown.items():
            if a <= t < z:
                return b
        last = self.btl.schedule.boards[-1] if self.btl.schedule.boards else None
        if last is None or any(c.board == last for c in self.btl.schedule.clears):
            return None              # (the last board cleared before a reading that opens what comes next)
        return last if t >= self.btl.schedule.shown[last][1] else None

    def canvas(self, board: str, t: float) -> np.ndarray:
        """The board with every element finished by t baked in (in a fixed order, so any route gives the same)."""
        if self._canvas_board != board or t < self._canvas_t or self._canvas is None:
            self._canvas, self._baked, self._canvas_board = self.paper.copy(), set(), board
        for d in self.drawables.get(board, []):
            if d.end <= t and d.id not in self._baked:
                _multiply(self._canvas, d.final, d.box)
                self._baked.add(d.id)
        self._canvas_t = t
        return self._canvas

    def finished_board(self, board: str) -> np.ndarray:
        """The board with all its elements finished, as its last frames show it before it clears."""
        c = self.paper.copy()
        for d in self.drawables.get(board, []):
            _multiply(c, d.final, d.box)
        return c

    def _base(self, t: float) -> np.ndarray:
        board = self.board_at(t)
        if board is None:
            return self.paper.copy()
        f = self.canvas(board, t).copy()
        for d in sorted(self.drawables[board], key=lambda d: (d.start, d.id)):
            if d.start <= t < d.end:
                patch = d.patch(t)
                if patch is not None:
                    _multiply(f, patch, d.box)
        img = None
        for d in self.drawables[board]:
            if isinstance(d, _Puff) and d.start < t < d.start + drawon.PUFF_SECONDS:
                img = Image.fromarray(f) if img is None else img
                d.overlay(img, t)
        if img is not None:
            f = np.asarray(img).copy()
        c = next((c for c in self.btl.schedule.clears if c.board == board), None)
        if c is not None and c.start <= t < c.end:
            u = render.ease((t - c.start) / max(c.end - c.start, 1e-6))
            f = (f.astype(np.float32) + (self.paper.astype(np.float32) - f) * u + 0.5).astype(np.uint8)
        return f

    def frame(self, t: float) -> np.ndarray:
        f = self._base(t)
        in_chapter_card = self._draw_chapter(f, t) if self.tl.show_chapters else False
        if not in_chapter_card:
            self._draw_verse(f, t)
        if self.tl.progress:
            self._draw_progress(f, t)
        return f


# ================================================================ putting it together

def band_overlays(plan: Any, duration: float, overlay_dir: Path, W: int, H: int, max_words: int = 55,
                  min_page_seconds: float = 4.0, theme: Theme = INK, fonts: Any = None) -> list[verses.Overlay]:
    """The scripture band pages, made exactly as `run.build_timeline` makes them: the reading windows (first
    sentence start - 0.2 s to last sentence end + 0.6 s, as the plan stored them), `verses.validate_scriptures`, then
    `verses.build_overlays` with the theme's band."""
    scriptures = [verses.Scripture(start=float(r["start"]), end=min(float(duration), float(r["end"])),
                                   reference=r.get("reference", ""), version=r.get("version", ""), text=r.get("text", ""))
                  for r in _g(plan, "readings", [])]
    scriptures = verses.validate_scriptures(scriptures, duration)
    if not scriptures:
        return []
    fonts = fonts or compose.Fonts.resolve()
    return verses.build_overlays(scriptures, Path(overlay_dir), W, H, fonts, max_words, min_page_seconds, "bottom",
                                 band=theme.band)


def item_shapes(items: Mapping[str, Any]) -> dict[str, Any]:
    """What layout should measure for each picture: the picture file itself, so its real ink box is used (a
    library `ItemImage` has a size but no ink box, which `shape_of` would read as all ink)."""
    out = {}
    for k, v in items.items():
        out[k] = getattr(v, "path", v) if v is not None and not isinstance(v, (str, Path, np.ndarray)) and \
            not hasattr(v, "convert") else v
    return out


def band_for(overlays: Sequence[verses.Overlay], windows: Sequence[tuple[float, float]],
             boards: Callable[[], Sequence[Any]] | Sequence[Any] | None = None, words: Sequence[Any] | None = None,
             duration: float | None = None):
    """`fit_board`'s band_for: (band top, last reading end, readings) of a board. With `boards` (the plan's boards
    in order, or a function giving the current ones), the band windows the board is seen under (`band_windows`:
    from its first drawing to the next board's first element, less a reading handed to the next board); without,
    the band windows that overlap its sentences. The band top is the tallest of the real overlay pages shown in
    those windows."""
    def f(board: Any):
        if boards is None:
            ws = [(a, z) for a, z in windows if a < board.end and z > board.start]
        else:
            bs = [board if x.id == board.id else x for x in (boards() if callable(boards) else boards)]
            if not any(x.id == board.id for x in bs):
                bs = sorted(bs + [board], key=lambda x: x.start)
            under = band_windows(bs, windows, words, duration).get(board.id)
            ws = list(under.windows) if under is not None else []
        if not ws:
            return None, None, []
        tops = [band_top_of(o.png) for o in overlays if any(o.start < z and o.end > a for a, z in ws)]
        tops = [t for t in tops if t is not None]
        return (min(tops) if tops else None), max(z for _, z in ws), ws
    return f


def band_rect(overlay: verses.Overlay, W: int, H: int) -> tuple[int, int, int, int] | None:
    """Where the scripture band page is drawn (frame pixels), as `render.Renderer._draw_verse` places it: the page
    picture's opaque part, raised 0.012 H."""
    with Image.open(overlay.png) as im:
        im = im.convert("RGBA")
        if im.size != (W, H):
            im = im.resize((W, H), Image.LANCZOS)
        if im.getbbox() is None:
            return None
        layer, x, y = render.trim(im)
    h, w = layer.shape[:2]
    y -= round(H * 0.012)
    return (x, y, x + w, y + h)


def band_conflicts(schedule: Schedule, boards_layouts: Iterable[tuple[Any, Layout]],
                   overlays: Sequence[verses.Overlay], W: int, H: int) -> list[str]:
    """Every element that is on screen (from the moment it starts drawing until its board has cleared) at a time a
    band page is up, where the band is drawn. Empty when the band never covers or touches anything."""
    pages = [(o.start, o.end, r) for o in overlays if (r := band_rect(o, W, H)) is not None]
    out: list[str] = []
    for board, lay in boards_layouts:
        span = schedule.shown.get(board.id)
        if span is None:
            continue
        for s in schedule.board_slots(board.id):
            if s.id in lay.elements:
                box = lay.elements[s.id].box
            elif s.id in lay.marks and lay.marks[s.id].paths:
                pts = [pt for path in lay.marks[s.id].paths for pt in path]
                pad = lay.stroke_px * 2
                box = (min(p[0] for p in pts) - pad, min(p[1] for p in pts) - pad, max(p[0] for p in pts) + pad,
                       max(p[1] for p in pts) + pad)
            else:
                continue
            for a, z, (x0, y0, x1, y1) in pages:
                if s.start <= z and a < span[1] and box[0] < x1 and x0 < box[2] and box[1] < y1 and y0 < box[3]:
                    out.append(f"{s.id} on board {board.id} (on screen {s.start:.2f}-{span[1]:.2f} s) meets the band "
                               f"shown {a:.2f}-{z:.2f} s")
    return out


def layout_plan(plan: bp.ResolvedPlan, items: Mapping[str, Any], W: int, H: int, overlays: Sequence[verses.Overlay],
                words: Sequence[Any] | None = None, *, chips: bool = False, settings: bp.BoardSettings | None = None,
                lettering: str = "", duration: float | None = None) -> tuple[bp.ResolvedPlan, list[tuple[Any, Layout]]]:
    """Lay out every board with `board_layout.fit_board`, applying its change requests with the plan owner's
    `board_plan.apply_change`. Each board keeps clear of the bands it is seen under (`band_windows`; `duration`:
    the clip's length, how long the last board can stay). Returns the changed plan and the (board, layout) pairs
    in board order."""
    shapes = item_shapes(items)
    holder = [plan]
    windows = _windows(plan.readings)
    bands = band_for(overlays, windows, lambda: holder[0].boards, words, duration)

    def apply(board: Any, req: Any) -> list[Any]:
        holder[0] = bp.apply_change(holder[0], req, list(words or []), settings)
        return bp.parts_of(holder[0], board.id)

    pairs: list[tuple[Any, Layout]] = []
    for b in list(plan.boards):
        if not bp.parts_of(holder[0], b.id):
            continue
        current = next(x for x in holder[0].boards if x.id == b.id)
        pairs += fit_board(current, shapes, W, H, band_for=bands, apply_change=apply, chips=chips,
                           lettering=lettering)
    final = holder[0]
    by_id = {x.id: x for x in final.boards}
    out = []
    for b, lay in pairs:
        fb = by_id.get(b.id, b)
        fb.band_top = bands(fb)[0]
        out.append((fb, lay))
    return final, out


def build_board_timeline(plan: bp.ResolvedPlan, items: Mapping[str, Any], words: Sequence[Any], duration: float,
                         overlay_dir: Path, W: int = 1920, H: int = 1080, *, cache_dir: Path | None = None,
                         max_words: int = 55, min_page_seconds: float = 4.0, theme: Theme = INK, chips: bool = False,
                         settings: bp.BoardSettings | None = None, lettering_font: str = "", clip_start: float = 0.0,
                         progress: bool = True, chapter_cards: bool = False, max_rounds: int = 6
                         ) -> tuple[BoardTimeline, bp.ResolvedPlan]:
    """Band pages, layout, pictures, schedule. A drop the timeline asks for goes back through the plan
    (`apply_change`, with its dependency closure) and the board is laid out again; after `max_rounds` the solver
    drops what it must itself. Returns the timeline and the plan as finally drawn."""
    overlays = band_overlays(plan, duration, overlay_dir, W, H, max_words, min_page_seconds, theme)
    notes: list[str] = []
    for round_ in range(max_rounds + 1):
        plan2, pairs = layout_plan(plan, items, W, H, overlays, words, chips=chips, settings=settings,
                                   lettering=lettering_font, duration=duration)
        pictures = prepare_pictures(pairs, items, cache_dir, theme.ink, theme.accent)
        sched = solve_timeline([b for b, _ in pairs], pairs, plan2.readings, duration, words=words,
                               f90={k: p.f90 for k, p in pictures.items()}, clip_start=clip_start, H=H,
                               allow_changes=round_ < max_rounds)
        if isinstance(sched, bp.ChangeRequest):
            notes.append(f"Timeline: dropped {sched.element} from board {sched.board}: {sched.reason}.")
            plan = bp.apply_change(plan2, sched, list(words), settings)
            continue
        sched.notes = notes + sched.notes + [f"Band: {c} (nothing should be under the scripture band)."
                                             for c in band_conflicts(sched, pairs, overlays, W, H)]
        chapters = []
        sent_s = {s["id"]: s["s"] for s in plan2.sentences}
        for k, c in enumerate(plan2.chapters):
            chapters.append(render.ChapterMark(number=k + 1, title=c["title"], start=sent_s.get(c["first"], 0.0)))
        btl = BoardTimeline(pairs, sched, duration, overlays, pictures, theme, chapters, chapter_cards, progress,
                            lettering_font, notes=sched.notes + [p.note for p in pictures.values() if p.note])
        return btl, plan2
    raise RuntimeError("unreachable")


def render_board(btl: BoardTimeline, audio: Path, out: Path, audio_start: float = 0.0, W: int = 1920, H: int = 1080,
                 fps: int = 24, *, start: float = 0.0, end: float | None = None, sheet: Path | None = None,
                 sheet_frames: int = 24, keep: Sequence[float] = ()) -> tuple[Path, dict[float, np.ndarray]]:
    """`render.render`'s loop for a board timeline: frames at clip seconds start + n / fps up to `end` (default the
    clip's end), audio from `audio_start + start`. Written to `<name>.partial.mp4` and renamed to `out` only when
    ffmpeg exits cleanly. `keep`: clip times whose frames are returned (full size), for key frames."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    end = btl.duration if end is None else end
    length = max(end - start, 1.0 / fps)
    total = max(1, int(round(length * fps)))
    partial = out.with_name(out.stem + ".partial" + (out.suffix or ".mp4"))
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
        "-ss", f"{audio_start + start:.3f}", "-t", f"{length:.3f}", "-i", str(audio),
        "-map", "0:v", "-map", "1:a",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", "-shortest", str(partial),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    r = BoardRenderer(btl, W, H, fps)
    picks = {int((k + 0.5) * total / sheet_frames) for k in range(sheet_frames)} if sheet else set()
    want = {min(max(int(round((t - start) * fps)), 0), total - 1): t for t in keep}
    kept: list[tuple[float, np.ndarray]] = []
    frames: dict[float, np.ndarray] = {}
    step = max(1, total // 20)
    try:
        for n in range(total):
            t = start + n / fps
            f = r.frame(t)
            try:
                proc.stdin.write(f.tobytes())
            except OSError:   # ffmpeg stopped (its message is above); reported below
                break
            if n in picks:
                kept.append((t, f[::2, ::2].copy()))
            if n in want:
                frames[want[n]] = f.copy()
            if n % step == 0:
                log.info("Rendering %3d%%", round(100 * n / total))
    finally:
        r.close()
        if proc.stdin:
            try:
                proc.stdin.close()
            except OSError:
                pass
        code = proc.wait()
    if code != 0:
        raise RuntimeError("ffmpeg failed while encoding the video; the unfinished file is " + partial.name)
    partial.replace(out)
    if sheet:
        render.contact_sheet(kept, sheet)
    return out, frames


# ================================================================ measuring landings (as the mock's measure.py)

def landing_masks(btl: BoardTimeline, W: int, H: int) -> dict[str, tuple[tuple[int, int, int, int], np.ndarray]]:
    """Per element, its box and the mask of its finished ink (darker than 200 per channel on average)."""
    r = BoardRenderer(btl, W, H)
    out = {}
    for ds in r.drawables.values():
        for d in ds:
            out[d.id] = (d.box, np.asarray(d.final).astype(np.int32).sum(axis=2) < 3 * 200)
    return out


def measure_landings(video: Path, btl: BoardTimeline, start: float, fps: int, W: int, H: int,
                     words: Sequence[Any] | None = None) -> list[dict]:
    """When each element is seen to start and to finish in the encoded video: from the frames themselves, in the
    element's ink mask. Finished = the first frame from which the ink stays within 10% of its look just before
    its board clears (or at the video's end). Pictures, puffs and strokes are judged by when they are complete,
    labels by when the writing starts; the error is against the anchor word's start."""
    masks = landing_masks(btl, W, H)
    sched = btl.schedule
    series: dict[str, list[np.ndarray]] = {k: [] for k in masks}
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(video), "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                         stdout=subprocess.PIPE)
    n = 0
    while True:
        buf = p.stdout.read(W * H)
        if len(buf) < W * H:
            break
        f = np.frombuffer(buf, np.uint8).reshape(H, W)
        for k, (box, m) in masks.items():
            x0, y0, x1, y1 = box
            series[k].append(f[y0:y1, x0:x1][m].astype(np.int32))
        n += 1
    p.wait()
    rows = []
    for k, s in series.items():
        sl = sched.slots[k]
        clear = next((c.start for c in sched.clears if c.board == sl.board), None)
        last = len(s) - 1 if clear is None else min(len(s) - 1, int(math.floor((clear - start) * fps)) - 1)
        if last < 0 or not len(s):
            continue
        fin = s[last]
        dark = max(float((255 - fin).sum()), 1.0)
        # searched from a second before the planned start: earlier, the scripture band can lie over the element's
        # place and would read as ink arriving
        lo = min(max(0, int(math.floor((sl.start - 1.0 - start) * fps))), last)
        err = np.array([np.abs(x - fin).sum() / dark for x in s[lo:last + 1]])
        started = lo + int(np.argmax(err < 0.95))
        done = lo + (len(err) - int(np.argmax(err[::-1] >= FINISHED)) if (err >= FINISHED).any() else 0)
        t_start, t_done = start + started / fps, start + done / fps
        label = sl.kind == "label"
        word = sl.target if label else sl.anchor
        rows.append({"id": k, "kind": sl.kind, "word_s": round(word, 2), "seen_start": round(t_start, 2),
                     "seen_done": round(t_done, 2),
                     "error_s": round((t_start if label else t_done) - (sl.target if label else sl.anchor), 2),
                     "measure": "writing starts vs first word" if label else "complete vs word onset"})
    rows.sort(key=lambda r: (r["word_s"], r["id"]))
    return rows
