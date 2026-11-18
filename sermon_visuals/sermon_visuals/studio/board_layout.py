"""Board layout: where every element of one filling board sits once the board is finished.

The whole board is known before its first frame, so the engine lays out the finished board and the video only
reveals it over time: room for items he names later is reserved from the start. Pure and deterministic: the same
board, items, frame size and band give the same layout. The only outside things it reads are the lettering font
(to measure labels, the same face the ink theme letters with) and, in the helpers at the bottom, the scripture
band's own overlay pictures (to size the band zone from the real band; the band code is not touched).

What it does, in order (design section 4):
1. Blocks. A picture and the labels that name it are one block; pictures of one `group` sit in a row in one
   block; free labels and counters are blocks of their own. Elements spanned by a bracket, brace or timeline are
   joined into one block, with a gutter above or below for the mark; a label that names the mark (by id, or said
   in the same breath: same sentence, a few words from the mark's anchor, or sharing its anchor word) is set right
   beside it. A label that names nothing but is the one label showing what exactly one picture shows (the plan's
   `shows`, the same id) is tied to that picture: under it as its caption when that id is an entity ("120
   disciples" and the crowd), beside it when it is a claim or relation the picture illustrates. A label the plan
   sets with a picture (`said_of`: a claim said of what the picture shows, "seen everything" of the crowd of the
   120) goes under it, after its caption. Label widths are measured with the lettering font at the size they will be
   drawn; a free label of three words or more takes two lines, a label of four words or more is lettered smaller;
   text never goes below 0.035 H. Blocks joined by an arrow or line sit at least LINK_GAP apart in a row.
2. Time classes, per element. On a board with a reading (the band windows it is seen under, which the caller works
   out: `board_render.band_windows`), an element on screen while the band is up (its word before the board's last
   reading ends, or its drawing starting, up to DRAW_LEAD earlier, before then) is early
   and must end above the band zone (band top minus 0.025 H); the pictures of one `group` are early together.
   Everything else may use the whole safe area, the band's area included: a label said after the reading may sit
   under a picture that had to stay above it, a row lifted for its early parts lets the late blocks at its end
   sink into the room under it, and late blocks after every early one may be drawn larger in rows of their own.
3. Templates. With no teaching pattern, the free layout: "rows" (blocks in speech order packed left to right,
   top to bottom) and "lead column" (the first block, a large or tall picture, in a full-height left column,
   the rest in rows to its right), the one with the larger scale winning. With patterns, one region per pattern
   (plus a free region for the rest, aesthetic items included), each filled by its pattern's template, the regions
   in the order he first speaks them (side by side left to right, stacked top to bottom); but a pattern never
   makes the board smaller than the free layout would, nor uses the page worse at much the same scale, and then
   the free layout is used instead (speech order kept).
4. Scale. One uniform scale: up to 1.4 when the board has room to spare (no picture past SIZE_CAP, lettering
   past TEXT_MAX), down to 0.6 until it fits. Each arrangement is tried with pictures' labels wrapped narrow and
   kept on one line; then every lone picture grows into the room left around it (ground line kept, up to
   GROW_MAX). The arrangement whose pictures then take the most of the board, less the largest empty rectangle
   they leave (a hole counts against it as much as picture area counts for it), wins, within AREA_GIVE of the
   largest scale whose connectors route simply; then the larger scale, fewer crossings, shorter connectors.
5. Connectors. Arrows and lines join the facing sides of their ends' ink boxes (an end's own labels count as part
   of it, so an arrow may leave from under them, but a side of the picture itself is preferred, an end under a
   caption reading as the caption's), pulled back; straight and curved candidates are costed by ink crossed,
   crossings with other connectors, running close along other items, ends in a narrow gap beside something else
   or under a caption, and length, a gentle curve being preferred, and none shorter than MIN_LINK; failing that
   an elbow through a gap, then the grid; failing that the connector is dropped and reported. An arrangement
   whose connectors start awkwardly (in a gap, under a caption) ranks with those that need an elbow. Brackets, braces and timelines sit in their block's
   gutter; strikes cross their target.
6. Overflow. If nothing fits at the 0.6 floor, `layout` returns a `ChangeRequest` (split the board before an
   element, or drop elements by priority) instead of a layout. Layout never edits the plan; `fit_board` runs the
   bounded loop (at most 2 splits per original board, 3 passes per board) with the plan owner's `apply_change`,
   and the last pass drops by priority inside the layout until the board fits (an empty board always fits).

Plan objects are read by attribute only (the stored, resolved shape of design section 2.1: a board with `id`,
`start`, `end`, `elements`, `patterns`; elements with `id`, `kind`, `anchor_time`, `anchor_index`, `shows`,
`role` and the per-kind fields), so the real `board_plan` dataclasses and test stand-ins both work.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np

# ---------------------------------------------------------------- geometry constants (fractions of the frame)

SAFE_X = (0.04, 0.96)          # of W
TOP, TOP_CHIPS, BOTTOM = 0.06, 0.11, 0.95   # of H
BAND_CLEAR = 0.025             # the band zone starts this far above the band's top edge
LETTER, LETTER_MIN = 0.045, 0.035           # lettering size and its absolute floor
TERM_LETTER = 0.065            # a definition's term, set large
LINE = 0.065                   # label line height (at LETTER)
ROW_GAP = 0.03                 # between rows of blocks
COL_GAP = 0.045                # between blocks in a row
GROUP_GAP = 0.02               # between the pictures of one group
LABEL_GAP = 0.012              # between a picture and its label
GUTTER = 0.05                  # one bracket, brace or timeline gutter
UNDERLINE = 0.018              # room for an emphasis underline under a label
SIZES = {"small": 0.17, "medium": 0.26, "large": 0.42}
SIZE_CAP = {"small": 0.25, "medium": 0.38, "large": 0.52}   # a board with room grows, but no picture beyond this
SCALE_MAX, SCALE_MIN, SCALE_STEP = 1.4, 0.6, 0.02   # above 1.0 only when the board has room to spare
TEXT_MAX = 1.15                # lettering grows with the board only this far (the mock lettered at 1.0)
LATE_RATIO = 1.5               # late blocks in rows of their own may be drawn up to this much larger
GROW_MAX, GROW_STEP = LATE_RATIO, 0.02   # a lone picture grows into the room left around it, at most this much
                                         # (its size cap kept)
AREA_STEP = 0.02               # pictures' share of the frame is compared in steps of this (of W x H)
AREA_GIVE = 0.12               # scale the layout may give up for an arrangement whose pictures take more room
GAP_CELL = 1 / 54              # grid cell the largest empty rectangle on a board is measured on (of H)
LINK_GAP = 0.07                # two blocks side by side that a connector joins are at least this far apart (of H;
                               # the mock's arrow from the 120 to the records ran about this long)
DRAW_LEAD = 1.5                # seconds an element starts drawing before its word, at most (the band must be gone)
STROKE, STROKE_MIN = 5 / 1080, 0.003         # connector stroke width and its absolute floor
PULL = 12 / 1080               # connector ends stop this far from the ink they point at
DILATE = 12 / 1080             # connectors keep this far from other ink
WIDE, TALL = 2.5, 0.5          # aspect beyond which an item is wide (double slot) or tall (lead column)
COUNTER_H, COUNTER_STEP = 0.11, 0.024        # tally marks: height, spacing
REGION_GAP = 0.04              # between pattern regions
WRAP_OVER = 1.5                # a label wraps only when one line would be this much wider than its picture...
WRAP_LOW = 3.0                 # ...or, in the arrangements tried with low labels, this much (a shallower row)
FREE_WRAP = 3                  # a free label of this many words or more is always set on two lines
LONG_WORDS, LONG_LETTER = 4, 0.85   # a label of this many words or more is lettered this much smaller (floor kept)
MAX_SPLITS = 64                # row-break alternatives tried per free arrangement
ROUTED_CANDIDATES = 6          # arrangements per scale whose connectors are routed in full to compare them
FULL_ROUTE_TRIES = 4          # arrangements routed in full (grid included) before a connector is given up
CONNECTOR_SCALE_GIVE = 0.16   # scale the layout may give up so a connector routes simply instead of being lost
SINK = 0.6                     # a late block may sink below its lifted row by at most this share of its height
UNBOUNDED = 1e9               # a region height meaning "as tall as it needs" (for measuring)
GRID = 1 / 90                  # cell of the fallback router's grid (of H)
NEAR, NEAR_COST = 0.03, 2.0    # a connector point this close to another item's ink costs this much (of H; px)
GAP_NEAR, END_GAP_COST = 0.035, 120.0   # a connector end this close to another item looks to start from the gap
FOOT_COST = 120.0              # a connector end under its picture's caption (reads as the caption's): costs this much
MIN_LINK = 0.05                # a straight or curved connector shorter than this (of H) is too short to read
LOW_SIDE = 0.2                 # a connector leaving the side of a captioned picture for something below it leaves
                               # this far up from the picture's bottom (of its height)
STRAIGHT_COST, BEND_COST, SHORT = 0.08, 0.5, 0.09   # straight lines cost a little more than a gentle curve (of
                                                    # the length), deep curves more again; short ones may be straight

BLOCK_KINDS = ("picture", "label", "counter")
CONNECTOR_KINDS = ("arrow", "line")
GUTTER_KINDS = {"bracket": "below", "brace": "above", "timeline": "below"}
MARK_KINDS = tuple(CONNECTOR_KINDS) + tuple(GUTTER_KINDS) + ("strike",)
ROW_TEMPLATES = ("source_flow", "sequence", "place", "count", "list")   # patterns laid out as rows
SPEECH_ORDER = ("list", "source_flow", "count")                          # ...of those, in speech order

Rect = tuple[float, float, float, float]


# ---------------------------------------------------------------- inputs

@dataclass(frozen=True)
class ItemShape:
    """What layout needs of a picture: its pixel size and the box its ink occupies (x0, y0, x1, y1)."""
    width: int
    height: int
    ink: tuple[int, int, int, int] | None = None
    placeholder: bool = False

    @property
    def ink_box(self) -> tuple[int, int, int, int]:
        return self.ink or (0, 0, self.width, self.height)

    @property
    def aspect(self) -> float:
        x0, y0, x1, y1 = self.ink_box
        return max(x1 - x0, 1) / max(y1 - y0, 1)


PLACEHOLDER = ItemShape(400, 300, placeholder=True)


def ink_box_of(rgb: np.ndarray, threshold: int = 235) -> tuple[int, int, int, int]:
    """The box of every pixel darker than `threshold` (luminance) in an RGB array; the whole array if blank."""
    a = np.asarray(rgb)
    lum = a[..., 0] * 0.2126 + a[..., 1] * 0.7152 + a[..., 2] * 0.0722 if a.ndim == 3 else a
    ys, xs = np.nonzero(lum < threshold)
    if len(xs) == 0:
        return (0, 0, a.shape[1], a.shape[0])
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def shape_of(item: Any) -> ItemShape:
    """Accepts an ItemShape, a PIL image, an RGB array, a path to a picture, a (width, height) pair, or any object
    with `width`/`height` (and optionally `ink_box` or `ink`), `size`, `image` or `path`. None -> placeholder."""
    if item is None:
        return PLACEHOLDER
    if isinstance(item, ItemShape):
        return item
    if isinstance(item, (tuple, list)) and len(item) == 2:
        return ItemShape(int(item[0]), int(item[1]))
    if isinstance(item, np.ndarray):
        return ItemShape(item.shape[1], item.shape[0], ink_box_of(item))
    if isinstance(item, (str, Path)):
        from PIL import Image
        with Image.open(item) as im:
            return shape_of(np.asarray(im.convert("RGB")))
    if hasattr(item, "convert") and hasattr(item, "size"):        # PIL image
        return shape_of(np.asarray(item.convert("RGB")))
    ink = getattr(item, "ink_box", None) or getattr(item, "ink", None)
    if hasattr(item, "width") and hasattr(item, "height"):
        return ItemShape(int(item.width), int(item.height), tuple(ink) if ink else None)
    if getattr(item, "size", None) is not None and len(item.size) == 2:
        return ItemShape(int(item.size[0]), int(item.size[1]), tuple(ink) if ink else None)
    for attr in ("image", "path"):
        if getattr(item, attr, None) is not None:
            return shape_of(getattr(item, attr))
    raise TypeError(f"cannot read a picture shape from {type(item).__name__}")


class Lettering:
    """Measures label text in the theme's lettering face (`render.Type(...).hand`: the [studio] lettering_font
    setting, Segoe Print Bold by default), at the pixel size it will be drawn."""

    def __init__(self, font: str = ""):
        try:
            from .render import Type
            self.path = Type(font).hand
        except Exception:      # no usable font on this machine: Pillow's own face, so layout still works
            self.path = ""
        self._size = lru_cache(maxsize=4096)(self._measure)

    def _measure(self, text: str, px: int) -> tuple[int, int]:
        from PIL import ImageFont
        f = ImageFont.truetype(self.path, px) if self.path else ImageFont.load_default(px)
        l, t, r, b = f.getbbox(text)
        return int(r - l), int(b - t)

    def __call__(self, text: str, px: int) -> tuple[int, int]:
        return self._size(text, px)


@lru_cache(maxsize=8)
def _lettering(font: str) -> Lettering:
    return Lettering(font)


# ---------------------------------------------------------------- outputs

@dataclass
class Placed:
    """One element that takes room on the board: a picture, a label or a counter."""
    id: str
    kind: str
    box: tuple[int, int, int, int]       # where it is drawn, frame pixels (a picture: its ink box, scaled)
    early: bool
    region: str                          # "free" or "<pattern type>#<n>"
    block: int                           # index of its block in reading order
    crop: tuple[int, int, int, int] | None = None   # picture: the source pixels drawn into `box`
    lines: list[str] = field(default_factory=list)   # label: its text, one entry per line
    font_px: int = 0                     # label: lettering size
    underline: bool = False              # label: orange underline under the last line
    paths: list[list[tuple[float, float]]] = field(default_factory=list)   # counter: tally strokes
    puff_radius: float = 0.0             # picture that puffs in: the puff's radius (sized against the regions)
    placeholder: bool = False            # picture with no item yet (drafts): a 4:3 placeholder box


@dataclass
class Mark:
    """A code-drawn stroke: arrow, line, bracket, brace, timeline or strike."""
    id: str
    kind: str
    paths: list[list[tuple[float, float]]]
    early: bool
    head: bool = False                   # an arrow head at the end of the last path
    route: str = ""                      # straight, curve, elbow, gutter, cross
    ends: tuple[str, ...] = ()           # the element ids it joins, spans or strikes


@dataclass
class BlockPlace:
    ids: list[str]
    region: str
    row: int
    box: tuple[int, int, int, int]
    first: float                         # earliest anchor time in the block
    early: bool


@dataclass
class Layout:
    board: str
    width: int
    height: int
    scale: float
    template: str
    safe: tuple[int, int, int, int]
    band_zone_top: int | None            # None on a board with no reading
    stroke_px: int
    elements: dict[str, Placed] = field(default_factory=dict)
    marks: dict[str, Mark] = field(default_factory=dict)
    blocks: list[BlockPlace] = field(default_factory=list)
    dropped: list[tuple[str, str]] = field(default_factory=list)   # (element id, plain reason)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Layout":
        d = dict(d)
        tup = lambda v: tuple(v) if v is not None else None
        d["safe"] = tuple(d["safe"])
        d["elements"] = {k: Placed(**{**v, "box": tuple(v["box"]), "crop": tup(v.get("crop")),
                                      "paths": [[tuple(p) for p in path] for path in v.get("paths", [])]})
                         for k, v in d.get("elements", {}).items()}
        d["marks"] = {k: Mark(**{**v, "paths": [[tuple(p) for p in path] for path in v["paths"]],
                                 "ends": tuple(v.get("ends", ()))}) for k, v in d.get("marks", {}).items()}
        d["blocks"] = [BlockPlace(**{**b, "box": tuple(b["box"])}) for b in d.get("blocks", [])]
        d["dropped"] = [tuple(x) for x in d.get("dropped", [])]
        return cls(**d)


@dataclass
class ChangeRequest:
    """What layout asks of the plan's owner when the board cannot fit: split it before an element (at the
    sentence boundary before that element's word, outside any reading), or drop elements (by density priority).
    Layout never edits the plan; the orchestrator applies this, re-validates, and lays out again."""
    board: str
    kind: str                            # "split" or "drop"
    before: str = ""                     # split: the first element of the second part
    drops: list[str] = field(default_factory=list)
    reason: str = ""

    def __str__(self) -> str:
        if self.kind == "split":
            return f"split board {self.board} before element {self.before}: {self.reason}"
        return f"drop {', '.join(self.drops)} from board {self.board}: {self.reason}"


# ---------------------------------------------------------------- reading the plan

def _g(o: Any, name: str, default: Any = None) -> Any:
    v = getattr(o, name, default)
    return default if v is None else v


@dataclass
class _El:
    id: str
    kind: str
    t: float
    i: int
    shows: str
    role: str
    obj: Any

    @property
    def aesthetic(self) -> bool:
        return self.shows == "aesthetic"


def _elements(board: Any) -> list[_El]:
    out = []
    for k, e in enumerate(_g(board, "elements", [])):
        t = _g(e, "anchor_time", 0.0)
        out.append(_El(str(e.id), str(e.kind), float(t), int(_g(e, "anchor_index", k)), str(_g(e, "shows", "")),
                       str(_g(e, "role", "")), e))
    out.sort(key=lambda x: (x.t, x.i, x.id))
    return out


def _closure(els: dict[str, _El], gone: set[str], reasons: list[tuple[str, str]], why: str) -> None:
    """Drop, to a fixed point, the marks and counters that lost a referent; labels that lose their picture
    stay as free labels (they are still his words on their word)."""
    changed = True
    while changed:
        changed = False
        for e in list(els.values()):
            if e.id in gone:
                continue
            refs: list[str] = []
            if e.kind in CONNECTOR_KINDS:
                refs = [str(_g(e.obj, "source", "")), str(_g(e.obj, "target", ""))]
            elif e.kind in GUTTER_KINDS:
                refs = [str(x) for x in _g(e.obj, "spans", [])]
            elif e.kind == "strike":
                refs = [str(_g(e.obj, "strikes", ""))]
            elif e.kind == "counter" and _g(e.obj, "counts", ""):
                refs = [str(_g(e.obj, "counts", ""))]
            groups = {str(_g(x.obj, "group", "")) for x in els.values() if x.id not in gone and x.kind == "picture"}
            if any(r and r in gone or (r and r not in els and r not in groups) for r in refs):
                gone.add(e.id)
                reasons.append((e.id, why))
                changed = True


# ---------------------------------------------------------------- blocks

@dataclass
class _Sub:
    head: str | None          # picture, counter or free label id at the top of this column
    head_kind: str
    labels: list[str]         # labels naming the head, stacked under it
    group: str = ""


@dataclass
class _Block:
    subs: list[_Sub]
    ids: list[str]
    first: float
    order: int
    early: bool
    above: list[str] = field(default_factory=list)    # gutter marks above the heads
    below: list[str] = field(default_factory=list)    # gutter marks between heads and labels
    block_labels: list[str] = field(default_factory=list)  # labels naming the group as a whole
    mark_labels: dict[str, list[str]] = field(default_factory=dict)   # gutter mark id -> labels set beside it
    region: str = "free"
    slot: tuple = ()


@dataclass
class _Stack:
    above: float = 0.0                   # height of the marks (and their labels) above the heads
    sub_y: float = 0.0                   # where the pictures' own labels start below the baseline
    block_y: float = 0.0                 # where the labels naming the whole group start
    down: float = 0.0                    # how far the block reaches below the baseline
    gut: dict[str, tuple[float, float]] = field(default_factory=dict)    # mark id -> (y0, y1) of its gutter
    labs: dict[str, tuple[float, float]] = field(default_factory=dict)   # mark label id -> (y0, height)


class _Geo:
    """Sizes of every element at one scale."""

    def __init__(self, ctx: "_Ctx", s: float, wrap_over: float = WRAP_OVER):
        self.ctx, self.s = ctx, s
        self.wrap_over = wrap_over           # how much wider than its picture a label may run on one line
        H = ctx.H
        ts = min(s, TEXT_MAX)
        self.font = max(round(LETTER * H * ts), math.ceil(LETTER_MIN * H))
        self.term_font = max(round(TERM_LETTER * H * ts), math.ceil(LETTER_MIN * H))
        self.gap = COL_GAP * H * s
        self.ggap = GROUP_GAP * H * s
        self.row_gap = ROW_GAP * H * s
        self.gutter = GUTTER * H * s
        self.lgap = LABEL_GAP * H * s
        self._label: dict[str, tuple[list[str], float, float, int]] = {}
        self._pic: dict[str, tuple[float, float]] = {}
        self._bm: dict[int, tuple] = {}
        self._st: dict[int, _Stack] = {}
        self.ul = UNDERLINE * H * s
        self.late: _Geo | None = None        # the trailing late blocks' sizes, when they are drawn larger
        self.late_ids: set[int] = set()

    def with_late(self, s_late: float, ids: set[int]) -> "_Geo":
        """Draw the blocks in `ids` (late blocks after every early one) at picture scale `s_late`; their lettering,
        gaps and gutters stay as everywhere else on the board."""
        g = _Geo(self.ctx, s_late, self.wrap_over)
        for k in ("font", "term_font", "gap", "ggap", "row_gap", "gutter", "lgap", "ul"):
            setattr(g, k, getattr(self, k))
        self.late, self.late_ids = g, set(ids)
        return self

    def gap_between(self, a: "_Block", b: "_Block") -> float:
        """The gap between two blocks side by side in a row: wider when a connector joins them, so the arrow
        between them is long enough to read."""
        if self.ctx.linked(a.ids, b.ids):
            return max(self.gap, LINK_GAP * self.ctx.H)
        return self.gap

    def of(self, b: "_Block") -> "_Geo":
        return self.late if self.late is not None and id(b) in self.late_ids else self

    def pic(self, pid: str) -> tuple[float, float]:
        if pid not in self._pic:
            e = self.ctx.els[pid]
            shape = self.ctx.shape(pid)
            size = str(_g(e.obj, "size", "medium"))
            size = size if size in SIZES else "medium"
            h = SIZES[size] * self.ctx.H * self.s
            if self.s > 1.0:
                h = min(h, max(SIZE_CAP[size] * self.ctx.H, SIZES[size] * self.ctx.H))
            a = shape.aspect
            if a > WIDE:             # a wide item gets a double-width slot, not its full width
                h = min(h, 2 * 1.6 * h / a)
            self._pic[pid] = (h * a, h)
        return self._pic[pid]

    def counter(self, cid: str) -> tuple[float, float]:
        n = max(int(_g(self.ctx.els[cid].obj, "count", 0)), 1)
        step = COUNTER_STEP * self.ctx.H * self.s
        groups = (n - 1) // 5
        return ((n - 1) * step + groups * step * 1.2 + step, COUNTER_H * self.ctx.H * self.s)

    def label(self, lid: str, max_w: float | None = None) -> tuple[list[str], float, float, int]:
        key = f"{lid}|{round(max_w) if max_w else ''}"
        if key in self._label:
            return self._label[key]
        e = self.ctx.els[lid]
        text = str(_g(e.obj, "text", "") or _g(e.obj, "words", "")).strip() or e.id
        words = text.split()
        px = self.term_font if e.role == "term" else self.font
        if len(words) >= LONG_WORDS and e.role != "term":
            # a long phrase is lettered smaller, so it reads as a note on the drawing, not a headline
            px = max(round(px * LONG_LETTER), math.ceil(LETTER_MIN * self.ctx.H))
        line_h = px * LINE / LETTER
        measure = self.ctx.measure
        one = measure(text, px)[0]
        lines, w = [text], float(one)
        # a label may run a little wider than its picture on one line; much wider (or wider than 0.3 W) wraps; a
        # free label of FREE_WRAP words or more always takes two lines, so it does not take a picture's room in a row
        limit = min(max_w * self.wrap_over, 0.30 * self.ctx.W) if max_w else 0.30 * self.ctx.W
        if not max_w and len(words) >= FREE_WRAP:
            limit = 0.0
        if one > limit and len(words) > 1:      # wrap to two lines at most, the most even break
            best = None
            for k in range(1, len(words)):
                a, b = " ".join(words[:k]), " ".join(words[k:])
                ww = max(measure(a, px)[0], measure(b, px)[0])
                if best is None or ww < best[0]:
                    best = (ww, [a, b])
            if best and best[0] < one:
                w, lines = float(best[0]), best[1]
        h = line_h * len(lines) + (self.ul if _g(e.obj, "emphasis", False) else 0)
        self._label[key] = (lines, w, h, px)
        return self._label[key]

    def head(self, sub: _Sub) -> tuple[float, float]:
        if sub.head is None:
            return (0.0, 0.0)
        if sub.head_kind == "picture":
            return self.pic(sub.head)
        if sub.head_kind == "counter":
            return self.counter(sub.head)
        _, w, h, _ = self.label(sub.head)
        return (w, h)

    def sub(self, sub: _Sub) -> tuple[float, float, float]:
        """(width, head height, labels height) of one column."""
        hw, hh = self.head(sub)
        lw, lh = 0.0, 0.0
        for lid in sub.labels:
            _, w, h, _ = self.label(lid, max_w=max(hw, 1.0))
            lw, lh = max(lw, w), lh + h
        return max(hw, lw), hh, lh

    def block(self, b: _Block) -> tuple[float, float, float, list]:
        """(width, height above the baseline, height below it, per-sub (x offset, width, head h, labels h))."""
        if self.late is not None and id(b) in self.late_ids:
            return self.late.block(b)
        k = id(b)
        if k in self._bm:
            return self._bm[k]
        subs, x = [], 0.0
        for j, sb in enumerate(b.subs):
            w, hh, lh = self.sub(sb)
            if j:
                same = sb.group and sb.group == b.subs[j - 1].group
                tight = same and w <= self.head(sb)[0] + 0.5 and subs[-1][1] <= self.head(b.subs[j - 1])[0] + 0.5
                x += self.ggap if tight else self.gap    # a group's pictures sit close unless labels overhang
            subs.append((x, w, hh, lh))
            x += w
        width = x
        bl_h = 0.0
        for lid in b.block_labels:
            _, w, h, _ = self.label(lid, max_w=width)
            width = max(width, w)
            bl_h += h
        for lid in (l for ls in b.mark_labels.values() for l in ls):
            width = max(width, self.label(lid)[1])
        if width > x and subs:    # a block label wider than the pictures: centre the pictures over it
            off = (width - x) / 2
            subs = [(sx + off, w, hh, lh) for sx, w, hh, lh in subs]
        lab_h = max((s[3] for s in subs), default=0.0)
        st = self._stack(b, lab_h, bl_h)
        self._st[k] = st
        up = st.above + max((s[2] for s in subs), default=0.0)
        self._bm[k] = (width, up, st.down, subs)
        return self._bm[k]

    def stack(self, b: _Block) -> "_Stack":
        """Where the marks and labels of a block sit, as `_stack` worked it out (measured with the block)."""
        if self.late is not None and id(b) in self.late_ids:
            return self.late.stack(b)
        self.block(b)
        return self._st[id(b)]

    def _stack(self, b: _Block, lab_h: float, bl_h: float) -> "_Stack":
        """The gutter marks above and below the heads, each with the labels that name it set right beside it
        (above a mark above the heads, under a mark below them), and where the pictures' own labels and the
        group's labels start. Below the heads a mark normally comes first, then the labels; but a mark with a
        label of its own goes under the pictures' labels, so its label sits right under it and the pictures keep
        theirs. Offsets from the baseline; above the heads, from the top of the tallest head (negative up)."""
        st = _Stack()
        y = 0.0
        for mid in b.above:                 # upwards from the heads' tops
            st.gut[mid] = (-(y + self.gutter), -y)
            y += self.gutter
            for lid in b.mark_labels.get(mid, []):
                h = self.label(lid)[2]
                st.labs[lid] = (-(y + h), h)
                y += h
        st.above = y

        def marks_below(y: float) -> float:
            for mid in b.below:
                st.gut[mid] = (y, y + self.gutter)
                y += self.gutter
                for lid in b.mark_labels.get(mid, []):
                    h = self.label(lid)[2]
                    st.labs[lid] = (y, h)
                    y += h
            return y

        if lab_h > 0 and any(b.mark_labels.get(m) for m in b.below):
            st.sub_y = self.lgap
            st.block_y = st.sub_y + lab_h
            st.down = marks_below(st.block_y + bl_h)
        else:
            y = marks_below(0.0)
            st.sub_y = y + self.lgap
            st.block_y = st.sub_y + lab_h
            st.down = st.block_y + bl_h if lab_h + bl_h > 0 else y
        return st

    def early_down(self, b: _Block) -> float | None:
        """How far below the block's baseline its lowest early part reaches (negative: only parts above the
        baseline are early), or None if nothing in the block is on screen while the band is up."""
        if self.late is not None and id(b) in self.late_ids:
            return self.late.early_down(b)
        ctx = self.ctx
        width, up, down, subs = self.block(b)
        maxhead = max((s[2] for s in subs), default=0.0)
        st = self.stack(b)
        gut, labs = st.gut, st.labs
        out: float | None = None

        def hit(v: float) -> None:
            nonlocal out
            out = v if out is None else max(out, v)

        for (sx, sw, hh, lh), sb in zip(subs, b.subs):
            if sb.head and ctx.el_early(sb.head):
                hit(0.0)
            y = st.sub_y
            for lid in sb.labels:
                y += self.label(lid, max_w=max(self.head(sb)[0], 1.0))[2]
                if ctx.el_early(lid):
                    hit(y)
        y = st.block_y
        for lid in b.block_labels:
            y += self.label(lid, max_w=width)[2]
            if ctx.el_early(lid):
                hit(y)
        for mid, (g0, g1) in gut.items():
            if ctx.el_early(mid):
                hit(g1 if mid in b.below else g1 - maxhead)
        for mid, ls in b.mark_labels.items():
            for lid in ls:
                if ctx.el_early(lid):
                    y0, h = labs[lid]
                    hit(y0 + h if mid in b.below else y0 + h - maxhead)
        return out


@dataclass
class _Ctx:
    board: Any
    els: dict[str, _El]
    shapes: dict[str, ItemShape]
    W: int
    H: int
    safe: Rect
    zone_top: float | None
    measure: Callable[[str, int], tuple[int, int]]
    last_reading_end: float | None
    links: set = field(default_factory=set)      # frozensets of the two ends of each arrow or line

    def __post_init__(self) -> None:
        if not self.links:
            for e in self.els.values():
                if e.kind in CONNECTOR_KINDS:
                    a, b = str(_g(e.obj, "source", "")), str(_g(e.obj, "target", ""))
                    if a and b:
                        self.links.add(frozenset((a, b)))

    def _names(self, ids: Iterable[str]) -> set[str]:
        out = set(ids)
        for i in ids:
            e = self.els.get(i)
            if e is not None and e.kind == "picture" and _g(e.obj, "group", ""):
                out.add(str(_g(e.obj, "group", "")))
        return out

    def linked(self, a: Iterable[str], b: Iterable[str]) -> bool:
        """Whether a connector joins something in `a` to something in `b`."""
        if not self.links:
            return False
        na, nb = self._names(a), self._names(b)
        return any(frozenset((x, y)) in self.links for x in na for y in nb if x != y)

    def shape(self, pid: str) -> ItemShape:
        return self.shapes.get(pid, PLACEHOLDER)

    def early(self, t: float) -> bool:
        """An element anchored at t is on screen while the band is up: it lands before the board's last reading
        ends, or starts drawing (up to DRAW_LEAD before its word) before then."""
        if self.zone_top is None:
            return False
        return self.last_reading_end is None or t - DRAW_LEAD < self.last_reading_end

    def el_early(self, eid: str) -> bool:
        """Whether one element must stay clear of the band zone. The pictures of one `group` share a ground line,
        so a group with one early picture is early as a whole; everything else goes by its own anchor (a label
        he says after the reading may sit in the band's area, under a picture that had to stay above it)."""
        e = self.els[eid]
        if e.kind == "picture":
            g = str(_g(e.obj, "group", ""))
            if g:
                return any(self.early(x.t) for x in self.els.values()
                           if x.kind == "picture" and str(_g(x.obj, "group", "")) == g)
        return self.early(e.t)


MARK_NEAR = 3                  # words between a free label's anchor and a mark's for the label to name the mark


def _words_of(text: str) -> set[str]:
    return {w.strip(".,;:!?\"'()").lower() for w in str(text).split()} - {""}


def _mark_named(label: _El, marks: list[_El]) -> _El | None:
    """The bracket, brace or timeline a label names, if any: one it names by id, or, for a label naming nothing
    on the board, one he marks in the same breath (same sentence, anchors at most MARK_NEAR words apart, or the
    mark's anchor word among the label's words). The nearest such mark wins."""
    n = str(_g(label.obj, "names", ""))
    if any(label.id in [str(x) for x in _g(m.obj, "spans", [])] for m in marks):
        return None                  # a label a mark spans is one of the things marked, not the mark's name
    for m in marks:
        if n and n == m.id:
            return m
    best, text = None, _words_of(_g(label.obj, "text", "") or _g(label.obj, "words", ""))
    for m in marks:
        ls, ms = _g(label.obj, "sentence", None), _g(m.obj, "sentence", None)
        if ls is not None and ms is not None and ls != ms:
            continue
        d = abs(label.i - m.i)
        shares = bool(_words_of(_g(m.obj, "anchor", "")) & text) and d <= 3 * MARK_NEAR
        if d <= MARK_NEAR or shares:
            if best is None or d < best[0]:
                best = (d, m)
    return best[1] if best else None


class _Everything:
    """Stands in for the entity ids of a board that does not list its entities (a test stand-in): every `shows` id
    counts as one, as before entities and claims were told apart."""

    def __contains__(self, _: object) -> bool:
        return True


def _entity_ids(board: Any):
    """The ids of the board's entities (the people, groups and things he names), or _Everything when the board
    object has no `entities` at all."""
    if not hasattr(board, "entities"):
        return _Everything()
    return {str(_g(x, "id", "")) for x in (_g(board, "entities", []) or [])}


def _build_blocks(ctx: _Ctx, live: list[_El]) -> list[_Block]:
    ids = {e.id for e in live}
    pics = [e for e in live if e.kind == "picture"]
    groups: dict[str, list[str]] = {}
    for e in pics:
        g = str(_g(e.obj, "group", ""))
        if g:
            groups.setdefault(g, []).append(e.id)
    heads = {e.id for e in live if e.kind in ("picture", "counter")}
    # labels: under the picture or counter they name; a label naming a group goes under the whole group
    under: dict[str, list[str]] = {}
    group_labels: dict[str, list[str]] = {}
    free: list[_El] = []
    spans = [e for e in live if e.kind in GUTTER_KINDS and _g(e.obj, "spans", [])]
    by_mark: dict[str, list[str]] = {}
    # a label that names nothing but is the one label showing what exactly one picture on the board shows is tied
    # to that picture by the plan itself (the same `shows` id, never by elimination). When that id is an entity
    # (the plan says both draw one thing: "120 disciples" and the crowd) the label is the picture's caption, set
    # under it; when it is a claim or relation (the picture illustrates a point the label quotes: "place Jesus'
    # birth" and a wheel of seasons) the label is set beside the picture, not under it, since it does not name it.
    # A label a bracket, brace or timeline spans, or a connector joins, keeps its own place.
    shown: dict[str, list[_El]] = {}
    for e in pics:
        if e.shows and not e.aesthetic:
            shown.setdefault(e.shows, []).append(e)
    tied = {str(x) for e in live if e.kind in GUTTER_KINDS for x in _g(e.obj, "spans", [])}
    tied |= {str(_g(e.obj, k, "")) for e in live if e.kind in CONNECTOR_KINDS for k in ("source", "target")}
    unnamed = [e for e in live if e.kind == "label" and not str(_g(e.obj, "names", "")) and e.id not in tied]
    shown = {k: v for k, v in shown.items() if len(v) == 1 and sum(1 for e in unnamed if e.shows == k) == 1}
    entities = _entity_ids(ctx.board)
    beside: dict[str, list[str]] = {}
    for e in live:
        if e.kind != "label":
            continue
        n = str(_g(e.obj, "names", ""))
        of = str(_g(e.obj, "said_of", ""))    # a claim said of what a picture shows: under it, after its caption
        if not n and of in heads and ctx.els[of].kind == "picture" and e.id not in tied:
            g = str(_g(ctx.els[of].obj, "group", ""))
            if g and len(groups.get(g, [])) > 1:
                group_labels.setdefault(g, []).append(e.id)
            else:
                under.setdefault(of, []).append(e.id)
        elif n in heads:
            under.setdefault(n, []).append(e.id)
        elif n and n in groups and n not in ids:
            group_labels.setdefault(n, []).append(e.id)
        elif (m := _mark_named(e, spans)) is not None:
            by_mark.setdefault(m.id, []).append(e.id)
        elif not n and e.id not in tied and e.shows in shown and e.role != "term":
            p = shown[e.shows][0]
            g = str(_g(p.obj, "group", ""))
            if e.shows not in entities:
                if g and len(groups.get(g, [])) > 1:
                    free.append(e)          # beside a whole group: its own block, next to it in speech order
                else:
                    beside.setdefault(p.id, []).append(e.id)
            elif g and len(groups.get(g, [])) > 1:
                group_labels.setdefault(g, []).append(e.id)
            else:
                under.setdefault(p.id, []).append(e.id)
        else:
            free.append(e)
    # one block per picture group, per lone picture, per counter and per free label
    blocks: list[_Block] = []
    seen: set[str] = set()
    for e in live:
        if e.id in seen:
            continue
        if e.kind == "picture":
            g = str(_g(e.obj, "group", ""))
            members = groups.get(g, [e.id]) if g else [e.id]
            subs = [_Sub(m, "picture", under.get(m, []), g) for m in members]
            subs += [_Sub(lid, "label", []) for m in members for lid in beside.get(m, [])]
            bl = group_labels.get(g, []) if g else []
        elif e.kind == "counter":
            members, subs, bl = [e.id], [_Sub(e.id, "counter", under.get(e.id, []))], []
        elif e.kind == "label" and e in free:
            members, subs, bl = [e.id], [_Sub(e.id, "label", [])], []
        else:
            continue
        all_ids = members + [s.head for s in subs if s.head and s.head not in members] + \
            [l for s in subs for l in s.labels] + bl
        seen.update(all_ids)
        blocks.append(_Block(subs, all_ids, 0.0, 0, False, block_labels=bl))
    owner = {i: b for b in blocks for i in b.ids}
    # elements spanned by one bracket, brace or timeline share a block (union of their blocks)
    for e in live:
        if e.kind not in GUTTER_KINDS:
            continue
        spanned = [owner[str(x)] for x in _g(e.obj, "spans", []) if str(x) in owner]
        if not spanned:
            continue
        keep = spanned[0]
        for other in spanned[1:]:
            if other is keep:
                continue
            keep.subs += other.subs
            keep.ids += other.ids
            keep.block_labels += other.block_labels
            keep.above += other.above
            keep.below += other.below
            keep.mark_labels.update(other.mark_labels)
            for i in other.ids:
                owner[i] = keep
            blocks.remove(other)
        side = GUTTER_KINDS[e.kind]
        (keep.above if side == "above" else keep.below).append(e.id)
        keep.ids.append(e.id)
        owner[e.id] = keep
        if by_mark.get(e.id):        # the labels naming this mark go right beside it
            keep.mark_labels[e.id] = list(by_mark[e.id])
            keep.ids += by_mark[e.id]
            for lid in by_mark[e.id]:
                owner[lid] = keep
    # a label meant for a mark that found nothing to span stands on its own after all
    attached = {lid for b in blocks for ls in b.mark_labels.values() for lid in ls}
    for e in live:
        if e.kind == "label" and any(e.id in ls for ls in by_mark.values()) and e.id not in attached:
            blocks.append(_Block([_Sub(e.id, "label", [])], [e.id], 0.0, 0, False))
    for b in blocks:
        ts = [ctx.els[i].t for i in b.ids]
        b.first = min(ts)
        b.order = min(ctx.els[i].i for i in b.ids)
        b.early = any(ctx.el_early(i) for i in b.ids)
        # columns in speech order, a group's pictures kept together
        def key(sb: _Sub) -> tuple:
            anchor = ctx.els[sb.head].t if sb.head else 0.0
            g0 = min((ctx.els[x.head].t for x in b.subs if sb.group and x.group == sb.group), default=anchor)
            return (g0, anchor)
        b.subs.sort(key=key)
    blocks.sort(key=lambda b: (b.first, b.order))
    return blocks


# ---------------------------------------------------------------- arrangements (positions relative to a region)

@dataclass
class _Arr:
    pos: dict[int, tuple[float, float, int]]   # id(block) -> (x, baseline y, row)
    height: float
    width: float


def _row_splits(geo: _Geo, blocks: list[_Block], rw: float, limit: int = 0) -> list[tuple[int, ...]]:
    """Ways to break blocks (order kept) into rows that each fit the width, as row lengths: the greedy one
    (fullest rows first) first, then others, at most `limit` (default MAX_SPLITS)."""
    limit = limit or MAX_SPLITS
    ws = [geo.block(b)[0] for b in blocks]
    if any(w > rw + 0.5 for w in ws):
        return []
    out: list[tuple[int, ...]] = []

    def rec(i: int, acc: tuple[int, ...]) -> None:
        if len(out) >= limit:
            return
        if i == len(ws):
            out.append(acc)
            return
        w, k, fits = 0.0, i, []
        while k < len(ws):
            w += (geo.gap_between(blocks[k - 1], blocks[k]) if k > i else 0.0) + ws[k]
            if w > rw + 0.5:
                break
            k += 1
            fits.append(k - i)
        for n in reversed(fits):        # longest row first, so the first result is the greedy one
            rec(i + n, acc + (n,))

    rec(0, ())
    return out


def _shelves(geo: _Geo, blocks: list[_Block], rw: float, rh: float, early_limit: float | None,
             stretch: bool = True, row0: int = 0, split: tuple[int, ...] | None = None) -> _Arr | None:
    """Blocks in the given order, left to right into rows, top to bottom (`split`: the row lengths; default the
    greedy fill). Early rows end above `early_limit`."""
    if not blocks:
        return _Arr({}, 0.0, 0.0)
    stretch = stretch and rh < UNBOUNDED
    if split is None:
        splits = _row_splits(geo, blocks, rw, limit=1)
        if not splits:
            return None
        split = splits[0]
    rows: list[list[_Block]] = []
    i = 0
    for n in split:
        rows.append(blocks[i:i + n])
        i += n
    if geo.late is not None and any(len({id(b) in geo.late_ids for b in r}) > 1 for r in rows):
        return None             # blocks drawn larger never share a row (a ground line) with the others
    ups = [max(geo.block(b)[1] for b in r) for r in rows]
    downs = [max(geo.block(b)[2] for b in r) for r in rows]
    hs = [u + d for u, d in zip(ups, downs)]
    total = sum(hs) + geo.row_gap * (len(rows) - 1)
    if total > rh + 0.5:
        return None
    n = len(rows)
    avail = rh if stretch else total
    # how far below its top each row reaches with things on screen while the band is up
    eds: list[float | None] = []
    for k, r in enumerate(rows):
        ds = [geo.early_down(b) for b in r]
        ds = [d for d in ds if d is not None]
        eds.append(ups[k] + max(ds) if ds else None)
    tops = _row_tops(hs, geo.row_gap, avail, eds, early_limit)
    if tops is None:
        return None
    pos: dict[int, tuple[float, float, int]] = {}
    width = 0.0
    for k, r in enumerate(rows):
        ws = [geo.block(b)[0] for b in r]
        gaps = [geo.gap_between(a, b) for a, b in zip(r, r[1:])] + [0.0]
        used = sum(ws) + sum(gaps)
        extra = (rw - used) / (len(r) + 1) if stretch else 0.0
        x = extra
        # a row lifted to keep its early parts above the band can leave room under it; the blocks at its end that
        # come only after the reading (nothing of them on screen while the band is up) sink into that room, so
        # the finished board uses the band's area
        below = (tops[k + 1] - geo.row_gap if k + 1 < n else avail) - (tops[k] + hs[k])
        sink_from = len(r)
        if stretch and early_limit is not None and eds[k] is not None and below > 0.5:
            while sink_from > 0 and geo.early_down(r[sink_from - 1]) is None:
                sink_from -= 1
        bottom = tops[k] + hs[k]
        for j, (b, w) in enumerate(zip(r, ws)):
            base = tops[k] + ups[k]
            if j >= sink_from:
                _, up_b, down_b, _ = geo.block(b)
                base += min(below, SINK * (up_b + down_b))
                bottom = max(bottom, base + down_b)
            pos[id(b)] = (x, base, row0 + k)
            x += w + gaps[j] + extra
        width = max(width, used)
        last_bottom = bottom
    return _Arr(pos, last_bottom if n else 0.0, width)


def _spread(hs: list[float], gap: float, avail: float, y0: float) -> list[float]:
    """Row tops that share the spare height evenly between and around the rows (never more than 1.5 rows' gap
    of air at the very top, so a sparse board does not float)."""
    used = sum(hs) + gap * (len(hs) - 1)
    extra = max(avail - used, 0.0) / (len(hs) + 1)
    tops, y = [], y0 + extra
    for h in hs:
        tops.append(y)
        y += h + gap + extra
    return tops


def _row_tops(hs: list[float], gap: float, avail: float, eds: list[float | None],
              early_limit: float | None) -> list[float] | None:
    """Row tops spread evenly over `avail`, except that a row with early parts (reaching `eds[k]` below its top)
    is lifted so they end above `early_limit`; the rows above a lifted row share the room above it, the rows
    below it the room below. None if the early parts cannot all end above the limit."""
    n = len(hs)
    if not n:
        return []
    mx = [avail - (sum(hs[k:]) + gap * (n - 1 - k)) for k in range(n)]
    if early_limit is not None:
        for k in range(n):
            if eds[k] is not None:
                mx[k] = min(mx[k], early_limit - eds[k])
    for k in range(n - 2, -1, -1):
        mx[k] = min(mx[k], mx[k + 1] - hs[k] - gap)
    y = 0.0
    for k in range(n):
        if y > mx[k] + 0.5:
            return None
        y += hs[k] + gap

    def spread(lo: int, hi: int, y0: float, y1: float) -> list[float]:
        if lo >= hi:
            return []
        t = _spread(hs[lo:hi], gap, y1 - y0, y0)
        bad = [k for k in range(lo, hi) if t[k - lo] > mx[k] + 0.5]
        if not bad:
            return t
        c = bad[-1]
        tc = mx[c]
        return spread(lo, c, y0, tc - gap) + [tc] + spread(c + 1, hi, tc + hs[c] + gap, y1)

    return spread(0, n, 0.0, avail)


def _lead(geo: _Geo, blocks: list[_Block], rw: float, rh: float, early_limit: float | None,
          split: tuple[int, ...] | None = None) -> _Arr | None:
    """The first block in a full-height left column; the rest in rows to its right."""
    lead, rest = blocks[0], blocks[1:]
    w, up, down, _ = geo.block(lead)
    if w > rw:
        return None
    if rh >= UNBOUNDED:
        base = up
    else:
        if up + down > rh + 0.5:
            return None
        base = (rh - up - down) / 2 + up          # centred in the full height...
        ed = geo.early_down(lead)
        if ed is not None and early_limit is not None:
            base = min(base, early_limit - ed)    # ...but what is on screen during the reading ends above the band
        if base - up < -0.5:
            return None
    right = rw - w - geo.gap
    arr = _shelves(geo, rest, right, rh, early_limit, row0=1, split=split) if rest else _Arr({}, 0.0, 0.0)
    if arr is None:
        return None
    pos = {id(lead): (0.0, base, 0)}
    for k, (x, y, r) in arr.pos.items():
        pos[k] = (x + w + geo.gap, y, r)
    return _Arr(pos, max(base + down, arr.height), rw)


def _columns(geo: _Geo, left: list[_Block], right: list[_Block], rw: float, rh: float,
             early_limit: float | None) -> _Arr | None:
    half = (rw - geo.gap * 2) / 2
    a = _shelves(geo, left, half, rh, early_limit)
    b = _shelves(geo, right, half, rh, early_limit)
    if a is None or b is None:
        return None
    pos = dict(a.pos)
    for k, (x, y, r) in b.pos.items():
        pos[k] = (x + half + geo.gap * 2, y, r)
    return _Arr(pos, max(a.height, b.height), rw)


def _definition(geo: _Geo, term: list[_Block], meaning: list[_Block], pics: list[_Block], rw: float, rh: float,
                early_limit: float | None) -> _Arr | None:
    centre = term + meaning
    if not centre:
        return _shelves(geo, pics, rw, rh, early_limit)
    cw = max(geo.block(b)[0] for b in centre)
    hs = [geo.block(b)[1] + geo.block(b)[2] for b in centre]
    ch = sum(hs) + geo.row_gap * (len(centre) - 1)
    lim = early_limit if (early_limit is not None and any(b.early for b in centre)) else rh
    if lim >= UNBOUNDED:
        lim = ch
    if ch > lim + 0.5 or cw > rw:
        return None
    side = (rw - cw - 2 * geo.gap) / 2
    left, right = pics[0::2], pics[1::2]
    a = _shelves(geo, left, side, rh, early_limit) if left else _Arr({}, 0.0, 0.0)
    b = _shelves(geo, right, side, rh, early_limit) if right else _Arr({}, 0.0, 0.0)
    if (left and (a is None or side <= 0)) or (right and (b is None or side <= 0)):
        return None
    pos: dict[int, tuple[float, float, int]] = {}
    for k, (x, y, r) in a.pos.items():
        pos[k] = (x, y, r)
    for k, (x, y, r) in b.pos.items():
        pos[k] = (x + side + cw + 2 * geo.gap, y, r)
    y = (lim - ch) / 2
    for blk, h in zip(centre, hs):
        w = geo.block(blk)[0]
        pos[id(blk)] = (side + geo.gap + (cw - w) / 2, y + geo.block(blk)[1], 0)
        y += h + geo.row_gap
    return _Arr(pos, max(a.height, b.height, ch), rw)


# ---------------------------------------------------------------- patterns -> regions

def _pattern_regions(ctx: _Ctx, blocks: list[_Block]) -> list[tuple[str, str, list[_Block], Any]]:
    """[(region name, template, blocks, pattern)] in the order of their first anchor, the free region included (so
    regions side by side read left to right, and stacked top to bottom, in the order he speaks them: a pattern he
    reaches last no longer takes the left of the board ahead of everything said before it)."""
    pats = list(_g(ctx.board, "patterns", []))[:2]
    taken: set[int] = set()
    regions = []
    for n, p in enumerate(pats):
        members = [str(m) for m in _g(p, "members", [])]
        ptype = str(_g(p, "type", "list"))
        mine = []
        for b in blocks:
            if id(b) in taken:
                continue
            hits = [(members.index(ctx.els[i].shows), ctx.els[i]) for i in b.ids
                    if ctx.els[i].kind in BLOCK_KINDS and not ctx.els[i].aesthetic and ctx.els[i].shows in members]
            if hits:
                b.slot = min(hits, key=lambda h: (h[0], h[1].t))
                b.region = f"{ptype}#{n + 1}"
                mine.append(b)
                taken.add(id(b))
        if mine:
            regions.append((f"{ptype}#{n + 1}", ptype, mine, p))
    rest = [b for b in blocks if id(b) not in taken]
    for b in rest:
        b.region = "free"
    if rest or not regions:
        regions.append(("free", "free", rest, None))
    regions.sort(key=lambda r: (min((b.first for b in r[2]), default=1e18), r[0] == "free"))
    return regions


def _roles(ctx: _Ctx, b: _Block) -> set[str]:
    return {ctx.els[i].role for i in b.ids if ctx.els[i].role}


def _arrange_region(ctx: _Ctx, geo: _Geo, template: str, blocks: list[_Block], rw: float, rh: float,
                    early_limit: float | None, variants: bool = False) -> list[tuple[str, _Arr]]:
    """Every arrangement this region's template allows, as (template name, arrangement)."""
    if not blocks:
        return [(template, _Arr({}, 0.0, 0.0))]
    speech = sorted(blocks, key=lambda b: (b.first, b.order))
    out: list[tuple[str, _Arr | None]] = []
    if template == "free":
        # every way of breaking the rows that keeps speech order, so connected items can end up near each other
        splits = _row_splits(geo, speech, rw) if variants else _row_splits(geo, speech, rw, limit=1)
        out += [("rows", _shelves(geo, speech, rw, rh, early_limit, split=sp)) for sp in splits]
        lead = speech[0]
        if len(lead.subs) == 1 and lead.subs[0].head_kind == "picture" and not lead.above and not lead.below:
            pid = lead.subs[0].head
            big = str(_g(ctx.els[pid].obj, "size", "medium")) == "large" or ctx.shape(pid).aspect < TALL
            if big and len(speech) > 1:
                right = rw - geo.block(lead)[0] - geo.gap
                splits = _row_splits(geo, speech[1:], right, limit=0 if variants else 1) if right > 0 else []
                out += [("lead column", _lead(geo, speech, rw, rh, early_limit, split=sp)) for sp in splits]
    elif template in ROW_TEMPLATES:
        order = speech if template in SPEECH_ORDER else sorted(blocks, key=lambda b: (b.slot[0], b.first))
        if template == "count":      # the counted item, then the tally or the label of his number word
            order = sorted(blocks, key=lambda b: (any(ctx.els[i].kind == "counter" or ctx.els[i].role == "count"
                                                      for i in b.ids), b.first))
        out.append((template, _shelves(geo, order, rw, rh, early_limit)))
    elif template == "contrast":
        a = [b for b in blocks if "side_a" in _roles(ctx, b)]
        bb = [b for b in blocks if "side_b" in _roles(ctx, b)]
        if not a or not bb:          # no roles: the side named first goes left
            slots = sorted({b.slot[0] for b in blocks})
            a = [b for b in blocks if b.slot[0] == slots[0]]
            bb = [b for b in blocks if b not in a]
        rest = [b for b in blocks if b not in a and b not in bb]
        out.append((template, _columns(geo, sorted(a + rest, key=lambda b: b.first),
                                       sorted(bb, key=lambda b: b.first), rw, rh, early_limit)))
    elif template == "part_whole":
        whole = [b for b in blocks if "whole" in _roles(ctx, b)] or [min(blocks, key=lambda b: (b.slot[0], b.first))]
        parts = sorted((b for b in blocks if b is not whole[0]), key=lambda b: (b.slot[0], b.first))
        out.append((template, _lead(geo, [whole[0]] + parts, rw, rh, early_limit)))
    elif template == "definition":
        labels = [b for b in speech if all(ctx.els[s.head].kind == "label" for s in b.subs if s.head)]
        term = [b for b in labels if "term" in _roles(ctx, b)] or labels[:1]
        meaning = [b for b in labels if "meaning" in _roles(ctx, b)] or [b for b in labels if b not in term][:1]
        pics = [b for b in speech if b not in term and b not in meaning]
        out.append((template, _definition(geo, term, meaning, pics, rw, rh, early_limit)))
    else:
        out.append((template, _shelves(geo, speech, rw, rh, early_limit)))
    return [(n, a) for n, a in out if a is not None]


@dataclass
class _Candidate:
    scale: float
    template: str
    pos: dict[int, tuple[float, float, int]]      # absolute (x, baseline y, row)
    geo: _Geo
    fill: float
    regions: dict[int, str] = field(default_factory=dict)   # id(block) -> region name in this arrangement


def _try_scale(ctx: _Ctx, blocks: list[_Block], s: float, variants: bool = False,
               mode: str = "pattern", late: float | None = None) -> list[_Candidate]:
    """Every arrangement of the board at scale s. mode "pattern": by the board's teaching patterns (the free
    layout when it has none); "free": the free layout whatever the patterns say. late: on a board with a reading
    laid out freely, the blocks after the last early one (nothing of them on screen while the band is up) are
    drawn at this larger picture scale, in rows of their own; no arrangement ([]) if that does not apply.
    Each arrangement is tried twice: with a picture's label wrapped once it runs well past the picture (narrow
    blocks), and kept on one line up to WRAP_LOW times the picture's width (shallow rows): a board short of height
    (a band zone below it) fits larger with shallow rows, one short of width with narrow blocks."""
    out = _try_scale_one(ctx, blocks, s, variants, mode, late, WRAP_OVER)
    narrow, low = _Geo(ctx, s, WRAP_OVER), _Geo(ctx, s, WRAP_LOW)
    if any(narrow.block(b)[:3] != low.block(b)[:3] for b in blocks):   # only when some label would differ
        out += _try_scale_one(ctx, blocks, s, variants, mode, late, WRAP_LOW)
    return out


def _try_scale_one(ctx: _Ctx, blocks: list[_Block], s: float, variants: bool, mode: str, late: float | None,
                   wrap_over: float) -> list[_Candidate]:
    geo = _Geo(ctx, s, wrap_over)
    x0, y0, x1, y1 = ctx.safe
    rw, rh = x1 - x0, y1 - y0
    lim = (ctx.zone_top - y0 - 0.5) if ctx.zone_top is not None else None   # half a pixel for rounding
    regions = _pattern_regions(ctx, blocks) if mode == "pattern" else [("free", "free", list(blocks), None)]
    if late is not None:
        speech = sorted(blocks, key=lambda b: (b.first, b.order))
        last = max((k for k, b in enumerate(speech) if b.early), default=-1)
        tail = speech[last + 1:]
        if ctx.zone_top is None or last < 0 or not tail or len(regions) != 1 or regions[0][1] != "free":
            return []
        geo.with_late(late, {id(b) for b in tail})
    names = {id(b): name for name, _, rb, _ in regions for b in rb}
    cands: list[_Candidate] = []
    if len(regions) == 1:
        name, template, rb, _ = regions[0]
        for tname, arr in _arrange_region(ctx, geo, template, rb, rw, rh, lim, variants):
            pos = {k: (x + x0, y + y0, r) for k, (x, y, r) in arr.pos.items()}
            cands.append(_Candidate(s, tname, pos, geo, _fill(geo, blocks, pos, rw), names))
        return cands
    gap = REGION_GAP * ctx.H * s
    # stacked: each region full width, heights by need, spare height shared
    needs = []
    for name, template, rb, _ in regions:
        arrs = _arrange_region(ctx, geo, template, rb, rw, UNBOUNDED, None)
        needs.append(min((a.height for _, a in arrs), default=None))
    if all(n is not None for n in needs):
        spare = rh - sum(needs) - gap * (len(regions) - 1)
        if spare >= -0.5:
            pos: dict = {}
            y, ok, tnames = 0.0, True, []
            for (name, template, rb, _), need in zip(regions, needs):
                h = need + spare / len(regions)
                sub_lim = None if lim is None else lim - y
                arrs = _arrange_region(ctx, geo, template, rb, rw, h, sub_lim)
                if not arrs:
                    ok = False
                    break
                tname, arr = arrs[0]
                tnames.append(tname)
                for k, (x, yy, r) in arr.pos.items():
                    pos[k] = (x + x0, yy + y0 + y, r + 100 * len(tnames))
                y += h + gap
            if ok:
                cands.append(_Candidate(s, "stacked: " + " / ".join(tnames), pos, geo, _fill(geo, blocks, pos, rw),
                                        names))
    # side by side: each region at least as wide as its widest block, the rest of the width shared in proportion
    # to what each region would need on one row
    widths = [sum(geo.block(b)[0] for b in rb) + geo.gap * max(len(rb) - 1, 0) for _, _, rb, _ in regions]
    mins = [max((geo.block(b)[0] for b in rb), default=0.0) for _, _, rb, _ in regions]
    avail = rw - gap * (len(regions) - 1)
    extra = [w - m for w, m in zip(widths, mins)]
    if sum(mins) <= avail and sum(widths) > 0:
        spare = avail - sum(mins)
        alloc = [m + (spare * e / sum(extra) if sum(extra) > 0 else spare / len(mins)) for m, e in zip(mins, extra)]
        pos, x, ok, tnames = {}, 0.0, True, []
        for (name, template, rb, _), ww in zip(regions, alloc):
            arrs = _arrange_region(ctx, geo, template, rb, ww, rh, lim)
            if not arrs:
                ok = False
                break
            tname, arr = arrs[0]
            tnames.append(tname)
            for k, (xx, yy, r) in arr.pos.items():
                pos[k] = (xx + x0 + x, yy + y0, r + 100 * len(tnames))
            x += ww + gap
        if ok:
            cands.append(_Candidate(s, "side by side: " + " | ".join(tnames), pos, geo, _fill(geo, blocks, pos, rw),
                                    names))
    return cands


def _quick(ctx: _Ctx, cand: _Candidate, blocks: list[_Block], live: list[_El]) -> tuple[int, float]:
    """(connectors whose straight line would pass through another block, total gap between connected blocks)."""
    geo = cand.geo
    boxes: dict[int, Rect] = {}
    owner: dict[str, int] = {}
    for b in blocks:
        if id(b) not in cand.pos:
            continue
        x, base, _ = cand.pos[id(b)]
        w, up, down, _ = geo.block(b)
        boxes[id(b)] = (x, base - up, x + w, base + down)
        for i in b.ids:
            owner[i] = id(b)
            g = str(_g(ctx.els[i].obj, "group", ""))
            if g:
                owner.setdefault(g, id(b))
    blocked, dist = 0, 0.0
    for e in live:
        if e.kind not in CONNECTOR_KINDS:
            continue
        a, b = owner.get(str(_g(e.obj, "source", ""))), owner.get(str(_g(e.obj, "target", "")))
        if a is None or b is None or a == b:
            continue
        ra, rb = boxes[a], boxes[b]
        dx = max(rb[0] - ra[2], ra[0] - rb[2], 0.0)
        dy = max(rb[1] - ra[3], ra[1] - rb[3], 0.0)
        dist += math.hypot(dx, dy)
        pts = _samples([((ra[0] + ra[2]) / 2, (ra[1] + ra[3]) / 2), ((rb[0] + rb[2]) / 2, (rb[1] + rb[3]) / 2)], 8.0)
        others = [r for k, r in boxes.items() if k not in (a, b)]
        if _inside(pts, others).any():
            blocked += 1
    return blocked, round(dist, 1)


def _fill(geo: _Geo, blocks: list[_Block], pos: dict, rw: float) -> float:
    """How unevenly the rows are filled (lower is better): spread of each row's used width over the width."""
    rows: dict[int, float] = {}
    for b in blocks:
        if id(b) in pos:
            rows[pos[id(b)][2]] = rows.get(pos[id(b)][2], 0.0) + geo.block(b)[0]
    if len(rows) < 2:
        return 0.0
    v = np.array(list(rows.values())) / rw
    return float(v.std())


def _scales() -> list[float]:
    n = int(round((SCALE_MAX - SCALE_MIN) / SCALE_STEP))
    return [round(SCALE_MAX - k * SCALE_STEP, 4) for k in range(n + 1)]


def _fits(ctx: _Ctx, blocks: list[_Block], s: float = SCALE_MIN, variants: bool = False) -> bool:
    return bool(_try_scale(ctx, blocks, s, variants)) or bool(_try_scale(ctx, blocks, s, variants, "free"))


def _largest_scale(ctx: _Ctx, blocks: list[_Block], mode: str) -> float | None:
    for s in _scales():
        if _try_scale(ctx, blocks, s, True, mode):
            return s
    return None


# ---------------------------------------------------------------- placing elements and marks

def _place(ctx: _Ctx, cand: _Candidate, blocks: list[_Block]) -> tuple[dict[str, Placed], dict[str, tuple], list[BlockPlace]]:
    """Element boxes from block positions. Also returns, per gutter mark, (y0, y1, side) of its gutter."""
    geo = cand.geo
    placed: dict[str, Placed] = {}
    gutters: dict[str, tuple] = {}
    bplaces: list[BlockPlace] = []
    growable: dict[str, tuple[set[str], _Geo]] = {}
    keep_side: dict[str, str] = {}      # a picture with a label beside it grows away from that label
    marked: list[Rect] = []
    for bi, b in enumerate(sorted(blocks, key=lambda b: (b.first, b.order))):
        if id(b) not in cand.pos:
            continue
        x, base, row = cand.pos[id(b)]
        region = cand.regions.get(id(b), b.region)
        geo = cand.geo.of(b)          # a late block drawn larger has its own sizes
        width, up, down, subs = geo.block(b)
        maxhead = max((s[2] for s in subs), default=0.0)
        st = geo.stack(b)
        gut, labs = st.gut, st.labs

        def label_at(lid: str, cx: float, y: float, max_w: float | None) -> float:
            lines, lw, lh1, px = geo.label(lid, max_w=max_w)
            # (top and bottom are rounded up alike, so labels stacked one under another never share a pixel row)
            placed[lid] = Placed(lid, "label", _ri((cx - lw / 2, math.ceil(y - 1e-6), cx + lw / 2,
                                                    math.ceil(y + lh1 - 1e-6))), False,
                                 region, bi,
                                 lines=lines, font_px=px, underline=bool(_g(ctx.els[lid].obj, "emphasis", False)))
            return lh1

        for (sx, sw, hh, lh), sb in zip(subs, b.subs):
            cx = x + sx + sw / 2
            if sb.head:
                hw, _ = geo.head(sb)
                box = (cx - hw / 2, base - hh, cx + hw / 2, base)
                e = ctx.els[sb.head]
                if sb.head_kind == "picture":
                    shape = ctx.shape(sb.head)
                    placed[sb.head] = Placed(sb.head, "picture", _ri(box), False, region, bi, crop=shape.ink_box,
                                             placeholder=shape.placeholder)
                elif sb.head_kind == "counter":
                    placed[sb.head] = Placed(sb.head, "counter", _ri(box), False, region, bi,
                                             paths=_tally(box, int(_g(e.obj, "count", 1))))
                else:
                    lines, _, _, px = geo.label(sb.head)
                    placed[sb.head] = Placed(sb.head, "label", _ri(box), False, region, bi, lines=lines, font_px=px,
                                             underline=bool(_g(e.obj, "emphasis", False)))
            y = base + st.sub_y
            hw = geo.head(sb)[0]
            for lid in sb.labels:
                y += label_at(lid, cx, y, max(hw, 1.0))
        y = base + st.block_y
        for lid in b.block_labels:
            y += label_at(lid, x + width / 2, y, width)
        for mid, (g0, g1) in gut.items():
            if mid in b.above:
                gutters[mid] = (base - maxhead + g0, base - maxhead + g1, "above")
            else:
                gutters[mid] = (base + g0, base + g1, "below")
        for mid, ls in b.mark_labels.items():
            # centred on what the mark spans, kept inside the block
            spanned = [placed[str(s_)].box for s_ in _g(ctx.els[mid].obj, "spans", []) if str(s_) in placed]
            cx = (min(r[0] for r in spanned) + max(r[2] for r in spanned)) / 2 if spanned else x + width / 2
            for lid in ls:
                lw = geo.label(lid)[1]
                c = min(max(cx, x + lw / 2), x + width - lw / 2)
                y0, _ = labs[lid]
                label_at(lid, c, (base - maxhead + y0) if mid in b.above else (base + y0), None)
        for i in b.ids:
            if i in placed:
                placed[i].early = ctx.el_early(i)
        bplaces.append(BlockPlace(list(b.ids), region, int(row), _ri((x, base - up, x + width, base + down)),
                                  b.first, b.early))
        if b.above or b.below:          # its marks' gutters are not placed yet: the whole block stays clear
            marked.append(bplaces[-1].box)
        elif len(b.subs) == 1 and b.subs[0].head_kind == "picture" and cand.geo.of(b) is cand.geo:
            growable[b.subs[0].head] = (set(b.ids), cand.geo)   # (a late block drawn larger has had its growth)
        elif (b.subs and b.subs[0].head_kind == "picture" and not b.subs[0].group and cand.geo.of(b) is cand.geo
              and all(sb.head_kind == "label" for sb in b.subs[1:])):
            pic = b.subs[0].head           # a picture with labels beside it: they stay put, it grows away from them
            growable[pic] = ({pic, *b.subs[0].labels}, cand.geo)
            right = all(placed[sb.head].box[0] >= placed[pic].box[2] for sb in b.subs[1:])
            keep_side[pic] = "right" if right else "left"
    if growable:
        _grow(ctx, placed, growable, marked, keep_side)
        for bp_ in bplaces:
            boxes = [placed[i].box for i in bp_.ids if i in placed] + [bp_.box]
            bp_.box = (min(r[0] for r in boxes), min(r[1] for r in boxes), max(r[2] for r in boxes),
                       max(r[3] for r in boxes))
    return placed, gutters, bplaces


def _picture_area(ctx: _Ctx, placed: dict[str, Placed]) -> int:
    """The pictures' share of the frame, in steps of AREA_STEP (so small differences leave the choice to the
    connectors)."""
    a = sum((p.box[2] - p.box[0]) * (p.box[3] - p.box[1]) for p in placed.values() if p.kind == "picture")
    return int(a / (ctx.W * ctx.H) / AREA_STEP)


def _gap_share(ctx: _Ctx, placed: dict[str, Placed]) -> float:
    """The largest empty rectangle left on the finished board, as a share of the frame: measured on a grid of
    GAP_CELL over the safe area (above the band zone when everything on the board is on screen while the band is
    up, since nothing may fill that strip), the element boxes counting as full."""
    x0, y0, x1, y1 = ctx.safe
    if ctx.zone_top is not None and placed and all(p.early for p in placed.values()):
        y1 = ctx.zone_top
    c = max(GAP_CELL * ctx.H, 2.0)
    nx, ny = int((x1 - x0) / c), int((y1 - y0) / c)
    if nx <= 0 or ny <= 0:
        return 0.0
    full = np.zeros((ny, nx), bool)
    for p in placed.values():
        bx0, by0, bx1, by1 = p.box
        # a cell is full when the box covers any of it
        i0, i1 = max(int((by0 - y0) // c), 0), min(int(math.ceil((by1 - y0) / c)), ny)
        j0, j1 = max(int((bx0 - x0) // c), 0), min(int(math.ceil((bx1 - x0) / c)), nx)
        if i0 < i1 and j0 < j1:
            full[i0:i1, j0:j1] = True
    best = 0
    hist = np.zeros(nx + 1, int)
    for r in range(ny):
        hist[:nx] = np.where(full[r], 0, hist[:nx] + 1)
        stack: list[int] = []
        for j in range(nx + 1):
            while stack and hist[stack[-1]] >= hist[j]:
                h = int(hist[stack.pop()])
                left = stack[-1] + 1 if stack else 0
                best = max(best, h * (j - left))
            stack.append(j)
    return best * c * c / (ctx.W * ctx.H)


def _room(ctx: _Ctx, placed: dict[str, Placed]) -> int:
    """How well an arrangement uses the page, in steps of AREA_STEP: the pictures' share of the frame less the
    largest empty rectangle left on it (a board whose pictures are a little smaller but spread over the page beats
    one with a hole in it)."""
    a = sum((p.box[2] - p.box[0]) * (p.box[3] - p.box[1]) for p in placed.values() if p.kind == "picture")
    return int((a / (ctx.W * ctx.H) - _gap_share(ctx, placed)) / AREA_STEP)


def _grow(ctx: _Ctx, placed: dict[str, Placed], growable: dict[str, tuple[set[str], "_Geo"]],
          keep_clear: Sequence[Rect] = (), keep_side: dict[str, str] | None = None) -> None:
    """Pictures grow into the room the arrangement left around them: each lone picture (no group, no bracket or
    brace) grows about its ground line (bottom centre kept, so labels under it and the row's ground line stay) in
    small even steps, all together, while it keeps a column gap from everything beside it and a row gap from
    everything above (or, where the arrangement already set something closer, comes no closer to it), stays in the
    safe area (moved sideways off its edge if need be) and under its size cap (GROW_MAX times its laid-out size at
    most). Something below its ground line (a neighbour's label) does not stop it."""
    sx0, sy0, sx1, _ = ctx.safe
    start = {pid: placed[pid].box for pid in growable}
    f = {pid: 1.0 for pid in growable}
    limit = {}
    for pid, (_, geo) in growable.items():
        x0, y0, x1, y1 = start[pid]
        size = str(_g(ctx.els[pid].obj, "size", "medium"))
        cap = SIZE_CAP.get(size, SIZE_CAP["medium"]) * ctx.H
        limit[pid] = max(1.0, min(GROW_MAX, cap / max(y1 - y0, 1)))

    side = keep_side or {}

    def box_at(pid: str, k: float) -> Rect:
        x0, y0, x1, y1 = start[pid]
        cx, w, h = (x0 + x1) / 2, (x1 - x0) * k, (y1 - y0) * k
        if side.get(pid) == "right":          # the edge facing its label beside it stays where it is
            cx = x1 - w / 2
        elif side.get(pid) == "left":
            cx = x0 + w / 2
        cx = min(max(cx, sx0 + w / 2), sx1 - w / 2)
        return (cx - w / 2, y1 - h, cx + w / 2, y1)

    def sep(r: Sequence[float], o: Sequence[float], gx: float, gy: float) -> float:
        """How clear r is of o, in gaps (1 = exactly the gap); o wholly under r's ground line is always clear."""
        if o[1] >= r[3]:
            return math.inf
        return max(max(o[0] - r[2], r[0] - o[2]) / gx, (r[1] - o[3]) / gy)

    def free(pid: str, r: Rect) -> bool:
        own, geo = growable[pid]
        if r[0] < sx0 - 0.5 or r[2] > sx1 + 0.5 or r[1] < sy0:
            return False
        for q in placed.values():
            if q.id in own:
                continue
            gx, gy = geo.gap, geo.row_gap
            if ctx.linked(own, growable[q.id][0] if q.id in growable else {q.id}):
                gx = gy = max(gx, LINK_GAP * ctx.H)        # keep the room a connector between them needs
            o = box_at(q.id, f[q.id]) if q.id in f else q.box
            o0 = start[q.id] if q.id in start else q.box
            if sep(r, o, gx, gy) < min(1.0, sep(start[pid], o0, gx, gy)) - 1e-9:
                return False
        for o in keep_clear:
            if sep(r, o, geo.gap, geo.row_gap) < min(1.0, sep(start[pid], o, geo.gap, geo.row_gap)) - 1e-9:
                return False
        return True

    active = [pid for pid in growable if limit[pid] > 1.0]
    while active:
        nxt = []
        for pid in sorted(active, key=lambda p: (f[p] * (start[p][3] - start[p][1]), p)):   # smallest first
            k = min(f[pid] + GROW_STEP, limit[pid])
            if k > f[pid] + 1e-9 and free(pid, box_at(pid, k)):
                f[pid] = k
                if k < limit[pid] - 1e-9:
                    nxt.append(pid)
        active = nxt
    for pid, k in f.items():
        if k > 1.0:
            placed[pid].box = _ri(box_at(pid, k))


def _ri(box: Sequence[float]) -> tuple[int, int, int, int]:
    return (int(math.floor(box[0])), int(math.floor(box[1])), int(math.ceil(box[2])), int(math.ceil(box[3])))


def _tally(box: Rect, n: int) -> list[list[tuple[float, float]]]:
    x0, y0, x1, y1 = box
    step = (x1 - x0) / max((n - 1) + ((n - 1) // 5) * 1.2 + 1, 1)
    paths, x = [], x0 + step / 2
    for k in range(n):
        if k % 5 == 4:      # the fifth mark crosses the four before it
            paths.append([(x - 4.6 * step, y1 - (y1 - y0) * 0.25), (x - 0.4 * step, y0 + (y1 - y0) * 0.25)])
            x += step * 1.2
            continue
        paths.append([(x, y0 + 2), (x, y1 - 2)])
        x += step
    return paths


def _bezier(p0, p1, p2, n: int = 40) -> list[tuple[float, float]]:
    t = np.linspace(0, 1, n)[:, None]
    p0, p1, p2 = map(np.asarray, (p0, p1, p2))
    pts = (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t ** 2 * p2
    return [(float(a), float(b)) for a, b in pts]


def _span_x(ctx: _Ctx, placed: dict[str, Placed], spans: list[str]) -> tuple[float, float, list[float]]:
    boxes = [placed[s].box for s in spans if s in placed]
    xs = [(bx[0] + bx[2]) / 2 for bx in boxes]
    return min(bx[0] for bx in boxes), max(bx[2] for bx in boxes), xs


def _gutter_mark(kind: str, x0: float, x1: float, g0: float, g1: float, side: str, ticks: list[float]) -> list:
    pad = (g1 - g0) * 0.18
    gh = g1 - g0
    if kind == "bracket":
        near, far = (g0 + pad, g1 - pad) if side == "below" else (g1 - pad, g0 + pad)
        return [[(x0, near), (x0, far), (x1, far), (x1, near)]]
    if kind == "brace":
        if side == "above":
            ends, mid, tip = g1 - pad, g0 + gh * 0.55, g0 + pad
        else:
            ends, mid, tip = g0 + pad, g1 - gh * 0.55, g1 - pad
        xm, c = (x0 + x1) / 2, min(30.0 * gh / 54, (x1 - x0) / 6)
        left = _bezier((x0, ends), (x0, mid), (x0 + c, mid))[:-1] + _bezier((x0 + c, mid), (xm - c, mid), (xm - c, mid))[:-1] \
            + _bezier((xm - c, mid), (xm, mid), (xm, tip))
        right = _bezier((xm, tip), (xm, mid), (xm + c, mid))[:-1] + _bezier((xm + c, mid), (x1 - c, mid), (x1 - c, mid))[:-1] \
            + _bezier((x1 - c, mid), (x1, mid), (x1, ends))
        return [left, right]
    # timeline: a line through the gutter's middle with a tick under each spanned item
    y = (g0 + g1) / 2
    paths = [[(x0, y), (x1, y)]]
    for tx in ticks:
        paths.append([(tx, y - gh * 0.22), (tx, y + gh * 0.22)])
    return paths


# ---------------------------------------------------------------- connector routing

def _samples(path: Sequence[tuple[float, float]], step: float) -> np.ndarray:
    p = np.asarray(path, np.float64)
    if len(p) < 2:
        return p
    seg = np.hypot(*np.diff(p, axis=0).T)
    L = np.r_[0, np.cumsum(seg)]
    n = max(int(L[-1] / step), 2)
    s = np.linspace(0, L[-1], n)
    return np.c_[np.interp(s, L, p[:, 0]), np.interp(s, L, p[:, 1])]


def _inside(pts: np.ndarray, rects: list[Rect]) -> np.ndarray:
    if not len(rects) or not len(pts):
        return np.zeros(len(pts), bool)
    r = np.asarray(rects, np.float64)
    x, y = pts[:, :1], pts[:, 1:2]
    return ((x > r[:, 0]) & (x < r[:, 2]) & (y > r[:, 1]) & (y < r[:, 3])).any(axis=1)


def _crossings(a: np.ndarray, b: np.ndarray) -> int:
    """How many segments of polyline a cross segments of polyline b."""
    if len(a) < 2 or len(b) < 2:
        return 0
    p, r = a[:-1], a[1:] - a[:-1]
    q, s = b[:-1], b[1:] - b[:-1]
    rxs = r[:, None, 0] * s[None, :, 1] - r[:, None, 1] * s[None, :, 0]
    qp = q[None, :, :] - p[:, None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (qp[..., 0] * s[None, :, 1] - qp[..., 1] * s[None, :, 0]) / rxs
        u = (qp[..., 0] * r[:, None, 1] - qp[..., 1] * r[:, None, 0]) / rxs
    hit = (np.abs(rxs) > 1e-9) & (t > 0) & (t < 1) & (u > 0) & (u < 1)
    return int(hit.any(axis=1).sum())


def _dilate(r: Rect, d: float) -> Rect:
    return (r[0] - d, r[1] - d, r[2] + d, r[3] + d)


@dataclass
class _Router:
    ctx: _Ctx
    obstacles: dict[str, Rect]           # element or gutter-mark id -> ink rect
    routed: list[np.ndarray] = field(default_factory=list)
    awkward: int = 0                     # connectors routed with an end in a narrow gap or under a caption

    def cost(self, path: list[tuple[float, float]], ends: tuple[str, ...], early: bool) -> tuple[int, float]:
        """(sample points on ink or out of bounds, cost). The cost adds to the length: ink crossed x 100, crossings
        with connectors already routed x 20, and a little for every point that runs close along another item
        (a path threading a narrow gap, or skimming under a row, reads as belonging to what it passes)."""
        H = self.ctx.H
        pts = _samples(path, max(2.0, 4.0 * H / 1080))
        d = DILATE * H
        others = [r for k, r in self.obstacles.items() if k not in ends]
        own = [r for k, r in self.obstacles.items() if k in ends]
        bad = _inside(pts, [_dilate(r, d) for r in others]) | _inside(pts, own)
        x0, y0, x1, y1 = self.ctx.safe
        bad |= (pts[:, 0] < x0) | (pts[:, 0] > x1) | (pts[:, 1] < y0) | (pts[:, 1] > y1)
        if early and self.ctx.zone_top is not None:
            bad |= pts[:, 1] > self.ctx.zone_top
        ink = int(bad.sum())
        near = int((_inside(pts, [_dilate(r, NEAR * H) for r in others]) & ~bad).sum())
        cross = sum(_crossings(_samples(path, 12.0), r) for r in self.routed)
        length = float(np.hypot(*np.diff(pts, axis=0).T).sum()) if len(pts) > 1 else 0.0
        return ink, ink * 100 + cross * 20 + near * NEAR_COST + length

    def ends(self, a: Rect, b: Rect, facing: bool = True, feet: tuple[float | None, float | None] = (None, None)
             ) -> list[tuple[tuple[float, float], tuple[float, float]]]:
        """End pairs on the sides of a and b that face each other (every pair, if not `facing`), pulled back from
        the ink. `feet`: where each end's own labels end below it, so an end on its bottom side starts under them."""
        pull = PULL * self.ctx.H

        def sides(r: Rect, foot: float | None) -> list[tuple[tuple[float, float], tuple[float, float]]]:
            cx, cy = (r[0] + r[2]) / 2, (r[1] + r[3]) / 2
            return [((r[2] + pull, cy), (1, 0)), ((r[0] - pull, cy), (-1, 0)),
                    ((cx, max(r[3], foot or r[3]) + pull), (0, 1)), ((cx, r[1] - pull), (0, -1))]

        ca = ((a[0] + a[2]) / 2, (a[1] + a[3]) / 2)
        cb = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
        out = []
        sa, sb = sides(a, feet[0]), sides(b, feet[1])
        if not facing:
            return [(pa, pb) for pa, _ in sa for pb, _ in sb]
        for pa, na in sa:
            if (cb[0] - pa[0]) * na[0] + (cb[1] - pa[1]) * na[1] <= 0:
                continue
            for pb, nb in sb:
                if (ca[0] - pb[0]) * nb[0] + (ca[1] - pb[1]) * nb[1] <= 0:
                    continue
                if (pb[0] - pa[0]) * na[0] + (pb[1] - pa[1]) * na[1] <= 0:
                    continue
                if (pa[0] - pb[0]) * nb[0] + (pa[1] - pb[1]) * nb[1] <= 0:
                    continue
                out.append((pa, pb))
        # an end with captions under it, and the other end below it: also leave from the low part of the picture's
        # own side (the side the other end lies towards), so the connector need not start under the captions
        for (r, foot, other, first) in ((a, feet[0], b, True), (b, feet[1], a, False)):
            if foot is None:
                continue
            co = ((other[0] + other[2]) / 2, (other[1] + other[3]) / 2)
            if co[1] <= r[3]:
                continue
            cx = (r[0] + r[2]) / 2
            low = r[3] - LOW_SIDE * (r[3] - r[1])
            p = (r[0] - pull, low) if co[0] < cx else (r[2] + pull, low)
            # into the other end's top, or its side facing back towards this end
            oy = (other[1] + other[3]) / 2
            for q in (((other[0] + other[2]) / 2, other[1] - pull),
                      (other[2] + pull, oy) if co[0] < cx else (other[0] - pull, oy)):
                if q[1] > p[1]:
                    out.append((p, q) if first else (q, p))
        return out

    def in_gap(self, p: tuple[float, float], ends: tuple[str, ...]) -> bool:
        """An end point that sits closer to another item than GAP_NEAR: it would seem to start from the gap."""
        g = GAP_NEAR * self.ctx.H
        others = [_dilate(r, g) for k, r in self.obstacles.items() if k not in ends]
        return bool(_inside(np.asarray([p], np.float64), others).any())

    def route(self, a: Rect, b: Rect, ends: tuple[str, ...], early: bool, grid: bool = True,
              feet: tuple[float | None, float | None] = (None, None)) -> tuple[list, str] | None:
        """The cheapest clear path from a to b: straight or a gentle curve between facing sides (a gentle curve
        is preferred, as the mock drew them; ends that sit in a narrow gap beside another item cost extra), then
        an elbow through a gap, then the grid."""
        best: tuple[float, list, str] | None = None
        H = self.ctx.H
        for pa, pb in self.ends(a, b, feet=feet):
            L = math.hypot(pb[0] - pa[0], pb[1] - pa[1])
            if L < max(MIN_LINK * H, 1.0):      # too short to read as an arrow (a stub under a caption)
                continue
            nx, ny = -(pb[1] - pa[1]) / L, (pb[0] - pa[0]) / L
            mx, my = (pa[0] + pb[0]) / 2, (pa[1] + pb[1]) / 2
            gap_cost = END_GAP_COST * (self.in_gap(pa, ends) + self.in_gap(pb, ends))
            # an end that starts under a picture's caption reads as starting from the caption's words: allowed, but
            # a side of the picture itself is preferred
            under = (feet[0] is not None and pa[1] > a[3] + 0.5) + (feet[1] is not None and pb[1] > b[3] + 0.5)
            gap_cost += FOOT_COST * under
            for k in (0.0, 0.2, -0.2, 0.3, -0.3, 0.4, -0.4):
                path = [pa, pb] if k == 0 else _bezier(pa, (mx + nx * k * L, my + ny * k * L), pb, 40)
                ink, c = self.cost(path, ends, early)
                if ink:
                    continue
                if k == 0:
                    c += STRAIGHT_COST * L if L > SHORT * H else 0.0
                else:
                    c += BEND_COST * L * max(abs(k) - 0.2, 0.0)
                c += gap_cost
                if best is None or c < best[0]:
                    best = (c, path, "straight" if k == 0 else "curve")
                    awkward = bool(gap_cost)
        if best is not None and awkward:
            self.awkward += 1            # it starts or ends in a narrow gap, or under a caption
        if best is None:
            best = self.elbow(a, b, ends, early)
        if best is None and grid:
            best = self.grid(a, b, ends, early)
        if best is None:
            return None
        self.routed.append(_samples(best[1], 12.0))
        return best[1], best[2]

    def grid(self, a: Rect, b: Rect, ends: tuple[str, ...], early: bool) -> tuple[float, list, str] | None:
        """Last resort: the shortest path on a coarse grid around every item (A*, turns cost extra), then
        straightened to the fewest segments that stay clear."""
        import heapq
        ctx = self.ctx
        c = max(4.0, GRID * ctx.H)
        x0, y0, x1, y1 = ctx.safe
        nx, ny = int((x1 - x0) / c) + 1, int((y1 - y0) / c) + 1
        # a cell is blocked when its centre is within the clearance of another item's ink, or inside the ink of
        # the connector's own ends; the straightened result is checked exactly afterwards
        cx = x0 + (np.arange(nx) + 0.5) * c
        cy = y0 + (np.arange(ny) + 0.5) * c
        blocked = np.zeros((ny, nx), bool)
        d = DILATE * ctx.H
        for k, r in self.obstacles.items():
            rr = r if k in ends else _dilate(r, d)
            blocked |= ((cy[:, None] > rr[1]) & (cy[:, None] < rr[3])) & ((cx[None, :] > rr[0]) & (cx[None, :] < rr[2]))
        if early and ctx.zone_top is not None:
            blocked |= (cy > ctx.zone_top)[:, None]
        cell = lambda p: (min(max(int((p[1] - y0) / c), 0), ny - 1), min(max(int((p[0] - x0) / c), 0), nx - 1))
        best = None
        for pa, pb in self.ends(a, b, facing=False):
            s, g = cell(pa), cell(pb)
            if blocked[s] or blocked[g]:
                if self.cost([pa, pa], ends, early)[0] or self.cost([pb, pb], ends, early)[0]:
                    continue
                blocked = blocked.copy()
                blocked[s] = blocked[g] = False   # the end points themselves are clear: start there
            steps = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
            dist = {(s, -1): 0.0}
            prev: dict = {}
            heap = [(0.0, 0.0, s, -1)]
            found = None
            while heap:
                f, gcost, node, dirn = heapq.heappop(heap)
                if node == g:
                    found = (node, dirn)
                    break
                if gcost > dist.get((node, dirn), 1e18):
                    continue
                for k, (di, dj) in enumerate(steps):
                    n2 = (node[0] + di, node[1] + dj)
                    if not (0 <= n2[0] < ny and 0 <= n2[1] < nx) or blocked[n2]:
                        continue
                    step = 1.4142 if di and dj else 1.0
                    g2 = gcost + step + (0.6 if dirn not in (-1, k) else 0.0)
                    if g2 < dist.get((n2, k), 1e18):
                        dist[(n2, k)] = g2
                        prev[(n2, k)] = (node, dirn)
                        h = math.hypot(n2[0] - g[0], n2[1] - g[1])
                        heapq.heappush(heap, (g2 + h, g2, n2, k))
            if found is None:
                continue
            cells, key = [], found
            while key in prev:
                cells.append(key[0])
                key = prev[key]
            cells.append(s)
            cells.reverse()
            pts = [pa] + [(x0 + (j + 0.5) * c, y0 + (i + 0.5) * c) for i, j in cells[1:-1]] + [pb]
            # straighten: from each point, jump to the farthest point still reachable in a clear straight line
            out, i = [pts[0]], 0
            while i < len(pts) - 1:
                j = len(pts) - 1
                while j > i + 1 and self.cost([pts[i], pts[j]], ends, early)[0] > 0:
                    j -= 1
                out.append(pts[j])
                i = j
            ink, cost = self.cost(out, ends, early)
            if ink == 0 and (best is None or cost < best[0]):
                best = (cost, out, "grid")
        return best

    def elbow(self, a: Rect, b: Rect, ends: tuple[str, ...], early: bool) -> tuple[float, list, str] | None:
        """An elbow through a gap: out of a's top or bottom, along a horizontal gap, into b's top or bottom; or
        the same turned on its side through a vertical gap."""
        pull, d = PULL * self.ctx.H, DILATE * self.ctx.H + 2
        rects = list(self.obstacles.values())
        ys = sorted({r[1] - d for r in rects} | {r[3] + d for r in rects})
        xs = sorted({r[0] - d for r in rects} | {r[2] + d for r in rects})
        acx, acy, bcx, bcy = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2, (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        best = None
        for gy in ys:
            pa = (acx, a[1] - pull) if gy < a[1] else (acx, a[3] + pull) if gy > a[3] else None
            pb = (bcx, b[1] - pull) if gy < b[1] else (bcx, b[3] + pull) if gy > b[3] else None
            if pa is None or pb is None:
                continue
            path = [pa, (acx, gy), (bcx, gy), pb]
            ink, c = self.cost(path, ends, early)
            if ink == 0 and (best is None or c < best[0]):
                best = (c, path, "elbow")
        for gx in xs:
            pa = (a[0] - pull, acy) if gx < a[0] else (a[2] + pull, acy) if gx > a[2] else None
            pb = (b[0] - pull, bcy) if gx < b[0] else (b[2] + pull, bcy) if gx > b[2] else None
            if pa is None or pb is None:
                continue
            path = [pa, (gx, acy), (gx, bcy), pb]
            ink, c = self.cost(path, ends, early)
            if ink == 0 and (best is None or c < best[0]):
                best = (c, path, "elbow")
        return best


def _end_rect(ctx: _Ctx, placed: dict[str, Placed], ref: str) -> Rect | None:
    if ref in placed:
        return placed[ref].box
    members = [p.box for k, p in placed.items() if p.kind == "picture"
               and str(_g(ctx.els[k].obj, "group", "")) == ref]
    if members:
        return (min(m[0] for m in members), min(m[1] for m in members), max(m[2] for m in members),
                max(m[3] for m in members))
    return None


def _own_labels(ctx: _Ctx, placed: dict[str, Placed], ref: str, rect: Rect) -> list[str]:
    """The labels that name `ref` (a picture, counter or group), or quote a claim said of it, and sit under it."""
    names = {ref} | {k for k, p in placed.items() if p.kind == "picture" and str(_g(ctx.els[k].obj, "group", "")) == ref}
    out = []
    for k, p in placed.items():
        if p.kind == "label" and (str(_g(ctx.els[k].obj, "names", "")) in names
                                  or str(_g(ctx.els[k].obj, "said_of", "")) in names) and p.box[1] >= rect[3] - 1                 and rect[0] <= (p.box[0] + p.box[2]) / 2 <= rect[2]:
            out.append(k)
    return out


def _marks(ctx: _Ctx, live: list[_El], placed: dict[str, Placed], gutters: dict[str, tuple],
           dropped: list[tuple[str, str]], count_only: bool = False) -> tuple[dict[str, Mark], tuple]:
    """Gutter marks, connectors and strikes. Returns the marks and (connectors that found no route, connectors
    that needed an elbow or start awkwardly (in a narrow gap, or under a caption), crossings between connectors,
    total connector length in frame heights). With count_only the grid router is not tried (it is the last resort)."""
    marks: dict[str, Mark] = {}
    for e in live:
        if e.kind in GUTTER_KINDS and e.id in gutters:
            spans = [str(x) for x in _g(e.obj, "spans", [])]
            x0, x1, ticks = _span_x(ctx, placed, spans)
            g0, g1, side = gutters[e.id]
            marks[e.id] = Mark(e.id, e.kind, _gutter_mark(e.kind, x0, x1, g0, g1, side, ticks), ctx.early(e.t),
                               route="gutter", ends=tuple(spans))
    obstacles: dict[str, Rect] = {k: p.box for k, p in placed.items()}
    for k, m in marks.items():
        pts = np.asarray([p for path in m.paths for p in path])
        obstacles[k] = (pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max())
    router = _Router(ctx, obstacles)
    failures = 0
    for e in live:
        if e.kind in CONNECTOR_KINDS:
            src, tgt = str(_g(e.obj, "source", "")), str(_g(e.obj, "target", ""))
            a, b = _end_rect(ctx, placed, src), _end_rect(ctx, placed, tgt)
            if a is None or b is None:
                continue
            ends = tuple(x for x in (src, tgt))
            ends = ends + tuple(k for k, p in placed.items() if p.kind == "picture"
                                and str(_g(ctx.els[k].obj, "group", "")) in (src, tgt))
            # an end's own labels belong to it: the arrow may start under them, and need not keep its distance
            la, lb = _own_labels(ctx, placed, src, a), _own_labels(ctx, placed, tgt, b)
            ends = ends + tuple(la) + tuple(lb)
            feet = (max((placed[k].box[3] for k in la), default=None), max((placed[k].box[3] for k in lb), default=None))
            r = router.route(a, b, ends, ctx.early(e.t), grid=not count_only, feet=feet)
            if r is None:
                failures += 1
                if not count_only:
                    dropped.append((e.id, "connector could not be routed clear of other items"))
                continue
            marks[e.id] = Mark(e.id, e.kind, [r[0]], ctx.early(e.t), head=e.kind == "arrow", route=r[1],
                               ends=(src, tgt))
        elif e.kind == "strike":
            tgt = str(_g(e.obj, "strikes", ""))
            r = _end_rect(ctx, placed, tgt)
            if r is None:
                continue
            ix, iy = (r[2] - r[0]) * 0.08, (r[3] - r[1]) * 0.08
            marks[e.id] = Mark(e.id, "strike", [[(r[0] + ix, r[1] + iy), (r[2] - ix, r[3] - iy)],
                                                [(r[2] - ix, r[1] + iy), (r[0] + ix, r[3] - iy)]],
                               ctx.early(e.t), route="cross", ends=(tgt,))
    crossings = sum(_crossings(router.routed[i], router.routed[j])
                    for i in range(len(router.routed)) for j in range(i + 1, len(router.routed)))
    length = sum(float(np.hypot(*np.diff(r, axis=0).T).sum()) for r in router.routed if len(r) > 1)
    bent = sum(1 for m in marks.values() if m.route in ("elbow", "grid")) + router.awkward
    return marks, (failures, bent, crossings, round(length / max(ctx.H, 1), 3))


def _puffs(ctx: _Ctx, placed: dict[str, Placed]) -> None:
    s = ctx.W / 2150
    for k, p in placed.items():
        if p.kind != "picture" or not _g(ctx.els[k].obj, "puff", False):
            continue
        x0, y0, x1, y1 = p.box
        r = float(np.clip(0.48 * math.sqrt((x1 - x0) * (y1 - y0)), 90 * s, 400 * s))
        cy = (y0 + y1) / 2
        if p.early and ctx.zone_top is not None:
            r = min(r, max(ctx.zone_top - cy, (y1 - y0) / 2))   # a puff before the reading ends stays above the band
        p.puff_radius = round(r, 1)


# ---------------------------------------------------------------- overflow: what to ask for

def _priority(ctx: _Ctx, live: list[_El], blocks: list[_Block]) -> list[str]:
    """Elements whose removal frees room, in the order the density rule drops them: free labels, then gutter
    marks and counters (connectors), then pictures (aesthetic ones first); the latest first within each class.
    Arrows, lines and strikes take no room, so dropping them never helps a board fit."""
    named = {str(_g(e.obj, "names", "")) for e in live if e.kind == "label"}
    heads = {e.id for e in live if e.kind in ("picture", "counter")}
    groups = {str(_g(e.obj, "group", "")) for e in live if e.kind == "picture"} - {""}
    free = [e for e in live if e.kind == "label" and str(_g(e.obj, "names", "")) not in heads | groups]
    marks = [e for e in live if e.kind in GUTTER_KINDS or e.kind == "counter"]
    pics = [e for e in live if e.kind == "picture"]
    order = sorted(free, key=lambda e: -e.t) + sorted(marks, key=lambda e: -e.t) \
        + sorted(pics, key=lambda e: (not e.aesthetic, -e.t))
    return [e.id for e in order]


def _drop_until_fits(ctx: _Ctx, live: list[_El]) -> tuple[list[_El], list[tuple[str, str]]]:
    gone: set[str] = set()
    reasons: list[tuple[str, str]] = []
    cur = list(live)
    while True:
        blocks = _build_blocks(ctx, cur)
        if not blocks or _fits(ctx, blocks, variants=True):
            return cur, reasons
        order = _priority(ctx, cur, blocks)
        if not order:
            return cur, reasons
        victim = order[0]
        gone.add(victim)
        reasons.append((victim, "board too full to fit, even at the smallest scale"))
        els = {e.id: e for e in cur}
        _closure(els, gone, reasons, "lost the item it refers to (dropped to make the board fit)")
        cur = [e for e in cur if e.id not in gone]


def _split_point(ctx: _Ctx, live: list[_El], readings: Sequence[tuple[float, float]],
                 min_part: float) -> str | None:
    """The element before which the board would be split: the first block that does not fit at the floor,
    moved out of any reading; None if no split leaves two parts of at least `min_part` seconds with a picture."""
    blocks = _build_blocks(ctx, live)
    k = len(blocks)
    for n in range(1, len(blocks) + 1):
        if not _fits(ctx, blocks[:n]):
            k = n - 1
            break
    if k <= 0 or k >= len(blocks):
        return None
    t = blocks[k].first
    for a, b in readings:
        if a <= t < b:
            t = a             # a board boundary never falls inside a reading: split before the reading
    start, end = float(_g(ctx.board, "start", live[0].t)), float(_g(ctx.board, "end", live[-1].t))
    first = [e for e in live if e.t < t]
    second = [e for e in live if e.t >= t]
    if not first or not second or t - start < min_part or end - t < min_part:
        return None
    if not any(e.kind == "picture" for e in first) or not any(e.kind == "picture" for e in second):
        return None
    return second[0].id


# ---------------------------------------------------------------- the entry points

def layout(board: Any, items: dict[str, Any], W: int, H: int, band_top: float | None = None,
           last_reading_end: float | None = None, chips: bool = False, *,
           readings: Sequence[tuple[float, float]] = (), allow_changes: bool = True, lettering: str = "",
           measure: Callable[[str, int], tuple[int, int]] | None = None,
           min_part: float = 15.0, pattern_fallback: bool = True) -> Layout | ChangeRequest:
    """Lay out one finished board.

    board: a resolved board (`id`, `start`, `end`, `elements`, `patterns`). items: element id -> picture (anything
    `shape_of` reads; missing or None = a 4:3 placeholder, as in drafts). band_top: the top edge, in frame pixels,
    of the tallest scripture band page shown during this board (`board_band_top`), or None on a board with no
    reading; last_reading_end: when the board's last reading ends (seconds). chips: chapter chips are on (the safe
    area starts lower). readings: (start, end) of the board's readings, so a split never falls inside one.
    allow_changes: when the board cannot fit at the floor scale, return a ChangeRequest (split, else drop); when
    False, drop by priority inside the layout until it fits and list the drops in `Layout.dropped`.
    lettering: the [studio] lettering_font setting. measure: (text, px) -> (width, height), to override the font.
    pattern_fallback: when the board's teaching patterns would make it smaller than the free layout, use the free
    layout (False: always the patterns, to check a template itself).
    """
    bid = str(_g(board, "id", ""))
    safe = (SAFE_X[0] * W, (TOP_CHIPS if chips else TOP) * H, SAFE_X[1] * W, BOTTOM * H)
    zone_top = (band_top - BAND_CLEAR * H) if band_top is not None else None
    if zone_top is not None:
        zone_top = max(zone_top, safe[1])
    all_els = _elements(board)
    shapes = {e.id: shape_of(items.get(e.id)) for e in all_els if e.kind == "picture"}
    ctx = _Ctx(board, {e.id: e for e in all_els}, shapes, W, H, safe, zone_top,
               measure or _lettering(lettering), last_reading_end)
    dropped: list[tuple[str, str]] = []
    gone: set[str] = set()
    for e in all_els:
        if e.kind not in BLOCK_KINDS + MARK_KINDS:
            gone.add(e.id)
            dropped.append((e.id, f"unknown element kind {e.kind!r}"))
    _closure(ctx.els, gone, dropped, "refers to an item that is not on this board")
    live = [e for e in all_els if e.id not in gone]

    blocks = _build_blocks(ctx, live)
    if blocks and not _fits(ctx, blocks, variants=True):
        if allow_changes:
            before = _split_point(ctx, live, readings, min_part)
            if before:
                return ChangeRequest(bid, "split", before=before,
                                     reason="the board does not fit even at the smallest scale")
            _, why = _drop_until_fits(ctx, live)
            return ChangeRequest(bid, "drop", drops=[i for i, _ in why],
                                 reason="the board does not fit even at the smallest scale and cannot be split")
        live, why = _drop_until_fits(ctx, live)
        dropped += why
        blocks = _build_blocks(ctx, live)

    # The largest scale that fits wins, then fewer connectors without a route, fewer bent into an elbow, fewer
    # crossings, shorter connectors, the more even fill. If at that scale some connector finds no straight or
    # curved route, the scale may give up to CONNECTOR_SCALE_GIVE to find an arrangement where every connector
    # does; if none does, the best arrangement at the largest scale is kept (elbows, the grid, or a drop).
    # A teaching pattern decides positions only if it does not make the board smaller than the free layout would,
    # nor use the page worse at much the same scale; otherwise the free layout (speech order) is used.
    best, fallback = _search(ctx, blocks, live, "pattern")
    if blocks and pattern_fallback and _g(board, "patterns", []):
        free_best, free_fallback = _search(ctx, blocks, live, "free")
        # the free layout also wins when it uses the page better (more picture, less hole: `_room`) at a scale
        # within AREA_GIVE of the pattern's, the same give a single arrangement is allowed for room
        if free_best is not None and (
                best is None or best.scale < free_best.scale - 1e-9
                or (free_best.scale >= best.scale - AREA_GIVE - 1e-9
                    and _room(ctx, _place(ctx, free_best, blocks)[0]) > _room(ctx, _place(ctx, best, blocks)[0]))):
            best, fallback = free_best, free_fallback
    assert best is not None   # fits at the floor was checked above
    placed, gutters, bplaces = _place(ctx, best, blocks)
    lost: list[tuple[str, str]] = []
    marks, _ = _marks(ctx, live, placed, gutters, lost)
    for c in fallback:            # a connector even the grid could not route: try the next arrangements in rank
        if not lost:
            break
        p2, g2, b2 = _place(ctx, c, blocks)
        lost2: list[tuple[str, str]] = []
        m2, _ = _marks(ctx, live, p2, g2, lost2)
        if len(lost2) < len(lost):
            best, placed, gutters, bplaces, marks, lost = c, p2, g2, b2, m2, lost2
    dropped += lost
    _puffs(ctx, placed)
    stroke = max(round(STROKE * H * min(best.scale, TEXT_MAX)), math.ceil(STROKE_MIN * H))
    return Layout(bid, W, H, best.scale, best.template, _ri(safe),
                  None if zone_top is None else int(math.floor(zone_top)), stroke, placed, marks, bplaces, dropped)


def _search(ctx: _Ctx, blocks: list[_Block], live: list[_El], mode: str) -> tuple[_Candidate | None, list]:
    """The arrangement to draw in one mode ("pattern" or "free"), and the next ones in rank to fall back on when a
    connector cannot be routed even by the grid; (None, []) if nothing fits."""
    best, first_s, seen, clean_s = None, None, [], None
    for s in _scales():
        # growth past 1.0 is only for room to spare: all of it may be given back for the connectors' sake
        if first_s is not None and s < min(first_s, 1.0) - CONNECTOR_SCALE_GIVE - 1e-9:
            break
        # below the largest scale whose connectors all route simply, a little scale may still be given up for an
        # arrangement whose pictures, grown into the room around them, take more of the board
        if clean_s is not None and s < clean_s - AREA_GIVE - 1e-9:
            break
        cands = _try_scale(ctx, blocks, s, True, mode) if blocks else [_Candidate(s, "empty", {}, _Geo(ctx, s), 0.0)]
        if not cands:
            continue
        if blocks and ctx.zone_top is not None:
            # what comes only after the reading may be drawn larger, in rows of its own, to fill the band's area
            for ls in (x for x in _scales() if s + 1e-9 < x <= min(SCALE_MAX, s * LATE_RATIO) + 1e-9):
                lc = _try_scale(ctx, blocks, s, True, mode, late=ls)
                if lc:
                    cands = cands + lc        # (they compete with the rest on how much room the pictures take)
                    break
        first_s = s if first_s is None else first_s
        # rank by a quick look at the connectors (whether other blocks sit between their ends), then by how much
        # of the board the pictures take once grown into the room around them, less the largest empty rectangle
        # they leave (`_room`), then by how far apart connected blocks are; route only the most promising few in full
        area = {id(c): _room(ctx, _place(ctx, c, blocks)[0]) for c in cands}
        quick = {id(c): _quick(ctx, c, blocks, live) for c in cands}
        cands = sorted(cands, key=lambda c: (quick[id(c)][0], -area[id(c)], quick[id(c)][1], c.fill))
        cands = cands[:ROUTED_CANDIDATES]
        for c in cands:
            placed, gutters, _ = _place(ctx, c, blocks)
            _, (fails, bent, crossing, length) = _marks(ctx, live, placed, gutters, [], count_only=True)
            seen.append((fails, bent, crossing, -area[id(c)], round(length, 1), c.fill, -s, c))
        if clean_s is None and any(x[6] == -s and x[0] == 0 and x[1] == 0 for x in seen):
            clean_s = s
    clean = [x for x in seen if x[0] == 0 and x[1] == 0]
    if clean:
        # the most picture (less the largest hole) first, then the larger scale, then fewer crossings, shorter
        # connectors, the even fill
        best = min(clean, key=lambda x: (x[3], x[6], x[2], x[4], x[5]))[-1]
    fallback: list = []
    if best is None and seen:
        # nothing within the give routes every connector straight or curved: losing a connector is worse than
        # a smaller board, so fewest unroutable first, then the larger scale, then the rest
        ranked = sorted(seen, key=lambda x: (x[0], x[6], x[1], x[2], x[3], x[4], x[5]))
        best, fallback = ranked[0][-1], [x[-1] for x in ranked[1:FULL_ROUTE_TRIES]]
    return best, fallback


def fit_board(board: Any, items: dict[str, Any], W: int, H: int, *,
              band_for: Callable[[Any], tuple[float | None, float | None, Sequence[tuple[float, float]]]],
              apply_change: Callable[[Any, ChangeRequest], list[Any]], chips: bool = False,
              max_splits: int = 2, max_passes: int = 3, **kw) -> list[tuple[Any, Layout]]:
    """The bounded loop of design section 4. `band_for(board)` gives (band_top, last_reading_end, readings) for a
    board; `apply_change(board, request)` is the plan owner's: it applies the request to the resolved plan,
    re-validates the affected board(s) and returns them (two boards for a split, one for a drop). At most
    `max_splits` splits per original board and `max_passes` layout passes per board; the last pass drops by
    priority inside the layout, which always fits. Returns the final (board, layout) pairs in board order."""
    out: list[tuple[Any, Layout]] = []
    queue: list[tuple[Any, int]] = [(board, 0)]
    splits = 0
    while queue:
        b, passes = queue.pop(0)
        while True:
            top, end, readings = band_for(b)
            final = passes >= max_passes - 1
            r = layout(b, items, W, H, top, end, chips, readings=readings, allow_changes=not final, **kw)
            passes += 1
            if isinstance(r, Layout):
                out.append((b, r))
                break
            if r.kind == "split" and splits >= max_splits:
                r = layout(b, items, W, H, top, end, chips, readings=readings, allow_changes=False, **kw)
                out.append((b, r))
                break
            parts = apply_change(b, r)
            if r.kind == "split":
                splits += 1
                queue = [(p, 0) for p in parts[1:]] + queue
                b, passes = parts[0], 0
            else:
                b = parts[0]
    return out


# ---------------------------------------------------------------- checks (used by tests and the run report)

def problems(lay: Layout) -> list[str]:
    """Everything wrong with a layout, in plain words; empty when it is sound: no two items' ink overlaps, no
    connector or mark crosses an item, everything inside the safe area, nothing early in the band zone."""
    out = []
    els = list(lay.elements.values())
    for i, a in enumerate(els):
        for b in els[i + 1:]:
            if _overlap(a.box, b.box):
                out.append(f"{a.id} overlaps {b.id}")
    sx0, sy0, sx1, sy1 = lay.safe
    for p in els:
        x0, y0, x1, y1 = p.box
        if x0 < sx0 - 1 or y0 < sy0 - 1 or x1 > sx1 + 1 or y1 > sy1 + 1:
            out.append(f"{p.id} outside the safe area")
        if p.early and lay.band_zone_top is not None and y1 > lay.band_zone_top + 1:
            out.append(f"{p.id} (early) enters the band zone")
    step = max(2.0, 4.0 * lay.height / 1080)
    for m in lay.marks.values():
        pts = np.vstack([_samples(path, step) for path in m.paths])
        if m.kind != "strike":       # a strike crosses its target by design; nothing else may cross an item
            for p in els:            # (connector ends stop short of their own items too)
                if _inside(pts, [p.box]).any():
                    out.append(f"{m.id} crosses {p.id}")
        if (pts[:, 0] < sx0 - 1).any() or (pts[:, 0] > sx1 + 1).any() or (pts[:, 1] < sy0 - 1).any() \
                or (pts[:, 1] > sy1 + 1).any():
            out.append(f"{m.id} outside the safe area")
        if m.early and lay.band_zone_top is not None and (pts[:, 1] > lay.band_zone_top + 1).any():
            out.append(f"{m.id} (early) enters the band zone")
    return out


def _overlap(a: Sequence[float], b: Sequence[float]) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def reading_order(lay: Layout, regions: Iterable[str] = ("free", "list", "sequence")) -> list[str]:
    """Blocks (in speech order) that break reading order in the regions where speech order decides position:
    a later block in an earlier row, or left of an earlier block in the same row. Empty when the order holds."""
    out = []
    keep = [b for b in lay.blocks if b.region.split("#")[0] in tuple(regions)]
    by_region: dict[str, list[BlockPlace]] = {}
    for b in keep:
        by_region.setdefault(b.region, []).append(b)
    for blocks in by_region.values():
        blocks = sorted(blocks, key=lambda b: b.first)
        for a, b in zip(blocks, blocks[1:]):
            if (b.row, b.box[0]) < (a.row, a.box[0]):
                out.append(f"{b.ids[0]} is placed before {a.ids[0]}")
    return out


# ---------------------------------------------------------------- the band zone, from the real band

def band_top_of(png: str | Path) -> int | None:
    """Top edge (frame pixels) of a scripture band overlay picture: its first row with any opacity."""
    from PIL import Image
    with Image.open(png) as im:
        a = np.asarray(im.convert("RGBA"))[..., 3]
    rows = np.nonzero(a.max(axis=1))[0]
    return int(rows.min()) if len(rows) else None


def board_band_top(overlays: Iterable[Any], start: float, end: float) -> int | None:
    """The band top for a board running from `start` to `end`: the top of the tallest band page shown while the
    board is up (the overlays as `verses.build_overlays` made them: `png`, `start`, `end`). None if no page is."""
    tops = [band_top_of(o.png) for o in overlays if o.start < end and o.end > start]
    tops = [t for t in tops if t is not None]
    return min(tops) if tops else None


def measure_band_top(reference: str, version: str, text: str, W: int, H: int, band: Any = None,
                     fonts: Any = None, max_words: int = 55, min_page_seconds: float = 4.0,
                     seconds: float = 1e9) -> int:
    """The band top for a reading not yet drawn: draws its pages with the unchanged band code
    (`verses.build_overlays`) into a temporary folder and returns the top of the tallest page."""
    import tempfile

    from .. import compose, verses
    band = band or verses.PAPER_BAND
    fonts = fonts or compose.Fonts.resolve()
    s = verses.Scripture(start=0.0, end=seconds, reference=reference, version=version, text=text)
    with tempfile.TemporaryDirectory() as d:
        ovs = verses.build_overlays([s], Path(d), W, H, fonts, max_words, min_page_seconds, "bottom", band=band)
        return min(t for t in (band_top_of(o.png) for o in ovs) if t is not None)


# ---------------------------------------------------------------- a quick look (boxes, or the real pictures)

def preview(lay: Layout, pictures: dict[str, Any] | None = None, lettering: str = "", band: Any = None,
            only: Iterable[str] | None = None):
    """A PIL picture of the finished board: pictures (when given, element id -> PIL image or path) or their boxes,
    labels in the lettering face, marks as plain strokes, the safe area and band zone faintly. `band`: an RGBA
    overlay picture (or path) drawn on top, as the scripture band would be. `only`: draw just these element ids
    (for example the early ones, to show the board as it stands while the band is up). For checking by eye."""
    from PIL import Image, ImageDraw, ImageFont
    W, H = lay.width, lay.height
    img = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.rectangle(lay.safe, outline=(225, 225, 235))
    if lay.band_zone_top is not None:
        d.line([(0, lay.band_zone_top), (W, lay.band_zone_top)], fill=(240, 190, 190), width=2)
    font_path = _lettering(lettering).path
    keep = set(only) if only is not None else None
    for p in lay.elements.values():
        if keep is not None and p.id not in keep:
            continue
        x0, y0, x1, y1 = p.box
        if p.kind == "picture":
            src = (pictures or {}).get(p.id)
            if src is not None:
                im = Image.open(src) if isinstance(src, (str, Path)) else src
                im = im.convert("RGB")
                if p.crop:
                    im = im.crop(p.crop)
                im = im.resize((max(x1 - x0, 1), max(y1 - y0, 1)), Image.LANCZOS)
                img.paste(im, (x0, y0))
            else:
                d.rectangle(p.box, outline=(60, 90, 160), width=3)
                d.line([(x0, y0), (x1, y1)], fill=(190, 200, 225))
                d.line([(x0, y1), (x1, y0)], fill=(190, 200, 225))
                d.text((x0 + 6, y0 + 4), p.id, fill=(60, 90, 160))
            if p.puff_radius:
                cx, cy, r = (x0 + x1) / 2, (y0 + y1) / 2, p.puff_radius
                d.ellipse((cx - r, cy - r, cx + r, cy + r), outline=(230, 180, 120))
        elif p.kind == "label":
            f = ImageFont.truetype(font_path, p.font_px) if font_path else ImageFont.load_default(p.font_px)
            lh = (y1 - y0 - (UNDERLINE * H * lay.scale if p.underline else 0)) / max(len(p.lines), 1)
            for k, line in enumerate(p.lines):
                l, t, r, b = f.getbbox(line)
                cx = (x0 + x1) / 2
                d.text((cx - (r - l) / 2 - l, y0 + k * lh + (lh - (b - t)) / 2 - t), line, font=f, fill=(32, 32, 32))
            if p.underline:
                d.line([(x0, y1 - 4), (x1, y1 - 4)], fill=(180, 80, 30), width=lay.stroke_px)
        elif p.kind == "counter":
            for path in p.paths:
                d.line(path, fill=(32, 32, 32), width=lay.stroke_px)
    for m in lay.marks.values():
        if keep is not None and m.id not in keep:
            continue
        col = (180, 80, 30) if m.kind == "arrow" else (32, 32, 32)
        for path in m.paths:
            d.line([tuple(map(float, q)) for q in path], fill=col, width=lay.stroke_px, joint="curve")
        if m.head and len(m.paths[-1]) >= 2:
            tip = m.paths[-1][-1]
            back = m.paths[-1][max(len(m.paths[-1]) - 6, 0)]
            ang = math.atan2(tip[1] - back[1], tip[0] - back[0])
            hl = 26 * H / 1080
            for da in (2.55, -2.55):
                d.line([tip, (tip[0] + hl * math.cos(ang + da), tip[1] + hl * math.sin(ang + da))], fill=col,
                       width=lay.stroke_px)
    if band is not None:
        ov = Image.open(band) if isinstance(band, (str, Path)) else band
        ov = ov.convert("RGBA").resize((W, H))
        img = Image.alpha_composite(img.convert("RGBA"), ov).convert("RGB")
    return img
