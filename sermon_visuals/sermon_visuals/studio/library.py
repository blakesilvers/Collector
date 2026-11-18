"""Board pictures: a reusable library of drawn items, made a sheet at a time and cut apart.

Every picture a board needs is looked for here first. An item is stored once, keyed by its subject, its drawing
text and the style it was drawn in, so the same scroll or the same simple figure comes back every time. New items
are asked for as one generated sheet of up to six separate drawings in an invisible grid, which is then cut apart
by connected ink; a cell that fails the cut (empty, merged, an extra drawing, a halo) is redrawn alone, at most
once. Every paid request reserves its cost before it is sent, the reservation is never given back, and every
request that was sent is written to the clip's ledger whether it worked or not.

What the cut cannot tell: a model that draws the wrong subject in a cell (a bowl where a lamp was asked), or two
subjects swapped between cells, passes the structural check. That is caught on the review page; new items are
never offered to the planner for reuse until someone has approved them.
"""

from __future__ import annotations

import contextlib
import hashlib
import html
import io
import json
import logging
import math
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..config import Config
from ..imagegen import ImageProvider, content_guard
from . import ink
from .assets import PENNY_FRACTION, Ledger, image_prompt, picture_references
from .levels import STYLES, is_whiteboard

log = logging.getLogger(__name__)

# ---------- settings ----------

MAX_SHEET = 6               # items asked for on one sheet
MAX_ATTEMPTS = 2            # paid requests any one item may appear in (its sheet, then one single redraw)
REDRAW_SHARE = 0.25         # expected share of new items redrawn singly (an estimate, not measured)
GRIDS = {1: (1, 1), 2: (1, 2), 3: (1, 3), 4: (2, 2), 5: (2, 3), 6: (2, 3)}
SHEET_ASPECT = "16:9"
SINGLE_ASPECT = "1:1"

# The cut. Pixel sizes are given for the long side of a 2K 16:9 sheet (2752 px) and scaled to the picture.
REF_LONG = 2752
INK_LEVEL = 245             # luminance (0-255) below which a pixel of the normalised sheet is ink
DILATE_PX = 6               # ink is grown by this much before connected parts are found (the mock's extract.py)
MERGE_PX = 12               # parts of one cell that touch after this much growth are one drawing
MARGIN_PX = 12              # white margin around a cut-out
MAJOR_SHARE = 0.003         # a drawing is at least this share of the sheet (grown area)
NOISE_SHARE = 0.0001        # below this a speck is ignored altogether
BLEED = 0.15                # a drawing may run this far (share of the cell) past its cell's border...
BLEED_CLEAR = 0.35          # ...or this far, when it stays clear of every other drawing and each cell it runs into
                            # still holds its own item (a tall figure whose feet cross the row line: the cut is safe)
NEAR = 0.10                 # a small loose part is kept if it lies this close (share of the cell) to the drawing
CHECK_PAD = 0.10            # white padding (share of the long side) round an item before the picture check

STATES = ("new", "approved", "struck")
INDEX_VERSION = 1

NUMBER_WORDS = {"two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "dozen",
                "hundred", "thousand"}
PERSON_WORDS = {
    "man", "men", "woman", "women", "person", "people", "figure", "figures", "group", "groups", "crowd", "crowds",
    "listener", "listeners", "disciple", "disciples", "child", "children", "boy", "boys", "girl", "girls",
    "shepherd", "shepherds", "king", "ruler", "rulers", "servant", "servants", "fisherman", "fishermen", "writer",
    "scribe", "scribes", "priest", "priests", "elder", "elders", "family", "apostle", "apostles", "prophet",
    "prophets", "witness", "witnesses", "eyewitness", "eyewitnesses", "traveller", "travellers", "soldier",
    "soldiers", "farmer", "farmers", "worker", "workers", "speaker", "teacher", "student", "students", "mother",
    "father", "son", "daughter", "wife", "husband", "brother", "brothers", "sister", "sisters", "adult", "adults",
    "villager", "villagers", "merchant", "merchants", "physician", "doctor", "historian",
}
# Words that say the item is meant to be several separate drawings standing together (a group, a pile, a pair).
MULTI_WORDS = NUMBER_WORDS | {
    "group", "groups", "crowd", "crowds", "people", "men", "women", "figures", "listeners", "disciples", "children",
    "shepherds", "servants", "elders", "family", "pair", "couple", "several", "many", "hands", "pile", "piles",
    "stack", "stacks", "set", "row", "witnesses", "eyewitnesses", "apostles", "priests", "soldiers", "workers",
    "students", "adults", "brothers", "sisters", "both", "and", "villagers", "fishermen", "scribes",
}


# ---------- keys ----------

def normalise_subject(text: str) -> str:
    """Lower case, single spaces, no punctuation at the ends. Names are matched exactly after this, never loosely."""
    return re.sub(r"\s+", " ", (text or "").strip().lower()).strip(" .,;:!?\"'")


def _hash(*parts: str, n: int = 16) -> str:
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()[:n]


def style_key(style_text: str, guard: str, model: str) -> str:
    """A change of style text, content guard or image model starts a new library instead of mixing hands."""
    return _hash(style_text.strip(), guard.strip(), (model or "").strip(), n=12)


def item_key(subject: str, drawing: str, skey: str) -> str:
    return _hash(normalise_subject(subject), re.sub(r"\s+", " ", (drawing or "").strip()), skey)


def variant_drawing(drawing: str, variant: int) -> str:
    """The drawing text a picture is made and kept under. Pictures with the same subject and drawing text are one
    library item, reused on purpose (the same scroll every time). A planner that wants several of the same thing to
    look different side by side gives them variant 1, 2, 3...: variant 0 or 1 is the plain drawing (so it can reuse
    the one already made), and 2 and up each become an item of their own, asked to differ a little."""
    drawing = (drawing or "").strip()
    n = int(variant or 0)
    if n <= 1:
        return drawing
    return f"{drawing} (Version {n} of this drawing: the same thing, drawn a little differently from the others.)".strip()


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z]+|\d+", (text or "").lower())


# Words in the drawing text (not the subject) that say the one item is drawn as several pieces: a number of things,
# or a pair of hands ("Two hands, one passing a closed rolled scroll to the other"). Narrower than MULTI_WORDS ("and",
# "set" and "row" are everyday words in a drawing text), so a drawing text never loosens the cut by accident.
DRAWING_MULTI_WORDS = NUMBER_WORDS | {"hands", "pair", "both", "several", "group", "crowd", "pile", "loaves"}


def is_multi_part(subject: str, drawing: str = "") -> bool:
    """True if the item names several things meant to stand together ("group of four listeners", "three scrolls",
    "four hands with scrolls"): such an item may be several separate drawings in its cell. Judged on the short
    subject, and on the drawing text for a number or a pair of hands only (DRAWING_MULTI_WORDS: "scroll handed
    over", drawn as two hands, is two pieces by design); a wrong guess either lets an extra drawing through (caught
    on the review page) or sends the item to a single redraw."""
    toks = _tokens(subject)
    if any(t in MULTI_WORDS or (t.isdigit() and int(t) >= 2) for t in toks):
        return True
    return any(t in DRAWING_MULTI_WORDS or (t.isdigit() and int(t) >= 2) for t in _tokens(drawing))


def kind_of(subject: str) -> str:
    """"figures" or "objects": sheets are filled with one kind at a time, so a sheet's drawings sit well together."""
    return "figures" if any(t in PERSON_WORDS for t in _tokens(subject)) else "objects"


def _get(e: Any, name: str, default: Any = None) -> Any:
    if isinstance(e, dict):
        return e.get(name, default)
    return getattr(e, name, default)


# ---------- prompts ----------

_COLS = {1: ["middle"], 2: ["left", "right"], 3: ["left", "middle", "right"]}
_ROWS = {1: [""], 2: ["top row, ", "bottom row, "], 3: ["top row, ", "middle row, ", "bottom row, "]}


def cell_names(rows: int, cols: int) -> list[str]:
    """Plain names of the grid cells in reading order: "Left", "Top row, middle", ... (no numbers: numbers in a
    prompt invite the model to write them)."""
    names = []
    for r in range(rows):
        for c in range(cols):
            s = _ROWS[rows][r] + _COLS[cols][c]
            names.append(s[0].upper() + s[1:])
    return names


def grid_for(n: int) -> tuple[int, int]:
    if not 1 <= n <= MAX_SHEET:
        raise ValueError(f"a sheet holds 1 to {MAX_SHEET} items, not {n}")
    return GRIDS[n]


def _describe(subject: str, drawing: str, parts: bool) -> str:
    text = subject.strip()
    if drawing.strip() and normalise_subject(drawing) != normalise_subject(subject):
        text = f"{text}: {drawing.strip().rstrip('.')}"
    if parts:
        text += " (drawn close together as one small group)"
    return text


# Said in every item request after the content guard. It is deliberately NOT part of the style key or the item
# key (both are hashes of what was drawn, not of how it was asked for), so adding or rewording it never makes the
# items already in a library look new: they stay where they are and are not drawn (or paid for) again.
ITEM_GUARD = (
    "Every object belongs to the world of the first-century Mediterranean, the time of the New Testament; nothing "
    "modern. No tablet computers, phones, screens, buttons or bezels; no ballpoint, fountain or clip pens and no "
    "metal pen nibs; no printed books with spines; no eyeglasses; no clocks. A writing tablet is a hinged pair of "
    "plain wooden boards with a recessed wax surface in a plain wooden frame, with no buttons, dots or bezels. A pen "
    "is a plain cut reed or a pointed stylus. A lamp is a small clay oil lamp."
)


def _item_guard(guard: str) -> str:
    return f"{guard.strip()} {ITEM_GUARD}".strip()


def sheet_prompt(style_text: str, guard: str, items: Sequence[tuple[str, str, bool]]) -> str:
    """One request for several items: (subject, drawing, multi-part) each, in reading order. The content guard and
    ITEM_GUARD are in every prompt; the scene stays last after "SCENE:" (assets.image_prompt), where the free draft
    provider reads it."""
    n = len(items)
    rows, cols = grid_for(n)
    names = cell_names(rows, cols)
    head = (f"A sheet of {n} separate drawings arranged in an invisible grid of {rows} row{'s' if rows > 1 else ''} and "
            f"{cols} column{'s' if cols > 1 else ''}, read left to right, top row first. Each drawing stands alone in its "
            "own cell of the grid, centred in it, with wide white space around it; nothing touches or crosses into a "
            "neighbouring cell. Keep every drawing well inside its cell, no taller or wider than about three quarters "
            "of it: a standing figure or anything tall is drawn smaller so its feet and top stay inside. Unless a "
            "cell asks for a small group, its drawing is one connected picture whose parts touch or overlap (hands "
            "holding what they pass), with nothing floating apart. No grid lines, frames, borders, numbers or labels.")
    cells = []
    for i, name in enumerate(names):
        if i < n:
            s, d, p = items[i]
            cells.append(f"{name} cell: {_describe(s, d, p)}.")
        else:
            cells.append(f"{name} cell: leave it empty.")
    return image_prompt(style_text, head + " " + " ".join(cells), _item_guard(guard))


def single_prompt(style_text: str, guard: str, subject: str, drawing: str, parts: bool) -> str:
    return image_prompt(style_text, "One drawing only, centred, with wide white margins all round: "
                        f"{_describe(subject, drawing, parts)}.", _item_guard(guard))


# ---------- connected ink (numpy only) ----------

def _dilate(mask: np.ndarray, r: int) -> np.ndarray:
    """Grow a boolean mask by r pixels (square neighbourhood), in time independent of r."""
    if r <= 0:
        return mask.copy()
    m = mask.astype(np.int32)
    for axis in (0, 1):
        n = m.shape[axis]
        pad = [(0, 0), (0, 0)]
        pad[axis] = (r + 1, r)
        c = np.cumsum(np.pad(m, pad), axis=axis)
        hi = np.take(c, np.arange(2 * r + 1, 2 * r + 1 + n), axis=axis)
        lo = np.take(c, np.arange(0, n), axis=axis)
        m = (hi - lo > 0).astype(np.int32)
    return m.astype(bool)


@dataclass
class _Parts:
    labels: np.ndarray      # int32 map, 0 = background, 1..n = part
    boxes: np.ndarray       # (n + 1, 4) x0, y0, x1, y1 (exclusive); row 0 unused
    areas: np.ndarray       # (n + 1,) pixel count
    seeds: np.ndarray       # (n + 1, 2) one (y, x) pixel inside each part
    n: int


def _label(mask: np.ndarray) -> _Parts:
    """8-connected parts of a boolean mask, by union-find over horizontal runs."""
    H, W = mask.shape
    m = np.zeros((H, W + 2), np.int8)
    m[:, 1:-1] = mask
    d = np.diff(m, axis=1)
    ys, xs = np.nonzero(d == 1)
    _, xe = np.nonzero(d == -1)
    n = len(ys)
    labels = np.zeros((H, W), np.int32)
    if n == 0:
        z = np.zeros((1, 4), np.int64)
        return _Parts(labels, z, np.zeros(1, np.int64), np.zeros((1, 2), np.int64), 0)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    rs = np.searchsorted(ys, np.arange(H + 1)).tolist()
    xs_l, xe_l = xs.tolist(), xe.tolist()
    for y in range(1, H):
        i, a1, j, b1 = rs[y - 1], rs[y], rs[y], rs[y + 1]
        while i < a1 and j < b1:
            if xs_l[i] <= xe_l[j] and xs_l[j] <= xe_l[i]:  # overlap, diagonal touch included
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[max(ri, rj)] = min(ri, rj)
            if xe_l[i] < xe_l[j]:
                i += 1
            else:
                j += 1
    roots = np.fromiter((find(i) for i in range(n)), np.int64, n)
    _, lab = np.unique(roots, return_inverse=True)
    lab = lab.astype(np.int64) + 1
    count = int(lab.max())
    lens = (xe - xs).astype(np.int64)
    starts = ys.astype(np.int64) * W + xs
    offsets = np.repeat(starts - np.concatenate(([0], np.cumsum(lens)[:-1])), lens) + np.arange(int(lens.sum()))
    labels.flat[offsets] = np.repeat(lab, lens)
    areas = np.bincount(lab, weights=lens, minlength=count + 1).astype(np.int64)
    boxes = np.zeros((count + 1, 4), np.int64)
    boxes[:, 0], boxes[:, 1] = W, H
    np.minimum.at(boxes[:, 0], lab, xs)
    np.minimum.at(boxes[:, 1], lab, ys)
    np.maximum.at(boxes[:, 2], lab, xe)
    np.maximum.at(boxes[:, 3], lab, ys + 1)
    first = np.zeros(count + 1, np.int64)
    _, idx = np.unique(lab, return_index=True)
    first[1:] = idx
    seeds = np.stack([ys[first], xs[first]], 1)
    return _Parts(labels, boxes, areas, seeds, count)


# ---------- the cut ----------

@dataclass
class CellCut:
    index: int                                  # cell in reading order, from 0
    ok: bool
    reason: str = ""                            # plain English, when not ok
    box: tuple[int, int, int, int] | None = None  # (x0, y0, x1, y1) on the sheet, margin included
    parts: int = 0                              # separate drawings kept for this item
    image: Image.Image | None = None            # normalised cut-out on white, tight crop with margin
    raw: Image.Image | None = None              # the raw picture inside the same outline, for the picture check


@dataclass
class SheetCut:
    rows: int
    cols: int
    n: int
    cells: list[CellCut]
    drawings: int                               # separate drawings found on the whole sheet
    notes: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(c.ok for c in self.cells)

    def summary(self) -> str:
        good = sum(c.ok for c in self.cells)
        bad = [f"{c.index + 1}: {c.reason}" for c in self.cells if not c.ok]
        return f"{good} of {self.n} cut cleanly ({self.drawings} drawings found)" + (f"; failed {'; '.join(bad)}" if bad else "")


def cut_sheet(img: Image.Image, n: int, *, rows: int | None = None, cols: int | None = None,
              parts: Sequence[bool] | None = None) -> SheetCut:
    """Cut a sheet of `n` items in a rows x cols grid into one picture per cell, in reading order.

    The sheet is normalised (`ink.normalize`), ink is grown by DILATE_PX and split into connected parts, and each
    part goes to the cell holding the centre of its box. Per cell: no drawing of at least MAJOR_SHARE of the sheet
    = item missing; a drawing that runs more than BLEED of the cell past a border = items merged or misplaced; two
    or more drawings that do not touch after MERGE_PX of growth = an extra drawing, unless `parts[i]` says the item
    is a group meant to be several drawings. Small loose parts close to the drawing are kept with it; specks are
    dropped. A structural check only: it cannot tell that the right subject is in a cell."""
    if rows is None or cols is None:
        rows, cols = grid_for(n)
    if not 1 <= n <= rows * cols:
        raise ValueError(f"{n} items do not fit a {rows} x {cols} grid")
    multi = list(parts) if parts is not None else [False] * n
    raw = img.convert("RGB")
    norm = ink.normalize(raw)
    a = np.asarray(norm)
    H, W = a.shape[:2]
    scale = max(W, H) / REF_LONG
    r_cut = max(1, round(DILATE_PX * scale))
    r_merge = max(r_cut + 1, round(MERGE_PX * scale))
    margin = max(2, round(MARGIN_PX * scale))
    inkmask = (a.astype(np.float32) @ np.array([0.2126, 0.7152, 0.0722], np.float32)) < INK_LEVEL
    p = _label(_dilate(inkmask, r_cut))
    wide = _label(_dilate(inkmask, r_merge))
    group_of = wide.labels[p.seeds[:, 0], p.seeds[:, 1]]  # each part's merged drawing
    total = float(W * H)
    major_px, noise_px = MAJOR_SHARE * total, NOISE_SHARE * total
    cw, ch = W / cols, H / rows

    # every part that is not a speck, by the cell holding the centre of its box
    by_cell: dict[int, list[int]] = {}
    for k in range(1, p.n + 1):
        if p.areas[k] < noise_px:
            continue
        x0, y0, x1, y1 = p.boxes[k]
        c = min(cols - 1, int(((x0 + x1) / 2) // cw))
        r = min(rows - 1, int(((y0 + y1) / 2) // ch))
        by_cell.setdefault(r * cols + c, []).append(k)

    drawings = int((wide.areas[1:] >= major_px).sum())
    out = SheetCut(rows, cols, n, [], drawings)

    # per cell: its parts by merged drawing, and the box of its major drawings (to tell a clear bleed from a merge)
    cell_groups: dict[int, dict[int, list[int]]] = {}
    cell_major: dict[int, list[int]] = {}
    cell_box: dict[int, tuple[int, int, int, int]] = {}
    for i in range(rows * cols):
        groups: dict[int, list[int]] = {}
        for k in by_cell.get(i, []):
            groups.setdefault(int(group_of[k]), []).append(k)
        area = {g: int(sum(p.areas[k] for k in ks)) for g, ks in groups.items()}
        cell_groups[i] = groups
        cell_major[i] = [g for g in groups if area[g] >= major_px]
        if cell_major[i]:
            kb = p.boxes[[k for g in cell_major[i] for k in groups[g]]]
            cell_box[i] = (int(kb[:, 0].min()), int(kb[:, 1].min()), int(kb[:, 2].max()), int(kb[:, 3].max()))

    def clear_bleed(i: int, box: tuple[int, int, int, int]) -> bool:
        """The drawing of cell i runs into other cells but stays clear of their drawings (with the merge gap), and
        every item cell it runs into still holds a drawing of its own: the cut-out is that drawing alone."""
        gx0, gy0, gx1, gy1 = box[0] - r_merge, box[1] - r_merge, box[2] + r_merge, box[3] + r_merge
        for j in range(rows * cols):
            if j == i:
                continue
            rj, cj = divmod(j, cols)
            jx0, jy0, jx1, jy1 = cj * cw, rj * ch, (cj + 1) * cw, (rj + 1) * ch
            if not (box[0] < jx1 and jx0 < box[2] and box[1] < jy1 and jy0 < box[3]):
                continue                      # it does not reach cell j
            if j < n and not cell_major[j]:
                return False                  # cell j's item is missing: perhaps it is part of this drawing
            o = cell_box.get(j)
            if o is not None and gx0 < o[2] and o[0] < gx1 and gy0 < o[3] and o[1] < gy1:
                return False                  # it comes up against cell j's drawing
        return True

    for i in range(rows * cols):
        r, c = divmod(i, cols)
        cx0, cy0, cx1, cy1 = c * cw, r * ch, (c + 1) * cw, (r + 1) * ch
        groups = cell_groups[i]
        major = cell_major[i]
        if i >= n:
            if major:
                out.notes.append(f"a drawing in the {cell_names(rows, cols)[i].lower()} cell, which was meant to stay empty")
            continue
        if not major:
            out.cells.append(CellCut(i, False, "no drawing in its cell (item missing)"))
            continue
        if len(major) > 1 and not multi[i]:
            out.cells.append(CellCut(i, False, f"{len(major)} separate drawings in its cell (an extra item, or the "
                                               "item drawn in pieces)"))
            continue
        keep = [k for g in major for k in groups[g]]
        kb = p.boxes[keep]
        bx0, by0, bx1, by1 = kb[:, 0].min(), kb[:, 1].min(), kb[:, 2].max(), kb[:, 3].max()
        over_x = max(cx0 - bx0, bx1 - cx1, 0) / cw
        over_y = max(cy0 - by0, by1 - cy1, 0) / ch
        over = max(over_x, over_y)
        if over > BLEED and not (over <= BLEED_CLEAR and clear_bleed(i, (int(bx0), int(by0), int(bx1), int(by1)))):
            out.cells.append(CellCut(i, False, f"the drawing runs {over:.0%} of a cell into the next "
                                               "cell (items merged or out of place)"))
            continue
        # small loose parts (a flame, a loose cord) close to the drawing stay with it
        nx, ny = NEAR * cw, NEAR * ch
        for g, ks in groups.items():
            if g in major:
                continue
            for k in ks:
                x0, y0, x1, y1 = p.boxes[k]
                if x1 >= bx0 - nx and x0 <= bx1 + nx and y1 >= by0 - ny and y0 <= by1 + ny:
                    keep.append(k)
        mask = np.isin(p.labels, keep)
        ysx, xsx = np.nonzero(mask)
        box = (max(int(xsx.min()) - margin, 0), max(int(ysx.min()) - margin, 0),
               min(int(xsx.max()) + 1 + margin, W), min(int(ysx.max()) + 1 + margin, H))
        cut = a.copy()
        cut[~mask] = 255
        rawa = np.asarray(raw).copy()
        rawa[~mask] = 255
        out.cells.append(CellCut(i, True, "", box, len(major), Image.fromarray(cut).crop(box),
                                 Image.fromarray(rawa).crop(box)))
    return out


def cut_single(img: Image.Image) -> CellCut:
    """A picture asked for alone: everything drawn on it is the item (a group may be several drawings)."""
    return cut_sheet(img, 1, rows=1, cols=1, parts=[True]).cells[0]


def picture_check(raw_item: Image.Image) -> ink.Quality:
    """`ink.check` on one cut-out (raw pixels on white), padded with white so the crop's own edge is not judged."""
    pad = round(CHECK_PAD * max(raw_item.size))
    canvas = Image.new("RGB", (raw_item.width + 2 * pad, raw_item.height + 2 * pad), (255, 255, 255))
    canvas.paste(raw_item.convert("RGB"), (pad, pad))
    return ink.check(canvas)


def ink_box(img: Image.Image) -> tuple[int, int, int, int]:
    """(x0, y0, x1, y1) of the ink in an item picture."""
    lum = np.asarray(img.convert("L"))
    ys, xs = np.nonzero(lum < INK_LEVEL)
    if not len(xs):
        return (0, 0, img.width, img.height)
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


# ---------- the library ----------

class LibraryBusy(RuntimeError):
    """Another run holds the library's lock file."""


class LibraryDamaged(RuntimeError):
    """The library index cannot be read and cannot be rebuilt from the item records."""


@dataclass
class LibraryItem:
    key: str
    subject: str
    drawing: str
    state: str = "new"                          # new (made, not reviewed) | approved | struck
    file: str = ""                              # picture file name inside the library folder
    size: tuple[int, int] = (0, 0)
    ink_box: tuple[int, int, int, int] = (0, 0, 0, 0)
    source: str = ""                            # sheet | single | seed
    sheet: str = ""                             # the picture it was cut from (kept for audit), relative to the library
    cell: int = -1
    sheet_box: tuple[int, int, int, int] | None = None
    check: dict = field(default_factory=dict)   # picture check: reasons, halo, grey_wash, off_palette
    made: str = ""
    struck_files: list[str] = field(default_factory=list)   # every earlier picture of this item, never deleted
    drawn_as: str = ""                          # the corrected description this picture was drawn from, if any
    redraw_as: str = ""                         # a corrected description waiting for the next drawing (`library redraw`)
    history: list[dict] = field(default_factory=list)       # the records of the earlier pictures, oldest first

    @property
    def name(self) -> str:
        return normalise_subject(self.subject)

    @classmethod
    def from_json(cls, d: dict) -> "LibraryItem":
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        for k in ("size", "ink_box", "sheet_box"):
            if isinstance(known.get(k), list):
                known[k] = tuple(known[k])
        return cls(**known)


def _record(it: LibraryItem) -> dict:
    """An item's record for its history: everything but its own history and file list."""
    d = asdict(it)
    d.pop("history", None)
    d.pop("struck_files", None)
    return d


def _write_atomic(path: Path, data: bytes) -> None:
    """Write to a temporary file beside `path` and rename it over: a reader never sees half a file."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise


def library_root(cfg: Config) -> Path:
    return cfg.paths.output_dir / "board_library"


class Library:
    """`<output_dir>/board_library/<style key>/`: `index.json`, `item_<key>.png` with an `item_<key>.json` record
    beside each (the index can be rebuilt from them), and `sheets/` with every picture items were cut from.

    Reading needs no lock. Changing it does: use it as a context manager (`with Library(...) as lib:`), which takes
    the folder's lock file for the whole run; a second run waits `wait` seconds and then stops with a plain message."""

    def __init__(self, folder: Path, skey: str, *, wait: float = 0.0):
        self.folder = Path(folder)
        self.style_key = skey
        self.wait = wait
        self.items: dict[str, LibraryItem] = {}
        self.notes: list[str] = []
        self._mutex = threading.RLock()
        self._locked = False
        self._load()

    @classmethod
    def for_config(cls, cfg: Config, model: str, *, wait: float = 0.0) -> "Library":
        skey = style_key(STYLES["ink"], content_guard(cfg), model)
        return cls(library_root(cfg) / skey, skey, wait=wait)

    # --- files ---
    @property
    def index_path(self) -> Path:
        return self.folder / "index.json"

    @property
    def lock_path(self) -> Path:
        return self.folder / ".lock"

    def _load(self) -> None:
        if not self.index_path.exists():
            return
        try:
            data = json.loads(self.index_path.read_text(encoding="utf-8"))
            self.items = {k: LibraryItem.from_json(v) for k, v in data.get("items", {}).items()}
            return
        except Exception as exc:  # damaged: rebuild from the per-item records
            records = sorted(self.folder.glob("item_*.json"))
            if not records:
                raise LibraryDamaged(
                    f"The picture library index {self.index_path} cannot be read ({exc}) and there are no item records "
                    "to rebuild it from. Move that folder aside to start a new library; nothing was spent.") from exc
            for r in records:
                try:
                    it = LibraryItem.from_json(json.loads(r.read_text(encoding="utf-8")))
                    self.items[it.key] = it
                except Exception:
                    self.notes.append(f"item record {r.name} could not be read and was skipped")
            self.notes.append(f"the library index could not be read ({exc}); it was rebuilt from {len(self.items)} "
                              "item records")

    def __enter__(self) -> "Library":
        self.folder.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + max(0.0, self.wait)
        while True:
            try:
                fd = os.open(self.lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    f.write(f"pid {os.getpid()} since {datetime.now(timezone.utc).isoformat(timespec='seconds')}\n")
                break
            except FileExistsError:
                if time.monotonic() >= deadline:
                    raise LibraryBusy(
                        f"Another run is using the picture library in {self.folder} (lock file {self.lock_path.name}). "
                        "Wait for it to finish and run again. If no other run is going, delete that lock file. "
                        "Nothing was spent.") from None
                time.sleep(0.25)
        self._locked = True
        try:  # pick up anything another run wrote before we took the lock
            self.items = {}
            self._load()
            if any("rebuilt" in n for n in self.notes):
                self.save()
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *exc) -> None:
        if self._locked:
            self._locked = False
            with contextlib.suppress(OSError):
                self.lock_path.unlink()

    @property
    def locked(self) -> bool:
        return self._locked

    def _need_lock(self) -> None:
        if not self._locked:
            raise RuntimeError("the picture library must be opened with `with` (it takes the lock) before it is changed")

    def save(self) -> None:
        self._need_lock()
        with self._mutex:
            data = {"version": INDEX_VERSION, "style_key": self.style_key,
                    "items": {k: asdict(v) for k, v in sorted(self.items.items())}}
            _write_atomic(self.index_path, json.dumps(data, indent=1).encode("utf-8"))

    # --- looking things up ---
    def get(self, key: str) -> LibraryItem | None:
        return self.items.get(key)

    def path(self, item: LibraryItem) -> Path:
        return self.folder / item.file

    def usable(self, key: str) -> LibraryItem | None:
        """An item that may be put on a board: made (new) or approved, its picture on disk, no halo."""
        it = self.items.get(key)
        if it is None or it.state == "struck" or it.check.get("halo") or not it.file or not self.path(it).exists():
            return None
        return it

    def offered_names(self) -> list[str]:
        """Names the planner may reuse: approved items only, and only names that pick out one item."""
        counts: dict[str, int] = {}
        for it in self.items.values():
            if it.state == "approved" and self.usable(it.key):
                counts[it.name] = counts.get(it.name, 0) + 1
        return sorted(n for n, c in counts.items() if c == 1)

    def by_name(self, name: str) -> LibraryItem | None:
        """The approved item with exactly this name (after `normalise_subject`), or None. Never a near match."""
        want = normalise_subject(name)
        hits = [it for it in self.items.values() if it.state == "approved" and it.name == want and self.usable(it.key)]
        return hits[0] if len(hits) == 1 else None

    # --- changing it ---
    def add(self, subject: str, drawing: str, picture: Image.Image, *, source: str, sheet: str = "", cell: int = -1,
            sheet_box: tuple[int, int, int, int] | None = None, check: dict | None = None,
            state: str = "new", drawn_as: str = "") -> LibraryItem:
        """Store a cut-out. An item with the same key is replaced; its old picture file is kept (never overwritten),
        listed in `struck_files`, and its record kept in `history`, so `restore` can bring it back. `drawn_as` is
        the corrected description the picture was drawn from, when it was not the plan's own drawing text."""
        self._need_lock()
        if state not in STATES:
            raise ValueError(f"state must be one of {STATES}")
        key = item_key(subject, drawing, self.style_key)
        with self._mutex:
            old = self.items.get(key)
            history = (list(old.history) + [_record(old)]) if old and old.file else (list(old.history) if old else [])
            struck = list(dict.fromkeys(list(old.struck_files) + ([old.file] if old.file else []))) if old else []
            fname, n = f"item_{key}.png", 1
            while (self.folder / fname).exists() or fname in struck:  # an earlier picture is never written over
                n += 1
                fname = f"item_{key}_{n}.png"
            buf = io.BytesIO()
            picture.convert("RGB").save(buf, "PNG")
            _write_atomic(self.folder / fname, buf.getvalue())
            it = LibraryItem(key=key, subject=subject.strip(), drawing=drawing.strip(), state=state, file=fname,
                             size=picture.size, ink_box=ink_box(picture), source=source, sheet=sheet, cell=cell,
                             sheet_box=tuple(int(v) for v in sheet_box) if sheet_box else None, check=check or {},
                             made=datetime.now(timezone.utc).isoformat(timespec="seconds"), struck_files=struck,
                             drawn_as=(drawn_as or "").strip(), history=history)
            self.items[key] = it
            self._write_item(it)
            self.save()
            return it

    def _write_item(self, it: LibraryItem) -> None:
        _write_atomic(self.folder / f"item_{it.key}.json", json.dumps(asdict(it), indent=1).encode("utf-8"))

    def resolve(self, k: str) -> LibraryItem:
        """The item with key `k`, or the one item whose key starts with `k` (6+ characters). KeyError otherwise."""
        it = self.items.get(k)
        if it is None:
            hits = [v for v in self.items.values() if len(k) >= 6 and v.key.startswith(k)]
            if len(hits) != 1:
                raise KeyError(f"no library item {k!r}" if not hits else f"{k!r} matches {len(hits)} items; give more of the key")
            it = hits[0]
        return it

    def _set_state(self, keys: Iterable[str], state: str, redraw_as: str | None = None) -> list[str]:
        self._need_lock()
        changed = []
        with self._mutex:
            found = [self.resolve(k) for k in keys]   # every key checked before anything is changed
            for it in found:
                it.state = state
                if state == "approved":
                    it.redraw_as = ""                  # approved as it is: no correction is waiting any more
                elif redraw_as is not None:
                    it.redraw_as = redraw_as.strip()
                self._write_item(it)
                changed.append(it.key)
            self.save()
        return changed

    def approve(self, keys: Iterable[str]) -> list[str]:
        """Mark items approved (offered to the planner for reuse from now on). Keys may be shortened to 6+ characters."""
        return self._set_state(keys, "approved")

    def strike(self, keys: Iterable[str]) -> list[str]:
        """Mark items struck: never used or offered again; the next run that needs one redraws it (priced and asked)."""
        return self._set_state(keys, "struck")

    def redraw(self, keys: Iterable[str], description: str | None = None) -> list[str]:
        """Strike items so the next run that needs them draws them again (priced and asked first; items struck
        together are drawn together on one sheet). `description`, if given, is what the image model is told
        instead of the plan's subject and drawing text, for this item's next drawing and any later redraw; the
        item keeps its key, so the plan still finds it. The old picture is kept (`restore` brings it back)."""
        keys = list(keys)
        if description is not None and description.strip() and len(keys) != 1:
            raise ValueError("a corrected description is for one picture at a time")
        return self._set_state(keys, "struck", (description or "").strip() or None)

    def restore(self, key: str) -> LibraryItem:
        """Undo the last redraw of an item: its previous picture comes back (state `new`, to be looked at again)
        and the picture it replaces is kept in its place in the history, so restoring again swaps them back."""
        self._need_lock()
        with self._mutex:
            it = self.resolve(key)
            if not it.history:
                raise ValueError(f"picture {it.key[:8]} ({it.subject}) has no earlier picture to bring back")
            prev = LibraryItem.from_json(it.history[-1])
            if not prev.file or not (self.folder / prev.file).exists():
                raise ValueError(f"the earlier picture of {it.key[:8]} ({prev.file or 'no file'}) is not in the library folder")
            history = list(it.history[:-1]) + [_record(it)]
            struck = [f for f in it.struck_files if f != prev.file] + [it.file]
            back = LibraryItem.from_json({**_record(prev), "state": "new", "redraw_as": "", "history": history,
                                          "struck_files": struck})
            self.items[it.key] = back
            self._write_item(back)
            self.save()
            return back

    def save_sheet(self, data: bytes) -> str:
        """Keep a generated picture for audit; returns its path relative to the library."""
        self._need_lock()
        try:
            fmt = (Image.open(io.BytesIO(data)).format or "png").lower()
        except Exception:
            fmt = "bin"
        rel = f"sheets/sheet_{hashlib.sha256(data).hexdigest()[:12]}.{'jpg' if fmt == 'jpeg' else fmt}"
        (self.folder / "sheets").mkdir(parents=True, exist_ok=True)
        if not (self.folder / rel).exists():
            _write_atomic(self.folder / rel, data)
        return rel


def seed_item(library: Library, subject: str, drawing: str, picture: Path | Image.Image,
              state: str = "new") -> LibraryItem:
    """Put an existing cut-out into the library for free (the mock's items, cut from paid style-test pictures).
    Seeded items start as `new`: approve them once someone has looked at them."""
    img = Image.open(picture).convert("RGB") if isinstance(picture, (str, Path)) else picture.convert("RGB")
    q = picture_check(img)
    img = ink.normalize(_padded(img)).crop(_pad_box(img))
    return library.add(subject, drawing, img, source="seed", check=_check_record(q), state=state)


def _pad_box(img: Image.Image) -> tuple[int, int, int, int]:
    pad = round(CHECK_PAD * max(img.size))
    return (pad, pad, pad + img.width, pad + img.height)


def _padded(img: Image.Image) -> Image.Image:
    x0, y0, _, _ = _pad_box(img)
    canvas = Image.new("RGB", (img.width + 2 * x0, img.height + 2 * y0), (255, 255, 255))
    canvas.paste(img, (x0, y0))
    return canvas


def _check_record(q: ink.Quality) -> dict:
    return {"reasons": q.reasons(), "halo": bool(q.halo), "grey_wash": round(q.grey_wash, 4),
            "off_palette": round(q.off_palette, 4)}


# ---------- what a board needs, and what it costs ----------

@dataclass
class _Want:
    key: str
    subject: str
    drawing: str
    parts: bool
    kind: str
    elements: list[str] = field(default_factory=list)
    told: str = ""              # a corrected description (`library redraw --drawing`): told to the model instead

    @property
    def asked(self) -> tuple[str, str, bool]:
        """(subject, drawing, multi-part) as the image model is told it."""
        return (self.told, self.told, self.parts) if self.told else (self.subject, self.drawing, self.parts)


@dataclass
class _Needs:
    reused: dict[str, LibraryItem]              # element id -> approved item named by the planner
    cached: dict[str, LibraryItem]              # element id -> item already made with the same key
    wants: list[_Want]                          # items to make, one per key
    dropped: dict[str, str]                     # element id -> reason (nothing to draw)
    notes: dict[str, str]                       # element id -> note (a reuse name not found, say)
    batches: list[list[_Want]]


def _needs(elements: Iterable[Any], library: Library, sheet_size: int) -> _Needs:
    size = max(1, min(MAX_SHEET, int(sheet_size or 1)))
    reused, cached, dropped, notes = {}, {}, {}, {}
    wants: dict[str, _Want] = {}
    for e in elements:
        if (_get(e, "kind", "picture") or "picture") != "picture":
            continue
        eid = str(_get(e, "id", ""))
        subject = (_get(e, "subject", "") or "").strip()
        drawing = (_get(e, "drawing", "") or "").strip()
        reuse = (_get(e, "reuse", "") or "").strip()
        if reuse:
            hit = library.by_name(reuse)
            if hit is not None:
                reused[eid] = hit
                continue
            notes[eid] = f"no approved library item is named {reuse!r}; drawn new instead"
            subject = subject or reuse
        if not subject and not drawing:
            dropped[eid] = "the picture has no subject or drawing text"
            continue
        drawing = variant_drawing(drawing, _get(e, "variant", 0) or 0)
        key = item_key(subject or drawing, drawing, library.style_key)
        hit = library.usable(key)
        if hit is not None:
            cached[eid] = hit
            continue
        explicit = _get(e, "parts", None)
        old = library.get(key)   # struck (or unusable): drawn again, from its corrected description if it has one
        told = (old.redraw_as or old.drawn_as) if old is not None else ""
        w = wants.setdefault(key, _Want(key, subject or drawing, drawing,
                                        explicit if isinstance(explicit, bool)
                                        else is_multi_part(subject or drawing, drawing),
                                        kind_of(subject or drawing), told=told))
        w.elements.append(eid)
    order = list(wants.values())
    batches: list[list[_Want]] = []
    for kind in ("objects", "figures"):
        same = [w for w in order if w.kind == kind]
        batches += [same[i:i + size] for i in range(0, len(same), size)]
    return _Needs(reused, cached, order, dropped, notes, batches)


@dataclass
class ItemEstimate:
    pictures: int               # picture elements on the boards
    reused: int                 # named by the planner from approved items (free)
    cached: int                 # already in the library with the same subject, drawing and style (free)
    new_items: int              # distinct items to make
    sheets: int                 # first requests: one per sheet (a sheet of one is a single picture)
    redraw_reserve: int         # most single redraws allowed: one per new item
    expected_redraws: int
    image_usd: float

    @property
    def expected_usd(self) -> float:
        return round((self.sheets + self.expected_redraws) * self.image_usd, 4)

    @property
    def ceiling_usd(self) -> float:
        """The most the pictures could cost: every sheet, and every allowed redraw."""
        return round((self.sheets + self.redraw_reserve) * self.image_usd, 4)

    def lines(self) -> list[str]:
        return [f"Pictures: {self.pictures} on the boards; {self.reused} reused and {self.cached} already in the library; "
                f"{self.new_items} new.",
                f"New pictures: {self.sheets} request(s) of up to {MAX_SHEET} items, about ${self.expected_usd:.2f} "
                f"(at most ${self.ceiling_usd:.2f} with a redraw reserve of {self.redraw_reserve})."]


def estimate_items(elements: Iterable[Any], library: Library, sheet_size: int, image_usd: float) -> ItemEstimate:
    """What the pictures for these elements would cost, without sending anything."""
    elements = list(elements)
    nd = _needs(elements, library, sheet_size)
    pictures = sum(1 for e in elements if (_get(e, "kind", "picture") or "picture") == "picture")
    new = len(nd.wants)
    return ItemEstimate(pictures, len(nd.reused), len(nd.cached), new, len(nd.batches), new,
                        math.ceil(new * REDRAW_SHARE), float(image_usd))


# ---------- making them ----------

@dataclass
class ItemImage:
    element_id: str
    key: str
    path: Path                  # cut-out on white, normalised
    size: tuple[int, int]
    subject: str
    state: str                  # new | approved
    source: str                 # reused | cached | sheet | single
    warnings: list[str] = field(default_factory=list)


@dataclass
class ItemReport:
    sheets_sent: int = 0
    singles_sent: int = 0
    reserved_usd: float = 0.0
    made: int = 0
    reused: int = 0
    cached: int = 0
    dropped: dict[str, str] = field(default_factory=dict)       # element id -> reason
    notes: dict[str, str] = field(default_factory=dict)         # element id -> note
    cuts: list[str] = field(default_factory=list)               # one line per sheet
    budget_stopped: str = ""
    unreviewed: list[str] = field(default_factory=list)         # keys of items used that are not approved yet

    def lines(self) -> list[str]:
        out = [f"Pictures: {self.made} made ({self.sheets_sent} sheet(s), {self.singles_sent} single(s), "
               f"${self.reserved_usd:.2f}), {self.reused} reused, {self.cached} from the library."]
        out += [f"  sheet: {c}" for c in self.cuts]
        out += [f"  {eid}: dropped, {why}" for eid, why in self.dropped.items()]
        out += [f"  {eid}: {why}" for eid, why in self.notes.items()]
        if self.unreviewed:
            out.append(f"  {len(self.unreviewed)} picture(s) not yet reviewed.")
        if self.budget_stopped:
            out.append(f"  {self.budget_stopped}")
        return out


class ItemResults(dict):
    """{element_id: ItemImage or None}, with `.report` (an ItemReport)."""

    def __init__(self) -> None:
        super().__init__()
        self.report = ItemReport()


class _OverAllowance(RuntimeError):
    pass


def ensure_items(cfg: Config, elements: Iterable[Any], provider: ImageProvider, ledger: Ledger, budget_left: float,
                 sheet_size: int, *, library: Library | None = None, image_usd: float | None = None,
                 workers: int | None = None, wait: float = 0.0) -> ItemResults:
    """A picture for every picture element: reused, from the library, or made now.

    `budget_left` is what may still be spent in this run. Each request (sheet or single) reserves its full cost
    before it is sent and is refused if that would pass `budget_left`; reservations are never given back, and
    every request that was sent is written to `ledger` whether it worked or not. An item appears in at most
    MAX_ATTEMPTS paid requests. An element whose picture cannot be made maps to None, with the reason in
    `.report.dropped` (its label stays on the board as a free label)."""
    if not is_whiteboard(cfg.studio.style):
        raise ValueError(f"board pictures are drawn in the ink style only, not {cfg.studio.style!r}; nothing was spent")
    if budget_left is None or not budget_left == budget_left:  # None or NaN
        raise ValueError("ensure_items needs the budget left for this run; nothing was spent")
    usd = float(image_usd if image_usd is not None else getattr(provider, "usd_per_image", cfg.studio.image_usd))
    elements = list(elements)
    if library is None:
        library = Library.for_config(cfg, getattr(provider, "model", "") or "", wait=wait)
    held = contextlib.nullcontext(library) if library.locked else library
    with held:
        return _ensure(cfg, elements, provider, ledger, float(budget_left), sheet_size, library, usd,
                       max(1, workers or cfg.studio.workers))


def _ensure(cfg: Config, elements: list, provider: ImageProvider, ledger: Ledger, budget_left: float, sheet_size: int,
            library: Library, usd: float, workers: int) -> ItemResults:
    results = ItemResults()
    rep = results.report
    nd = _needs(elements, library, sheet_size)
    rep.dropped.update(nd.dropped)
    rep.notes.update(nd.notes)
    style_text, guard = STYLES["ink"], content_guard(cfg)
    refs = picture_references(cfg, [])
    lock = threading.Lock()
    reserved = 0.0
    attempts: dict[str, int] = {w.key: 0 for w in nd.wants}
    made: dict[str, LibraryItem] = {}
    failed: dict[str, str] = {}

    def reserve() -> bool:
        nonlocal reserved
        with lock:
            if not reserved + usd <= budget_left + PENNY_FRACTION:
                rep.budget_stopped = ("Some pictures were not asked for because that would have gone past what is "
                                      "left of the budget; their labels stay on the board as free labels.")
                return False
            reserved += usd
            rep.reserved_usd = round(reserved, 4)
            return True

    def paid(prompt: str, aspect: str, sheet: bool) -> bytes:
        """One request the provider may bill. Reserved first; counted in the ledger once sent, failed or not."""
        if not reserve():
            raise _OverAllowance("over the budget")
        try:
            return provider.generate(prompt, aspect, refs)
        finally:
            ledger.add(usd, images=1, **({"sheets": 1} if sheet else {}))
            with lock:
                if sheet:
                    rep.sheets_sent += 1
                else:
                    rep.singles_sent += 1

    def store(w: _Want, cut: CellCut, sheet_rel: str, source: str) -> str:
        """Check and keep one cut-out; returns "" or the reason it was rejected."""
        q = picture_check(cut.raw)
        if q.halo:
            return "orange near the top of a head that could read as a halo"
        it = library.add(w.subject, w.drawing, cut.image, source=source, sheet=sheet_rel, cell=cut.index,
                         sheet_box=cut.box, check=_check_record(q), drawn_as=w.told)
        with lock:
            made[w.key] = it
        return ""

    def do_sheet(batch: list[_Want]) -> list[tuple[_Want, str]]:
        """Returns the items still to make, each with the reason its cell failed."""
        with lock:
            for w in batch:
                attempts[w.key] += 1
        prompt = sheet_prompt(style_text, guard, [w.asked for w in batch])
        try:
            data = paid(prompt, SHEET_ASPECT, True)
            img = Image.open(io.BytesIO(data))
            img.load()
        except _OverAllowance:
            with lock:
                for w in batch:
                    attempts[w.key] = MAX_ATTEMPTS  # never sent: nothing more is tried for these
            return [(w, "not asked for: the budget would be passed") for w in batch]
        except Exception as exc:
            log.warning("A sheet of %d pictures failed (%s); each will be asked for alone", len(batch), exc)
            with lock:
                rep.cuts.append(f"{len(batch)} items: the request failed ({exc})")
            return [(w, f"the sheet request failed ({exc})") for w in batch]
        rel = library.save_sheet(data)
        cut = cut_sheet(img, len(batch), parts=[w.parts for w in batch])
        with lock:
            rep.cuts.append(f"{rel}: {cut.summary()}" + (f"; {'; '.join(cut.notes)}" if cut.notes else ""))
        again = []
        for w, c in zip(batch, cut.cells):
            why = c.reason if not c.ok else store(w, c, rel, "sheet")
            if why:
                again.append((w, why))
        return again

    def do_single(w: _Want, why: str) -> None:
        while attempts[w.key] < MAX_ATTEMPTS:
            with lock:
                attempts[w.key] += 1
            try:
                data = paid(single_prompt(style_text, guard, *w.asked), SINGLE_ASPECT, False)
                img = Image.open(io.BytesIO(data))
                img.load()
            except _OverAllowance:
                why = "not asked for: the budget would be passed"
                break
            except Exception as exc:
                why = f"the request failed ({exc})"
                continue
            rel = library.save_sheet(data)
            c = cut_single(img)
            why = c.reason if not c.ok else store(w, c, rel, "single")
            if not why:
                return
        with lock:
            failed[w.key] = why

    sheets = [b for b in nd.batches if len(b) > 1]
    redo: list[tuple[_Want, str]] = [(b[0], "") for b in nd.batches if len(b) == 1]
    if sheets:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for again in pool.map(do_sheet, sheets):
                redo += again
    if redo:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(lambda wr: do_single(*wr), redo))

    rep.made = len(made)
    rep.reused, rep.cached = len(nd.reused), len(nd.cached)
    want_of = {eid: w for w in nd.wants for eid in w.elements}
    for e in elements:  # in the order the elements were given
        eid = str(_get(e, "id", ""))
        if eid in nd.reused:
            results[eid] = _image(library, eid, nd.reused[eid], "reused")
        elif eid in nd.cached:
            results[eid] = _image(library, eid, nd.cached[eid], "cached")
        elif eid in want_of:
            w = want_of[eid]
            if w.key in made:
                results[eid] = _image(library, eid, made[w.key], made[w.key].source)
            else:
                results[eid] = None
                rep.dropped[eid] = failed.get(w.key, "not made") + "; its label stays as a free label"
        elif eid in nd.dropped:
            results[eid] = None
    rep.unreviewed = sorted({img.key for img in results.values() if img is not None and img.state != "approved"})
    return results


def _image(library: Library, eid: str, it: LibraryItem, source: str) -> ItemImage:
    warnings = [r for r in it.check.get("reasons", []) if not r.startswith("orange near")]
    return ItemImage(eid, it.key, library.path(it), tuple(it.size), it.subject, it.state, source, warnings)


# ---------- a free provider for drafts and tests ----------

class DraftSheet:
    """Free stand-in for the image model: draws each asked-for item as a grey shape with its subject written in it,
    in the asked grid, so a board can be built end to end for $0 and the cutter can be tested on known layouts.
    `layouts` records, per call, (subject, box) for every shape drawn."""

    name = "draft"
    model = "draft-sheet"
    usd_per_image = 0.0

    def __init__(self) -> None:
        self.layouts: list[list[tuple[str, tuple[int, int, int, int]]]] = []
        self.prompts: list[str] = []

    def generate(self, prompt: str, aspect: str, references: list[Path], *, scene_reference: bool = False) -> bytes:
        self.prompts.append(prompt)
        scene = prompt.split("SCENE:", 1)[-1].strip()
        W, H = (2752, 1536) if aspect == "16:9" else (1024, 1024)
        m = re.search(r"grid of (\d+) rows? and (\d+) columns?", scene)
        if m:
            rows, cols = int(m.group(1)), int(m.group(2))
            names = cell_names(rows, cols)
            marks = [scene.find(f"{nm} cell: ") for nm in names]
            labels = []
            for i, pos in enumerate(marks):
                end = marks[i + 1] if i + 1 < len(marks) else len(scene)
                text = scene[pos + len(names[i]) + 7:end].strip().rstrip(".") if pos >= 0 else ""
                labels.append("" if text.startswith("leave it empty") else text)
        else:
            rows, cols = 1, 1
            labels = [scene.split(":", 1)[-1].strip().rstrip(".")]
        img = Image.new("RGB", (W, H), (255, 255, 255))
        d = ImageDraw.Draw(img)
        cw, ch = W / cols, H / rows
        try:
            from ..compose import Fonts
            font = ImageFont.truetype(Fonts.resolve().sans, max(14, round(ch * 0.06)))
        except Exception:
            font = ImageFont.load_default()
        drawn = []
        for i, label in enumerate(labels):
            if not label:
                continue
            r, c = divmod(i, cols)
            h = int(hashlib.sha1(label.encode()).hexdigest(), 16)
            sw, sh = cw * (0.45 + (h % 10) / 100), ch * (0.45 + (h >> 4) % 10 / 100)
            x0, y0 = c * cw + (cw - sw) / 2, r * ch + (ch - sh) / 2
            box = (round(x0), round(y0), round(x0 + sw), round(y0 + sh))
            outline = max(3, round(min(cw, ch) / 120))
            shape = h % 3
            if shape == 0:
                d.ellipse(box, fill=(160, 160, 160), outline=(20, 20, 20), width=outline)
            elif shape == 1:
                d.rounded_rectangle(box, radius=round(min(sw, sh) / 6), fill=(160, 160, 160), outline=(20, 20, 20),
                                    width=outline)
            else:
                d.polygon([(box[0], box[3]), ((box[0] + box[2]) / 2, box[1]), (box[2], box[3])], fill=(160, 160, 160),
                          outline=(20, 20, 20), width=outline)
            words = label.split(":")[0].split()[:3]
            d.text(((box[0] + box[2]) / 2, (box[1] + 2 * box[3]) / 3), " ".join(words), font=font, fill=(30, 30, 30),
                   anchor="mm")
            drawn.append((label.split(":")[0].replace(" (drawn close together as one small group)", ""), box))
        self.layouts.append(drawn)
        buf = io.BytesIO()
        img.save(buf, "PNG")
        return buf.getvalue()


# ---------- review ----------

def review_contact_sheet(library: Library, items: Sequence[LibraryItem], thumb: int = 240) -> Image.Image:
    """Every item with its subject, state and key in one picture."""
    cols = max(1, min(6, len(items)))
    rows = max(1, math.ceil(len(items) / cols))
    cell_w, cell_h = thumb + 20, thumb + 64
    sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    try:
        from ..compose import Fonts
        font = ImageFont.truetype(Fonts.resolve().sans, 14)
    except Exception:
        font = ImageFont.load_default()
    for i, it in enumerate(items):
        r, c = divmod(i, cols)
        x, y = c * cell_w + 10, r * cell_h + 8
        try:
            im = Image.open(library.path(it)).convert("RGB")
            im.thumbnail((thumb, thumb))
            sheet.paste(im, (x + (thumb - im.width) // 2, y + (thumb - im.height) // 2))
        except Exception:
            d.rectangle((x, y, x + thumb, y + thumb), outline=(200, 0, 0), width=2)
        d.text((x, y + thumb + 4), it.subject[:34], font=font, fill=(20, 20, 20))
        d.text((x, y + thumb + 24), f"{it.state}  {it.key[:8]}", font=font, fill=(120, 120, 120))
    return sheet


def write_review_page(library: Library, out: Path | None = None, *, keys: Sequence[str] | None = None) -> Path:
    """An HTML page (and a contact sheet PNG beside it) in the library folder showing items to review: new ones
    first, each with its subject, drawing text, picture check notes and the command that approves or strikes it.
    `keys` limits it to those items (the ones a run used, say). Approving writes nothing by itself: the page
    builds the `library approve` / `library strike` command for the ticked items."""
    out = Path(out) if out else library.folder / "review.html"
    order = {"new": 0, "struck": 1, "approved": 2}
    items = [it for it in library.items.values() if keys is None or it.key in set(keys)]
    items.sort(key=lambda it: (order.get(it.state, 3), it.made, it.key))
    sheet_path = out.with_name(out.stem + "_contact.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    review_contact_sheet(library, items).save(sheet_path)

    def rel(p: Path) -> str:
        try:
            return os.path.relpath(p, out.parent).replace(os.sep, "/")
        except ValueError:
            return p.as_uri()

    cards = []
    for it in items:
        notes = "".join(f"<li>{html.escape(r)}</li>" for r in it.check.get("reasons", [])) or "<li>no picture-check notes</li>"
        if it.drawn_as:
            notes += f"<li>drawn from the corrected description: {html.escape(it.drawn_as)}</li>"
        if it.redraw_as and it.state == "struck":
            notes += f"<li>to be drawn again as: {html.escape(it.redraw_as)}</li>"
        if it.history:
            notes += f"<li>{len(it.history)} earlier picture(s) kept; <code>library restore {it.key[:8]}</code> brings the last one back</li>"
        cards.append(
            f'<figure class="card {it.state}"><label><input type="checkbox" value="{it.key}"> '
            f'<span class="state">{it.state}</span> <code>{it.key[:8]}</code></label>'
            f'<img src="{html.escape(rel(library.path(it)))}" alt="{html.escape(it.subject)}">'
            f"<figcaption><b>{html.escape(it.subject)}</b><br><small>{html.escape(it.drawing)}</small>"
            f"<ul>{notes}</ul></figcaption></figure>")
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Picture library review</title>
<style>
:root {{ --bg: #fbfaf7; --fg: #222; --muted: #777; --card: #fff; --line: #ddd; --accent: #c4561c; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg: #1d1d1f; --fg: #eee; --muted: #aaa; --card: #2a2a2d; --line: #444; }} }}
body {{ background: var(--bg); color: var(--fg); font: 15px/1.4 system-ui, sans-serif; margin: 0; padding: 16px; }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr)); gap: 12px; }}
.card {{ background: var(--card); border: 1px solid var(--line); border-radius: 8px; margin: 0; padding: 8px; }}
.card img {{ width: 100%; height: 200px; object-fit: contain; background: #fff; border-radius: 4px; }}
.card.new {{ border-color: var(--accent); }} .card.struck {{ opacity: .5; }}
.state {{ font-weight: 600; }} small, ul {{ color: var(--muted); }} ul {{ padding-left: 18px; margin: 4px 0 0; }}
pre {{ background: var(--card); border: 1px solid var(--line); padding: 8px; white-space: pre-wrap; word-break: break-all; }}
</style></head><body>
<h1>Picture library review</h1>
<p>{len(items)} item(s); {sum(it.state == "new" for it in items)} not yet reviewed. A new item is used in the run that made it,
but is offered for reuse only once approved. Look for: the wrong subject, writing, a halo or glow near a head, a divine figure,
Christmas or church imagery. Tick items, then run one of the commands below. Contact sheet: <a href="{html.escape(rel(sheet_path))}">{html.escape(sheet_path.name)}</a>.</p>
<pre id="approve">python -m sermon_visuals library approve</pre>
<pre id="strike">python -m sermon_visuals library strike</pre>
<p>To have one picture drawn again with a better description, run (one picture at a time):</p>
<pre>python -m sermon_visuals library redraw KEY --drawing "what it should look like"</pre>
<div class="grid">
{chr(10).join(cards)}
</div>
<script>
const boxes = [...document.querySelectorAll('input[type=checkbox]')];
function update() {{
  const keys = boxes.filter(b => b.checked).map(b => b.value.slice(0, 8)).join(' ');
  document.getElementById('approve').textContent = 'python -m sermon_visuals library approve ' + keys;
  document.getElementById('strike').textContent = 'python -m sermon_visuals library strike ' + keys;
}}
boxes.forEach(b => b.addEventListener('change', update));
</script>
</body></html>
"""
    _write_atomic(out, page.encode("utf-8"))
    return out
