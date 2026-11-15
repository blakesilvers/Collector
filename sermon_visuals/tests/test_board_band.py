"""Nothing on a filling board is ever under the scripture band while the band is up, and a reading at the very end
of a board does not cost that board the band's room. Offline and free: the live plan is a fixture (his words and
scripture only), the band pages are drawn by the band code itself or, on random boards, as plain rectangles.

The check is independent of the code under test: every element is on screen from the moment it starts drawing
until its board has cleared (`Schedule.shown`), every band page from its start to its end, drawn where the renderer
draws it (its opaque box, raised 0.012 H); no element's box (a mark's path, padded by its stroke) may meet a band
page's box while both are on screen.
"""

from __future__ import annotations

import json
import random
from functools import lru_cache
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from sermon_visuals import verses
from sermon_visuals.studio import board_layout as bl
from sermon_visuals.studio import board_plan as B
from sermon_visuals.studio import board_render as R
from sermon_visuals.studio import render
from sermon_visuals.studio.board_layout import ItemShape, Layout

FIX = Path(__file__).parent / "fixtures" / "board" / "live_plan_0180.json"


def band_boxes(overlays, H):
    out = []
    for o in overlays:
        with Image.open(o.png) as im:
            layer, x, y = render.trim(im.convert("RGBA"))
        h, w = layer.shape[:2]
        out.append((o.start, o.end, (x, y - round(H * 0.012), x + w, y - round(H * 0.012) + h)))
    return out


def element_box(lay: Layout, eid: str):
    if eid in lay.elements:
        return lay.elements[eid].box
    pts = [p for path in lay.marks[eid].paths for p in path]
    pad = 2 * lay.stroke_px
    return (min(p[0] for p in pts) - pad, min(p[1] for p in pts) - pad, max(p[0] for p in pts) + pad,
            max(p[1] for p in pts) + pad)


def under_the_band(sched: R.Schedule, pairs, overlays, H) -> list[str]:
    bands = band_boxes(overlays, H)
    out = []
    for board, lay in pairs:
        if board.id not in sched.shown:
            continue
        gone = sched.shown[board.id][1]                   # the board has cleared by then
        for s in sched.board_slots(board.id):
            x0, y0, x1, y1 = element_box(lay, s.id)
            for a, z, (bx0, by0, bx1, by1) in bands:
                if s.start <= z and a < gone and x0 < bx1 and bx0 < x1 and y0 < by1 and by0 < y1:
                    out.append(f"{board.id} {s.id} on screen {s.start:.2f}-{gone:.2f} under the band {a:.2f}-{z:.2f}")
    return out


# ---------------------------------------------------------------- the live plan (about_christmas 3:00-5:00)

@lru_cache(maxsize=1)
def live(tmp: str):
    d = json.loads(FIX.read_text(encoding="utf-8"))
    plan = B.plan_from_dict(d["plan"])
    items = {k: ItemShape(v[0], v[1], tuple(v[2:])) for k, v in d["pictures"].items()}
    W, H = d["frame"]
    overlays = R.band_overlays(plan, 120.0, Path(tmp), W, H)
    plan2, pairs = R.layout_plan(plan, items, W, H, overlays, None, duration=120.0)
    sched = R.solve_timeline([b for b, _ in pairs], pairs, plan2.readings, 120.0, H=H)
    assert isinstance(sched, R.Schedule), sched
    return plan2, pairs, sched, overlays, H


@pytest.fixture(scope="module")
def live_run(tmp_path_factory):
    return live(str(tmp_path_factory.mktemp("bands")))


def test_nothing_on_the_live_boards_is_ever_under_the_band(live_run):
    plan, pairs, sched, overlays, H = live_run
    assert len(overlays) == 4                            # Luke 1:1 (twice), 1:2, 1:3
    assert under_the_band(sched, pairs, overlays, H) == []
    assert R.band_conflicts(sched, pairs, overlays, 1920, H) == []


def test_a_reading_in_a_boards_last_seconds_is_handed_to_what_follows(live_run):
    # Luke 1:3 begins at 118.01 s, 1.7 s before board 3's last sentence ends and after its last element (the arrow
    # at 116.75 s): board 3 clears before it instead of keeping its bottom third clear for the whole board
    plan, pairs, sched, overlays, H = live_run
    lay = dict((b.id, l) for b, l in pairs)["w1.b3"]
    clear = next(c for c in sched.clears if c.board == "w1.b3")
    assert clear.end == pytest.approx(118.01, abs=0.01) and clear.next_board == ""
    assert sched.shown["w1.b3"][1] == pytest.approx(118.01, abs=0.01)
    assert clear.start >= max(s.end for s in sched.board_slots("w1.b3")) + R.HOLD_MIN - 1e-6
    late = [p for p in lay.elements.values() if not p.early]
    assert len(late) >= 4                                 # everything after Luke 1:2 is late...
    assert max(p.box[3] for p in late) > lay.band_zone_top   # ...and uses the band's room
    x0, y0, x1, y1 = lay.safe
    assert max(p.box[3] for p in lay.elements.values()) >= y1 - 0.05 * H


def test_a_reading_read_while_the_board_still_draws_stays_with_it(live_run):
    # Luke 1:1 (27.9-39.1 s) is read while board 1 still draws (its inkpot lands at 30.8 s) and lasts to the board's
    # end: board 1 keeps it, everything on it stays above the band, and it clears just in time for board 2
    plan, pairs, sched, overlays, H = live_run
    lay = dict((b.id, l) for b, l in pairs)["w1.b1"]
    assert all(p.early for p in lay.elements.values())
    assert all(c.next_board == "w1.b2" for c in sched.clears if c.board == "w1.b1")


def test_a_band_that_ends_before_a_board_draws_does_not_shrink_it(live_run):
    # the first Luke 1:1 band (three lines) runs 0.16 s past board 2's first sentence but ends 5 s before board 2
    # draws anything: board 2 keeps clear only of the band it is seen under (Luke 1:1 again at 51.9-60.2 s, two
    # lines, so its zone starts lower)
    plan, pairs, sched, overlays, H = live_run
    lay = dict((b.id, l) for b, l in pairs)["w1.b2"]
    assert lay.band_zone_top == 789 - round(bl.BAND_CLEAR * H)


# ---------------------------------------------------------------- random boards, readings anywhere

def _page(path: Path, W: int, H: int, top: int) -> str:
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(im).rectangle([round(0.04 * W), top, round(0.96 * W), round(0.95 * H)], fill=(250, 246, 236, 230))
    im.save(path)
    return str(path)


def _random_plan(rng: random.Random):
    import test_board_layout as T
    boards, items, offset = [], {}, 0.0
    for k in range(rng.randint(2, 4)):
        b, its = T._random_board(rng, rng.randint(2, 7))
        start = offset + rng.uniform(0.2, 1.5)
        for e in b.elements:
            e.id = f"b{k}.{e.id}"
            e.anchor_time += start
            for f in ("source", "target", "names", "counts", "strikes"):
                if getattr(e, f):
                    setattr(e, f, f"b{k}.{getattr(e, f)}")
            e.spans = [f"b{k}.{x}" for x in e.spans]
            if e.group:
                e.group = f"b{k}.{e.group}"
        items.update({f"b{k}.{p}": v for p, v in its.items()})
        last = max(e.anchor_time for e in b.elements)
        b.id, b.start, b.end = f"b{k}", start, last + rng.uniform(0.5, 6.0)
        boards.append(b)
        offset = b.end
    duration = offset + rng.uniform(0.0, 5.0)
    readings = []
    for b in boards:
        anchors = sorted(e.anchor_time for e in b.elements)
        kind = rng.choice(["middle", "tail", "end", "none", "gap"])
        if kind == "middle":
            a = rng.uniform(anchors[0], anchors[-1])
            readings.append((a, a + rng.uniform(1.5, 10.0)))
        elif kind == "tail":                              # read in the board's last seconds, after its last element
            a = anchors[-1] + rng.uniform(0.2, 3.0)
            readings.append((a, a + rng.uniform(1.2, 6.0)))
        elif kind == "end":                               # read while the board still draws, to its end
            a = rng.uniform(anchors[len(anchors) // 2], anchors[-1])
            readings.append((a, b.end + rng.uniform(0.0, 3.0)))
        elif kind == "gap":                               # after the board's last sentence, before the next draws
            a = b.end + rng.uniform(0.0, 1.0)
            readings.append((a, a + rng.uniform(1.0, 4.0)))
    readings = [(a, min(z, duration)) for a, z in sorted(readings) if min(z, duration) - a >= 1.0]
    merged = []
    for a, z in readings:                                 # no two bands at once (validate_scriptures' rule)
        if merged and a < merged[-1][1] + 0.1:
            continue
        merged.append((a, z))
    return boards, items, merged, duration


@pytest.mark.parametrize("seed", range(40))
def test_random_boards_never_put_anything_under_the_band(seed, tmp_path):
    rng = random.Random(1000 + seed)
    W, H = 1920, 1080
    boards, items, windows, duration = _random_plan(rng)
    overlays = [verses.Overlay(png=_page(tmp_path / f"band{i}.png", W, H, round(rng.uniform(0.55, 0.8) * H)),
                               start=a, end=z) for i, (a, z) in enumerate(windows)]
    bands = R.band_for(overlays, windows, boards, None, duration)
    pairs = []
    for b in boards:
        top, end, ws = bands(b)
        lay = bl.layout(b, items, W, H, band_top=top, last_reading_end=end, readings=ws, allow_changes=False,
                        measure=lambda text, px: (int(len(text) * px * 0.5), px))
        assert isinstance(lay, Layout)
        pairs.append((b, lay))
    sched = R.solve_timeline(boards, pairs, windows, duration, H=H, allow_changes=False)
    assert isinstance(sched, R.Schedule)
    assert under_the_band(sched, pairs, overlays, H) == [], seed
    assert R.band_conflicts(sched, pairs, overlays, W, H) == []
    for c in sched.clears:                                # a clear never starts before the board is complete
        done = max(s.end for s in sched.board_slots(c.board))
        assert c.start >= done + R.HOLD_MIN - 1e-6, (seed, c)


def test_random_boards_hand_over_tail_readings_and_hold_late_drawings_for_the_band():
    # the property test above is not empty: across its seeds some boards hand a tail reading on, and some element
    # laid out in the band's room has its drawing held until the band has gone
    handed = held = 0
    for seed in range(40):
        rng = random.Random(1000 + seed)
        boards, items, windows, duration = _random_plan(rng)
        under = R.band_windows(boards, windows, None, duration)
        handed += sum(1 for u in under.values() if u.clear_by is not None)
        for b in boards:
            u = under.get(b.id)
            if u is None or u.last_end is None:
                continue
            lay = bl.layout(b, items, 1920, 1080, band_top=round(0.7 * 1080), last_reading_end=u.last_end,
                            readings=u.windows, allow_changes=False, measure=lambda text, px: (int(len(text) * px * 0.5), px))
            sched = R.solve_timeline([b], [(b, lay)], u.windows, duration, H=1080, allow_changes=False)
            held += sum(1 for s in sched.slots.values() if s.not_before > -1e8 and s.start == pytest.approx(s.not_before))
    assert handed >= 3 and held >= 1, (handed, held)
