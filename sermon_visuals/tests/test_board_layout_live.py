"""Board layout on the plan of the first live run (about_christmas 3:00-5:00: three boards, 33 elements, labels
of four and five words, a scripture band on every board). Pure and offline: the plan is a fixture (his words and
scripture only), the pictures are their measured sizes and ink boxes. No API calls.

The first live output used mostly the top half of each board, drew the pictures small and let long free labels
take a picture's room in a row; these tests hold the fix to that on the real plan.
"""

from __future__ import annotations

import json
import math
import statistics
from functools import lru_cache
from pathlib import Path

import pytest

from sermon_visuals.studio import board_layout as bl
from sermon_visuals.studio import board_plan as B
from sermon_visuals.studio import board_render as R
from sermon_visuals.studio.board_layout import ItemShape, Layout

FIX = Path(__file__).parent / "fixtures" / "board" / "live_plan_0180.json"


@lru_cache(maxsize=1)
def _fixture():
    d = json.loads(FIX.read_text(encoding="utf-8"))
    plan = B.plan_from_dict(d["plan"])
    items = {k: ItemShape(v[0], v[1], tuple(v[2:])) for k, v in d["pictures"].items()}
    return plan, items, tuple(d["frame"])


@lru_cache(maxsize=None)
def live_layout(board_id: str) -> tuple[object, Layout]:
    plan, items, (W, H) = _fixture()
    board = next(b for b in plan.boards if b.id == board_id)
    under = R.band_windows(plan.boards, R._windows(plan.readings), None, 120.0)[board_id]
    top = min(BAND_TOPS[i] for i, w in enumerate(R._windows(plan.readings)) if w in under.windows)
    lay = bl.layout(board, items, W, H, band_top=top, last_reading_end=under.last_end, readings=under.windows)
    assert isinstance(lay, Layout), lay
    return board, lay


BOARDS = ["w1.b1", "w1.b2", "w1.b3"]
# the top edge of each reading's band (frame pixels at 1920 x 1080), as the band code draws Luke 1:1 (twice), 1:2
# and 1:3 (`board_layout.band_top_of` on the real overlay pages)
BAND_TOPS = (728, 789, 789, 850)


def _usable_bottom(lay: Layout) -> int:
    """The band zone's top when everything on the board is on screen while the band is up, else the safe bottom."""
    if lay.band_zone_top is not None and all(p.early for p in lay.elements.values()):
        return lay.band_zone_top
    return lay.safe[3]


def _share(lay: Layout, kind: str) -> float:
    x0, y0, x1, _ = lay.safe
    area = (x1 - x0) * (_usable_bottom(lay) - y0)
    return sum((p.box[2] - p.box[0]) * (p.box[3] - p.box[1]) for p in lay.elements.values() if p.kind == kind) / area


def test_the_fixture_is_the_live_plan_and_carries_nothing_private():
    plan, items, _ = _fixture()
    assert [b.id for b in plan.boards] == BOARDS
    assert sum(len(b.elements) for b in plan.boards) == 33
    assert all(b.band_top for b in plan.boards)               # a scripture band on every board
    text = FIX.read_text(encoding="utf-8")
    for needle in (":\\", ":/", "Users", ".env", "sk-ant", "AIza"):
        assert needle not in text, needle


@pytest.mark.parametrize("bid", BOARDS)
def test_live_boards_are_sound(bid):
    _, lay = live_layout(bid)
    # no two items overlap, no connector crosses a picture or label, nothing early in the band zone, all in the
    # safe area; and nothing is dropped
    assert bl.problems(lay) == []
    assert lay.dropped == []
    assert all(p.box[3] <= lay.band_zone_top for p in lay.elements.values() if p.early)


@pytest.mark.parametrize("bid,pictures,median_h", [("w1.b1", 0.40, 0.20), ("w1.b2", 0.32, 0.23),
                                                   ("w1.b3", 0.38, 0.27)])
def test_live_boards_are_mostly_pictures_and_use_the_page(bid, pictures, median_h):
    # first live output (pictures' share of the usable page, median picture height): 0.30/0.22, 0.28/0.26,
    # 0.37/0.24; the approved hand mock: 0.36/0.21 of a page with no band
    _, lay = live_layout(bid)
    H = lay.height
    hs = [(p.box[3] - p.box[1]) / H for p in lay.elements.values() if p.kind == "picture"]
    assert _share(lay, "picture") >= pictures
    assert statistics.median(hs) >= median_h
    assert min(hs) >= 0.19                                       # (first live output: 0.14, an inkpot)
    assert _share(lay, "picture") >= 3 * _share(lay, "label")   # pictures, not text, are the mass of the board
    lowest = max(p.box[3] for p in lay.elements.values())
    assert lowest >= _usable_bottom(lay) - 0.03 * H              # down to the band zone, or the foot of the page


@pytest.mark.parametrize("bid", BOARDS)
def test_long_labels_keep_his_words_on_at_most_two_lines(bid):
    board, lay = live_layout(bid)
    for e in board.elements:
        if e.kind != "label":
            continue
        p = lay.elements[e.id]
        assert " ".join(p.lines) == e.text                       # his words exactly, only broken onto lines
        assert len(p.lines) <= 2
        normal = max(round(bl.LETTER * lay.height * min(lay.scale, bl.TEXT_MAX)), math.ceil(bl.LETTER_MIN * lay.height))
        if len(e.text.split()) >= bl.LONG_WORDS:                 # a long phrase is lettered smaller, floor kept
            assert p.font_px == max(round(normal * bl.LONG_LETTER), math.ceil(bl.LETTER_MIN * lay.height))
        else:
            assert p.font_px == normal


def test_free_labels_of_three_words_or_more_take_two_lines():
    for bid in BOARDS:
        board, lay = live_layout(bid)
        heads = {b.ids[0] for b in lay.blocks if len(b.ids) == 1}
        for e in board.elements:
            if e.kind == "label" and e.id in heads and len(e.text.split()) >= bl.FREE_WRAP:
                assert len(lay.elements[e.id].lines) == 2, e.text


def test_a_label_showing_the_entity_one_picture_shows_is_its_caption():
    # "120 disciples" and the crowd both show the entity "120 disciples": the label is the crowd's caption
    _, lay = live_layout("w1.b3")
    lab, pic = lay.elements["w1.e32"].box, lay.elements["w1.e33"].box
    assert 0 <= lab[1] - pic[3] <= 0.03 * lay.height           # right under it
    assert abs((lab[0] + lab[2]) / 2 - (pic[0] + pic[2]) / 2) <= 2   # centred on it
    assert any("w1.e32" in b.ids and "w1.e33" in b.ids for b in lay.blocks)


def test_a_label_showing_the_claim_one_picture_illustrates_sits_beside_it():
    # "place Jesus' birth" and the wheel of seasons both show a claim (that the events place the birth in a season):
    # the label quotes the point, it does not name the wheel, so it is set beside the wheel, not under it as a caption
    board, lay = live_layout("w1.b1")
    e8 = next(e for e in board.elements if e.id == "w1.e8")
    assert e8.shows not in {x.id for x in board.entities}
    lab, pic = lay.elements["w1.e8"].box, lay.elements["w1.e6"].box
    assert lab[0] >= pic[2] or lab[2] <= pic[0]                  # beside it, not under it
    assert lab[1] < pic[3] and pic[1] < lab[3]                   # level with it
    assert lab[0] - pic[2] <= 0.08 * lay.width or pic[0] - lab[2] <= 0.08 * lay.width
    assert any("w1.e8" in b.ids and "w1.e6" in b.ids for b in lay.blocks)   # one block: never split across rows


def test_a_label_and_picture_sharing_nothing_are_not_tied():
    # no rule ties a label to a picture by elimination: "the story of another birth" shows a claim no picture shows
    _, lay = live_layout("w1.b1")
    assert all(b.ids == ["w1.e10"] for b in lay.blocks if "w1.e10" in b.ids)


@pytest.mark.parametrize("bid,arrow", [("w1.b2", "w1.e24"), ("w1.b3", "w1.e38")])
def test_arrows_are_long_enough_to_read_and_clear_of_every_picture(bid, arrow):
    _, lay = live_layout(bid)
    m = lay.marks[arrow]
    pts = [pt for path in m.paths for pt in path]
    length = sum(((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5 for (x0, y0), (x1, y1) in zip(pts, pts[1:]))
    assert length >= 0.05 * lay.height       # (packing the two labels it joins side by side once left it ~0.03 H)
    assert not [p for p in bl.problems(lay) if arrow in p]


def test_the_mock_still_lays_out_at_least_as_well():
    # the approved mock's plan (tests/fixtures/board/mock_plan.json) with Luke 1:2's band; before this change it laid
    # out at scale 1.02 with the pictures taking 0.358 of the page and something on 0.9626 of its height
    import test_board_layout as T
    lay = T.real_layout()
    assert bl.problems(lay) == []
    x0, y0, x1, y1 = lay.safe
    pics = sum((p.box[2] - p.box[0]) * (p.box[3] - p.box[1]) for p in lay.elements.values() if p.kind == "picture")
    assert lay.scale >= 1.02
    assert pics / ((x1 - x0) * (y1 - y0)) >= 0.358
    assert T.rows_used(lay) >= 0.9625
