"""The re-planned live boards (about_christmas 3:00-5:00): no large hole, regions read in the order he speaks them,
a connector never runs from a label standing alone into a picture it does not name, a claim said of someone drawn
sits with that picture, and the planner is told not to draw what he says is absent. Offline and free: the plan is a
fixture (tests/fixtures/board/live_plan_0180_v2.json: his words and scripture only, planner prose blanked, pictures
as their measured sizes), band pages are drawn by the band code itself.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from sermon_visuals.studio import board_layout as bl
from sermon_visuals.studio import board_plan as B
from sermon_visuals.studio import board_render as R
from sermon_visuals.studio.board_layout import ItemShape, Layout

import test_board_band as TB
import test_board_plan as TP

FIX = Path(__file__).parent / "fixtures" / "board" / "live_plan_0180_v2.json"


@lru_cache(maxsize=1)
def _fixture():
    d = json.loads(FIX.read_text(encoding="utf-8"))
    plan = B.plan_from_dict(d["plan"])
    items = {k: ItemShape(v[0], v[1], tuple(v[2:])) for k, v in d["pictures"].items()}
    return plan, items, tuple(d["frame"])


@lru_cache(maxsize=1)
def _run(tmp: str):
    """Lay out and schedule the plan the way a run does (band pages from the band code)."""
    plan, items, (W, H) = _fixture()
    overlays = R.band_overlays(plan, 120.0, Path(tmp), W, H)
    plan2, pairs = R.layout_plan(plan, items, W, H, overlays, None, duration=120.0)
    sched = R.solve_timeline([b for b, _ in pairs], pairs, plan2.readings, 120.0, H=H)
    assert isinstance(sched, R.Schedule), sched
    return plan2, pairs, sched, overlays, H


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    return _run(str(tmp_path_factory.mktemp("bands_v2")))


def lay_of(run, bid: str) -> tuple[object, Layout]:
    return next((b, lay) for b, lay in run[1] if b.id == bid)


def largest_hole(lay: Layout) -> float:
    """The largest empty rectangle among the element boxes, as a share of the area the board may use (the safe area;
    above the band zone when everything on the board is on screen while a band is up), on a 4 px grid."""
    x0, y0, x1, y1 = lay.safe
    if lay.band_zone_top is not None and all(p.early for p in lay.elements.values()):
        y1 = lay.band_zone_top
    c = 4
    nx, ny = (x1 - x0) // c, (y1 - y0) // c
    full = np.zeros((ny, nx), bool)
    for p in lay.elements.values():
        bx0, by0, bx1, by1 = p.box
        full[max((by0 - y0) // c, 0):max(-(-(by1 - y0) // c), 0), max((bx0 - x0) // c, 0):max(-(-(bx1 - x0) // c), 0)] = True
    best, hist = 0, np.zeros(nx + 1, int)
    for r in range(ny):
        hist[:nx] = np.where(full[r], 0, hist[:nx] + 1)
        stack: list[int] = []
        for j in range(nx + 1):
            while stack and hist[stack[-1]] >= hist[j]:
                h = int(hist[stack.pop()])
                best = max(best, h * (j - (stack[-1] + 1 if stack else 0)))
            stack.append(j)
    return best / (nx * ny)


def test_the_fixture_carries_nothing_private():
    text = FIX.read_text(encoding="utf-8")
    for needle in (":\\", ":/", "Users", ".env", "sk-ant", "AIza"):
        assert needle not in text, needle


def test_the_live_boards_are_sound_and_nothing_is_ever_under_the_band(run):
    plan, pairs, sched, overlays, H = run
    for b, lay in pairs:
        assert bl.problems(lay) == [], b.id
        assert lay.dropped == [], b.id
    assert TB.under_the_band(sched, pairs, overlays, H) == []
    assert R.band_conflicts(sched, pairs, overlays, 1920, H) == []


@pytest.mark.parametrize("bid,most", [("w1.b1", 0.10), ("w1.b2", 0.09), ("w1.b3", 0.13)])
def test_no_board_leaves_a_large_hole(run, bid, most):
    # before: board 2 left 0.129 of its page empty in one block (x 588-1120, y 612-1024: the two sheets of papers
    # stacked on the far left, "a good rundown" alone in the hole), board 3 0.149 of the room above its band
    _, lay = lay_of(run, bid)
    assert largest_hole(lay) <= most, largest_hole(lay)


def test_regions_read_in_the_order_he_speaks_them(run):
    # board 2: the sequence (gathered sheets, then the ordered stack) is said last, so it is drawn right of (or
    # under) everything said before it, never on the far left
    board, lay = lay_of(run, "w1.b2")
    late = [lay.elements[i].box for i in ("w1.e24", "w1.e25")]
    earlier = [p.box for k, p in lay.elements.items() if k not in ("w1.e24", "w1.e25")]
    for box in late:
        assert all(box[0] >= o[2] or box[1] >= o[3] for o in earlier), box
    assert bl.reading_order(lay) == []


def test_an_arrow_from_a_captioned_picture_leaves_the_picture_not_its_caption(run):
    # "a good historian" is the Luke picture's caption; the arrow to "a good rundown" leaves the picture itself
    _, lay = lay_of(run, "w1.b2")
    m = lay.marks["w1.e23"]
    assert m.ends == ("w1.e20", "w1.e22")
    (sx, sy) = m.paths[0][0]
    pic, cap = lay.elements["w1.e20"].box, lay.elements["w1.e21"].box
    assert sy <= pic[3] and not (cap[0] <= sx <= cap[2] and sy >= cap[1])


def test_a_claim_said_of_the_crowd_sits_with_it_and_the_arrow_starts_from_the_crowd(run):
    # "seen everything" ("most of whom had seen everything", said of the 120 disciples) used to stand alone with an
    # arrow into the basket of scrolls, as though the basket had seen everything
    board, lay = lay_of(run, "w1.b3")
    lab = next(e for e in board.elements if e.id == "w1.e38")
    arrow = next(e for e in board.elements if e.id == "w1.e40")
    assert lab.said_of == "w1.e33" and arrow.source == "w1.e33" and arrow.target == "w1.e39"
    crowd, l120, seen = (lay.elements[i].box for i in ("w1.e33", "w1.e34", "w1.e38"))
    assert seen[1] >= l120[3] >= crowd[3]                       # under the crowd, after its caption "120"
    assert crowd[0] <= (seen[0] + seen[2]) / 2 <= crowd[2]
    assert any({"w1.e33", "w1.e34", "w1.e38"} <= set(b.ids) for b in lay.blocks)
    pts = [pt for path in lay.marks["w1.e40"].paths for pt in path]
    length = sum(float(np.hypot(x1 - x0, y1 - y0)) for (x0, y0), (x1, y1) in zip(pts, pts[1:]))
    assert length >= bl.MIN_LINK * lay.height


@pytest.mark.parametrize("bid", ["w1.b1", "w1.b2", "w1.b3"])
def test_no_connector_is_a_stub(run, bid):
    _, lay = lay_of(run, bid)
    for m in lay.marks.values():
        if m.kind in bl.CONNECTOR_KINDS:
            pts = [pt for path in m.paths for pt in path]
            length = sum(float(np.hypot(x1 - x0, y1 - y0)) for (x0, y0), (x1, y1) in zip(pts, pts[1:]))
            assert length >= bl.MIN_LINK * lay.height, (m.id, length)


# ---------------------------------------------------------------- the plan side, on the mock stretch's words

def _with_seen_everything(about: str = "", words: str = "most of whom had seen everything") -> dict:
    """The mock plan with "seen everything" as a label standing alone and an arrow from it into the records."""
    d = TP.mock()
    b = TP.board0(d)
    b["elements"] = [e for e in b["elements"] if e["id"] != "e13"]           # (the brace over the groups)
    b["claims"][5]["words"] = "there were 120 disciples there on that day of Pentecost"
    b["claims"].append({"id": "c8", "sentence": 52, "words": words, "gist": "", "kind": "state", "main": False,
                        "about": about})
    b["relations"].append({"id": "r5", "type": "cause", "source": "c8", "target": "c7", "stated": True,
                           "sentence": 53, "words": "And so, he had a good set of records"})
    b["elements"] += [
        {"id": "e17", "kind": "label", "shows": "c8", "sentence": 52, "anchor": "everything", "words": "seen everything"},
        {"id": "e18", "kind": "arrow", "shows": "r5", "sentence": 53, "anchor": "good", "source": "e17", "target": "e15"},
    ]
    return d


def test_an_arrow_from_a_label_said_of_a_drawn_group_starts_from_that_picture():
    p, drops = TP.resolve(_with_seen_everything())
    b = p.boards[0]
    lab, arrow = b.element("w1.e17"), b.element("w1.e18")
    assert arrow is not None and lab is not None, drops
    assert lab.said_of == "w1.e12" and arrow.source == "w1.e12" and arrow.target == "w1.e15"
    assert lab not in B.standing_alone(b)
    assert "w1.c8" in B.stands_for(b)["w1.e12"]                 # the crowd now stands for what is said of it
    assert any("w1.e17" in n and "said of 120 disciples" in n and "w1.e18 arrow now starts from" in n
               for n in p.notes), p.notes


def test_the_planners_about_ties_a_claim_without_a_relative_word():
    p, drops = TP.resolve(_with_seen_everything(about="n3", words="had seen everything, experienced everything"))
    b = p.boards[0]
    assert b.element("w1.e17").said_of == "w1.e12" and b.element("w1.e18").source == "w1.e12"


def test_a_label_said_of_nothing_drawn_keeps_its_place_and_its_arrow():
    p, drops = TP.resolve(_with_seen_everything(words="had seen everything, experienced everything"))
    b = p.boards[0]
    assert b.element("w1.e17").said_of == "" and b.element("w1.e18").source == "w1.e17"


def test_old_plans_without_the_new_fields_still_load():
    d = json.loads(FIX.read_text(encoding="utf-8"))["plan"]
    for b in d["boards"]:
        for c in b["claims"]:
            c.pop("about", None)
        for e in b["elements"]:
            e.pop("said_of", None)
    plan = B.plan_from_dict(d)
    assert all(c.about == "" for b in plan.boards for c in b.claims)


def test_a_picture_of_what_he_says_did_not_happen_is_reported():
    d = TP.mock()
    p, drops = TP.resolve(d)
    # the mock's e1 shows c1 ("while he was not an eyewitness of all the events", a negation) with no strike
    assert any("w1.e1 picture" in n and "did not happen" in n for n in p.notes), p.notes


def test_the_planner_is_told_to_draw_what_he_affirms_and_to_join_pictures():
    s = B.SYSTEM_BOARD
    assert "Draw what he affirms" in s and "unless a strike crosses it out" in s
    assert "never\n     start an arrow at a label standing alone" in s or "never start an arrow at a label" in s.replace("\n     ", " ")
    assert "about" in B.ClaimSpec.model_fields
