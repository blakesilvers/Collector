"""Board layout (studio.board_layout): pure, offline, no API calls.

The plan objects here are minimal stand-ins named as design section 2.1 names them (`ResolvedBoard`, `Pattern`,
and one element dataclass carrying the per-kind fields); layout reads them by attribute only, so the real
`board_plan` dataclasses can replace them without changing the tests' meaning.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import pytest

from sermon_visuals.studio import board_layout as bl
from sermon_visuals.studio.board_layout import ChangeRequest, ItemShape, Layout


# ---------------------------------------------------------------- stand-ins for the resolved plan (section 2.1)

@dataclass
class ResolvedElement:
    id: str
    kind: str
    anchor_index: int
    anchor_time: float
    shows: str = "c1"
    role: str = ""
    size: str = "medium"
    group: str = ""
    puff: bool = False
    text: str = ""
    names: str = ""
    emphasis: bool = False
    source: str = ""
    target: str = ""
    spans: list[str] = field(default_factory=list)
    count: int = 0
    counts: str = ""
    strikes: str = ""


@dataclass
class Pattern:
    type: str
    members: list[str]
    relations: list[str] = field(default_factory=list)


@dataclass
class ResolvedBoard:
    id: str
    start: float
    end: float
    elements: list[ResolvedElement]
    patterns: list[Pattern] = field(default_factory=list)


E = ResolvedElement
W, H = 1920, 1080

# The approved mock (about_christmas 261.0-297.8 s): its 16 elements, anchors as in its build, item sizes and ink
# boxes measured from its seven cut-out pictures. Luke 1:2 is read 274.6-281.9 s; its band top is 789 px (0.731 H).
MOCK_ITEMS = {
    "luke": ItemShape(730, 1351, (64, 18, 713, 1318)),
    "scroll_a": ItemShape(737, 578, (18, 18, 717, 554)),
    "scroll_b": ItemShape(751, 712, (18, 18, 734, 695)),
    "scroll_c": ItemShape(643, 682, (18, 18, 626, 665)),
    "group": ItemShape(1687, 1064, (18, 18, 1670, 1046)),
    "crowd": ItemShape(765, 575, (18, 18, 748, 555)),
    "records": ItemShape(2072, 1230, (24, 18, 2055, 1213)),
}
LUKE_1_2 = (274.6, 281.9)
LUKE_BAND_TOP = 789


def mock_board(patterns: bool = False) -> ResolvedBoard:
    els = [
        E("luke", "picture", 654, 263.87, shows="n_luke", size="large"),
        E("scroll_a", "picture", 665, 267.27, shows="c2", size="small", group="scrolls"),
        E("scroll_b", "picture", 666, 268.11, shows="c2", size="small", group="scrolls"),
        E("scroll_c", "picture", 669, 269.49, shows="c2", size="small", group="scrolls", puff=True),
        E("label_in_order", "label", 671, 270.03, shows="c2", text="in order", names="scroll_b"),
        E("order_bracket", "bracket", 672, 270.23, shows="r2", spans=["scroll_a", "scroll_b", "scroll_c"]),
        E("label_luke", "label", 683, 273.33, shows="n_luke", text="Luke", names="luke"),
        E("group", "picture", 695, 277.93, shows="n_eye"),
        E("delivered_arrow", "arrow", 701, 280.81, shows="r1", source="group", target="luke"),
        E("label_eyewitnesses", "label", 711, 285.19, shows="n_eye", text="eyewitnesses", names="group"),
        E("label_120", "label", 716, 288.11, shows="n_120", text="120", names="crowd", emphasis=True),
        E("crowd", "picture", 717, 288.65, shows="n_120"),
        E("seen_brace", "brace", 728, 291.57, shows="c5", spans=["group", "crowd"]),
        E("so_arrow", "arrow", 733, 294.57, shows="r4", source="crowd", target="records"),
        E("records", "picture", 740, 295.97, shows="n_records"),
        E("label_records", "label", 740, 295.97, shows="n_records", text="records", names="records"),
    ]
    pats = [Pattern("source_flow", ["n_eye", "n_luke"], ["r1"]), Pattern("list", ["c2"], [])] if patterns else []
    return ResolvedBoard("b1", 261.0, 297.8, els, pats)


def fixed_measure(text: str, px: int) -> tuple[int, int]:
    """A font-free measure (0.55 em per character) for the property tests, so they do not depend on fonts."""
    return int(len(text) * px * 0.55), px


def assert_sound(lay, free_order: bool = True):
    assert isinstance(lay, Layout), lay
    assert bl.problems(lay) == []
    if free_order:
        assert bl.reading_order(lay) == []


# ---------------------------------------------------------------- the mock

def test_mock_board_lays_out_cleanly_with_no_band():
    lay = bl.layout(mock_board(), MOCK_ITEMS, W, H)
    assert_sound(lay)
    assert set(lay.elements) == {"luke", "scroll_a", "scroll_b", "scroll_c", "label_in_order", "label_luke", "group",
                                 "label_eyewitnesses", "label_120", "crowd", "records", "label_records"}
    assert set(lay.marks) == {"order_bracket", "delivered_arrow", "seen_brace", "so_arrow"}
    assert lay.dropped == []
    assert lay.template == "lead column"          # the mock's own arrangement: Luke in a full-height left column
    assert lay.scale == 1.0
    # labels sit under what they name
    for lab, pic in (("label_luke", "luke"), ("label_eyewitnesses", "group"), ("label_120", "crowd"),
                     ("label_records", "records")):
        lb, pb = lay.elements[lab].box, lay.elements[pic].box
        assert lb[1] >= pb[3] and pb[0] <= (lb[0] + lb[2]) / 2 <= pb[2]
    # the bracket sits under the three scrolls and over "in order"; the brace over the two groups
    br = lay.marks["order_bracket"].paths[0]
    assert min(y for _, y in br) >= max(lay.elements[s].box[3] for s in ("scroll_a", "scroll_b", "scroll_c"))
    assert max(y for _, y in br) <= lay.elements["label_in_order"].box[1]
    brace = [p for path in lay.marks["seen_brace"].paths for p in path]
    assert max(y for _, y in brace) <= min(lay.elements[s].box[1] for s in ("group", "crowd"))
    assert lay.elements["scroll_c"].puff_radius > 0


def test_mock_board_with_the_real_luke_band_keeps_early_items_above_it():
    lay = bl.layout(mock_board(), MOCK_ITEMS, W, H, band_top=LUKE_BAND_TOP, last_reading_end=LUKE_1_2[1],
                    readings=[LUKE_1_2])
    assert_sound(lay)
    assert lay.band_zone_top == int(LUKE_BAND_TOP - 0.025 * H)
    early = {k for k, p in lay.elements.items() if p.early}
    # the eyewitnesses group lands during the reading, and its label after it: the whole block is early
    assert {"luke", "group", "label_eyewitnesses", "scroll_a"} <= early
    assert "records" not in early
    assert all(p.box[3] <= lay.band_zone_top for k, p in lay.elements.items() if k in early)
    assert lay.marks["delivered_arrow"].early and not lay.marks["so_arrow"].early
    assert lay.scale < 1.0                         # the band costs room


def test_mock_board_with_its_two_patterns():
    lay = bl.layout(mock_board(patterns=True), MOCK_ITEMS, W, H, band_top=LUKE_BAND_TOP,
                    last_reading_end=LUKE_1_2[1])
    assert_sound(lay, free_order=False)
    regions = {p.region for p in lay.elements.values()}
    assert {"source_flow#1", "list#2", "free"} <= regions
    assert lay.elements["luke"].region == "source_flow#1"
    assert lay.elements["scroll_a"].region == "list#2"
    assert bl.reading_order(lay, regions=("list",)) == []


def test_layout_is_deterministic_and_round_trips_through_json():
    a = bl.layout(mock_board(), MOCK_ITEMS, W, H, band_top=LUKE_BAND_TOP, last_reading_end=LUKE_1_2[1])
    b = bl.layout(mock_board(), MOCK_ITEMS, W, H, band_top=LUKE_BAND_TOP, last_reading_end=LUKE_1_2[1])
    assert a.to_dict() == b.to_dict()
    import json
    back = Layout.from_dict(json.loads(json.dumps(a.to_dict())))
    assert back.to_dict() == a.to_dict()


def test_preview_size_scales_everything():
    lay = bl.layout(mock_board(), MOCK_ITEMS, 960, 540, band_top=LUKE_BAND_TOP // 2, last_reading_end=LUKE_1_2[1])
    assert_sound(lay)
    full = bl.layout(mock_board(), MOCK_ITEMS, W, H, band_top=LUKE_BAND_TOP, last_reading_end=LUKE_1_2[1])
    assert lay.template == full.template
    assert lay.elements["luke"].box[3] - lay.elements["luke"].box[1] == pytest.approx(
        (full.elements["luke"].box[3] - full.elements["luke"].box[1]) / 2, abs=3)
    # lettering never below 0.035 H (19 px at 540)
    assert min(p.font_px for p in lay.elements.values() if p.kind == "label") >= 19


# ---------------------------------------------------------------- labels, measured

def test_labels_are_measured_in_the_lettering_face():
    m = bl.Lettering("")
    w_short, _ = m("in", 48)
    w_long, _ = m("eyewitnesses", 48)
    assert 0 < w_short < w_long
    assert m("eyewitnesses", 96)[0] > 1.8 * w_long


def test_a_six_word_label_wider_than_its_picture_wraps_and_widens_the_block():
    els = [E("p", "picture", 1, 1.0, size="small"),
           E("l", "label", 2, 1.5, text="he had a good set of", names="p"),
           E("q", "picture", 3, 2.0)]
    lay = bl.layout(ResolvedBoard("b", 0, 30, els), {"p": ItemShape(100, 400), "q": ItemShape(400, 300)}, W, H)
    assert_sound(lay)
    lab, pic = lay.elements["l"], lay.elements["p"]
    assert len(lab.lines) == 2 and " ".join(lab.lines) == "he had a good set of"
    assert lab.box[2] - lab.box[0] > pic.box[2] - pic.box[0]     # the label is wider than its picture
    blk = next(b for b in lay.blocks if "p" in b.ids)
    assert blk.box[2] - blk.box[0] >= lab.box[2] - lab.box[0]


def test_text_floor_holds_when_the_board_shrinks():
    els = [E(f"p{i}", "picture", i * 2, float(i * 2), size="large") for i in range(8)]
    els += [E(f"l{i}", "label", i * 2 + 1, float(i * 2 + 1), text="word", names=f"p{i}") for i in range(8)]
    lay = bl.layout(ResolvedBoard("b", 0, 60, els), {}, W, H, allow_changes=False)
    assert isinstance(lay, Layout)
    assert all(p.font_px >= round(0.035 * H) for p in lay.elements.values() if p.kind == "label")
    assert lay.scale >= 0.6


# ---------------------------------------------------------------- band zone

def test_band_top_measured_from_the_real_band_code(tmp_path):
    from sermon_visuals import compose, verses
    text = "Even as they delivered them to us, which from the beginning were eyewitnesses, and ministers of the word;"
    top = bl.measure_band_top("Luke 1:2", "AKJV", text, W, H, band=verses.PAPER_BAND)
    assert 0.6 * H < top < 0.8 * H
    ovs = verses.build_overlays([verses.Scripture(start=10, end=20, reference="Luke 1:2", version="AKJV", text=text)],
                                tmp_path, W, H, compose.Fonts.resolve(), band=verses.PAPER_BAND)
    assert bl.board_band_top(ovs, 0, 30) == top
    assert bl.board_band_top(ovs, 21, 40) is None
    # a 55-word page pushes the band up (design: to about 0.52 H)
    long = " ".join(["word"] * 55)
    assert bl.measure_band_top("Luke 1:1", "", long, W, H, band=verses.PAPER_BAND) < top


def test_a_55_word_band_keeps_early_items_in_the_top_half():
    lay = bl.layout(mock_board(), MOCK_ITEMS, W, H, band_top=round(0.52 * H), last_reading_end=LUKE_1_2[1],
                    readings=[LUKE_1_2], allow_changes=False)
    assert isinstance(lay, Layout)
    assert bl.problems(lay) == []
    zone = lay.band_zone_top
    assert all(p.box[3] <= zone for p in lay.elements.values() if p.early)


def test_a_55_word_band_asks_for_a_split_or_drop_rather_than_overlapping():
    r = bl.layout(mock_board(), MOCK_ITEMS, W, H, band_top=round(0.52 * H), last_reading_end=LUKE_1_2[1],
                  readings=[LUKE_1_2])
    assert isinstance(r, (Layout, ChangeRequest))
    if isinstance(r, ChangeRequest):
        assert r.board == "b1" and r.kind in ("split", "drop")
        if r.kind == "split":   # never inside the reading
            t = next(e.anchor_time for e in mock_board().elements if e.id == r.before)
            assert not (LUKE_1_2[0] < t < LUKE_1_2[1])


def test_mixed_early_and_late_group_is_early_as_a_whole():
    els = [E("a", "picture", 1, 5.0, group="g"), E("b", "picture", 2, 25.0, group="g"),
           E("c", "picture", 3, 26.0), E("d", "picture", 4, 27.0)]
    lay = bl.layout(ResolvedBoard("b", 0, 40, els), {}, W, H, band_top=round(0.73 * H), last_reading_end=20.0)
    assert_sound(lay)
    assert lay.elements["a"].early and lay.elements["b"].early
    assert not lay.elements["c"].early
    assert lay.elements["b"].box[3] <= lay.band_zone_top


def test_late_items_may_use_the_band_zone():
    els = [E(f"p{i}", "picture", i, float(i), size="large") for i in range(6)]
    lay = bl.layout(ResolvedBoard("b", 0, 40, els), {}, W, H, band_top=round(0.6 * H), last_reading_end=0.5)
    assert_sound(lay)
    assert lay.elements["p0"].early
    assert any(p.box[3] > lay.band_zone_top for p in lay.elements.values() if not p.early)


# ---------------------------------------------------------------- connectors

def test_rows_are_broken_so_connected_items_need_no_detour():
    # a, mid and b fit on one row, which would put mid between the arrow's ends; the layout breaks the rows
    # (speech order kept) so the arrow runs straight or curved instead
    els = [E("a", "picture", 1, 1.0), E("mid", "picture", 2, 2.0), E("b", "picture", 3, 3.0),
           E("arr", "arrow", 4, 4.0, source="a", target="b")]
    lay = bl.layout(ResolvedBoard("b", 0, 30, els), {}, W, H)
    assert_sound(lay)
    assert lay.marks["arr"].route in ("straight", "curve") and lay.marks["arr"].head


@pytest.mark.parametrize("gap_items", [1, 3])
def test_router_goes_around_items_in_the_way(gap_items):
    board = ResolvedBoard("b", 0, 30, [])
    ctx = bl._Ctx(board, {}, {}, W, H, (76.0, 64.0, 1844.0, 1026.0), None, fixed_measure, None)
    a, b = (100.0, 400.0, 300.0, 600.0), (1500.0, 400.0, 1700.0, 600.0)
    obstacles = {"a": a, "b": b}
    for k in range(gap_items):          # a wall of items between a and b
        obstacles[f"w{k}"] = (700.0 + 120 * k, 300.0, 800.0 + 120 * k, 700.0)
    router = bl._Router(ctx, obstacles)
    path, how = router.route(a, b, ("a", "b"), early=False)
    assert how in ("curve", "elbow", "grid")
    pts = bl._samples(path, 3.0)
    assert not bl._inside(pts, [r for k, r in obstacles.items()]).any()


def test_router_last_resort_is_the_grid():
    board = ResolvedBoard("b", 0, 30, [])
    ctx = bl._Ctx(board, {}, {}, W, H, (76.0, 64.0, 1844.0, 1026.0), None, fixed_measure, None)
    a, b = (900.0, 450.0, 1000.0, 550.0), (1500.0, 450.0, 1600.0, 550.0)
    # a is in a cup open only at the bottom left, under a shelf that runs past b: the way out is down, left,
    # round the cup and over the top; no straight, curved or one-elbow route gets out
    obstacles = {"a": a, "b": b, "top": (800.0, 300.0, 1100.0, 380.0), "left": (800.0, 300.0, 860.0, 650.0),
                 "right": (1040.0, 300.0, 1100.0, 715.0), "shelf": (700.0, 720.0, 1800.0, 780.0)}
    router = bl._Router(ctx, obstacles)
    r = router.route(a, b, ("a", "b"), early=False)
    assert r is not None
    path, how = r
    assert how == "grid"
    assert not bl._inside(bl._samples(path, 3.0), list(obstacles.values())).any()


def test_router_gives_up_on_an_item_walled_in_on_every_side():
    board = ResolvedBoard("b", 0, 30, [])
    ctx = bl._Ctx(board, {}, {}, W, H, (76.0, 64.0, 1844.0, 1026.0), None, fixed_measure, None)
    a, b = (900.0, 450.0, 1000.0, 550.0), (1500.0, 450.0, 1600.0, 550.0)
    walls = {"n": (850.0, 400.0, 1050.0, 420.0), "s": (850.0, 580.0, 1050.0, 600.0),
             "w": (850.0, 400.0, 870.0, 600.0), "e": (1030.0, 400.0, 1050.0, 600.0)}
    router = bl._Router(ctx, {"a": a, "b": b, **walls})
    assert router.route(a, b, ("a", "b"), early=False) is None


def test_connector_that_cannot_be_routed_is_dropped_and_reported(monkeypatch):
    els = [E("a", "picture", 1, 1.0), E("b", "picture", 2, 2.0), E("arr", "arrow", 3, 3.0, source="a", target="b")]
    monkeypatch.setattr(bl._Router, "route", lambda self, *a, **k: None)
    lay = bl.layout(ResolvedBoard("b", 0, 30, els), {}, W, H, measure=fixed_measure)
    assert isinstance(lay, Layout) and "arr" not in lay.marks
    assert lay.dropped == [("arr", "connector could not be routed clear of other items")]
    assert set(lay.elements) == {"a", "b"}


def test_strike_crosses_its_target_and_line_has_no_head():
    els = [E("palace", "picture", 1, 1.0), E("manger", "picture", 2, 2.0),
           E("x", "strike", 3, 3.0, strikes="palace"), E("ln", "line", 4, 4.0, source="palace", target="manger")]
    lay = bl.layout(ResolvedBoard("b", 0, 30, els), {}, W, H)
    assert_sound(lay)
    pb = lay.elements["palace"].box
    pts = [p for path in lay.marks["x"].paths for p in path]
    assert all(pb[0] <= x <= pb[2] and pb[1] <= y <= pb[3] for x, y in pts)
    assert not lay.marks["ln"].head


def test_timeline_and_counter():
    els = [E("d1", "label", 1, 1.0, text="first year"), E("d2", "label", 2, 2.0, text="second year"),
           E("d3", "label", 3, 3.0, text="third"), E("tl", "timeline", 4, 4.0, spans=["d1", "d2", "d3"]),
           E("sheep", "picture", 5, 5.0), E("n", "counter", 6, 6.0, count=7, counts="sheep")]
    lay = bl.layout(ResolvedBoard("b", 0, 30, els), {}, W, H)
    assert_sound(lay)
    tl = lay.marks["tl"]
    assert len(tl.paths) == 1 + 3                        # the line and a tick under each date
    line_y = tl.paths[0][0][1]
    assert all(line_y >= lay.elements[d].box[3] for d in ("d1", "d2", "d3"))
    assert len(lay.elements["n"].paths) == 7


# ---------------------------------------------------------------- patterns

def _pattern_board(ptype: str, n: int, roles: list[str] | None = None, extra_aesthetic: int = 0) -> ResolvedBoard:
    els, members = [], []
    for i in range(n):
        m = f"n{i}"
        members.append(m)
        kind = "label" if ptype == "definition" and i < 2 else "picture"
        els.append(E(f"e{i}", kind, i, float(i * 2), shows=m, role=(roles[i] if roles else ""),
                     text=("grace" if i == 0 else "a gift not earned") if kind == "label" else ""))
    for j in range(extra_aesthetic):
        els.append(E(f"a{j}", "picture", 100 + j, 1.0 + j * 2, shows="aesthetic", size="small"))
    return ResolvedBoard("b", 0, 60, els, [Pattern(ptype, list(reversed(members)) if ptype == "sequence" else members)])


@pytest.mark.parametrize("ptype", ["source_flow", "sequence", "contrast", "list", "part_whole", "count", "place",
                                   "definition"])
@pytest.mark.parametrize("n", [2, 3, 5, 8])
def test_each_pattern_template_with_2_to_8_items(ptype, n):
    roles = None
    if ptype == "contrast":
        roles = ["side_a" if i < n / 2 else "side_b" for i in range(n)]
    if ptype == "part_whole":
        roles = ["whole"] + ["part"] * (n - 1)
    if ptype == "definition":
        roles = ["term", "meaning"] + [""] * (n - 2)
    board = _pattern_board(ptype, n, roles, extra_aesthetic=1)
    lay = bl.layout(board, {}, W, H, measure=fixed_measure)
    assert isinstance(lay, Layout), lay
    assert bl.problems(lay) == []
    assert lay.elements["a0"].region == "free"           # aesthetic items never take a template slot
    assert all(lay.elements[f"e{i}"].region == f"{ptype}#1" for i in range(n))
    boxes = {f"e{i}": lay.elements[f"e{i}"].box for i in range(n)}
    if ptype == "sequence":          # stated order (members reversed here), not speech order
        assert boxes[f"e{n - 1}"][0] <= boxes["e0"][0] or boxes[f"e{n - 1}"][1] < boxes["e0"][1]
    if ptype == "contrast":
        left = [boxes[f"e{i}"][2] for i in range(n) if roles[i] == "side_a"]
        right = [boxes[f"e{i}"][0] for i in range(n) if roles[i] == "side_b"]
        assert max(left) <= min(right)
    if ptype == "part_whole":
        assert all(boxes["e0"][2] <= boxes[f"e{i}"][0] for i in range(1, n))
    if ptype == "definition":
        assert boxes["e0"][3] <= boxes["e1"][1]          # the term above its meaning
        assert lay.elements["e0"].font_px > lay.elements["e1"].font_px
    if ptype in ("list",):
        assert bl.reading_order(lay, regions=("list",)) == []


def test_two_pattern_board():
    els = [E("a", "picture", 1, 1.0, shows="x1"), E("b", "picture", 2, 2.0, shows="x2"),
           E("c", "picture", 3, 3.0, shows="y1"), E("d", "picture", 4, 4.0, shows="y2"),
           E("f", "picture", 5, 5.0, shows="aesthetic", size="small"),
           E("arr", "arrow", 6, 6.0, shows="r1", source="a", target="b")]
    board = ResolvedBoard("b", 0, 30, els, [Pattern("source_flow", ["x1", "x2"], ["r1"]),
                                            Pattern("contrast", ["y1", "y2"], ["r2"])])
    lay = bl.layout(board, {}, W, H)
    assert isinstance(lay, Layout)
    assert bl.problems(lay) == []
    assert lay.elements["a"].region == "source_flow#1" and lay.elements["c"].region == "contrast#2"
    assert lay.elements["f"].region == "free"
    assert lay.template.startswith(("stacked", "side by side"))


# ---------------------------------------------------------------- overflow and the bounded loop

def _crowded(n: int, start=0.0, end=120.0) -> ResolvedBoard:
    step = (end - start) / (n + 1)
    els = [E(f"p{i}", "picture", i, start + step * (i + 1), size="large") for i in range(n)]
    return ResolvedBoard("big", start, end, els)


def test_overflow_asks_for_a_split_before_the_first_item_that_does_not_fit():
    r = bl.layout(_crowded(20), {}, W, H, measure=fixed_measure)
    assert isinstance(r, ChangeRequest) and r.kind == "split" and r.before.startswith("p")
    assert "split board big before element" in str(r)


def test_overflow_that_cannot_split_asks_for_drops_in_priority_order():
    board = _crowded(20, 0.0, 20.0)            # too short to split into two parts of 15 s
    board.elements.append(E("free", "label", 99, 19.5, text="records"))
    board.elements[3].shows = "aesthetic"
    r = bl.layout(board, {}, W, H, measure=fixed_measure)
    assert isinstance(r, ChangeRequest) and r.kind == "drop"
    assert r.drops[0] == "free"                # free labels go first
    assert r.drops[1] == "p3"                  # then aesthetic pictures, before the others
    lay = bl.layout(board, {}, W, H, measure=fixed_measure, allow_changes=False)
    assert isinstance(lay, Layout) and bl.problems(lay) == []
    assert [i for i, _ in lay.dropped] == r.drops


def test_dropping_a_picture_drops_its_connectors_and_frees_its_label():
    board = _crowded(20, 0.0, 20.0)
    board.elements.append(E("lab", "label", 50, 19.9, text="last", names="p19"))
    board.elements.append(E("arr", "arrow", 51, 19.95, source="p0", target="p19"))
    lay = bl.layout(board, {}, W, H, measure=fixed_measure, allow_changes=False)
    assert isinstance(lay, Layout) and bl.problems(lay) == []
    gone = dict(lay.dropped)
    assert "p19" in gone and "arr" in gone
    if "lab" in lay.elements:
        assert lay.elements["lab"].kind == "label"   # kept as a free label


def test_fit_board_runs_the_bounded_loop():
    calls = []

    def apply_change(board, req):
        calls.append(req)
        if req.kind == "split":
            k = next(i for i, e in enumerate(board.elements) if e.id == req.before)
            t = board.elements[k].anchor_time
            return [ResolvedBoard(board.id + "a", board.start, t, board.elements[:k]),
                    ResolvedBoard(board.id + "b", t, board.end, board.elements[k:])]
        keep = [e for e in board.elements if e.id not in req.drops]
        return [ResolvedBoard(board.id, board.start, board.end, keep)]

    out = bl.fit_board(_crowded(40, 0.0, 400.0), {}, W, H, band_for=lambda b: (None, None, ()),
                       apply_change=apply_change, measure=fixed_measure)
    assert len([c for c in calls if c.kind == "split"]) <= 2
    assert len(out) <= 3
    kept = set()
    for b, lay in out:
        assert isinstance(lay, Layout) and bl.problems(lay) == []
        kept |= set(lay.elements)
    assert kept                                  # nothing invented, something kept
    total = sum(len(b.elements) for b, _ in out)
    assert total <= 40


# ---------------------------------------------------------------- property tests on random boards

def _random_board(rng: random.Random, n_pics: int) -> tuple[ResolvedBoard, dict]:
    els, items, t, idx = [], {}, 0.0, 0
    pics = []
    groups = ["", "", "", "g1", "g2"]
    for i in range(n_pics):
        t += rng.uniform(0.5, 4.0)
        idx += 1
        pid = f"p{i}"
        els.append(E(pid, "picture", idx, t, size=rng.choice(["small", "medium", "medium", "large"]),
                     group=rng.choice(groups), shows=rng.choice(["c1", "aesthetic"])))
        items[pid] = ItemShape(rng.randint(200, 1400), rng.randint(200, 1400))
        pics.append(pid)
        if rng.random() < 0.6:
            t += rng.uniform(0.0, 2.0)
            idx += 1
            words = " ".join(rng.choice(["the", "records", "in", "order", "eyewitnesses", "120", "Luke"])
                             for _ in range(rng.randint(1, 4)))
            els.append(E(f"l{i}", "label", idx, t, text=words, names=pid if rng.random() < 0.8 else ""))
    for k in range(rng.randint(0, 3)):
        a, b = rng.sample(pics, 2) if len(pics) > 1 else (pics[0], pics[0])
        if a == b:
            continue
        t += rng.uniform(0.2, 2.0)
        idx += 1
        els.append(E(f"c{k}", rng.choice(["arrow", "line"]), idx, t, source=a, target=b))
    if len(pics) >= 3 and rng.random() < 0.5:
        t += 1.0
        idx += 1
        els.append(E("br", rng.choice(["bracket", "brace"]), idx, t, spans=pics[:2]))
    return ResolvedBoard("r", 0.0, max(t + 2, 30.0), els), items


@pytest.mark.parametrize("seed", range(30))
def test_random_boards_are_sound(seed):
    rng = random.Random(seed)
    board, items = _random_board(rng, rng.randint(2, 8))
    reading = rng.random() < 0.5
    band = round(rng.uniform(0.55, 0.8) * H) if reading else None
    end = board.elements[len(board.elements) // 2].anchor_time if reading else None
    size = rng.choice([(W, H), (960, 540)])
    if size != (W, H) and band is not None:
        band //= 2
    lay = bl.layout(board, items, *size, band_top=band, last_reading_end=end, measure=fixed_measure,
                    allow_changes=False)
    assert isinstance(lay, Layout)
    assert bl.problems(lay) == [], (seed, bl.problems(lay))
    assert bl.reading_order(lay) == []
    again = bl.layout(board, items, *size, band_top=band, last_reading_end=end, measure=fixed_measure,
                      allow_changes=False)
    assert again.to_dict() == lay.to_dict()
