"""Board rendering (studio.board_render): the timeline solver, just-in-time clearing, the board renderer and its
output files. Offline and free: pictures are drawn here with Pillow, audio is generated silence."""

from __future__ import annotations

import hashlib
import json
import random
import wave
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from sermon_visuals import attribution
from sermon_visuals.config import load_config
from sermon_visuals.studio import board_plan as B
from sermon_visuals.studio import board_render as R
from sermon_visuals.studio import render
from sermon_visuals.studio.board_layout import Layout, Mark, Placed
from sermon_visuals.studio.plan import Reading, Word, sentences_from_words
from sermon_visuals.studio.theme import INK

FIX = Path(__file__).parent / "fixtures" / "board"


# ---------------------------------------------------------------- small builders

def pic(eid, t, puff=False, shows="c1"):
    return B.PictureElement(id=eid, kind="picture", shows=shows, sentence=1, anchor="x", anchor_index=int(t * 100),
                            anchor_time=t, subject="a clay jar", puff=puff)


def lab(eid, t, names="", word=0, underline=False):
    return B.LabelElement(id=eid, kind="label", shows="c1", sentence=1, anchor="x", anchor_index=int(t * 100),
                          anchor_time=t, words="x", names=names, emphasis=underline, word_first=word, word_last=word,
                          text="jar")


def arrow(eid, t, src, tgt, shows="r1"):
    return B.ConnectorElement(id=eid, kind="arrow", shows=shows, sentence=1, anchor="x", anchor_index=int(t * 100),
                              anchor_time=t, source=src, target=tgt)


def board(bid, start, end, els, relations=()):
    return B.ResolvedBoard(id=bid, window="w1", first=0, last=0, word_first=0, word_last=0, start=start, end=end,
                           elements=sorted(els, key=lambda e: e.anchor_time), relations=list(relations))


def lay_out(b, W=320, H=180, puff_radius=30.0):
    """A hand-made layout: pictures in a row, labels under them, marks as straight lines."""
    els, marks = {}, {}
    x = 10
    for e in b.elements:
        if e.kind == "picture":
            els[e.id] = Placed(e.id, "picture", (x, 20, x + 60, 80), False, "free", 0,
                               puff_radius=puff_radius if e.puff else 0.0)
            x += 70
    for e in b.elements:
        if e.kind == "label":
            px = els[e.names].box[0] if e.names in els else x
            els[e.id] = Placed(e.id, "label", (px, 90, px + 60, 115), False, "free", 0, lines=["jar"], font_px=16,
                               underline=e.emphasis)
            if e.names not in els:
                x += 70
        elif e.kind in ("arrow", "line"):
            marks[e.id] = Mark(e.id, e.kind, [[(20.0, 140.0), (200.0, 140.0)]], False, head=e.kind == "arrow",
                               route="straight", ends=(e.source, e.target))
    return Layout(b.id, W, H, 1.0, "test", (0, 0, W, H), None, 3, els, marks)


def words_at(times):
    return [Word(w="jar", s=t, e=t + 0.3) for t in times]


def check(s: R.Schedule, tol=R.TOLERANCE):
    """Every rule of the solver holds."""
    assert isinstance(s, R.Schedule), s
    for x in s.slots.values():
        assert abs(x.error) <= tol + 1e-6, (x.id, x.error)
        assert x.end - x.start >= R.FLOOR - 1e-6
        assert x.start <= x.land + 1e-6 or x.kind == "label"
        for p in x.points_at:
            if p in s.slots:
                assert s.slots[p].start <= x.end + 1e-6, (p, "starts after", x.id, "finishes")
    for t in sorted({x.start for x in s.slots.values()}):
        units = {x.unit for x in s.slots.values() if x.start <= t < x.end}
        assert len(units) <= R.MAX_AT_ONCE, (t, units)
    for c in s.clears:
        last = max(x.end for x in s.slots.values() if x.board == c.board)
        if c.next_board:
            first = min(x.start for x in s.slots.values() if x.board == c.next_board)
            assert c.end <= first + 1e-6                     # just in time, or before a reading handed on
        assert c.end - c.start == pytest.approx(R.CLEAR)
        assert c.start >= last + R.HOLD_MIN - 1e-6           # the last element is seen complete
    return s


def solve(boards, words=None, **kw):
    return R.solve_timeline(boards, {b.id: lay_out(b) for b in boards}, kw.pop("readings", ()), kw.pop("duration", 100.0),
                            words=words, H=180, **kw)


# ---------------------------------------------------------------- the solver

def test_the_mock_plan_lands_every_element_on_its_word():
    words = [Word(**w) for w in json.loads((FIX / "words.json").read_text(encoding="utf-8"))]
    readings = [Reading(**r) for r in json.loads((FIX / "readings.json").read_text(encoding="utf-8"))]
    spans = attribution.split_transcript((FIX / "transcript_excerpt.txt").read_text(encoding="utf-8"))
    mock = B.BoardPlan.model_validate(json.loads((FIX / "mock_plan.json").read_text(encoding="utf-8")))
    plan, drops = B.resolve_and_check([(B.Window(1, 48, 53), mock)], words, sentences_from_words(words), readings, spans)
    assert drops == []
    plan2, pairs = R.layout_plan(plan, {}, 1920, 1080, [], words)   # placeholders: no pictures needed
    s = check(R.solve_timeline([b for b, _ in pairs], pairs, plan2.readings, 300.0, words=words))
    assert len(s.slots) == 16 and s.max_error() < 1e-6
    # Luke 1:3 is read after the board's last sentence, opening what comes next: the board clears before it
    luke_1_3 = next(r["start"] for r in plan2.readings if r["reference"] == "Luke 1:3")
    assert [(c.board, c.next_board) for c in s.clears] == [("w1.b1", "")]
    assert s.clears[0].end == pytest.approx(luke_1_3) and s.shown["w1.b1"][1] == pytest.approx(luke_1_3)
    assert s.slots["w1.e4"].kind == "puff"                          # the one puff, not near Luke 1:2
    assert s.slots["w1.e16"].unit == "w1.e15"                       # "records" is written with its picture
    # the arrow on "so" points at the records table, which lands 1.4 s later
    assert s.slots["w1.e15"].start <= s.slots["w1.e14"].end + 1e-6
    for x in s.slots.values():
        if x.kind == "picture":
            assert R.PICTURE_LEN[0] <= x.length <= R.PICTURE_LEN[1]
        if x.kind == "label":
            assert x.start == pytest.approx(words[next(e for b, _ in pairs for e in b.elements if e.id == x.id).word_first].s - R.LABEL_LEAD)


def test_dense_anchors_five_in_two_seconds_fit_by_shortening():
    b = board("b1", 9.0, 20.0, [pic(f"p{k}", 10.0 + 0.5 * k) for k in range(5)])
    s = check(solve([b]))
    assert set(s.slots) == {f"p{k}" for k in range(5)}
    assert any(x.length < x.preferred for x in s.slots.values()) or all(x.length == R.MIN_LEN["picture"] for x in s.slots.values())


def test_dense_anchors_beyond_room_ask_to_drop_the_lowest_priority():
    # two pictures and an arrow all drawing between 9.9 and 10.25 s, every one already at its shortest
    els = [pic("p1", 10.0), pic("p2", 10.1), arrow("a1", 10.15, "p1", "p2")]
    req = solve([board("b1", 9.0, 20.0, els)])
    assert isinstance(req, B.ChangeRequest) and req.action == "drop" and req.element == "a1"
    assert "too many items" in req.reason
    # five in one second: something is asked for; a final pass may not ask, leaves elements out itself, the rest holds
    els = [pic("p1", 10.0), pic("p2", 10.25), arrow("a1", 10.5, "p1", "p2"), pic("p3", 10.75), pic("p4", 11.0)]
    assert isinstance(solve([board("b1", 9.0, 20.0, els)]), B.ChangeRequest)
    s = check(solve([board("b1", 9.0, 20.0, els)], allow_changes=False))
    assert s.dropped and len(s.slots) + len(s.dropped) == 5


def test_a_label_and_its_picture_on_one_word_count_as_one_draw_on():
    els = [pic("p1", 20.0), lab("l1", 20.0, names="p1", word=0), arrow("a1", 20.3, "p1", "p1", shows="x")]
    s = check(solve([board("b1", 19.0, 30.0, els)], words_at([20.0])))
    assert s.slots["l1"].unit == "p1" and s.slots["l1"].start == pytest.approx(20.0 - R.LABEL_LEAD)
    assert set(s.slots) == {"p1", "l1", "a1"}


def test_an_element_at_the_clip_start_draws_in_the_time_there_is():
    els = [pic("p1", 0.3), arrow("a1", 0.05, "p1", "p1", shows="x")]
    s = solve([board("b1", 0.0, 10.0, els)], allow_changes=False)
    for x in s.slots.values():
        assert x.start >= 0.0 and x.end - x.start >= R.FLOOR - 1e-9
    assert s.slots["p1"].start == 0.0


def test_nothing_ends_after_the_clip():
    s = check(solve([board("b1", 50.0, 60.0, [pic("p1", 59.85), lab("l1", 59.6, word=0)])], words_at([59.6]),
                    duration=60.0), tol=0.2)
    assert all(x.end <= 60.0 + 1e-9 for x in s.slots.values())


def test_a_picture_pointed_at_starts_before_the_pointer_finishes():
    els = [pic("p0", 37.0), arrow("a1", 40.0, "p0", "p1"), pic("p1", 41.4)]
    s = check(solve([board("b1", 36.0, 45.0, els)]))
    assert s.slots["p1"].start <= s.slots["a1"].end + 1e-9
    assert s.slots["p1"].length > R.picture_length((0, 0, 60, 60), 180)   # lengthened to start in time


def test_no_puff_near_a_reading():
    b = board("b1", 9.0, 30.0, [pic("p1", 10.0), pic("p2", 15.0, puff=True)])
    assert solve([b]).slots["p2"].kind == "puff"
    s = solve([b], readings=[(15.5, 20.0)])
    assert s.slots["p2"].kind == "picture" and any("puff" in n for n in s.notes)


def test_a_puff_pointed_at_before_it_appears_is_drawn_on_instead():
    els = [pic("p1", 10.0), arrow("a1", 12.0, "p1", "p2"), pic("p2", 12.6, puff=True)]
    s = check(solve([board("b1", 9.0, 20.0, els)]))
    assert s.slots["p2"].kind == "picture" and s.slots["p2"].start <= s.slots["a1"].end
    assert any("instead of puffed" in n for n in s.notes)


def test_adjacent_boards_clear_just_in_time():
    a = board("b1", 9.0, 20.0, [pic("p1", 10.0), pic("p2", 19.0)])
    z = board("b2", 20.0, 30.0, [pic("p3", 22.0), pic("p4", 25.0)])
    s = check(solve([a, z]))
    (c,) = s.clears
    assert (c.board, c.next_board, c.hold) == ("b1", "b2", R.HOLD)
    assert s.shown["b1"] == (0.0, c.end) and s.shown["b2"][0] == c.end


def test_adjacent_boards_half_a_second_apart_drop_a_connector_that_ends_the_old_board():
    a = board("b1", 9.0, 20.0, [pic("p1", 10.0), arrow("a1", 20.0, "p1", "p1", shows="x")])
    z = board("b2", 20.0, 30.0, [pic("p3", 20.5), pic("p4", 25.0)])
    req = solve([a, z])
    assert isinstance(req, B.ChangeRequest) and (req.board, req.element) == ("b1", "a1")
    # a picture ending the old board is kept; the lower-priority first element of the new board goes
    a = board("b1", 9.0, 20.0, [pic("p1", 10.0), pic("p2", 20.0)])
    z = board("b2", 20.0, 30.0, [arrow("a2", 20.5, "p3", "p3", shows="x"), pic("p3", 22.0)])
    req = solve([a, z])
    assert isinstance(req, B.ChangeRequest) and (req.board, req.element) == ("b2", "a2")


def test_adjacent_boards_a_little_further_apart_shorten_the_hold():
    a = board("b1", 9.0, 20.0, [pic("p1", 10.0), arrow("a1", 20.0, "p1", "p1", shows="x")])
    z = board("b2", 20.0, 30.0, [arrow("a2", 21.0, "p3", "p3", shows="x"), pic("p3", 23.0)])
    s = check(solve([a, z]))
    (c,) = s.clears
    assert c.hold == R.HOLD_MIN and c.start >= s.slots["a1"].end + R.HOLD_MIN - 1e-9


# ---------------------------------------------------------------- the renderer

def drawing(seed: int, w=120, h=100) -> Image.Image:
    rng = random.Random(seed)
    im = Image.new("RGB", (w, h), (255, 255, 255))
    d = ImageDraw.Draw(im)
    d.ellipse((15, 15, w - 15, h - 15), outline=(30, 30, 30), width=4)
    for _ in range(4):
        d.line([(rng.randint(20, w - 20), rng.randint(20, h - 20)) for _ in range(3)], fill=(30, 30, 30), width=3)
    d.rectangle((w // 2 - 8, h // 2 - 8, w // 2 + 8, h // 2 + 8), fill=(180, 80, 30))
    return im


def two_boards(tmp_path, readings=(), progress=False):
    a = board("b1", 0.5, 4.0, [pic("p1", 1.2), lab("l1", 1.2, names="p1", word=0, underline=True),
                                 arrow("a1", 2.0, "p1", "p1", shows="r1"), pic("p2", 2.6, puff=True)],
              relations=[B.ResolvedRelation(id="r1", type="source", source="n1", target="n2", stated=True,
                                            sentence=1, words="x", word_first=0, word_last=0)])
    z = board("b2", 4.0, 6.0, [pic("p3", 4.9)])
    words = words_at([1.2])
    pairs = [(a, lay_out(a)), (z, lay_out(z))]
    items = {"p1": drawing(1), "p2": drawing(2), "p3": drawing(3)}
    pictures = R.prepare_pictures(pairs, items, tmp_path / "cache")
    s = R.solve_timeline([a, z], pairs, readings, 6.0, words=words, f90={k: p.f90 for k, p in pictures.items()}, H=180)
    check(s)
    return R.BoardTimeline(pairs, s, 6.0, [], pictures, INK, progress=progress)


def digest(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def test_frames_are_the_same_forward_shuffled_and_repeated(tmp_path):
    btl = two_boards(tmp_path, progress=True)
    times = [round(0.1 * k, 3) for k in range(60)]
    r = R.BoardRenderer(btl, 320, 180)
    fwd = {t: digest(r.frame(t)) for t in times}
    shuffled = times[:]
    random.Random(4).shuffle(shuffled)
    r2 = R.BoardRenderer(btl, 320, 180)
    assert {t: digest(r2.frame(t)) for t in shuffled} == fwd
    r3 = R.BoardRenderer(btl, 320, 180)
    assert all(digest(r3.frame(t)) == fwd[t] for t in [2.0, 2.0, 0.5, 2.0, 5.9, 5.9, 1.3])
    assert len(set(fwd.values())) > 20          # it does move


def test_a_board_ends_as_its_baked_canvas_and_clears_just_in_time(tmp_path):
    btl = two_boards(tmp_path)
    r = R.BoardRenderer(btl, 320, 180)
    (c,) = btl.schedule.clears
    held = r.frame(c.start - 1e-3)
    assert np.array_equal(held, r.finished_board("b1"))
    assert (held < 200).any()
    mid = r.frame((c.start + c.end) / 2)
    assert mid.mean() > held.mean()                                   # fading to paper
    first = btl.schedule.slots["p3"]
    assert first.start == pytest.approx(c.end)
    assert (r.frame(c.end) >= 254).all()                               # blank only at the instant drawing starts
    after = r.frame(first.end + 0.01)                                  # the next board's first item is not erased
    assert np.array_equal(after, r.finished_board("b2"))
    assert (after < 200).any()
    # the one stated link on the board is drawn in the accent colour
    arrow_box = next(d for d in r.drawables["b1"] if d.id == "a1")
    assert tuple(arrow_box.colour) == INK.accent


def test_the_band_is_drawn_exactly_as_the_level_renderer_draws_it(tmp_path):
    plan = type("P", (), {"readings": [{"start": 1.0, "end": 4.5, "reference": "Luke 1:2", "version": "AKJV",
                                        "text": "Even as they delivered them unto us, which from the beginning were "
                                                "eyewitnesses, and ministers of the word;"}]})()
    overlays = R.band_overlays(plan, 6.0, tmp_path / "ov", 320, 180)
    assert len(overlays) == 1 and overlays[0].start == 1.0 and overlays[0].end == 4.5
    btl = two_boards(tmp_path, progress=True)
    btl.overlays = overlays
    r = R.BoardRenderer(btl, 320, 180)
    plain = render.Renderer(render.Timeline(duration=6.0, shots=[], verses=overlays, theme=INK), 320, 180)
    for t in (1.1, 2.0, 3.3, 4.4, 5.0):
        want = r._base(t).copy()
        plain._draw_verse(want, t)
        plain._draw_progress(want, t)
        got = r.frame(t)
        assert np.array_equal(got, want), t
    assert not np.array_equal(r.frame(2.0), r._base(2.0))              # the band is really there


def silence(path: Path, seconds: float = 8.0) -> Path:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(b"\x00\x00" * int(8000 * seconds))
    return path


def test_rendered_video_lands_every_element_within_a_quarter_second(tmp_path):
    btl = two_boards(tmp_path)
    audio = silence(tmp_path / "quiet.wav")
    out, frames = R.render_board(btl, audio, tmp_path / "board.mp4", 0.0, 320, 180, 30, start=0.0, end=6.0, keep=[2.0])
    assert out.exists() and not (tmp_path / "board.partial.mp4").exists()
    assert 2.0 in frames
    rows = R.measure_landings(out, btl, 0.0, 30, 320, 180)
    assert {r["id"] for r in rows} == {"p1", "l1", "a1", "p2", "p3"}
    for row in rows:
        assert abs(row["error_s"]) <= 0.25, row


def test_a_failed_encode_leaves_no_finished_looking_file(tmp_path):
    btl = two_boards(tmp_path)
    out = tmp_path / "board.mp4"
    with pytest.raises(RuntimeError, match="partial"):
        R.render_board(btl, tmp_path / "no_such_audio.wav", out, 0.0, 320, 180, 30, start=0.0, end=1.0)
    assert not out.exists()


def test_schedule_round_trips_through_json():
    a = board("b1", 9.0, 20.0, [pic("p1", 10.0), pic("p2", 19.0)])
    z = board("b2", 20.0, 30.0, [pic("p3", 22.0)])
    s = check(solve([a, z]))
    back = R.Schedule.from_dict(json.loads(json.dumps(s.to_dict())))
    assert back == s


def test_lettering_candidates_prefer_a_relative_path(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    relative = Path("assets/fonts/Kalam-Bold.ttf")
    assert render.lettering_candidates(relative.as_posix())[0] == str(relative)
    assert render.lettering_candidates("segoeprb.ttf") == [str(Path(d) / "segoeprb.ttf") for d in render.FONT_DIRS]
    Path("segoeprb.ttf").touch()
    assert render.lettering_candidates("segoeprb.ttf")[0] == "segoeprb.ttf"


def test_lettering_loads_the_local_kalam_font(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    relative = Path("assets/fonts/Kalam-Bold.ttf")
    font = root / relative
    if not font.is_file():
        pytest.skip("The demo's Kalam font is a local asset")
    monkeypatch.chdir(root)
    candidates = render.lettering_candidates(relative.as_posix())
    resolved = next(Path(candidate).resolve() for candidate in candidates if Path(candidate).is_file())
    assert resolved == font.resolve()
    for name in (relative.as_posix(), str(resolved)):
        fonts = render.Type(name)
        assert Path(fonts.hand).resolve() == resolved
        assert fonts.get("hand", 24).getname() == ("Kalam", "Bold")


@pytest.mark.parametrize("setting, resolved", [
    ("assets/fonts/Kalam-Bold.ttf", True),
    ("fonts/Kalam-Bold.ttf", True),
    ("segoeprb.ttf", False),
])
def test_config_resolves_relative_lettering_font(tmp_path, setting, resolved):
    font = tmp_path / "assets" / "fonts" / "Kalam-Bold.ttf"
    font.parent.mkdir(parents=True)
    font.touch()
    config = tmp_path / "config.toml"
    config.write_text(f'[studio]\nlettering_font = "{setting}"\n', encoding="utf-8")

    assert load_config(config).studio.lettering_font == (str(font.resolve()) if resolved else setting)


def test_lettering_is_written_left_to_right():
    p = Placed("l1", "label", (20, 20, 300, 80), False, "free", 0, lines=["eyewitnesses"], font_px=40)
    font = render.Type().hand
    for pen in (True, False):
        lab_ = R._Label(p, font, INK.ink, INK.accent, 320, 180, 1.0, 3, 0.0, 1.0, 1.0, pen_order=pen)
        half = 255 - lab_.compose(0.5, 0.0).astype(np.int32)
        w = half.shape[1]
        assert half[:, : w // 2].sum() > 3 * half[:, w // 2:].sum()      # the left half is written first
        assert np.array_equal(lab_.compose(1.0, 1.0), lab_.final)


def test_layout_measures_library_items_by_their_file():
    from sermon_visuals.studio.library import ItemImage
    it = ItemImage("e1", "k", Path("item_k.png"), (100, 80), "a jar", "new", "cached")
    assert R.item_shapes({"e1": it, "e2": None}) == {"e1": Path("item_k.png"), "e2": None}
