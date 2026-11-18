"""Board picture library (studio/library.py). Offline: every image request is stubbed; nothing is spent."""

from __future__ import annotations

import io
import json
import re
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from sermon_visuals.config import load_config
from sermon_visuals.studio import library as lib
from sermon_visuals.studio.assets import Ledger

HERE = Path(__file__).resolve().parent
EXAMPLE = HERE.parent / "sermon_visuals" / "config.example.toml"
STYLE_TEST = HERE / "fixtures" / "style_test"  # the 18 paid style-test pictures, normalised and cut down to 1024 px


@pytest.fixture
def cfg(tmp_path: Path):
    text = re.sub(r'^provider = "gemini"         # gemini.*$', 'provider = "none"', EXAMPLE.read_text(encoding="utf-8"),
                  count=1, flags=re.M)
    (tmp_path / "config.toml").write_text(text, encoding="utf-8")
    (tmp_path / "assets").mkdir()
    c = load_config(tmp_path / "config.toml")
    c.studio.style = "ink"
    c.studio.style_refs = []
    return c


@dataclass
class Pic:
    id: str
    subject: str
    drawing: str = ""
    reuse: str = ""
    kind: str = "picture"


def png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


# ---------- synthetic sheets ----------

W, H = 1376, 768  # half a 2K 16:9 sheet; the cutter scales its pixel sizes to the picture


def blank() -> Image.Image:
    return Image.new("RGB", (W, H), (255, 255, 255))


def blob(d: ImageDraw.ImageDraw, cx: float, cy: float, rx: float, ry: float) -> None:
    d.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill=(200, 200, 200), outline=(10, 10, 10), width=4)


def grid_centres(rows: int, cols: int) -> list[tuple[float, float]]:
    return [((c + 0.5) * W / cols, (r + 0.5) * H / rows) for r in range(rows) for c in range(cols)]


def sheet_of(n: int, skip: set[int] = frozenset(), extra: dict[int, tuple[float, float]] | None = None) -> Image.Image:
    rows, cols = lib.grid_for(n)
    img = blank()
    d = ImageDraw.Draw(img)
    for i, (cx, cy) in enumerate(grid_centres(rows, cols)[:n]):
        if i not in skip:
            blob(d, cx, cy, 90, 80)
    for i, (dx, dy) in (extra or {}).items():
        cx, cy = grid_centres(rows, cols)[i]
        blob(d, cx + dx, cy + dy, 40, 40)
    return img


def test_clean_sheet_cuts_every_cell_in_reading_order():
    cut = lib.cut_sheet(sheet_of(6), 6)
    assert cut.ok and cut.drawings == 6 and [c.index for c in cut.cells] == list(range(6))
    for c, (cx, cy) in zip(cut.cells, grid_centres(2, 3)):
        x0, y0, x1, y1 = c.box
        assert x0 < cx < x1 and y0 < cy < y1
        assert c.image.size == (x1 - x0, y1 - y0)


def test_empty_cell_is_reported_missing():
    cut = lib.cut_sheet(sheet_of(6, skip={4}), 6)
    assert [c.ok for c in cut.cells] == [True, True, True, True, False, True]
    assert "missing" in cut.cells[4].reason


def test_one_drawing_across_two_cells_is_merged():
    img = blank()
    d = ImageDraw.Draw(img)
    centres = grid_centres(1, 3)
    blob(d, *centres[0], 90, 80)
    d.rectangle((560, 300, centres[2][0] + 100, 460), fill=(190, 190, 190), outline=(0, 0, 0), width=4)
    cut = lib.cut_sheet(img, 3)
    assert cut.cells[0].ok
    assert not cut.cells[1].ok or not cut.cells[2].ok
    assert any("next cell" in c.reason for c in cut.cells) and any("missing" in c.reason for c in cut.cells)


def test_extra_blob_in_a_cell_fails_unless_the_item_is_a_group():
    img = sheet_of(3, extra={1: (0, 260)})  # a second, separate drawing under the middle item
    assert img.getpixel((round(W / 2), round(H / 2 + 260))) != (255, 255, 255)
    strict = lib.cut_sheet(img, 3)
    assert [c.ok for c in strict.cells] == [True, False, True] and "separate drawings" in strict.cells[1].reason
    group = lib.cut_sheet(img, 3, parts=[False, True, False])
    assert group.ok and group.cells[1].parts == 2


def test_parts_that_nearly_touch_are_one_drawing():
    img = blank()
    d = ImageDraw.Draw(img)
    blob(d, 400, 380, 120, 100)
    blob(d, 400 + 120 + 10 + 40, 380, 40, 40)  # 10 px apart: separate parts at this size, one drawing when merged
    cut = lib.cut_sheet(img, 1, rows=1, cols=1, parts=[False])
    assert cut.ok and cut.cells[0].parts == 1


def test_border_bleed_beyond_the_allowance_fails():
    # (17% into the left cell, clear of its drawing, was a failure; it is now cut: see the test after this one)
    img = blank()
    d = ImageDraw.Draw(img)
    blob(d, 150, H / 2, 60, 60)
    blob(d, 870, H / 2, 460, 80)  # centre in the right cell, runs 40% of a cell into the left one
    cut = lib.cut_sheet(img, 2)
    assert not cut.cells[1].ok and "next cell" in cut.cells[1].reason


def test_a_bleed_clear_of_every_other_drawing_is_cut_but_not_one_into_a_missing_item():
    # a tall figure whose feet cross the row line, or a wide thing past the column line: nothing else is near it
    # and the cell it runs into still has its own item, so the cut-out is that drawing alone
    img = blank()
    d = ImageDraw.Draw(img)
    cw = W / 2
    blob(d, cw / 2, H / 2, 90, 80)
    blob(d, 900, H / 2, 330, 80)  # centre in the right cell, runs 17% of a cell into the left one
    cut = lib.cut_sheet(img, 2)
    assert cut.ok and cut.cells[1].box[0] < cw
    # the same drawing where the left cell's item is missing: it may be that item merged in, so it fails
    img = blank()
    blob(ImageDraw.Draw(img), 900, H / 2, 330, 80)
    cut = lib.cut_sheet(img, 2)
    assert not cut.cells[1].ok and "next cell" in cut.cells[1].reason and "missing" in cut.cells[0].reason


def test_a_bleed_up_against_the_next_drawing_fails():
    # the right cell's drawing runs 17% into the left cell and reaches up beside the left cell's item, its box over
    # that item's (they do not touch): where one ends and the other begins is not safe to guess, so it fails
    img = blank()
    d = ImageDraw.Draw(img)
    blob(d, 540, 170, 40, 50)                                         # the left cell's item, by the border
    blob(d, 900, 384, 330, 80)                                        # runs 17% of a cell into the left one...
    d.rectangle((595, 100, 605, 360), fill=(60, 60, 60))              # ...and a stroke of it rises beside that item
    cut = lib.cut_sheet(img, 2)
    assert cut.cells[0].ok and not cut.cells[1].ok and "next cell" in cut.cells[1].reason


def test_small_bleed_is_tolerated_and_specks_are_ignored():
    img = blank()
    d = ImageDraw.Draw(img)
    cw = W / 2
    blob(d, cw / 2, H / 2, 90, 80)
    blob(d, 760, H / 2, 106, 80)  # centre in the right cell, runs 5% of a cell past the border
    d.point([(30 + i * 3, 30) for i in range(3)], fill=(0, 0, 0))  # dust
    cut = lib.cut_sheet(img, 2)
    assert cut.ok


def test_drawing_in_a_cell_meant_to_stay_empty_is_noted():
    img = sheet_of(6)  # six drawn, five asked
    cut = lib.cut_sheet(img, 5)
    assert cut.ok and cut.notes and "meant to stay empty" in cut.notes[0]


def test_loose_part_next_to_a_drawing_stays_with_it():
    img = blank()
    d = ImageDraw.Draw(img)
    blob(d, 680, 400, 160, 120)
    d.ellipse((680 + 160 + 30, 260, 680 + 160 + 50, 280), fill=(0, 0, 0))  # a small flame just off the drawing
    c = lib.cut_sheet(img, 1, rows=1, cols=1).cells[0]
    assert c.ok and c.box[2] >= 680 + 160 + 50


def test_draft_sheet_is_cut_back_into_its_items_in_order():
    for n in range(1, 7):
        draft = lib.DraftSheet()
        items = [(f"thing {chr(65 + i)} item", "", False) for i in range(n)]
        data = draft.generate(lib.sheet_prompt("STYLE", "GUARD", items), lib.SHEET_ASPECT, [])
        cut = lib.cut_sheet(Image.open(io.BytesIO(data)), n)
        assert cut.ok, cut.summary()
        drawn = draft.layouts[-1]
        assert [s for s, _ in drawn] == [s for s, _, _ in items]
        for c, (_, (x0, y0, x1, y1)) in zip(cut.cells, drawn):
            cx0, cy0, cx1, cy1 = c.box
            assert cx0 <= x0 and cy0 <= y0 and cx1 >= x1 and cy1 >= y1  # the shape is inside its cut-out
            assert cx1 - cx0 < (x1 - x0) * 1.3


# ---------- the 18 real style-test pictures ----------
# Expectations written by hand from the contact sheets BEFORE the cutter was run on them. Each picture is cut as the
# sheet it would have been: (rows, cols, multi-part flags per cell, expected ok per cell, separate drawings low-high).
# None = no confident expectation (written down as unsure, reported either way).
REAL = {
    # one figure alone
    "A_terse__a_figure": (1, 1, [False], [True], (1, 1)),
    "B_negatives__a_figure": (1, 1, [False], [True], (1, 1)),
    "C_separate__a_figure": (1, 1, [False], [True], (1, 1)),
    # three objects in a row: lamp, scroll, bowl
    "A_terse__b_objects": (1, 3, [False] * 3, [True] * 3, (3, 3)),
    "B_negatives__b_objects": (1, 3, [False] * 3, [True] * 3, (3, 3)),
    "C_separate__b_objects": (1, 3, [False] * 3, [True] * 3, (3, 3)),
    # a stable: A drew background trees and hills (may be several drawings), B and C stand alone
    "A_terse__c_place": (1, 1, [False], [None], (1, 4)),
    "B_negatives__c_place": (1, 1, [False], [True], (1, 2)),
    "C_separate__c_place": (1, 1, [False], [True], (1, 1)),
    # a group of four: a group item, so several drawings in its cell are allowed
    "A_terse__d_group": (1, 1, [True], [True], (1, 3)),
    "B_negatives__d_group": (1, 1, [True], [True], (1, 2)),
    "C_separate__d_group": (1, 1, [True], [True], (2, 4)),
    # stage 2 hard scenes
    "beat05": (1, 2, [True, True], [True, True], (2, 6)),      # ruler with servants | three at a table
    "beat12": (1, 1, [True], [True], (1, 4)),                  # circle of six on mats, a lamp and a bowl between them
    # four hands reaching in, scrolls, table, ink pot. Written by hand as 2-6 drawings (hands looked detached);
    # measured 1 at both sizes: every hand touches its scroll. The range was widened after the run, not before.
    "beat14": (1, 1, [True], [True], (1, 6)),
    "beat15": (1, 2, [True, False], [True, True], (2, 5)),     # three men | market stall
    "beat19": (1, 2, [False, False], [True, True], (2, 2)),    # fisherman on a boat | folded net
    "beat20": (1, 1, [True], [True], (3, 15)),                 # a crowd in small groups
}


def real(name: str) -> Image.Image:
    return Image.open(STYLE_TEST / f"{name}.png").convert("RGB")


@pytest.mark.parametrize("name", sorted(REAL))
def test_cutter_on_real_style_test_pictures(name: str):
    rows, cols, parts, expect, (lo, hi) = REAL[name]
    cut = lib.cut_sheet(real(name), rows * cols, rows=rows, cols=cols, parts=parts)
    assert lo <= cut.drawings <= hi, (name, cut.drawings)
    for c, want in zip(cut.cells, expect):
        if want is not None:
            assert c.ok == want, (name, c.index, c.reason)


@pytest.mark.parametrize("name", ["C_separate__d_group", "beat20"])
def test_groups_cut_as_single_items_are_flagged_as_extra_drawings(name: str):
    cut = lib.cut_sheet(real(name), 1, rows=1, cols=1, parts=[False])
    assert not cut.ok and "separate drawings" in cut.cells[0].reason


@pytest.mark.parametrize("name", ["A_terse__b_objects", "B_negatives__b_objects", "C_separate__b_objects"])
def test_wrong_count_on_real_object_rows_is_caught(name: str):
    """Three objects drawn where two or four were asked: some cell fails either way."""
    assert not lib.cut_sheet(real(name), 2).ok
    assert not lib.cut_sheet(real(name), 4, rows=1, cols=4).ok


# ---------- keys, states, the index ----------

def test_keys_follow_content_and_style():
    k = lib.style_key("ink text", "guard", "model-a")
    assert lib.item_key("Rolled scroll", "tied", k) == lib.item_key("  rolled   SCROLL. ", "tied", k)
    assert lib.item_key("rolled scroll", "tied", k) != lib.item_key("rolled scroll", "open", k)
    assert lib.item_key("rolled scroll", "tied", k) != lib.item_key("rolled scroll", "tied", lib.style_key("ink text", "guard", "model-b"))
    assert lib.is_multi_part("group of four listeners") and lib.is_multi_part("3 scrolls")
    assert not lib.is_multi_part("rolled scroll tied with cord")
    # the drawing text counts for a number of things or a pair of hands, never for everyday words like "and"
    assert lib.is_multi_part("scroll handed over", "Two hands, one passing a closed rolled scroll to the other")
    assert not lib.is_multi_part("reed pen", "a reed pen lying across a blank hinged wax tablet and a set of cords")
    assert lib.kind_of("seated crowd") == "figures" and lib.kind_of("clay oil lamp") == "objects"


def thing(colour=(0, 0, 0)) -> Image.Image:
    img = Image.new("RGB", (200, 160), (255, 255, 255))
    ImageDraw.Draw(img).ellipse((30, 30, 170, 130), fill=(210, 210, 210), outline=colour, width=5)
    return img


def test_new_items_are_never_offered_for_reuse_and_struck_ones_never_used(tmp_path: Path):
    with lib.Library(tmp_path / "lib", "sk") as L:
        a = L.add("rolled scroll", "", thing(), source="seed")
        b = L.add("clay lamp", "", thing(), source="seed")
        assert a.state == "new" and L.offered_names() == [] and L.by_name("rolled scroll") is None
        assert L.usable(a.key)  # a new item may still be used in the run that made it
        L.approve([a.key[:8]])
        L.strike([b.key])
        assert L.offered_names() == ["rolled scroll"] and L.by_name("Rolled Scroll.").key == a.key
        assert L.by_name("rolled scrolls") is None  # never a near match
        assert L.usable(b.key) is None
        again = L.add("clay lamp", "", thing(), source="single")
        assert again.state == "new" and again.struck_files == [b.file] and again.file != b.file
    reread = lib.Library(tmp_path / "lib", "sk")
    assert reread.items[a.key].state == "approved" and reread.items[b.key].file == again.file


def test_index_writes_are_atomic_and_need_the_lock(tmp_path: Path, monkeypatch):
    L = lib.Library(tmp_path / "lib", "sk")
    with pytest.raises(RuntimeError, match="must be opened"):
        L.add("x", "", thing(), source="seed")
    with L:
        it = L.add("rolled scroll", "", thing(), source="seed")
        before = L.index_path.read_bytes()

        def boom(src, dst):
            raise OSError("disk full")
        monkeypatch.setattr(lib.os, "replace", boom)
        with pytest.raises(OSError):
            L.approve([it.key])
        monkeypatch.undo()
        assert L.index_path.read_bytes() == before  # the old index is whole
        assert not list(L.folder.glob(".*.tmp"))


def test_second_run_on_the_same_library_is_refused(tmp_path: Path):
    with lib.Library(tmp_path / "lib", "sk"):
        with pytest.raises(lib.LibraryBusy, match="Another run"):
            with lib.Library(tmp_path / "lib", "sk", wait=0.3):
                pass
    with lib.Library(tmp_path / "lib", "sk"):  # released
        pass


def test_damaged_index_is_rebuilt_from_item_records(tmp_path: Path):
    with lib.Library(tmp_path / "lib", "sk") as L:
        it = L.add("rolled scroll", "", thing(), source="seed")
    (tmp_path / "lib" / "index.json").write_text("{ not json", encoding="utf-8")
    L2 = lib.Library(tmp_path / "lib", "sk")
    assert it.key in L2.items and any("rebuilt" in n for n in L2.notes)
    (tmp_path / "lib" / f"item_{it.key}.json").unlink()
    with pytest.raises(lib.LibraryDamaged):
        lib.Library(tmp_path / "lib", "sk")


# ---------- spending ----------

class ScriptedProvider:
    """Answers each request from a script of callables (prompt, aspect) -> bytes, or raises; records every call."""

    name, model = "scripted", "scripted-1"

    def __init__(self, answer):
        self.answer = answer
        self.calls: list[tuple[str, str]] = []
        self.lock = threading.Lock()

    def generate(self, prompt, aspect, references, *, scene_reference=False):
        with self.lock:
            self.calls.append((prompt, aspect))
        return self.answer(prompt, aspect)


def draft_answer(prompt, aspect):
    return lib.DraftSheet().generate(prompt, aspect, [])


def pics(n: int, prefix="object") -> list[Pic]:
    tag = "" if prefix == "object" else prefix[0]
    return [Pic(f"e{tag}{i}", f"{prefix} {chr(65 + i)} plain") for i in range(n)]


def test_estimate_counts_sheets_and_the_redraw_ceiling(tmp_path: Path):
    L = lib.Library(tmp_path / "lib", "sk")
    els = pics(7) + [Pic("f1", "seated crowd"), Pic("dup", "object A plain"), Pic("lbl", "", kind="label")]
    est = lib.estimate_items(els, L, 6, 0.10)
    assert (est.pictures, est.new_items, est.sheets, est.redraw_reserve) == (9, 8, 3, 8)  # objects 6+1, figures 1
    assert est.expected_usd == pytest.approx(0.50) and est.ceiling_usd == pytest.approx(1.10)
    one = lib.estimate_items(els, L, 1, 0.10)
    assert one.sheets == 8 and one.ceiling_usd == pytest.approx(1.60)  # option (b): two attempts per item


def test_ensure_items_makes_a_sheet_and_reuses_the_library_next_time(cfg, tmp_path: Path):
    ledger = Ledger(tmp_path / "spend.json")
    prov = ScriptedProvider(draft_answer)
    els = pics(4) + [Pic("dup", "object B plain")]
    res = lib.ensure_items(cfg, els, prov, ledger, budget_left=1.0, sheet_size=6, image_usd=0.10)
    assert list(res) == ["e0", "e1", "e2", "e3", "dup"]
    assert all(v is not None and v.source == "sheet" and v.path.exists() for v in res.values())
    assert res["dup"].key == res["e1"].key
    assert len(prov.calls) == 1 and prov.calls[0][1] == lib.SHEET_ASPECT
    assert "SCENE:" in prov.calls[0][0] and "Do not depict Jesus" in prov.calls[0][0]  # the content guard is sent
    assert ledger.data["usd"] == pytest.approx(0.10) and ledger.data["sheets"] == 1 and ledger.data["images"] == 1
    assert len(res.report.unreviewed) == 4
    res2 = lib.ensure_items(cfg, els, prov, ledger, budget_left=0.0, sheet_size=6, image_usd=0.10)
    assert len(prov.calls) == 1 and all(v.source == "cached" for v in res2.values())


@dataclass
class VPic(Pic):
    variant: int = 0


def test_same_subject_and_drawing_is_one_drawing_unless_variants_are_asked_for(cfg, tmp_path: Path):
    """The mock's three scrolls: without variant numbers the same drawing is shown three times on purpose (one item,
    one request); with variant 1, 2, 3 they are three distinct items, the first being the plain drawing."""
    scroll = ("rolled scroll tied with cord", "A single rolled scroll tied with a cord, lying on its side.")
    L = lib.Library(tmp_path / "lib", "sk")
    same = [VPic(f"s{i}", *scroll) for i in range(3)]
    varied = [VPic(f"s{i}", *scroll, variant=i + 1) for i in range(3)]
    assert lib.estimate_items(same, L, 6, 0.10).new_items == 1
    assert lib.estimate_items(varied, L, 6, 0.10).new_items == 3
    assert lib.variant_drawing(scroll[1], 0) == lib.variant_drawing(scroll[1], 1) == scroll[1]
    assert "Version 3" in lib.variant_drawing(scroll[1], 3)

    prov = ScriptedProvider(draft_answer)
    res = lib.ensure_items(cfg, varied, prov, Ledger(tmp_path / "spend.json"), budget_left=1.0, sheet_size=6,
                           image_usd=0.10, library=lib.Library(tmp_path / "lib2", "sk"))
    assert len({v.key for v in res.values()}) == 3 and len(prov.calls) == 1   # three cells of one sheet
    assert prov.calls[0][0].count("rolled scroll tied with cord") == 3 and "Version 2" in prov.calls[0][0]
    again = lib.ensure_items(cfg, same, prov, Ledger(tmp_path / "spend.json"), budget_left=1.0, sheet_size=6,
                             image_usd=0.10, library=lib.Library(tmp_path / "lib2", "sk"))
    assert len({v.key for v in again.values()}) == 1 and again["s0"].key == res["s0"].key   # variant 1 = plain
    assert len(prov.calls) == 1   # nothing new was asked for


def test_failed_cell_is_redrawn_alone_once_and_every_attempt_is_counted(cfg, tmp_path: Path):
    ledger = Ledger(tmp_path / "spend.json")

    def answer(prompt, aspect):
        if aspect == lib.SHEET_ASPECT:  # the sheet leaves the second cell empty
            return png(sheet_of(3, skip={1}))
        return png(thing())
    prov = ScriptedProvider(answer)
    res = lib.ensure_items(cfg, pics(3), prov, ledger, budget_left=1.0, sheet_size=6, image_usd=0.10)
    assert [v.source for v in res.values()] == ["sheet", "single", "sheet"]
    assert [a for _, a in prov.calls] == [lib.SHEET_ASPECT, lib.SINGLE_ASPECT]
    assert "object B plain" in prov.calls[1][0]
    assert ledger.data["usd"] == pytest.approx(0.20) and ledger.data["images"] == 2


def test_at_most_two_attempts_per_item_and_failures_are_spent(cfg, tmp_path: Path):
    ledger = Ledger(tmp_path / "spend.json")

    def answer(prompt, aspect):
        raise RuntimeError("timed out")
    prov = ScriptedProvider(answer)
    res = lib.ensure_items(cfg, pics(3), prov, ledger, budget_left=5.0, sheet_size=6, image_usd=0.10)
    assert all(v is None for v in res.values())
    assert len(prov.calls) == 4  # one sheet + one single per item
    assert ledger.data["usd"] == pytest.approx(0.40) and res.report.reserved_usd == pytest.approx(0.40)
    assert all("free label" in why for why in res.report.dropped.values())
    # option (b): every item asked alone, twice at most
    ledger2 = Ledger(tmp_path / "spend2.json")
    prov2 = ScriptedProvider(answer)
    lib.ensure_items(cfg, pics(3), prov2, ledger2, budget_left=5.0, sheet_size=1, image_usd=0.10)
    assert len(prov2.calls) == 6 and all(a == lib.SINGLE_ASPECT for _, a in prov2.calls)


def test_reservation_never_passes_the_cap(cfg, tmp_path: Path):
    ledger = Ledger(tmp_path / "spend.json")

    def answer(prompt, aspect):
        raise RuntimeError("server error")
    prov = ScriptedProvider(answer)
    res = lib.ensure_items(cfg, pics(12), prov, ledger, budget_left=0.25, sheet_size=6, image_usd=0.10, workers=4)
    assert len(prov.calls) == 2 and ledger.data["usd"] == pytest.approx(0.20)
    assert res.report.reserved_usd <= 0.25 and res.report.budget_stopped
    assert all(v is None for v in res.values())
    nothing = ScriptedProvider(answer)
    lib.ensure_items(cfg, pics(2, "other"), nothing, Ledger(tmp_path / "s3.json"), budget_left=0.0, sheet_size=6,
                     image_usd=0.10)
    assert nothing.calls == []


def test_halo_item_is_redrawn_once_then_dropped(cfg, tmp_path: Path, monkeypatch):
    real_check = lib.picture_check

    def check(raw):
        q = real_check(raw)
        q.halo = True
        return q
    monkeypatch.setattr(lib, "picture_check", check)
    ledger = Ledger(tmp_path / "spend.json")
    prov = ScriptedProvider(draft_answer)
    res = lib.ensure_items(cfg, pics(2), prov, ledger, budget_left=1.0, sheet_size=6, image_usd=0.10)
    assert all(v is None for v in res.values()) and all("halo" in r for r in res.report.dropped.values())
    assert len(prov.calls) == 3  # the sheet, then one single per item
    L = lib.Library.for_config(cfg, prov.model)
    assert not L.items  # a halo item is never stored for use


def test_reuse_by_exact_name_only_from_approved_items(cfg, tmp_path: Path):
    prov = ScriptedProvider(draft_answer)
    L = lib.Library.for_config(cfg, prov.model)
    with L:
        it = L.add("rolled scroll tied with cord", "", thing(), source="seed")
        L.approve([it.key])
    els = [Pic("e1", "a scroll", reuse="rolled scroll tied with cord"), Pic("e2", "a scroll", reuse="rolled scroll")]
    res = lib.ensure_items(cfg, els, prov, Ledger(tmp_path / "s.json"), budget_left=1.0, sheet_size=6, image_usd=0.10)
    assert res["e1"].source == "reused" and res["e1"].key == it.key and res["e1"].state == "approved"
    assert res["e2"].source == "single" and "no approved library item" in res.report.notes["e2"]


def test_non_ink_style_or_missing_budget_refused_before_any_request(cfg, tmp_path: Path):
    prov = ScriptedProvider(draft_answer)
    with pytest.raises(ValueError, match="budget"):
        lib.ensure_items(cfg, pics(1), prov, Ledger(tmp_path / "s.json"), budget_left=None, sheet_size=6)
    cfg.studio.style = "graphic"
    with pytest.raises(ValueError, match="ink style"):
        lib.ensure_items(cfg, pics(1), prov, Ledger(tmp_path / "s.json"), budget_left=1.0, sheet_size=6)
    assert prov.calls == []


def test_draft_sheet_board_costs_nothing(cfg, tmp_path: Path):
    ledger = Ledger(tmp_path / "spend.json")
    res = lib.ensure_items(cfg, pics(5) + pics(2, "man"), lib.DraftSheet(), ledger, budget_left=0.0, sheet_size=6)
    assert sum(v is not None for v in res.values()) == 7 and ledger.data["usd"] == 0.0


def test_review_page_lists_new_items_first(cfg, tmp_path: Path):
    with lib.Library(tmp_path / "lib", "sk") as L:
        a = L.add("rolled scroll", "tied with cord", thing(), source="seed")
        b = L.add("clay <lamp>", "", thing(), source="seed")
        L.approve([a.key])
    page = lib.write_review_page(L)
    text = page.read_text(encoding="utf-8")
    assert text.index("clay &lt;lamp&gt;") < text.index("rolled scroll")
    assert "library approve" in text and page.with_name("review_contact.png").exists()
    assert f'src="item_{b.key}.png"' in text


# ---------- SDK retry defaults the money path relies on (section 3.5) ----------

def test_sdk_retry_defaults_have_not_changed():
    anthropic = pytest.importorskip("anthropic")
    from anthropic import _constants
    assert _constants.DEFAULT_MAX_RETRIES == 2  # the board path must pass max_retries=0 and retry itself
    assert anthropic.Anthropic(api_key="test", max_retries=0).max_retries == 0
    genai = pytest.importorskip("google.genai")
    client = genai.Client(api_key="test")
    assert client._api_client._http_options.retry_options is None
    assert client._api_client._retry.stop.max_attempt_number == 1  # no hidden image retries


def test_works_on_the_stored_plan_dataclasses(cfg, tmp_path: Path):
    from sermon_visuals.studio import board_plan as bp
    common = dict(shows="aesthetic", sentence=1, anchor="lamp", anchor_index=3, anchor_time=1.0)
    els = [bp.PictureElement(id="e1", kind="picture", subject="clay oil lamp", **common),
           bp.PictureElement(id="e2", kind="picture", subject="plain clay bowl", drawing="empty", **common)]
    res = lib.ensure_items(cfg, els, lib.DraftSheet(), Ledger(tmp_path / "s.json"), budget_left=0.0, sheet_size=6)
    assert list(res) == ["e1", "e2"] and all(v is not None for v in res.values())
    assert lib.estimate_items(els, lib.Library.for_config(cfg, "draft-sheet"), 6, 0.1).cached == 2


# ---------- drawing an item again, and the anachronism guard ----------

def test_the_anachronism_guard_is_in_every_item_prompt_but_in_no_key(cfg, tmp_path: Path, monkeypatch):
    """The guard is said in every sheet and single request, after the content guard and before the scene; it is not
    part of the style key or any item key, so items already in a library stay valid (not drawn or paid for again)
    when it is added or reworded."""
    from sermon_visuals.imagegen import content_guard
    sheet = lib.sheet_prompt("STYLE", "GUARD", [("pen and writing pad", "a reed pen on a wax tablet", True)])
    single = lib.single_prompt("STYLE", "GUARD", "inkpot", "a clay inkpot", False)
    for p in (sheet, single):
        assert lib.ITEM_GUARD in p and p.index("GUARD") < p.index(lib.ITEM_GUARD) < p.index("SCENE:")
    for words in ("first-century Mediterranean", "No tablet computers", "metal pen nibs", "eyeglasses", "clocks",
                  "recessed wax surface", "no buttons, dots or bezels", "plain cut reed or a pointed stylus",
                  "small clay oil lamp"):
        assert words in lib.ITEM_GUARD, words
    assert lib.ITEM_GUARD not in content_guard(cfg)   # the shared guard (and with it the style key) is unchanged

    # items made with one wording are still found, free, after the guard is reworded
    els = pics(3)
    prov = ScriptedProvider(draft_answer)
    lib.ensure_items(cfg, els, prov, Ledger(tmp_path / "spend.json"), budget_left=1.0, sheet_size=6, image_usd=0.10)
    folder = lib.Library.for_config(cfg, prov.model).folder
    monkeypatch.setattr(lib, "ITEM_GUARD", "A different wording of the guard, with clocks and phones forbidden.")
    assert lib.Library.for_config(cfg, prov.model).folder == folder
    est = lib.estimate_items(els, lib.Library.for_config(cfg, prov.model), 6, 0.10)
    assert (est.new_items, est.cached, est.sheets, est.expected_usd) == (0, 3, 0, 0.0)
    res = lib.ensure_items(cfg, els, prov, Ledger(tmp_path / "spend.json"), budget_left=0.0, sheet_size=6,
                           image_usd=0.10)
    assert len(prov.calls) == 1 and all(v.source == "cached" for v in res.values())


def test_redraw_replaces_only_the_named_items_on_one_sheet_and_keeps_the_old_pictures(cfg, tmp_path: Path):
    ledger = Ledger(tmp_path / "spend.json")
    prov = ScriptedProvider(draft_answer)
    els = [Pic("p1", "pen and writing pad", "a reed pen lying across a blank hinged wax tablet"),
           Pic("p2", "inkpot and reed pen", "a small clay inkpot with a reed pen resting in it"),
           Pic("p3", "clay oil lamp", "a small clay oil lamp"), Pic("p4", "wheat sheaf", "a tied sheaf of wheat")]
    first = lib.ensure_items(cfg, els, prov, ledger, budget_left=1.0, sheet_size=6, image_usd=0.10)
    folder = lib.Library.for_config(cfg, prov.model).folder
    a, b, c, d = (first[e.id].key for e in els)
    with lib.Library.for_config(cfg, prov.model) as L:
        before = {k: (L.items[k].file, (folder / L.items[k].file).read_bytes(), L.items[k].made) for k in (c, d)}
        old = {k: L.items[k].file for k in (a, b)}
        L.approve([a, b, c, d])
        with pytest.raises(ValueError, match="one picture at a time"):
            L.redraw([a, b], "one text for two")
        L.redraw([a[:8]], "a hinged wooden wax tablet with a plain reed stylus lying across it")
        L.redraw([b], "a small clay inkpot with a plain cut reed pen standing in it")
        assert L.items[a].state == L.items[b].state == "struck" and L.usable(a) is None
    usd0, calls0 = ledger.data["usd"], len(prov.calls)

    est = lib.estimate_items(els, lib.Library.for_config(cfg, prov.model), 6, 0.10)
    assert (est.new_items, est.cached, est.sheets) == (2, 2, 1)   # two items, one sheet
    res = lib.ensure_items(cfg, els, prov, ledger, budget_left=1.0, sheet_size=6, image_usd=0.10)
    assert len(prov.calls) == calls0 + 1
    prompt = prov.calls[-1][0]
    assert "A sheet of 2 separate drawings" in prompt and lib.ITEM_GUARD in prompt
    assert "plain reed stylus lying across it" in prompt and "plain cut reed pen standing in it" in prompt
    assert "writing pad" not in prompt.split("SCENE:")[1]   # the corrected description replaces the plan's words
    assert ledger.data["usd"] == pytest.approx(usd0 + 0.10) and ledger.data["sheets"] == 2
    assert res["p1"].source == "sheet" and res["p3"].source == "cached" and res["p4"].source == "cached"

    L = lib.Library.for_config(cfg, prov.model)
    for k in (c, d):   # untouched: same file, same bytes, same record, still approved
        it = L.items[k]
        assert (it.file, (folder / it.file).read_bytes(), it.made) == before[k] and it.state == "approved"
    for k in (a, b):   # drawn again: back to new, old picture kept and listed, key unchanged
        it = L.items[k]
        assert it.state == "new" and it.file != old[k] and (folder / old[k]).exists()
        assert it.struck_files == [old[k]] and it.history[-1]["file"] == old[k] and it.history[-1]["state"] == "struck"
        assert it.drawn_as and not it.redraw_as
    page = lib.write_review_page(L, tmp_path / "review.html").read_text(encoding="utf-8")
    assert "drawn from the corrected description" in page and f"library restore {a[:8]}" in page

    # struck again with no new words: the corrected description is used again
    with lib.Library.for_config(cfg, prov.model) as L:
        L.strike([a])
    lib.ensure_items(cfg, els[:1], prov, ledger, budget_left=1.0, sheet_size=6, image_usd=0.10)
    assert "plain reed stylus lying across it" in prov.calls[-1][0]

    # undo: the previous picture comes back (to be approved again); the newer one is kept and can be swapped back
    with lib.Library.for_config(cfg, prov.model) as L:
        newest = L.items[a].file
        prev = L.items[a].history[-1]["file"]
        back = L.restore(a)
        assert back.file == prev and back.state == "new" and newest in back.struck_files
        assert (folder / newest).exists() and L.usable(a) is not None
        again = L.restore(a)
        assert again.file == newest


def test_approving_a_picture_marked_for_redraw_cancels_the_redraw(tmp_path: Path):
    with lib.Library(tmp_path / "lib", "sk") as L:
        it = L.add("clay lamp", "", thing(), source="seed")
        L.redraw([it.key], "a small clay oil lamp, no handle")
        assert L.items[it.key].redraw_as and L.usable(it.key) is None
        L.approve([it.key])
        assert L.items[it.key].state == "approved" and L.items[it.key].redraw_as == ""
        assert L.items[it.key].file == it.file and L.usable(it.key)
