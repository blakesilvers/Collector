"""Board plan (filling-board mode, work package 1): schema, validation to a fixed point, label attribution through
the spoken words around a label, readings, windows, cost and the call wrapper. No network and no spending: every
Claude call here goes to a stub."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from sermon_visuals import attribution
from sermon_visuals.config import load_config
from sermon_visuals.studio import board_plan as B
from sermon_visuals.studio.plan import Reading, Sentence, Word, sentences_from_words

HERE = Path(__file__).parent
FIX = HERE / "fixtures" / "board"
EXAMPLE = HERE.parent / "sermon_visuals" / "config.example.toml"

WORDS = [Word(**w) for w in json.loads((FIX / "words.json").read_text(encoding="utf-8"))]
SENTS = sentences_from_words(WORDS)
READINGS = [Reading(**r) for r in json.loads((FIX / "readings.json").read_text(encoding="utf-8"))]
SPANS = attribution.split_transcript((FIX / "transcript_excerpt.txt").read_text(encoding="utf-8"))
MOCK = json.loads((FIX / "mock_plan.json").read_text(encoding="utf-8"))
MOCK_WINDOW = B.Window(1, 48, 53)  # the mock's stretch, 261.0-297.8 s of about_christmas


def mock() -> dict:
    return copy.deepcopy(MOCK)


def board0(d: dict) -> dict:
    return d["boards"][0]


def el(d: dict, eid: str) -> dict:
    return next(e for e in board0(d)["elements"] if e["id"] == eid)


def resolve(d: dict, words=WORDS, spans=SPANS, settings=None, window=MOCK_WINDOW):
    p, drops = B.resolve_and_check([(window, B.BoardPlan.model_validate(d))], words, SENTS if words is WORDS else
                                   sentences_from_words(words), READINGS, spans, settings)
    return p, {d.id: d.reason for d in drops}


def kept(p: B.ResolvedPlan) -> list[str]:
    return [e.id for b in p.boards for e in b.elements]


# ---------- the approved mock as a machine-valid plan ----------

def test_mock_plan_keeps_all_sixteen_elements():
    p, drops = resolve(mock())
    assert drops == {}
    assert len(p.boards) == 1
    b = p.boards[0]
    assert (b.first, b.last) == (48, 53) and b.start == pytest.approx(261.87) and b.end == pytest.approx(297.29)
    assert [e.id for e in b.elements] == [f"w1.e{i}" for i in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16)]
    # every element lands on the same word as in the mock (out/timing.json word_s)
    mock_times = {"w1.e1": 263.87, "w1.e2": 267.27, "w1.e3": 268.11, "w1.e4": 269.49, "w1.e5": 270.03,
                  "w1.e6": 270.23, "w1.e7": 273.33, "w1.e8": 277.93, "w1.e9": 280.81, "w1.e10": 285.19,
                  "w1.e11": 288.11, "w1.e12": 288.65, "w1.e13": 291.57, "w1.e14": 294.57, "w1.e15": 295.97,
                  "w1.e16": 295.97}
    assert {e.id: e.anchor_time for e in b.elements} == pytest.approx(mock_times)
    kinds = [e.kind for e in b.elements]
    assert kinds.count("picture") == 7 and kinds.count("label") == 5
    assert sum(k in ("arrow", "bracket", "brace") for k in kinds) == 4
    # the labels show exactly the timed words, punctuation trimmed
    assert [e.text for e in b.elements if isinstance(e, B.LabelElement)] == ["in order", "Luke", "eyewitnesses", "120", "records"]
    from sermon_visuals.studio.render import PHRASE_MARKS
    assert B.PHRASE_MARKS == PHRASE_MARKS  # trimmed exactly as key phrases are
    # the structure of section T: claims, relations (2 stated, 2 implied), two patterns, the one puff, one underline
    assert len(b.claims) == 7 and all(c.main for c in b.claims)
    assert [(r.type, r.stated) for r in b.relations] == [("source", True), ("sequence", True), ("part_of", False), ("cause", False)]
    assert [p_.type for p_ in b.patterns] == ["source_flow", "list"]
    assert [e.id for e in b.elements if getattr(e, "puff", False)] == ["w1.e4"]
    assert [e.id for e in b.elements if getattr(e, "emphasis", False)] == ["w1.e11"]
    assert b.readings and b.last_reading_end == pytest.approx(281.91 + 0.6)
    assert [e.kind for e in b.elements if e.anchor_time >= 274.39 and e.anchor_time <= 282.51] == ["picture", "arrow"]
    assert {e.id: e.role for e in b.elements if e.role} == {"w1.e1": "to", "w1.e2": "item", "w1.e3": "item",
                                                           "w1.e4": "item", "w1.e8": "from"}
    claim_c4 = next(c for c in b.claims if c.id == "w1.c4")
    assert claim_c4.kind == "scripture"


def test_mock_plan_informational_numbers():
    p, _ = resolve(mock())
    (n,) = B.board_numbers(p)
    assert (n.main_claims_drawn, n.main_claims) == (7, 7)
    assert (n.showing_claim, n.showing_entity, n.showing_relation, n.aesthetic) == (10, 2, 4, 0)
    assert (n.links_stated, n.links_implied) == (2, 2)
    assert 0.5 < n.speech_covered <= 1.0
    text = B.format_numbers([n])
    assert "main claims drawn 7 of 7" in text and "aesthetic 0" in text


def test_resolved_plan_round_trips_through_json(tmp_path):
    p, _ = resolve(mock())
    path = tmp_path / "storyboard_board.json"
    B.save_plan(p, path)
    back = B.load_plan(path)
    assert B.plan_to_dict(back) == B.plan_to_dict(p)
    assert type(back.boards[0].elements[8]) is B.ConnectorElement
    assert not (tmp_path / "storyboard_board.json.partial").exists()


# ---------- labels: his words only, checked through the words around them (2.4) ----------

def test_eyewitnesses_label_passes_through_its_context_window():
    # On its own the word is in Luke 1:2, and is also his; the eight spoken words around it are found as his.
    assert attribution.whose("eyewitnesses", SPANS) == attribution.SCRIPTURE
    p, drops = resolve(mock())
    assert "w1.e10" in kept(p) and "w1.e10" not in drops


def test_records_label_passes_with_one_tidied_word_beside_it():
    # He says "a good set of records"; the edited transcript prints "a good set a records". No exact window of 5 to 8
    # spoken words containing "records" is in the transcript, so one word outside the label may differ.
    assert attribution.whose("so he had a good set of records", SPANS) is None
    p, drops = resolve(mock())
    assert "w1.e16" in kept(p)


def test_a_mishearing_inside_a_label_is_caught():
    words = [w.model_copy() for w in WORDS]
    words[711] = words[711].model_copy(update={"w": "eyewitness."})  # Whisper heard it wrong
    d = mock()
    el(d, "e10")["words"] = "eyewitness"
    el(d, "e10")["anchor"] = "eyewitness"
    p, drops = resolve(d, words=words)
    assert drops["w1.e10"] == attribution.REASONS[None]


def test_label_of_another_authors_words_is_dropped():
    spans = SPANS + [attribution.Span(attribution.OTHER_AUTHOR, "This is important when you sit down to read through Luke.", 99, 99)]
    p, drops = resolve(mock(), spans=spans)
    assert drops["w1.e7"] == attribution.REASONS[attribution.OTHER_AUTHOR]


def test_short_quotations_inside_his_prose_stay_his():
    # Pinned on purpose (design 2.4): a quotation under attribution.MIN_QUOTED_WORDS words inside his prose counts as
    # his, so a label inside it is shown. Changing that rule must be a deliberate change to this test.
    assert attribution.MIN_QUOTED_WORDS == 4
    spans = attribution.split_transcript("So here is a man who laid it all out, “in order”, he says, for all of us.")
    assert [s.kind for s in spans] == [attribution.SPEAKER]
    assert attribution.whose("in order", spans) == attribution.SPEAKER


def test_without_a_transcript_labels_are_checked_against_the_audio_only():
    p, drops = resolve(mock(), spans=None)
    assert drops == {} and any("audio only" in n for n in p.notes)


def test_label_rules():
    d = mock()
    el(d, "e5")["anchor"] = "set"  # not one of the label's own words: the anchor becomes its first word
    p, drops = resolve(d)
    assert next(e for e in p.boards[0].elements if e.id == "w1.e5").anchor_index == 671
    d = mock()
    el(d, "e5")["words"] = "collected them and set them in order"
    _, drops = resolve(d)
    assert "1 to 6" in drops["w1.e5"]
    d = mock()
    el(d, "e5")["words"] = "in good order"
    _, drops = resolve(d)
    assert drops["w1.e5"] == "not his words as heard in that sentence"
    d = mock()
    board0(d)["elements"].append({"id": "e17", "kind": "label", "shows": "c4", "sentence": 50, "anchor": "ministers",
                                  "words": "ministers of the word"})
    _, drops = resolve(d)
    assert "scripture reading" in drops["w1.e17"]
    d = mock()
    board0(d)["elements"].append({"id": "e17", "kind": "label", "shows": "c3", "sentence": 48, "anchor": "them",
                                  "nth": 2, "words": "in order"})
    _, drops = resolve(d)
    assert drops["w1.e17"] == "the same words are already on this board"
    d = mock()
    el(d, "e7")["emphasis"] = True
    p, _ = resolve(d)
    assert [e.id for e in p.boards[0].elements if getattr(e, "emphasis", False)] == ["w1.e7"]


# ---------- anchors, ids and references (2.3 steps 2, 3, 5) ----------

def test_anchor_rules():
    d = mock()
    el(d, "e2")["nth"] = 3  # said once: that one is used
    p, drops = resolve(d)
    assert drops == {} and next(e for e in p.boards[0].elements if e.id == "w1.e2").anchor_index == 665
    d = mock()
    el(d, "e2")["anchor"] = "carefully"
    p, drops = resolve(d)
    assert drops["w1.e2"] == "not heard in that sentence"
    assert "member w1.e2" in drops["w1.e6"]  # the bracket over the scrolls loses a member
    d = mock()
    el(d, "e1")["nth"] = 5  # "he" is said 3 times there
    p, drops = resolve(d)
    assert "not said 5 times" in drops["w1.e1"]
    assert "w1.e1" in drops["w1.e9"]  # the arrow to Luke goes with him
    label = next(e for e in p.boards[0].elements if e.id == "w1.e7")
    assert label.names == "" and any("now stands alone" in n for n in p.notes)  # his name stays, as a free label
    d = mock()
    el(d, "e3")["sentence"] = 30
    _, drops = resolve(d)
    assert drops["w1.e3"] == "its sentence is not in this part of the program"


def test_duplicate_ids_that_are_referenced_are_dropped():
    d = mock()
    el(d, "e3")["id"] = "e2"
    p, drops = resolve(d)
    assert "used twice" in drops["w1.e2"] and "w1.e2" in kept(p)  # the first e2 stays
    assert "w1.e6" in drops  # the bracket named e3, which is gone


def test_reference_rules():
    d = mock()
    el(d, "e13")["anchor"] = "were"  # the brace would land before the crowd it gathers is drawn
    _, drops = resolve(d)
    assert "not drawn yet" in drops["w1.e13"]
    d = mock()
    el(d, "e14")["source"] = "e13"
    _, drops = resolve(d)
    assert "is a brace" in drops["w1.e14"]
    d = mock()
    el(d, "e6")["spans"] = ["e2"]
    _, drops = resolve(d)
    assert "gathers 2 to" in drops["w1.e6"]
    d = mock()
    el(d, "e9")["source"], el(d, "e9")["target"] = "e1", "e8"  # backwards against r1 (eyewitnesses to Luke)
    _, drops = resolve(d)
    assert "in his direction" in drops["w1.e9"]
    d = mock()
    el(d, "e14")["target"] = "e14"
    _, drops = resolve(d)
    assert "itself" in drops["w1.e14"]


def test_two_items_on_one_word_only_for_a_label_and_its_picture():
    d = mock()
    board0(d)["elements"].append({"id": "e17", "kind": "picture", "shows": "aesthetic", "sentence": 48,
                                  "anchor": "collected", "subject": "clay oil lamp", "drawing": "A small clay oil lamp."})
    _, drops = resolve(d)
    assert "same word" in drops["w1.e17"]


def test_too_many_items_landing_at_once_drops_the_lowest_priority():
    d = mock()
    for i, (anchor, nth) in enumerate((("them", 1), ("and", 1)), start=17):
        board0(d)["elements"].append({"id": f"e{i}", "kind": "picture", "shows": "aesthetic", "sentence": 48,
                                      "anchor": anchor, "nth": nth, "subject": "clay oil lamp",
                                      "drawing": "A small clay oil lamp."})
    p, drops = resolve(d, settings=B.BoardSettings(max_pictures=10))
    assert list(drops) == ["w1.e18"] and "too many items" in drops["w1.e18"]


# ---------- pictures: content limits, decoration welcome (2.3 steps 6, 10) ----------

def test_aesthetic_pictures_are_kept():
    d = mock()
    board0(d)["elements"].append({"id": "e17", "kind": "picture", "shows": "aesthetic", "sentence": 49,
                                  "anchor": "sit", "subject": "clay oil lamp", "drawing": "A small clay oil lamp."})
    board0(d)["elements"].append({"id": "e18", "kind": "picture", "shows": "aesthetic", "sentence": 49,
                                  "anchor": "important", "subject": "fig tree", "drawing": "A small fig tree."})
    p, drops = resolve(d, settings=B.BoardSettings(max_pictures=10))
    assert drops == {} and {"w1.e17", "w1.e18"} <= set(kept(p))
    (n,) = B.board_numbers(p)
    assert n.aesthetic == 2


@pytest.mark.parametrize("subject, drawing, word", [
    ("Jesus as a child", "A small child.", "Jesus"),
    ("man praying", "A man looking up to God.", "God"),
    ("small christmas tree", "A decorated tree.", "christmas"),
    ("wreath on a door", "A round wreath.", "wreath"),
    ("old chapel", "A small stone chapel.", "chapel"),
    ("hill with the cross", "A bare hill with the cross on top.", "the cross"),
])
def test_forbidden_pictures_are_dropped_even_when_aesthetic(subject, drawing, word):
    d = mock()
    board0(d)["elements"].append({"id": "e17", "kind": "picture", "shows": "aesthetic", "sentence": 49,
                                  "anchor": "sit", "subject": subject, "drawing": drawing})
    _, drops = resolve(d)
    assert word.lower() in drops["w1.e17"].lower()


def test_config_avoid_list_drops_a_picture():
    d = mock()
    board0(d)["elements"].append({"id": "e17", "kind": "picture", "shows": "aesthetic", "sentence": 49,
                                  "anchor": "sit", "subject": "two camels", "drawing": "Two camels resting."})
    _, drops = resolve(d, settings=B.BoardSettings(avoid=("camels",)))
    assert "avoid" in drops["w1.e17"]


def test_picture_with_no_subject_is_dropped():
    d = mock()
    el(d, "e15")["subject"] = " "
    _, drops = resolve(d)
    assert drops["w1.e15"] == "a picture needs a subject"
    assert "w1.e14" in drops  # the arrow into it


def test_puff_rules_never_drop_a_picture():
    d = mock()
    el(d, "e2")["puff"] = True  # the first puff on the board wins; the mock's puff (e4) is drawn on instead
    p, drops = resolve(d)
    assert drops == {}
    assert [e.id for e in p.boards[0].elements if getattr(e, "puff", False)] == ["w1.e2"]
    assert any("only one puff per board" in n for n in p.notes)
    d = mock()
    el(d, "e1")["puff"] = True  # a person, and the board's first item
    el(d, "e4")["puff"] = False
    p, _ = resolve(d)
    assert not any(getattr(e, "puff", False) for e in p.boards[0].elements)
    d = mock()
    board0(d)["elements"].append({"id": "e17", "kind": "picture", "shows": "aesthetic", "sentence": 51,
                                  "anchor": "So", "subject": "clay jar", "drawing": "A clay jar.", "puff": True})
    el(d, "e4")["puff"] = False
    p, _ = resolve(d)
    assert any("near a scripture reading" in n for n in p.notes)


# ---------- structure: entities, claims, relations, links (2.3 step 10, 2.6) ----------

def test_claim_whose_words_are_not_found_cascades_to_a_fixed_point():
    # c5's words are wrong -> c5 dropped -> its label e10 dropped -> the eyewitness group e8 no longer stands for the
    # eyewitnesses -> the arrow e9 and the brace e13 that need it are dropped. Three levels, one pass of the closure.
    d = mock()
    next(c for c in board0(d)["claims"] if c["id"] == "c5")["words"] = "he took his works from witnesses"
    p, drops = resolve(d)
    assert drops["w1.c5"] == "his words for it were not found in that sentence"
    assert "w1.c5" in drops["w1.e10"] and "dropped" in drops["w1.e10"]
    assert "do not show the two sides of w1.r1" in drops["w1.e9"]
    assert "not about anything named" in drops["w1.e13"]
    assert len(kept(p)) == 13
    assert next(e for e in p.boards[0].elements if e.id == "w1.e8").role == ""  # no longer in the source flow


def test_relation_rules():
    d = mock()
    next(r for r in board0(d)["relations"] if r["id"] == "r3")["words"] = "most of them saw it"
    _, drops = resolve(d)
    assert "not found" in drops["w1.r3"] and "w1.r3" in drops["w1.e13"]
    d = mock()
    next(r for r in board0(d)["relations"] if r["id"] == "r4")["words"] = "he had a good set of records"
    _, drops = resolve(d)
    assert "no linking word for a cause link" in drops["w1.r4"] and "w1.e14" in drops
    d = mock()  # a scripture claim may join another claim only as source, sequence or contrast
    board0(d)["relations"].append({"id": "r5", "type": "cause", "source": "c4", "target": "c5", "stated": False,
                                   "sentence": 51, "words": "So, he got his works"})
    _, drops = resolve(d)
    assert "scripture claim" in drops["w1.r5"]
    d = mock()
    board0(d)["relations"].append({"id": "r5", "type": "source", "source": "c4", "target": "c5", "stated": False,
                                   "sentence": 51, "words": "he got his works from eyewitnesses"})
    _, drops = resolve(d)
    assert "w1.r5" not in drops
    d = mock()
    board0(d)["relations"].append({"id": "r5", "type": "source", "source": "n2", "target": "n2", "stated": True,
                                   "sentence": 51, "words": "got his works from"})
    _, drops = resolve(d)
    assert "itself" in drops["w1.r5"]


def test_connectors_are_never_aesthetic():
    d = mock()
    el(d, "e14")["shows"] = "aesthetic"
    _, drops = resolve(d)
    assert "never decoration" in drops["w1.e14"]


def test_element_showing_a_dropped_entity_is_dropped_not_made_aesthetic():
    d = mock()
    next(n for n in board0(d)["entities"] if n["id"] == "n4")["words"] = "scrolls"
    _, drops = resolve(d)
    assert "w1.n4" in drops and "w1.n4" in drops["w1.e16"]


def test_pattern_without_its_relation_falls_back_to_free_layout():
    d = mock()
    board0(d)["patterns"][0]["relations"] = []
    p, drops = resolve(d)
    assert "source relation between every pair" in drops["pattern source_flow"]
    assert "free layout" in drops["pattern source_flow"]
    b = p.boards[0]
    assert [x.type for x in b.patterns] == ["list"] and len(b.elements) == 16  # no picture lost
    assert next(e for e in b.elements if e.id == "w1.e8").role == ""


def test_density_limits_drop_by_priority_and_cascade():
    p, drops = resolve(mock(), settings=B.BoardSettings(max_elements=14))
    assert set(drops) == {"w1.e5", "w1.e14"}  # the free label first, then the latest connector
    p, drops = resolve(mock(), settings=B.BoardSettings(max_pictures=6))
    assert "more than 6 pictures" in drops["w1.e15"]  # the latest picture
    assert "w1.e15" in drops["w1.e14"]  # the arrow into it goes too (closure after a density drop)
    assert next(e for e in p.boards[0].elements if e.id == "w1.e16").names == ""


# ---------- synthetic stretches for the rules the mock does not exercise ----------

def synth(*sentences: str, step: float = 0.4, gap: float = 1.0) -> tuple[list[Word], list[Sentence]]:
    words, t = [], 0.0
    for s in sentences:
        for tok in s.split():
            words.append(Word(w=tok, s=round(t, 3), e=round(t + step * 0.9, 3)))
            t += step
        t += gap
    return words, sentences_from_words(words)


def run_synth(words, sents, boards, readings=(), spans=None, settings=B.BoardSettings(min_board_seconds=0), chapters=()):
    d = {"title": "t", "chapters": list(chapters), "boards": boards}
    p, drops = B.resolve_and_check(B.BoardPlan.model_validate(d), words, sents, list(readings), spans, settings)
    return p, {x.id: x.reason for x in drops}


def board(first, last, entities=(), claims=(), relations=(), patterns=(), elements=()):
    return {"first": first, "last": last, "entities": list(entities), "claims": list(claims),
            "relations": list(relations), "patterns": list(patterns), "elements": list(elements)}


STRIKE_TEXT = ("He was born in a small house.", "It was not in a palace at all.", "Not all the witnesses were absent.")


def test_strike_needs_a_denied_thing_named_after_the_negation():
    words, sents = synth(*STRIKE_TEXT)
    ents = [{"id": "n1", "sentence": 1, "words": "a palace", "kind": "place"},
            {"id": "n2", "sentence": 2, "words": "the witnesses", "kind": "group"},
            {"id": "n3", "sentence": 0, "words": "a small house", "kind": "place"}]
    claims = [{"id": "c1", "sentence": 1, "words": "It was not in a palace", "gist": "", "kind": "negation", "main": True},
              {"id": "c2", "sentence": 2, "words": "Not all the witnesses were absent", "gist": "", "kind": "negation", "main": True},
              {"id": "c3", "sentence": 0, "words": "born in a small house", "gist": "", "kind": "event", "main": True}]
    els = [{"id": "e1", "kind": "picture", "shows": "n3", "sentence": 0, "anchor": "house", "subject": "small house"},
           {"id": "e2", "kind": "picture", "shows": "n1", "sentence": 1, "anchor": "palace", "subject": "palace"},
           {"id": "e3", "kind": "strike", "shows": "c1", "sentence": 1, "anchor": "all", "strikes": "e2"},
           {"id": "e4", "kind": "picture", "shows": "n2", "sentence": 2, "anchor": "witnesses", "subject": "three people"},
           {"id": "e5", "kind": "strike", "shows": "c2", "sentence": 2, "anchor": "absent", "strikes": "e4"},
           {"id": "e6", "kind": "strike", "shows": "c3", "sentence": 2, "anchor": "were", "strikes": "e1"}]
    p, drops = run_synth(words, sents, [board(0, 2, ents, claims, (), (), els)])
    assert "w1.e3" in kept(p)
    assert "negates a quantity" in drops["w1.e5"]
    assert 'kind "negation"' in drops["w1.e6"]


def test_strike_only_on_the_thing_his_negation_denies():
    """"while he was not an eyewitness of all the events": he denies being an eyewitness, not the events. A strike
    on the eyewitness is allowed; a strike on "the events" (6 words after "not", with a noun and "of" between) is
    dropped."""
    words, sents = synth("While he was not an eyewitness of all the events he wrote it down.", step=0.7)
    ents = [{"id": "n1", "sentence": 0, "words": "an eyewitness", "kind": "person"},
            {"id": "n2", "sentence": 0, "words": "the events", "kind": "object"}]
    claims = [{"id": "c1", "sentence": 0, "words": "he was not an eyewitness of all the events", "gist": "",
               "kind": "negation", "main": True}]
    els = [{"id": "e1", "kind": "picture", "shows": "n1", "sentence": 0, "anchor": "eyewitness", "subject": "a man"},
           {"id": "e2", "kind": "strike", "shows": "c1", "sentence": 0, "anchor": "of", "strikes": "e1"},
           {"id": "e3", "kind": "picture", "shows": "n2", "sentence": 0, "anchor": "events", "subject": "a busy street"},
           {"id": "e4", "kind": "strike", "shows": "c1", "sentence": 0, "anchor": "wrote", "strikes": "e3"}]
    p, drops = run_synth(words, sents, [board(0, 0, ents, claims, (), (), els)])
    assert "w1.e2" in kept(p) and "w1.e3" in kept(p)
    assert "w1.e4" not in kept(p) and "not clearly what he denies" in drops["w1.e4"]


def test_counter_rules():
    words, sents = synth("There were three jars on the shelf.", "And there were 120 people.")
    ents = [{"id": "n1", "sentence": 0, "words": "three jars", "kind": "object"},
            {"id": "n2", "sentence": 1, "words": "120 people", "kind": "group"}]
    claims = [{"id": "c1", "sentence": 0, "words": "There were three jars on the shelf", "gist": "", "kind": "count", "main": True}]
    els = [{"id": "e1", "kind": "counter", "shows": "c1", "sentence": 0, "anchor": "three", "count": 3, "counts": "e2"},
           {"id": "e2", "kind": "picture", "shows": "n1", "sentence": 0, "anchor": "jars", "subject": "clay jar"},
           {"id": "e3", "kind": "counter", "shows": "c1", "sentence": 0, "anchor": "shelf", "count": 3, "counts": "e2"},
           {"id": "e4", "kind": "counter", "shows": "n2", "sentence": 1, "anchor": "120", "count": 120, "counts": "e2"}]
    p, drops = run_synth(words, sents, [board(0, 1, ents, claims, (), (), els)])
    assert "w1.e1" in kept(p)  # the jars picture is still being drawn as he says "three"
    assert "not the number 3" in drops["w1.e3"]
    assert "2 to 12" in drops["w1.e4"]


def test_definition_must_be_stated():
    words, sents = synth("The word gospel means good news.", "That is what he told them.")
    ents = [{"id": "n1", "sentence": 0, "words": "gospel", "kind": "object"},
            {"id": "n2", "sentence": 0, "words": "good news", "kind": "object"}]
    for stated, ok in ((True, True), (False, False)):
        rel = {"id": "r1", "type": "definition", "source": "n1", "target": "n2", "stated": stated, "sentence": 0,
               "words": "The word gospel means good news"}
        p, drops = run_synth(words, sents, [board(0, 1, ents, (), [rel])])
        assert ("w1.r1" not in drops) is ok
        if not ok:
            assert "must be stated" in drops["w1.r1"]


def test_back_to_back_sequence_needs_no_linking_word():
    words, sents = synth("He wrote it down and read it aloud to them.")
    claims = [{"id": "c1", "sentence": 0, "words": "He wrote it down", "gist": "", "kind": "event", "main": True},
              {"id": "c2", "sentence": 0, "words": "read it aloud to them", "gist": "", "kind": "event", "main": True}]
    fwd = {"id": "r1", "type": "sequence", "source": "c1", "target": "c2", "stated": True, "sentence": 0,
           "words": "wrote it down and read it"}
    back = dict(fwd, id="r2", source="c2", target="c1")
    _, drops = run_synth(words, sents, [board(0, 0, (), claims, [fwd, back])])
    assert "w1.r1" not in drops and "no linking word" in drops["w1.r2"]


# ---------- boards (2.3 step 1) ----------

LONG = " ".join(["word"] * 20)


def test_board_repair():
    # 12 sentences of 21 words (about 9 s each); a reading at sentences 4-5; a chapter starting at 8
    words, sents = synth(*[f"{LONG} s{i}." for i in range(12)], gap=0.5)
    readings = [Reading(first=4, last=5, reference="Luke 1:1", version="", text="x")]
    specs = [board(0, 4), board(9, 9), board(10, 11)]  # ends inside the reading; 9 is a stub; a chapter starts at 8
    p, _ = run_synth(words, sents, specs, readings, settings=B.BoardSettings(min_board_seconds=15),
                     chapters=[{"first": 8, "title": "Next"}])
    ranges = [(b.first, b.last) for b in p.boards]
    assert ranges[0] == (0, 5)  # moved to the reading's end
    assert all(not (4 < b.first <= 5) for b in p.boards)  # no board starts inside the reading
    assert any(b.first == 8 for b in p.boards)  # the chapter start begins a board
    assert all(b.end - b.start >= 15 for b in p.boards)
    assert [(a.last + 1) for a in p.boards[:-1]] == [b.first for b in p.boards[1:]]  # contiguous
    assert p.boards[-1].last == 11
    # one long board is split near its middle, outside a reading
    p, _ = run_synth(words, sents, [board(0, 11)], readings, settings=B.BoardSettings(max_board_seconds=60))
    assert len(p.boards) >= 2 and all(b.end - b.start <= 60 or b.first == b.last for b in p.boards)
    assert all(not (4 < b.first <= 5) for b in p.boards)


# ---------- windows and their merge ----------

def long_program(minutes: float, every: int = 40) -> tuple[list[Sentence], list[Reading]]:
    sents, t, i = [], 0.0, 0
    while t < minutes * 60:
        dur = 6.0 + (i % 5)
        pause = 0.3 + (1.7 if i % 9 == 4 else 0.0)
        sents.append(Sentence(id=i, first=i * 10, last=i * 10 + 9, s=t, e=t + dur, text=f"s{i}"))
        t += dur + pause
        i += 1
    readings = [Reading(first=k, last=k + 3, reference="Ps 1", version="", text="x") for k in range(5, i - 4, every)]
    return sents, readings


def test_windows_never_cut_a_reading_and_cover_everything():
    for minutes in (5, 28):
        sents, readings = long_program(minutes)
        ws = B.plan_windows(sents, readings)
        assert ws[0].first == 0 and ws[-1].last == sents[-1].id
        assert [w.last + 1 for w in ws[:-1]] == [w.first for w in ws[1:]]
        for w in ws:
            assert not any(r.first < w.first <= r.last for r in readings)
        if minutes == 5:
            assert len(ws) == 1
        else:
            assert 4 <= len(ws) <= 6
    sents, readings = long_program(28)
    plain = B.plan_windows(sents, readings)
    ideal = sents[-1].e * 3 / len(plain)  # the third cut aims here
    chapter = next(s.id for s in sents if s.s > ideal - 40)
    assert all(w.first != chapter for w in plain)
    ws = B.plan_windows(sents, readings, chapters=(chapter,))
    assert any(w.first == chapter for w in ws)  # a chapter start near a cut is the cut


def test_split_window_for_a_cut_off_reply():
    sents, readings = long_program(10)
    w = B.Window(2, 10, 60)
    a, b = B.split_window(w, sents, readings)
    assert (a.tag, b.tag) == ("w2a", "w2b") and a.first == 10 and b.last == 60 and a.last + 1 == b.first
    assert not any(r.first < b.first <= r.last for r in readings)
    assert B.split_window(a, sents, readings) is None  # never more than one split


def two_windows():
    words, sents = synth(*[f"{LONG} part one {i}." for i in range(4)], *[f"{LONG} part two {i}." for i in range(4)])
    wa, wb = B.Window(1, 0, 3), B.Window(2, 4, 7)

    def plan_for(first, last, anchor_word, extra=False):
        els = [{"id": "e1", "kind": "picture", "shows": "aesthetic", "sentence": first, "anchor": anchor_word,
                "subject": "clay jar"}]
        if extra:
            els.append({"id": "e2", "kind": "picture", "shows": "aesthetic", "sentence": last, "anchor": "two",
                        "subject": "stone"})
        return B.BoardPlan(title="t", chapters=[], boards=[B.BoardSpec(**board(first, last, elements=els))])
    return words, sents, wa, wb, plan_for


def test_ids_stay_the_same_when_one_window_is_replanned():
    words, sents, wa, wb, plan_for = two_windows()
    pairs = [(wa, plan_for(0, 3, "one")), (wb, plan_for(4, 7, "two"))]
    p1, _ = B.resolve_and_check(pairs, words, sents, [], None)
    pairs2 = B.replace_window(pairs, 2, [(wb, plan_for(4, 7, "two", extra=True))])
    p2, _ = B.resolve_and_check(pairs2, words, sents, [], None)
    one = lambda p: [B.plan_to_dict(p)["boards"][i] for i, b in enumerate(p.boards) if b.window == "w1"]  # noqa: E731
    assert one(p1) == one(p2)
    assert [e.id for b in p2.boards for e in b.elements] == ["w1.e1", "w2.e1", "w2.e2"]
    assert all(b.window in ("w1", "w2") for b in p2.boards)


def test_items_planned_outside_their_window_are_dropped():
    words, sents, wa, wb, plan_for = two_windows()
    stray = plan_for(0, 3, "one")
    stray.boards[0].elements[0].sentence = 5
    _, drops = B.resolve_and_check([(wa, stray)], words, sents, [], None)
    assert {d.id: d.reason for d in drops}["w1.e1"] == "its sentence is not in this part of the program"


def test_plan_is_re_resolved_when_word_timings_change():
    p, _ = resolve(mock())
    s = B.BoardSettings()
    assert not B.needs_resolve(p, WORDS, READINGS, s)
    words = [w.model_copy() for w in WORDS]
    words[654] = words[654].model_copy(update={"s": 263.80})
    assert B.needs_resolve(p, words, READINGS, s)
    again, drops = B.resolve_and_check(p, words, SENTS, READINGS, SPANS, s)
    assert drops == []
    assert next(e for e in again.boards[0].elements if e.id == "w1.e1").anchor_time == pytest.approx(263.80)
    assert again.inputs == B.input_hashes(words, READINGS, s)


# ---------- layout requests ----------

def test_apply_change_drop_and_split():
    p, _ = resolve(mock())
    after = B.apply_change(p, B.ChangeRequest("drop", "w1.b1", "w1.e12"))
    ids = [e.id for e in after.boards[0].elements]
    assert "w1.e12" not in ids and "w1.e13" not in ids and "w1.e14" not in ids  # the brace and arrow that need it
    assert next(e for e in after.boards[0].elements if e.id == "w1.e11").names == ""
    assert "w1.e12" in kept(p)  # the input plan is unchanged
    # layout's own request shape (kind / before / drops) is read too
    after = B.apply_change(p, SimpleNamespace(board="w1.b1", kind="drop", before="", drops=["w1.e5", "w1.e6"], reason="full"))
    assert {"w1.e5", "w1.e6"}.isdisjoint(e.id for e in after.boards[0].elements)
    # split before the crowd: 261.9-286.8 s and 287.5-297.3 s; the second part is under 15 s, so it is not split
    after = B.apply_change(p, B.ChangeRequest("split", "w1.b1", "w1.e12"))
    assert len(after.boards) == 1 and "w1.e12" not in kept(after)
    # with a lower minimum it splits; the arrow across the parts (eyewitnesses -> Luke stays; brace across goes)
    after = B.apply_change(p, B.ChangeRequest("split", "w1.b1", "w1.e12"), WORDS, B.BoardSettings(min_board_seconds=5))
    parts = B.parts_of(after, "w1.b1")
    assert [b.id for b in parts] == ["w1.b1.1", "w1.b1.2"] and (parts[0].last, parts[1].first) == (51, 52)
    assert "w1.e13" not in kept(after)  # the brace gathered an item from each part
    assert {"w1.e11", "w1.e12", "w1.e14", "w1.e15", "w1.e16"} <= {e.id for e in parts[1].elements}
    assert parts[0].readings and not parts[1].readings


# ---------- the reading timeline (2.5) ----------

def test_readings_are_carried_over_from_a_level_storyboard(tmp_path):
    from sermon_visuals.studio.plan import Storyboard
    assert B.fix_readings(tmp_path, SENTS) == (None, "")
    sb = Storyboard(title="t", chapters=[], beats=[], readings=READINGS)
    (tmp_path / "storyboard_L3.json").write_text(sb.model_dump_json(), encoding="utf-8")
    readings, src = B.fix_readings(tmp_path, SENTS)
    assert src == "storyboard_L3.json" and readings == READINGS and (tmp_path / "readings.json").exists()
    edited = [r.model_copy(update={"reference": "Luke 1:2 (edited)"}) if r.first == 50 else r for r in READINGS]
    B.save_readings(edited, tmp_path / "readings.json")
    readings, src = B.fix_readings(tmp_path, SENTS)
    assert src == "readings.json" and readings[2].reference == "Luke 1:2 (edited)"  # a person's edit wins


def test_scripture_heard_outside_any_reading_is_reported():
    assert B.unlisted_scripture(READINGS, WORDS, SENTS, SPANS) == []
    found = B.unlisted_scripture([r for r in READINGS if r.first != 50], WORDS, SENTS, SPANS)
    assert found and found[0][0] == pytest.approx(276.39) and "eyewitnesses" in found[0][2]


# ---------- prompt, cost and the call wrapper (stubs only: nothing is sent, nothing is spent) ----------

@pytest.fixture
def cfg(tmp_path: Path):
    text = re.sub(r'^provider = "gemini"         # gemini.*$', 'provider = "none"', EXAMPLE.read_text(encoding="utf-8"),
                  count=1, flags=re.M)
    (tmp_path / "config.toml").write_text(text, encoding="utf-8")
    (tmp_path / "programs").mkdir()
    (tmp_path / "assets").mkdir()
    return load_config(tmp_path / "config.toml")


def test_system_prompt_states_the_owner_rulings():
    s = " ".join(B.SYSTEM_BOARD.split())
    for needle in ("aesthetic", "never depict Jesus or God", "only his exact words", "linking word",
                   "Scripture readings are listed for you and are fixed", "no writing, letters or numbers in a picture", "When unsure, leave the link out"):
        assert needle.lower() in s.lower(), needle


def test_request_and_ceiling_for_five_minutes(cfg, capsys):
    ctx = B.WindowContext(sentences=SENTS, reference="", previous=None)
    (w,) = B.plan_windows(SENTS, READINGS)
    shared, mine = B.board_request(cfg, w, ctx, READINGS, [("scroll_tied", "rolled scroll tied with cord")])
    assert "[48] (261.9-270.5s) He seems to imply" in shared and "scroll_tied: rolled scroll" in shared
    assert "sentences 0 to 54" in mine and "[50-50]" in mine and "Luke 1:2" in mine
    assert "depict_christ: false" in shared
    most = B.board_plan_ceiling(cfg, w, ctx, READINGS, [])
    expected_out = B.MAX_TOKENS * cfg.studio.claude_output_usd_per_mtok / 1e6
    assert expected_out < most < expected_out + 0.5
    allow = B.board_plan_ceiling(cfg, w, ctx, READINGS, [], reference_known=False)
    assert allow > most
    est = B.board_plan_estimate(cfg.studio, 300)
    assert 0.3 <= est <= 1.0
    print(f"\n5-minute board plan: estimate ${est:.2f}, ceiling ${most:.2f} (${allow:.2f} before the transcript is read)")


class FakeStream:
    def __init__(self, message=None, fail=None):
        self.message, self.fail = message, fail

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get_final_message(self):
        if self.fail:
            raise self.fail
        return self.message


class FakeClaude:
    def __init__(self, *messages):
        self.queue = list(messages)
        self.calls: list[dict] = []
        outer = self

        class Messages:
            def stream(self, **kwargs):
                outer.calls.append(kwargs)
                return FakeStream(outer.queue.pop(0))

        self.messages = Messages()


def reply(plan: B.BoardPlan | None = None, stop="end_turn", usage=None):
    return SimpleNamespace(stop_reason=stop, parsed_output=plan, usage=usage,
                           content=[SimpleNamespace(type="text", text=plan.model_dump_json() if plan else "")])


USAGE = SimpleNamespace(input_tokens=20_000, output_tokens=10_000, cache_creation_input_tokens=0, cache_read_input_tokens=0)


def test_make_board_plan_streams_the_flat_schema_with_cached_blocks(cfg):
    bp = B.BoardPlan.model_validate(mock())
    client = FakeClaude(reply(bp, usage=USAGE))
    ctx = B.WindowContext(sentences=SENTS)
    got, usd = B.make_board_plan(cfg, MOCK_WINDOW, ctx, READINGS, [], client=client)
    assert got == bp and usd == pytest.approx((20_000 * 4.0 + 10_000 * 20.0) / 1e6)
    kw = client.calls[0]
    assert "output_format" not in kw and "format" not in kw["output_config"] and kw["max_tokens"] == B.MAX_TOKENS
    assert kw["system"][0]["text"] == B.SYSTEM_BOARD_JSON and kw["system"][0]["cache_control"]["type"] == "ephemeral"
    assert kw["system"][0]["text"].startswith(B.SYSTEM_BOARD)
    blocks = kw["messages"][0]["content"]
    assert blocks[0]["cache_control"]["type"] == "ephemeral" and "cache_control" not in blocks[1]


def test_a_new_client_is_made_with_no_retries(cfg, monkeypatch):
    import anthropic
    made = {}

    def fake(**kwargs):
        made.update(kwargs)
        return FakeClaude(reply(B.BoardPlan.model_validate(mock()), usage=USAGE))

    monkeypatch.setattr(anthropic, "Anthropic", fake)
    B.make_board_plan(cfg, MOCK_WINDOW, B.WindowContext(sentences=SENTS), READINGS, [])
    assert made == {"max_retries": 0}


def test_plain_failures(cfg):
    ctx = B.WindowContext(sentences=SENTS)
    for stop, words in (("max_tokens", "cut off"), ("refusal", "declined")):
        with pytest.raises(B.BoardPlanFailed) as info:
            B.make_board_plan(cfg, MOCK_WINDOW, ctx, READINGS, [], client=FakeClaude(reply(None, stop=stop)))
        assert words in str(info.value) and info.value.charged and info.value.cut_off == (stop == "max_tokens")
        assert "storyboard" not in str(info.value)
    half = SimpleNamespace(stop_reason="end_turn", parsed_output=None, usage=USAGE,
                           content=[SimpleNamespace(type="text", text='{"title": "hal')])
    with pytest.raises(B.BoardPlanFailed) as info:
        B.make_board_plan(cfg, MOCK_WINDOW, ctx, READINGS, [], client=FakeClaude(half))
    assert info.value.charged and info.value.usd is not None and "Traceback" not in str(info.value)


def test_call_window_records_spend_and_respects_the_budget(cfg, tmp_path):
    from sermon_visuals.studio.assets import Ledger
    ctx = B.WindowContext(sentences=SENTS)
    bp = B.BoardPlan.model_validate(mock())
    ledger = Ledger(tmp_path / "spend.json")
    got, spent = B.call_window(cfg, MOCK_WINDOW, ctx, READINGS, [], ledger, 10.0, client=FakeClaude(reply(bp, usage=USAGE)))
    assert got == [(MOCK_WINDOW, bp)] and spent == pytest.approx(0.28) and ledger.data["usd"] == pytest.approx(0.28)
    # unknown cost: the most it could have been is counted
    most = B.board_plan_ceiling(cfg, MOCK_WINDOW, ctx, READINGS, [])
    _, spent = B.call_window(cfg, MOCK_WINDOW, ctx, READINGS, [], ledger, 10.0, client=FakeClaude(reply(bp)))
    assert spent == pytest.approx(most, abs=1e-4)
    # over the budget: refused before any call, nothing recorded
    client = FakeClaude()
    before = ledger.data["usd"]
    with pytest.raises(B.BoardPlanFailed) as info:
        B.call_window(cfg, MOCK_WINDOW, ctx, READINGS, [], ledger, most - 0.01, client=client)
    assert not info.value.charged and client.calls == [] and ledger.data["usd"] == before


def test_call_window_splits_a_cut_off_window_once_after_asking(cfg, tmp_path):
    from sermon_visuals.studio.assets import Ledger
    ctx = B.WindowContext(sentences=SENTS)
    window = B.Window(1, 0, 54)
    halves = B.split_window(window, SENTS, READINGS)
    plan_a = B.BoardPlan(title="a", chapters=[], boards=[])
    plan_b = B.BoardPlan(title="b", chapters=[], boards=[])
    cut = reply(None, stop="max_tokens", usage=USAGE)
    ledger = Ledger(tmp_path / "spend.json")
    asked: list[str] = []
    client = FakeClaude(cut, reply(plan_a, usage=USAGE), reply(plan_b, usage=USAGE))
    got, spent = B.call_window(cfg, window, ctx, READINGS, [], ledger, 20.0, client=client,
                               confirm=lambda q: asked.append(q) or "y")
    assert [w for w, _ in got] == list(halves) and len(client.calls) == 3 and len(asked) == 1
    assert ledger.data["storyboards"] == 3 and spent == pytest.approx(3 * 0.28)
    # declined, or no way to ask: the cut-off is raised and only the first call is counted
    ledger2 = Ledger(tmp_path / "spend2.json")
    with pytest.raises(B.BoardPlanFailed):
        B.call_window(cfg, window, ctx, READINGS, [], ledger2, 20.0, client=FakeClaude(cut), confirm=lambda q: "n")
    assert ledger2.data["storyboards"] == 1


def test_readings_call_and_its_ceiling(cfg):
    got = B.ReadingsReply(readings=READINGS + [Reading(first=60, last=70, reference="X 1:1", version="", text="y")])
    client = FakeClaude(reply(got, usage=USAGE))
    readings, usd = B.make_readings(cfg, SENTS, "", client=client)
    assert readings == READINGS  # out-of-range reading cleaned away
    assert client.calls[0]["output_format"] is B.ReadingsReply
    assert B.readings_ceiling(cfg, SENTS, "") < B.board_plan_ceiling(cfg, MOCK_WINDOW, B.WindowContext(sentences=SENTS), READINGS, [])
    assert 0 < B.readings_estimate(cfg.studio, 1800) <= 0.2


# ---------- reply format: schemas against a budget, and the plain-JSON check ----------

def _schema_shape(schema) -> dict:
    """Size, optional properties, union branches and enums of a JSON schema, counted the way the API's documented
    structured-output limits count them (an optional property is one not listed in `required`)."""
    out = {"bytes": len(json.dumps(schema, separators=(",", ":"))), "optional": 0, "unions": 0, "enums": 0}

    def walk(n):
        if isinstance(n, dict):
            if isinstance(n.get("properties"), dict):
                req = set(n.get("required", []))
                out["optional"] += sum(1 for k in n["properties"] if k not in req)
            if "anyOf" in n or "oneOf" in n or isinstance(n.get("type"), list):
                out["unions"] += 1
            out["enums"] += "enum" in n
            for v in n.values():
                walk(v)
        elif isinstance(n, list):
            for v in n:
                walk(v)

    walk(schema)
    return out


# The board plan's schema travels in the system prompt (cached), not as a strict output format: as a strict format
# the API refused it ("The compiled grammar is too large"), both as BoardPlan (7,815 bytes, 18 optional properties)
# and with every property required. Its budget keeps the prompt from quietly growing. (18 -> 19 optional on purpose:
# a claim's `about`, the entity it is said of, so a label quoting it can sit with that picture.)
BOARD_SCHEMA_BUDGET = {"bytes": 8000, "optional": 19, "unions": 0, "enums": 6}
# The readings call is still a strict structured output; its grammar must stay small.
READINGS_SCHEMA_BUDGET = {"bytes": 1200, "optional": 0, "unions": 0, "enums": 0}


def test_schemas_stay_inside_their_budgets():
    import anthropic
    from pydantic import TypeAdapter
    board = _schema_shape(B.BoardPlan.model_json_schema())
    assert all(board[k] <= BOARD_SCHEMA_BUDGET[k] for k in board), board
    assert json.dumps(B.BoardPlan.model_json_schema(), separators=(",", ":")) in B.SYSTEM_BOARD_JSON
    sent = _schema_shape(anthropic.transform_schema(TypeAdapter(B.ReadingsReply).json_schema()))  # as the SDK sends it
    assert all(sent[k] <= READINGS_SCHEMA_BUDGET[k] for k in sent), sent


def test_parse_board_plan_accepts_the_plan_and_only_harmless_wrapping():
    bp = B.BoardPlan.model_validate(mock())
    assert B.parse_board_plan(json.dumps(mock())) == bp  # defaults left out
    assert B.parse_board_plan(bp.model_dump_json()) == bp  # defaults written
    assert B.parse_board_plan("```json\n" + bp.model_dump_json() + "\n```") == bp
    assert B.parse_board_plan("Here is the plan:\n" + bp.model_dump_json() + "\nDone.") == bp


def test_parse_board_plan_folds_enum_case_but_checks_every_value():
    d = mock()
    e0 = board0(d)["elements"][0]
    e0["kind"], e0["size"] = e0["kind"].title(), "Large"
    board0(d)["entities"][0]["kind"] = board0(d)["entities"][0]["kind"].upper() + " "
    got = B.parse_board_plan(json.dumps(d))
    assert got.boards[0].elements[0].kind == mock()["boards"][0]["elements"][0]["kind"]
    assert got.boards[0].elements[0].size == "large"
    assert got.boards[0].entities[0].kind == mock()["boards"][0]["entities"][0]["kind"]
    e0["kind"] = "image"
    with pytest.raises(ValueError):
        B.parse_board_plan(json.dumps(d))


@pytest.mark.parametrize("spoil", ["extra key", "nested extra key", "string for int", "missing field", "not json",
                                   "array"])
def test_parse_board_plan_is_as_strict_as_the_grammar_was(spoil):
    d = mock()
    if spoil == "extra key":
        d["colour"] = "red"
    elif spoil == "nested extra key":
        board0(d)["elements"][0]["subjects"] = "a scroll"
    elif spoil == "string for int":
        board0(d)["elements"][0]["sentence"] = str(board0(d)["elements"][0]["sentence"])
    elif spoil == "missing field":
        del board0(d)["elements"][0]["anchor"]
    text = {"not json": '{"title": "x", "chapters": [], "boards": [', "array": "[1, 2]"}.get(spoil, json.dumps(d))
    with pytest.raises(ValueError):
        B.parse_board_plan(text)


def test_an_unusable_plain_reply_fails_in_plain_words_and_is_counted(cfg):
    d = mock()
    board0(d)["elements"][0]["kind"] = "image"
    bad = SimpleNamespace(stop_reason="end_turn", parsed_output=None, usage=USAGE,
                          content=[SimpleNamespace(type="text", text=json.dumps(d))])
    with pytest.raises(B.BoardPlanFailed) as info:
        B.make_board_plan(cfg, MOCK_WINDOW, B.WindowContext(sentences=SENTS), READINGS, [], client=FakeClaude(bad))
    assert info.value.charged and info.value.usd is not None and not info.value.cut_off
    assert "cut off or incomplete" in str(info.value) and "Traceback" not in str(info.value)


def test_the_ceiling_counts_the_schema_in_the_system_prompt(cfg, monkeypatch):
    ctx = B.WindowContext(sentences=SENTS)
    with_schema = B.board_plan_ceiling(cfg, MOCK_WINDOW, ctx, READINGS, [])
    monkeypatch.setattr(B, "SYSTEM_BOARD_JSON", B.SYSTEM_BOARD)
    without = B.board_plan_ceiling(cfg, MOCK_WINDOW, ctx, READINGS, [])
    rate = max(cfg.studio.claude_input_usd_per_mtok, cfg.studio.claude_cache_write_usd_per_mtok)
    extra = len(B._reply_format().encode("utf-8"))
    assert with_schema - without == pytest.approx(extra * rate / 1e6)


# ---------- a board is mostly pictures: labels standing alone are capped ----------

def _pic(eid, i, shows):
    return B.PictureElement(id=eid, kind="picture", shows=shows, sentence=0, anchor="x", anchor_index=i,
                            anchor_time=float(i), subject="a clay jar")


def _lab(eid, i, shows, text, names="", emphasis=False):
    return B.LabelElement(id=eid, kind="label", shows=shows, sentence=0, anchor="x", anchor_index=i,
                          anchor_time=float(i), words=text, names=names, emphasis=emphasis, word_first=i,
                          word_last=i, text=text)


def _arrow(eid, i, src, tgt):
    return B.ConnectorElement(id=eid, kind="arrow", shows="r1", sentence=0, anchor="x", anchor_index=i,
                              anchor_time=float(i), source=src, target=tgt)


def _board(*els):
    return B.ResolvedBoard(id="w1.b1", window="w1", first=0, last=0, word_first=0, word_last=0, start=0.0,
                           end=30.0, elements=list(els))


def test_labels_standing_alone_are_those_tied_to_no_picture():
    b = _board(_pic("p1", 1, "n1"), _pic("p2", 2, "c2"), _pic("p3", 3, "aesthetic"),
               _lab("l1", 4, "n9", "a good historian", names="p1"),   # names a picture: its caption
               _lab("l2", 5, "c2", "place his birth"),                # shows what p2 illustrates: set beside it
               _lab("l3", 6, "c3", "the story of another birth"),     # alone
               _lab("l4", 7, "aesthetic", "in order"))               # alone (an aesthetic picture shows nothing)
    assert [e.id for e in B.standing_alone(b)] == ["l3", "l4"]
    assert B.free_label_cap(b) == 1                                   # half of three pictures, at least one


def test_extra_labels_standing_alone_go_the_least_needed_first():
    b = _board(_pic("p1", 1, "n1"), _pic("p2", 2, "n2"), _pic("p3", 3, "n3"), _pic("p4", 4, "n4"),
               _lab("a", 5, "c1", "reported among the first Christians"),
               _lab("b", 6, "c2", "put the whole thing together"),
               _lab("c", 7, "c3", "a good rundown"),
               _arrow("arr", 8, "b", "c"),
               _lab("d", 9, "c4", "set them in order", emphasis=True))
    assert B.free_label_cap(b) == 2
    lose, why = B._free_labels(b)
    assert lose.id == "a"                     # nothing refers to it, no emphasis: it goes first
    assert "at most 2 with 4 picture(s)" in why and "mostly pictures" in why
    b.elements.remove(lose)
    lose, _ = B._free_labels(b)
    assert lose.id == "b"                     # the rest are each kept for one reason; the longer goes
    b.elements.remove(lose)
    assert B._free_labels(b) is None


def test_the_cap_drops_through_validation_with_a_message():
    words, sents = synth("Luke wrote it down with care.", "He collected the records first.",
                         "He set them in order for us.", "It was a good rundown of it all.",
                         "He was not an eyewitness himself.")
    claims = [{"id": f"c{i}", "sentence": i, "words": w, "gist": "", "kind": "event", "main": False} for i, w in
              enumerate(["wrote it down with care", "collected the records first", "set them in order for us",
                         "It was a good rundown of it all", "He was not an eyewitness himself"])]
    els = [{"id": "e1", "kind": "picture", "shows": "c0", "sentence": 0, "anchor": "Luke", "subject": "a writer",
            "drawing": "a man writing"},
           {"id": "e2", "kind": "picture", "shows": "c1", "sentence": 1, "anchor": "records", "subject": "scrolls",
            "drawing": "a stack of scrolls"},
           {"id": "e3", "kind": "label", "shows": "c2", "sentence": 2, "anchor": "order", "words": "in order"},
           {"id": "e4", "kind": "label", "shows": "c3", "sentence": 3, "anchor": "rundown", "words": "a good rundown"},
           {"id": "e5", "kind": "label", "shows": "c4", "sentence": 4, "anchor": "eyewitness",
            "words": "not an eyewitness"}]
    p, drops = run_synth(words, sents, [board(0, 4, claims=claims, elements=els)])
    alone = [e.id for e in B.standing_alone(p.boards[0])]
    assert len(alone) == 1                     # two pictures: one label may stand alone
    assert sum("more labels standing alone than this board allows" in r for r in drops.values()) == 2


def test_system_prompt_asks_for_pictures_first_and_readings_that_open_a_board():
    s = " ".join(B.SYSTEM_BOARD.split())
    for needle in ("do not end a board with a reading", "the reading opens the board that goes on to explain it",
                   "draw one to three pictures of what it names", "set beside it",
                   "at most one for every two pictures on the board", "A board is mostly pictures",
                   "only his exact words"):
        assert needle.lower() in s.lower(), needle
