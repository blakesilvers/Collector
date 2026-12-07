"""Board mode run (work package 5): the command line, the one spend question, the caps, the ledger, the clip-folder
lock, saved files, the review state and the library command. Offline: Claude and the image model are stubs, the
network is shut, and every question to the owner is answered by the test."""

from __future__ import annotations

import contextlib
import io
import json
import re
import shutil
import socket
from pathlib import Path
from types import SimpleNamespace

import pytest

from sermon_visuals import cli
from sermon_visuals.studio import board_plan as B
from sermon_visuals.studio import board_render as R
from sermon_visuals.studio import board_run as BR
from sermon_visuals.studio import library as L
from sermon_visuals.studio.plan import Word, sentences_from_words
from sermon_visuals.verses import Overlay

HERE = Path(__file__).resolve().parent
FIX = HERE / "fixtures" / "board"
EXAMPLE = HERE.parent / "sermon_visuals" / "config.example.toml"
STEM = "board_fixture"
FIRST_SENTENCE = 48                    # the mock's stretch, sentences 48-53 of about_christmas 0:00-5:00
LEAD = 0.5                             # seconds of quiet before the first word of the fixture clip
SECONDS = 37.0
USAGE = SimpleNamespace(input_tokens=20_000, output_tokens=10_000, cache_creation_input_tokens=0,
                        cache_read_input_tokens=0)
PLAN_USD = (20_000 * 4.0 + 10_000 * 20.0) / 1e6
_REAL_RUN_BOARD = BR.run_board


# ---------- the fixture clip: the mock's stretch as a 37-second program of its own ----------

def _words() -> list[Word]:
    words = [Word(**w) for w in json.loads((FIX / "words.json").read_text(encoding="utf-8"))]
    sents = sentences_from_words(words)
    a, z = sents[FIRST_SENTENCE].first, sents[FIRST_SENTENCE + 5].last
    t0 = sents[FIRST_SENTENCE].s - LEAD
    return [Word(w=w.w, s=round(w.s - t0, 3), e=round(w.e - t0, 3)) for w in words[a:z + 1]]


def _shift(d, by: int):
    """The mock plan with sentence ids moved to the fixture clip's numbering."""
    if isinstance(d, dict):
        return {k: (v - by if k in ("sentence", "first", "last") and isinstance(v, int) else _shift(v, by))
                for k, v in d.items()}
    if isinstance(d, list):
        return [_shift(x, by) for x in d]
    return d


def mock_plan() -> B.BoardPlan:
    return B.BoardPlan.model_validate(_shift(json.loads((FIX / "mock_plan.json").read_text(encoding="utf-8")),
                                             FIRST_SENTENCE))


def _readings() -> list[dict]:
    rs = json.loads((FIX / "readings.json").read_text(encoding="utf-8"))
    return [dict(r, first=r["first"] - FIRST_SENTENCE, last=r["last"] - FIRST_SENTENCE) for r in rs
            if FIRST_SENTENCE <= r["first"] <= FIRST_SENTENCE + 5]


def _sine_wav(path: Path, seconds: float, rate: int = 16000) -> Path:
    import wave

    import numpy as np
    t = np.arange(int(seconds * rate)) / rate
    pcm = (np.sin(2 * np.pi * 220 * t) * 4000).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())
    return path


def make_root(root: Path, *, style: str = "ink", mode: str | None = None, readings: bool = True) -> Path:
    text = EXAMPLE.read_text(encoding="utf-8")
    text, n = re.subn(r'^style = "graphic"', f'style = "{style}"', text, count=1, flags=re.M)
    assert n == 1
    small = "fps = 8\nwidth = 480\nheight = 270\n" + (f'mode = "{mode}"\n' if mode else "")
    text, n = re.subn(r"^level = 3\n", "level = 3\n" + small, text, count=1, flags=re.M)
    assert n == 1
    if mode:
        text = re.sub(r'^mode = "levels"\n', "", text, count=1, flags=re.M)
    (root / "config.toml").write_text(text, encoding="utf-8")
    (root / "programs").mkdir()
    (root / "assets").mkdir()
    _sine_wav(root / "programs" / f"{STEM}.wav", SECONDS)
    shutil.copyfile(FIX / "transcript_excerpt.txt", root / "programs" / f"{STEM}.txt")
    work = clip(root)
    work.mkdir(parents=True)
    (work / "words.json").write_text(json.dumps([w.model_dump() for w in _words()]), encoding="utf-8")
    if readings:
        (work / "readings.json").write_text(json.dumps(_readings()), encoding="utf-8")
    return root


def clip(root: Path) -> Path:
    return root / "output" / STEM / "studio" / "full"


# ---------- stubs ----------

class _Stream:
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
    """Stands in for anthropic.Anthropic: records how it was made and every call."""
    made: list[dict] = []
    calls: list[dict] = []
    answers: list = []

    def __init__(self, **kwargs):
        FakeClaude.made.append(kwargs)
        outer = self

        class Messages:
            def stream(self, **kw):
                FakeClaude.calls.append(kw)
                a = FakeClaude.answers.pop(0)
                return _Stream(fail=a) if isinstance(a, Exception) else _Stream(a)

        self.messages = Messages()

    @classmethod
    def reset(cls, *answers):
        cls.made, cls.calls, cls.answers = [], [], list(answers)


def reply(plan: B.BoardPlan):
    return SimpleNamespace(stop_reason="end_turn", parsed_output=plan, usage=USAGE,
                           content=[SimpleNamespace(type="text", text=plan.model_dump_json())])


class PaidStub(L.DraftSheet):
    """The image model, as far as money goes: $0.10 a request, every request counted."""
    name = "stub"
    model = "stub-image-model"
    usd_per_image = 0.10


class _Refused(AssertionError):
    pass


def _forbid(what: str):
    def refuse(*a, **k):
        raise _Refused(f"the run tried to use {what}")
    return refuse


@pytest.fixture
def offline(monkeypatch):
    """Network shut; Claude is FakeClaude; the image model is PaidStub (counted); keys present but fake."""
    import anthropic
    for name in ("connect", "connect_ex", "sendto"):
        monkeypatch.setattr(socket.socket, name, _forbid("the network"))
    monkeypatch.setattr(socket, "create_connection", _forbid("the network"))
    monkeypatch.setattr(anthropic, "Anthropic", FakeClaude)
    made = []

    def provider(cfg):
        made.append(PaidStub())
        return made[-1]
    monkeypatch.setattr(BR, "make_provider", provider)
    from sermon_visuals.studio import plan as level_plan
    monkeypatch.setattr(level_plan, "align_words", _forbid("Whisper"))
    for key in ("ANTHROPIC_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.setenv(key, "not-a-real-key")
    FakeClaude.reset()
    return SimpleNamespace(providers=made)


def run_cli(root: Path, argv: list[str], monkeypatch, answers: list[str] | None = None):
    """cli.main with the given answers to questions (None: any question fails the test). Returns (code, out, err,
    questions asked)."""
    asked: list[str] = []

    def ask(q=""):
        asked.append(q)
        if answers is None:
            raise _Refused(f"unexpected question: {q}")
        return answers.pop(0)
    monkeypatch.setattr("builtins.input", ask)
    real = _REAL_RUN_BOARD   # run_studio's `confirm=input` default was bound before the patch: hand the answers in
    monkeypatch.setattr(BR, "run_board", lambda *a, **k: real(*a, **{**k, "confirm": ask}))
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(["-c", str(root / "config.toml"), *argv])
    return code, out.getvalue(), err.getvalue(), asked


def ledger(root: Path) -> dict:
    p = clip(root) / "spend.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"usd": 0.0}


# ---------- the money path ----------

def test_declining_the_one_question_spends_nothing(tmp_path, monkeypatch, offline):
    root = make_root(tmp_path)
    code, out, err, asked = run_cli(root, ["studio", STEM, "--board"], monkeypatch, ["n"])
    assert code == 0, err
    assert len(asked) == 1 and asked[0].startswith("  Spend about $")
    assert "set aside for them and this run will not spend more than" in asked[0]
    assert "Plan (Claude, 1 call(s)" in out and "Pictures: not known until the plan exists" in out
    assert "Stopped before spending. Nothing was charged." in out
    assert FakeClaude.made == [] and offline.providers == [] and ledger(root)["usd"] == 0.0
    assert not (clip(root) / BR.PLAN_NAME).exists() and not (clip(root) / BR.LOCK_NAME).exists()


def test_worst_case_over_max_spend_is_refused_before_any_call(tmp_path, monkeypatch, offline):
    root = make_root(tmp_path)
    code, out, err, asked = run_cli(root, ["studio", STEM, "--board", "--max-spend", "0.50", "--yes"], monkeypatch)
    assert code == 1 and "could cost up to $" in err and "--max-spend is $0.50" in err and "Nothing was spent" in err
    assert asked == [] and FakeClaude.made == [] and ledger(root)["usd"] == 0.0


def test_worst_case_over_the_budget_is_refused_even_with_yes(tmp_path, monkeypatch, offline):
    root = make_root(tmp_path)
    cfg_path = root / "config.toml"   # the fixture clip is the whole program, so it gets the whole budget
    cfg_path.write_text(re.sub(r"^budget_usd = 200", "budget_usd = 3", cfg_path.read_text(encoding="utf-8"),
                               count=1, flags=re.M), encoding="utf-8")
    (clip(root) / "spend.json").write_text(json.dumps({"usd": 2.5, "images": 0, "clip_seconds": 0, "storyboards": 0}))
    code, out, err, asked = run_cli(root, ["studio", STEM, "--board", "--yes"], monkeypatch)
    assert code == 1 and "left of the $3.00 budget" in err and FakeClaude.made == []
    assert ledger(root)["usd"] == 2.5


def test_full_board_run_then_approval_through_the_command_line(tmp_path, monkeypatch, offline):
    root = make_root(tmp_path)
    FakeClaude.reset(reply(mock_plan()))
    code, out, err, asked = run_cli(root, ["studio", STEM, "--board"], monkeypatch, ["y"])
    assert code == 0, err + out
    work = clip(root)
    # one question, one Claude client with no hidden retries, one call
    assert len(asked) == 1
    assert FakeClaude.made == [{"max_retries": 0}] and len(FakeClaude.calls) == 1
    # plain JSON against the schema in the system prompt: no strict output format (its grammar was refused live)
    assert "output_format" not in FakeClaude.calls[0] and "format" not in FakeClaude.calls[0]["output_config"]
    assert FakeClaude.calls[0]["system"][0]["text"] == B.SYSTEM_BOARD_JSON
    # every request counted; the run stayed inside what the question said
    last = json.loads((work / "last_run_board.json").read_text(encoding="utf-8"))
    led = ledger(root)
    images = sum(len(p.prompts) for p in offline.providers)
    assert led["storyboards"] == 1 and led["images"] == images >= 1
    assert led["usd"] == pytest.approx(PLAN_USD + 0.10 * images)
    assert led["usd"] <= last["most"] + 1e-9
    # files: plan, layout, schedule, raw replies, review page, video named unreviewed until approved
    for name in (BR.PLAN_NAME, BR.LAYOUT_NAME, BR.SCHEDULE_NAME, BR.RAW_NAME, BR.REVIEW_NAME):
        assert (work / name).exists(), name
    assert Path(last["video"]).name == f"{STEM}_board_unreviewed.mp4" and Path(last["video"]).exists()
    assert not list(work.glob("*.partial.mp4")) and not (work / BR.LOCK_NAME).exists()
    plan = B.load_plan(work / BR.PLAN_NAME)
    assert len(plan.boards) >= 1 and any(e.kind == "picture" for b in plan.boards for e in b.elements)
    layout = json.loads((work / BR.LAYOUT_NAME).read_text(encoding="utf-8"))
    assert layout["width"] == 480 and set(layout["boards"]) >= {b.id for b in plan.boards if b.elements}
    assert "Main claims drawn".lower() in out.lower() and "Landing:" in out
    assert last["unreviewed_pictures"] and last["unreviewed_boards"]
    # the three scrolls are three different drawings (variant 1, 2, 3 in the plan)
    keys = {e.id: e for b in plan.boards for e in b.elements}
    assert {keys[f"w1.e{i}"].variant for i in (2, 3, 4)} == {1, 2, 3}

    # approve every picture and board, as the review page's command would
    code, out2, err2, _ = run_cli(root, ["library", "approve", *[k[:8] for k in last["unreviewed_pictures"]],
                                         *[k[:10] for k in last["unreviewed_boards"]]], monkeypatch)
    assert code == 0, err2 + out2
    # run again: everything is saved, so nothing is asked, called or spent, and the video loses "_unreviewed"
    FakeClaude.reset()
    calls_before = images
    code, out3, err3, asked3 = run_cli(root, ["studio", STEM, "--board"], monkeypatch)
    assert code == 0, err3 + out3
    assert asked3 == [] and FakeClaude.made == [] and sum(len(p.prompts) for p in offline.providers) == calls_before
    assert ledger(root) == led
    last3 = json.loads((work / "last_run_board.json").read_text(encoding="utf-8"))
    assert Path(last3["video"]).name == f"{STEM}_board.mp4" and not last3["unreviewed_boards"]


def test_a_failed_plan_call_is_counted_as_spent(tmp_path, monkeypatch, offline):
    import anthropic
    import httpx
    root = make_root(tmp_path)
    FakeClaude.reset(anthropic.APIConnectionError(request=httpx.Request("POST", "https://example.invalid")))
    code, out, err, asked = run_cli(root, ["studio", STEM, "--board", "--yes"], monkeypatch)
    assert code == 1 and "Could not reach Anthropic" in err
    led = ledger(root)
    assert led["failed_attempts"] == 1 and led["storyboards"] == 1 and led["usd"] > 1.0   # counted at its ceiling
    assert offline.providers == []   # no picture was asked for after the plan failed


def test_a_refused_key_is_recorded_as_an_attempt_but_not_billed(tmp_path, monkeypatch, offline):
    import anthropic
    import httpx
    root = make_root(tmp_path)
    resp = httpx.Response(401, request=httpx.Request("POST", "https://example.invalid"))
    FakeClaude.reset(anthropic.AuthenticationError("bad key", response=resp, body=None))
    code, out, err, _ = run_cli(root, ["studio", STEM, "--board", "--yes"], monkeypatch)
    assert code == 1 and "did not accept the API key" in err
    led = ledger(root)
    assert led["failed_attempts"] == 1 and led["usd"] == 0.0


# ---------- flags, modes and guards ----------

def test_draft_with_a_saved_plan_is_offline_and_free(tmp_path, monkeypatch, offline):
    """`mode = "board"` in the config (no --board), a plan already in the clip folder, --draft: no paid client is
    made, nothing is asked, the clip's ledger is not touched, and a complete video comes out."""
    import anthropic
    root = make_root(tmp_path, mode="board")
    BR.save_raw(clip(root), {"windows": [{"index": 1, "part": "", "first": 0, "last": 5,
                                          "plan": mock_plan().model_dump()}], "cut_off": []})
    monkeypatch.setattr(anthropic, "Anthropic", _forbid("Claude"))
    code, out, err, asked = run_cli(root, ["studio", STEM, "--draft", "--preview"], monkeypatch)
    assert code == 0, err + out
    assert asked == [] and offline.providers == [] and not (clip(root) / "spend.json").exists()
    assert (clip(root) / f"{STEM}_board_draft_preview.mp4").exists()
    assert (clip(root) / "draft_library" / "index.json").exists()
    assert not (root / "output" / "board_library").exists() or not list((root / "output" / "board_library").rglob("item_*.png"))


def test_draft_that_needs_a_plan_asks_once_for_the_plan_only(tmp_path, monkeypatch, offline):
    root = make_root(tmp_path)
    FakeClaude.reset(reply(mock_plan()))
    code, out, err, asked = run_cli(root, ["studio", STEM, "--board", "--draft", "--preview"], monkeypatch, ["y"])
    assert code == 0, err + out
    assert len(asked) == 1 and "set aside" not in asked[0] and "Pictures: free in a draft" in out
    assert offline.providers == [] and ledger(root)["usd"] == pytest.approx(PLAN_USD)


def test_plan_only_asks_for_the_plan_and_stops(tmp_path, monkeypatch, offline):
    root = make_root(tmp_path)
    FakeClaude.reset(reply(mock_plan()))
    code, out, err, asked = run_cli(root, ["studio", STEM, "--board", "--plan-only"], monkeypatch, ["y"])
    assert code == 0, err + out
    assert len(asked) == 1 and "Pictures:" not in asked[0] and (clip(root) / BR.PLAN_NAME).exists()
    assert not list(clip(root).glob("*.mp4")) and offline.providers == []


def test_replan_window_replans_only_that_part_and_checks_its_number(tmp_path, monkeypatch, offline):
    root = make_root(tmp_path)
    BR.save_raw(clip(root), {"windows": [{"index": 1, "part": "", "first": 0, "last": 5,
                                          "plan": mock_plan().model_dump()}], "cut_off": []})
    code, out, err, asked = run_cli(root, ["studio", STEM, "--board", "--replan-window", "2", "--plan-only"], monkeypatch)
    assert code == 1 and "no part 2" in err and asked == [] and FakeClaude.made == []
    FakeClaude.reset(reply(mock_plan()))
    code, out, err, asked = run_cli(root, ["studio", STEM, "--board", "--replan-window", "1", "--plan-only"],
                                    monkeypatch, ["y"])
    assert code == 0, err + out
    assert len(FakeClaude.calls) == 1 and "sentences 0-5" in out


def test_second_run_on_the_same_clip_folder_is_refused(tmp_path, monkeypatch, offline):
    root = make_root(tmp_path)
    (clip(root) / BR.LOCK_NAME).write_text("pid 1\n")
    code, out, err, asked = run_cli(root, ["studio", STEM, "--board"], monkeypatch)
    assert code == 1 and "Another board run is using this clip folder" in err and asked == []


def test_board_mode_needs_the_ink_style(tmp_path, monkeypatch, offline):
    root = make_root(tmp_path, style="graphic")
    code, out, err, asked = run_cli(root, ["studio", STEM, "--board"], monkeypatch)
    assert code == 1 and 'set style = "ink" under [studio]' in err and asked == [] and FakeClaude.made == []


def test_board_options_are_refused_in_levels_mode(tmp_path, monkeypatch, offline):
    root = make_root(tmp_path)
    code, out, err, asked = run_cli(root, ["studio", STEM, "--max-spend", "3"], monkeypatch)
    assert code == 1 and "board mode only" in err and asked == []


def test_unknown_board_setting_is_refused(tmp_path, monkeypatch, offline):
    root = make_root(tmp_path)
    cfg_path = root / "config.toml"
    cfg_path.write_text(cfg_path.read_text(encoding="utf-8").replace("chapter_cards = false", "chapter_card = false"),
                        encoding="utf-8")
    code, out, err, asked = run_cli(root, ["studio", STEM, "--board"], monkeypatch)
    assert code == 1 and "chapter_card" in err and asked == []


def test_config_mode_must_be_levels_or_board(tmp_path):
    from sermon_visuals.config import load_config
    root = make_root(tmp_path, mode="boards")
    with pytest.raises(ValueError, match="studio.mode"):
        load_config(root / "config.toml")


@pytest.mark.parametrize("verse, ready, clears, expected", [
    pytest.param((8.0, 10.0), 9.65, True, 9.68, id="fade-out-to-plateau-before-clear"),
    pytest.param((8.0, 10.0), 9.65, False, 9.68, id="fade-out-to-plateau-at-clip-end"),
    pytest.param((9.9, 10.5), 9.8, False, 9.8583, id="tail-fade-in-to-clean-board"),
    pytest.param((9.92, 10.1), 9.91, False, 9.9392, id="no-plateau-or-clean-frame"),
    pytest.param((8.0, 9.0), 9.65, False, 9.9583, id="no-overlapping-verse"),
    pytest.param((8.0, 10.4), 9.65, False, 9.9583, id="already-opaque"),
])
def test_review_frame_time(verse, ready, clears, expected):
    bid = "b1"
    length = 12.0 if clears else 10.0
    slot = R.Slot("label", bid, "label", 9.0, 9.0, start=9.0, end=ready)
    clear = [R.Clear(bid, 10.0, 10.5, "b2", 0.0)] if clears else []
    schedule = R.Schedule({slot.id: slot}, clear, [bid], {bid: (8.0, length)})
    timeline = R.BoardTimeline([], schedule, length, [Overlay(png="verse.png", start=verse[0], end=verse[1])])

    assert BR._review_frame_time(bid, timeline, length, fps=24) == expected


# ---------- readings carried over, library command ----------

def test_readings_are_carried_over_from_a_folder_covering_the_clip(tmp_path):
    out_dir = tmp_path / "output" / STEM / "studio"
    whole = out_dir / "clip_0000_0300"
    whole.mkdir(parents=True)
    shutil.copyfile(FIX / "words.json", whole / "words.json")
    shutil.copyfile(FIX / "readings.json", whole / "readings.json")
    words = [Word(**w) for w in json.loads((FIX / "words.json").read_text(encoding="utf-8"))]
    t0 = sentences_from_words(words)[FIRST_SENTENCE].s - LEAD
    work = out_dir / "clip_0261_0037"
    work.mkdir()
    got = BR.carry_readings(work, t0, SECONDS, 300.0, sentences_from_words(_words()))
    assert got is not None
    readings, source = got
    assert source == "clip_0000_0300" and [(r.first, r.last, r.reference) for r in readings] == [(2, 2, "Luke 1:2")]
    # a folder that does not cover the whole clip is not used
    assert BR.carry_readings(work, t0, 60.0, 700.0, sentences_from_words(_words())) is None


def test_library_command_checks_every_key_before_changing_anything(tmp_path, monkeypatch, offline):
    root = make_root(tmp_path)
    from sermon_visuals.config import load_config
    cfg = load_config(root / "config.toml")
    lib = BR.open_library(cfg)
    from PIL import Image
    with lib:
        it = lib.add("rolled scroll", "a scroll", Image.new("RGB", (64, 64), (255, 255, 255)), source="seed")
    code, out, err, _ = run_cli(root, ["library", "approve", it.key[:8], "zzzzzzzz"], monkeypatch)
    assert code == 1 and "no picture 'zzzzzzzz'" in out
    assert BR.open_library(cfg).items[it.key].state == "new"
    code, out, err, _ = run_cli(root, ["library", "approve", it.key[:8]], monkeypatch)
    assert code == 0 and BR.open_library(cfg).items[it.key].state == "approved"
    code, out, err, _ = run_cli(root, ["library", "review"], monkeypatch)
    assert code == 0 and "Picture review page" in out


# ---------- drawing a picture again ----------

def test_redraw_draws_only_the_named_pictures_on_one_sheet_through_the_clip_ledger(tmp_path, monkeypatch, offline):
    """The owner rejects two pictures: `library redraw` marks them (with corrected descriptions), and the same studio
    command run again draws only those two, together on one sheet, after the one estimate and question; it is
    written to the clip's ledger, the plan is not made again, every other picture is untouched, the old pictures
    are kept, and the new ones wait for approval."""
    from sermon_visuals.config import load_config
    root = make_root(tmp_path)
    FakeClaude.reset(reply(mock_plan()))
    code, out, err, _ = run_cli(root, ["studio", STEM, "--board"], monkeypatch, ["y"])
    assert code == 0, err + out
    cfg = load_config(root / "config.toml")
    lib = BR.open_library(cfg)
    objects = sorted(k for k, it in lib.items.items() if L.kind_of(it.subject) == "objects")
    assert len(objects) >= 3, "the mock plan has several object pictures"
    a, b = objects[:2]
    others = {k: (it.file, (lib.folder / it.file).read_bytes(), it.state) for k, it in lib.items.items()
              if k not in (a, b)}
    old = {k: lib.items[k].file for k in (a, b)}
    led0 = ledger(root)
    raw_bytes = (clip(root) / BR.RAW_NAME).read_bytes()

    fix_a = "a hinged wooden wax tablet with a plain reed stylus lying across it"
    fix_b = "a small clay inkpot with a plain cut reed pen standing in it"
    for k, fix in ((a, fix_a), (b, fix_b)):
        code, out1, err1, asked = run_cli(root, ["library", "redraw", k[:8], "--drawing", fix], monkeypatch)
        assert code == 0 and asked == [], err1 + out1
        assert "to be drawn again" in out1 and "Nothing was spent" in out1
    assert ledger(root) == led0

    # the run asks first; declining spends nothing
    FakeClaude.reset()
    sent_before = sum(len(p.prompts) for p in offline.providers)
    code, out2, err2, asked2 = run_cli(root, ["studio", STEM, "--board"], monkeypatch, ["n"])
    assert code == 0, err2 + out2
    assert len(asked2) == 1 and asked2[0] == "  Spend about $0.20 (at most $0.30)? [y/N] "
    assert "Pictures: 2 new" in out2 and "1 request(s) of up to 6" in out2 and "Plan (Claude" not in out2
    assert FakeClaude.made == [] and sum(len(p.prompts) for p in offline.providers) == sent_before
    assert ledger(root) == led0

    # yes: one sheet for the two, no plan call, the clip's ledger counts it
    code, out3, err3, asked3 = run_cli(root, ["studio", STEM, "--board"], monkeypatch, ["y"])
    assert code == 0, err3 + out3
    assert len(asked3) == 1 and FakeClaude.made == []
    new_prompts = [q for p in offline.providers for q in p.prompts][sent_before:]
    assert len(new_prompts) == 1 and "A sheet of 2 separate drawings" in new_prompts[0]
    assert fix_a in new_prompts[0] and fix_b in new_prompts[0] and L.ITEM_GUARD in new_prompts[0]
    led = ledger(root)
    assert led["usd"] == pytest.approx(led0["usd"] + 0.10)
    assert led["images"] == led0["images"] + 1 and led["sheets"] == led0["sheets"] + 1
    assert led["storyboards"] == led0["storyboards"]
    assert (clip(root) / BR.RAW_NAME).read_bytes() == raw_bytes   # the saved plan was reused, not made again

    lib = BR.open_library(cfg)
    for k, (f, data, state) in others.items():
        it = lib.items[k]
        assert (it.file, it.state) == (f, state) and (lib.folder / f).read_bytes() == data
    for k, fix in ((a, fix_a), (b, fix_b)):
        it = lib.items[k]
        assert it.state == "new" and it.file != old[k] and (lib.folder / old[k]).exists()
        assert it.struck_files == [old[k]] and it.history[-1]["file"] == old[k] and it.drawn_as == fix
    last = json.loads((clip(root) / "last_run_board.json").read_text(encoding="utf-8"))
    assert Path(last["video"]).name.endswith("_unreviewed.mp4") and {a, b} <= set(last["unreviewed_pictures"])

    # a third run spends nothing: the new pictures are in the library
    code, out4, err4, asked4 = run_cli(root, ["studio", STEM, "--board"], monkeypatch)
    assert code == 0 and asked4 == [] and ledger(root) == led, err4 + out4

    # undo: the old picture comes back, the newer one is kept
    new_file = lib.items[a].file
    code, out5, err5, _ = run_cli(root, ["library", "restore", a[:8]], monkeypatch)
    assert code == 0, err5 + out5
    back = BR.open_library(cfg).items[a]
    assert back.file == old[a] and back.state == "new" and new_file in back.struck_files
    assert (BR.open_library(cfg).folder / new_file).exists()


def test_redraw_command_refuses_unclear_requests_without_changing_anything(tmp_path, monkeypatch, offline):
    root = make_root(tmp_path)
    from PIL import Image

    from sermon_visuals.config import load_config
    cfg = load_config(root / "config.toml")
    with BR.open_library(cfg) as lib:
        x = lib.add("rolled scroll", "a scroll", Image.new("RGB", (64, 64), (255, 255, 255)), source="seed")
        y = lib.add("clay oil lamp", "a lamp", Image.new("RGB", (64, 64), (255, 255, 255)), source="seed")
    cases = [(["library", "redraw", x.key[:8], y.key[:8], "--drawing", "one text for two"], "one picture at a time"),
             (["library", "redraw", x.key[:8], "zzzzzzzz"], "no picture 'zzzzzzzz'"),
             (["library", "strike", x.key[:8], "--drawing", "text"], "--drawing goes with `library redraw` only"),
             (["library", "redraw", "b-12345678"], "Boards are not drawn again"),
             (["library", "restore", x.key[:8]], "has no earlier picture")]
    for argv, says in cases:
        code, out, err, _ = run_cli(root, argv, monkeypatch)
        assert code != 0 and says in out, (argv, out, err)
        items = BR.open_library(cfg).items
        assert items[x.key].state == "new" and items[y.key].state == "new" and not items[x.key].redraw_as
