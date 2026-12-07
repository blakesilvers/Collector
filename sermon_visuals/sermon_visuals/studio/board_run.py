"""Board mode run: word timings -> readings -> plan windows -> validation -> pictures through the library -> layout
-> timeline -> render -> report. `run.run_studio` hands over to `run_board` (imported lazily) when the mode is
"board"; nothing of a level run is read, reused or overwritten.

Money rules. Before anything is sent there is ONE estimate and ONE question covering every paid call of the run
(a readings call if one is needed, the plan windows not yet saved, the pictures), each with an expected and a
most-it-could-cost figure. When the plan is still to be made, the pictures are not known yet: an allowance is set
aside for them, the question says so, and the run never spends more than the stated total (pictures past the
allowance are left out and their labels stay as free labels). The run refuses before any call when the worst case
passes what is left of the pro-rated budget, or `--max-spend`. Every attempt that was sent is written to the clip's
`spend.json`, failed or not: a failure whose charge is unknown is counted at its ceiling. The Anthropic client is made
with `max_retries=0` (the SDK would otherwise retry twice on its own); there are no retries here at all: a failed
call stops the run, keeping everything already made and paid for.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import math
import os
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image

from .. import attribution
from ..config import Config
from ..imagegen import ImageProvider, make_provider
from ..transcribe import edited_transcript, find_audio
from . import assets, board_plan as bp, board_render, library as L, plan
from .levels import is_whiteboard
from .run import _duration, studio_dir

log = logging.getLogger(__name__)

LOCK_NAME = ".board_run.lock"
RAW_NAME = "board_windows.json"          # the planner's raw replies, one per window, saved as each call returns
PLAN_NAME = "storyboard_board.json"      # the effective plan (after layout and the timeline solver)
LAYOUT_NAME = "board_layout.json"
SCHEDULE_NAME = "board_schedule.json"
REVIEW_NAME = "board_review.html"
BOARDS_INDEX = "boards.json"             # board approvals, in the library folder (keyed by composition)

# Before the plan exists the pictures are unknown, so an allowance is set aside for them. The approved mock drew 7
# pictures in 36.8 s (about 11.4 a minute) in a dense stretch; a whole stretch averages less (design 3.1: 8 to 11).
MOST_PICTURES_PER_MINUTE = 11.4
EXPECTED_PICTURES_PER_MINUTE = 9.5
# The previous window's last board is sent with the next window as read-only context. Its size is not known until
# that window is planned, so the ceiling allows this many bytes for it.
PREVIOUS_ALLOWANCE_BYTES = 40_000
READINGS_SLACK_BYTES = 4_000             # reading lines not known yet when a readings call comes first

BOARD_KEYS = ("sheet_size", "max_pictures", "max_elements", "chapter_cards")


# ---------------------------------------------------------------- settings

@dataclass(frozen=True)
class RunSettings:
    sheet_size: int = 6
    max_pictures: int = 8
    max_elements: int = 18
    chapter_cards: bool = False


def run_settings(cfg: Config) -> RunSettings:
    """The [studio.board] table, checked before anything is spent."""
    table = dict(getattr(cfg.studio, "board", None) or {})
    unknown = sorted(set(table) - set(BOARD_KEYS))
    if unknown:
        raise ValueError(f"Unknown setting(s) under [studio.board]: {', '.join(unknown)}. Known: {', '.join(BOARD_KEYS)}. "
                         "Nothing was spent.")
    try:
        s = RunSettings(sheet_size=int(table.get("sheet_size", 6)), max_pictures=int(table.get("max_pictures", 8)),
                        max_elements=int(table.get("max_elements", 18)),
                        chapter_cards=bool(table.get("chapter_cards", False)))
    except (TypeError, ValueError):
        raise ValueError("[studio.board] sheet_size, max_pictures and max_elements must be whole numbers, and "
                         "chapter_cards true or false. Nothing was spent.") from None
    if not 1 <= s.sheet_size <= L.MAX_SHEET:
        raise ValueError(f"[studio.board] sheet_size must be 1 to {L.MAX_SHEET}, got {s.sheet_size}. Nothing was spent.")
    if s.max_pictures < 1 or s.max_elements < 1:
        raise ValueError("[studio.board] max_pictures and max_elements must be at least 1. Nothing was spent.")
    return s


def image_model(cfg: Config) -> str:
    """The image model the library is drawn with (part of its style key, so a change starts a new library)."""
    return cfg.images.gemini_model if cfg.images.provider == "gemini" else cfg.images.openai_model


def open_library(cfg: Config) -> L.Library:
    return L.Library.for_config(cfg, image_model(cfg))


# ---------------------------------------------------------------- the clip-folder lock

@contextlib.contextmanager
def clip_lock(work: Path):
    """One board run per clip folder at a time. A second run stops with a plain message."""
    path = work / LOCK_NAME
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise RuntimeError(
            f"Another board run is using this clip folder ({work}; lock file {LOCK_NAME}). Wait for it to finish and "
            "run again. If no other run is going, delete that lock file. Nothing was spent.") from None
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(f"pid {os.getpid()} since {datetime.now(timezone.utc).isoformat(timespec='seconds')}\n")
    try:
        yield path
    finally:
        with contextlib.suppress(OSError):
            path.unlink()


# ---------------------------------------------------------------- readings carried over from another clip folder

def _folder_span(tag: str, full: float) -> tuple[float, float] | None:
    if tag == "full":
        return 0.0, full
    m = re.fullmatch(r"clip_(\d{4})_(\d{4})", tag)
    if not m:
        return None
    a = float(int(m.group(1)))
    n = int(m.group(2))
    return a, (a + n) if n else full


def _readings_of(folder: Path, n_sentences: int) -> list[plan.Reading] | None:
    if (folder / "readings.json").exists():
        try:
            return bp.clean_readings(bp.load_readings(folder / "readings.json"), n_sentences)
        except Exception:  # noqa: BLE001 - a damaged file is skipped, never trusted
            return None
    for src in sorted(folder.glob("storyboard_L*.json"), key=lambda p: (p.stat().st_mtime, p.name), reverse=True):
        try:
            return bp.clean_readings(plan.Storyboard.model_validate_json(src.read_text(encoding="utf-8")).readings,
                                     n_sentences)
        except Exception:  # noqa: BLE001
            continue
    return None


def carry_readings(work: Path, start: float, length: float, full: float,
                   sentences: list[plan.Sentence]) -> tuple[list[plan.Reading], str] | None:
    """Readings for this clip taken, free, from another clip folder of the same program whose stretch covers this
    whole clip and which has a readings.json or a level storyboard (possibly hand-corrected) and its words.json. Each
    reading is moved by program time onto this clip's sentences (a sentence belongs to it when at least half of the
    sentence lies inside the reading). None when no folder covers the clip."""
    root = work.parent
    if not root.exists():
        return None
    for folder in sorted(p for p in root.iterdir() if p.is_dir() and p != work):
        span = _folder_span(folder.name, full)
        if span is None or not (span[0] <= start + 0.01 and start + length <= span[1] + 0.01):
            continue
        if not (folder / "words.json").exists():
            continue
        try:
            words = [w for w in plan.load_words(folder / "words.json") if w.s < span[1] - span[0]]
        except Exception:  # noqa: BLE001
            continue
        theirs = plan.sentences_from_words(words)
        readings = _readings_of(folder, len(theirs))
        if readings is None:
            continue
        out: list[plan.Reading] = []
        for r in readings:
            ps, pe = span[0] + theirs[r.first].s, span[0] + theirs[r.last].e
            if pe < start or ps > start + length:
                continue  # outside this clip
            ids = [s.id for s in sentences
                   if min(s.e + start, pe) - max(s.s + start, ps) >= 0.5 * max(s.e - s.s, 1e-6)]
            if ids:
                out.append(r.model_copy(update={"first": min(ids), "last": max(ids)}))
        return bp.clean_readings(out, len(sentences)), folder.name
    return None


# ---------------------------------------------------------------- the planner's raw replies

def load_raw(work: Path) -> dict:
    path = work / RAW_NAME
    if path.exists():
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
            return {"windows": list(d.get("windows", [])), "cut_off": list(d.get("cut_off", []))}
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"{path} cannot be read ({exc}). Move it aside to plan again (priced and asked first). "
                               "Nothing was spent.") from None
    if (work / PLAN_NAME).exists():  # an effective plan saved without its raw file: recover the raw windows from it
        try:
            p = bp.load_plan(work / PLAN_NAME)
            return {"windows": [{"index": w.index, "part": w.part, "first": w.first, "last": w.last,
                                 "plan": b.model_dump()} for w, b in bp.windows_of(p)], "cut_off": []}
        except Exception:  # noqa: BLE001
            pass
    return {"windows": [], "cut_off": []}


def save_raw(work: Path, raw: dict) -> None:
    tmp = work / (RAW_NAME + ".partial")
    tmp.write_text(json.dumps(raw, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(work / RAW_NAME)


def _saved_pairs(raw: dict) -> dict[tuple[int, str], tuple[bp.Window, bp.BoardPlan]]:
    out = {}
    for w in raw["windows"]:
        win = bp.Window(int(w["index"]), int(w["first"]), int(w["last"]), w.get("part", ""))
        out[(win.index, win.part)] = (win, bp.BoardPlan.model_validate(w["plan"]))
    return out


def _put_raw(raw: dict, window: bp.Window, got: bp.BoardPlan) -> None:
    raw["windows"] = [w for w in raw["windows"] if not (int(w["index"]) == window.index and w.get("part", "") == window.part)]
    raw["windows"].append({"index": window.index, "part": window.part, "first": window.first, "last": window.last,
                           "plan": got.model_dump()})
    raw["windows"].sort(key=lambda w: (int(w["first"]), w.get("part", "")))


@dataclass
class WindowWork:
    """What one planned window needs: either saved plans (`done`) or the window(s) to ask for (`ask`)."""
    window: bp.Window
    done: list[tuple[bp.Window, bp.BoardPlan]] = field(default_factory=list)
    ask: list[bp.Window] = field(default_factory=list)


def window_work(windows: list[bp.Window], raw: dict, sentences: list[plan.Sentence], readings: list[plan.Reading],
                replan: bool, replan_window: int | None) -> list[WindowWork]:
    """Which windows are already planned (saved replies covering exactly the same sentences) and which must be
    asked for. A window whose reply was cut off on an earlier run is asked for as two halves from the start."""
    saved = {} if replan else _saved_pairs(raw)
    out = []
    for w in windows:
        ww = WindowWork(w)
        whole = saved.get((w.index, ""))
        a, b = saved.get((w.index, "a")), saved.get((w.index, "b"))
        fresh = replan or replan_window == w.index
        if not fresh and whole and (whole[0].first, whole[0].last) == (w.first, w.last):
            ww.done = [whole]
        elif not fresh and a and b and a[0].first == w.first and b[0].last == w.last and a[0].last + 1 == b[0].first:
            ww.done = [a, b]
        else:
            halves = bp.split_window(w, sentences, readings) if w.index in raw.get("cut_off", []) else None
            ww.ask = list(halves) if halves else [w]
        out.append(ww)
    return out


# ---------------------------------------------------------------- money

@dataclass
class Part:
    what: str
    expected: float
    most: float


def _input_rate(cfg: Config) -> float:
    st = cfg.studio
    return max(st.claude_input_usd_per_mtok, st.claude_cache_write_usd_per_mtok)


def window_ceiling(cfg: Config, w: bp.Window, sentences: list[plan.Sentence], reference: str,
                   previous: bp.BoardSpec | None, needs_previous: bool, readings: list[plan.Reading], names,
                   readings_known: bool = True) -> float:
    """The most one planning call could cost: today's ceiling rule on the exact request, plus an allowance for the
    previous window's board when it is not planned yet, plus slack for reading lines not known yet."""
    most = bp.board_plan_ceiling(cfg, w, bp.WindowContext(sentences, reference, previous), readings, names)
    extra = (PREVIOUS_ALLOWANCE_BYTES if needs_previous and previous is None else 0) + \
        (0 if readings_known else READINGS_SLACK_BYTES)
    return most + extra * _input_rate(cfg) / 1e6


def picture_allowance(minutes: float, sheet_size: int, image_usd: float) -> tuple[int, Part]:
    """What is set aside for pictures before the plan exists: up to MOST_PICTURES_PER_MINUTE new pictures, made as
    sheets of `sheet_size`, with a single redraw for a quarter of them. The run never spends more than this on
    pictures; the rest are left out."""
    most_items = max(1, math.ceil(MOST_PICTURES_PER_MINUTE * minutes))
    sheets = math.ceil(most_items / sheet_size)
    redraws = math.ceil(most_items * L.REDRAW_SHARE)
    exp_items = max(1, math.ceil(EXPECTED_PICTURES_PER_MINUTE * minutes))
    exp = (math.ceil(exp_items / sheet_size) + math.ceil(exp_items * L.REDRAW_SHARE)) * image_usd
    most = (sheets + redraws) * image_usd
    what = (f"Pictures: not known until the plan exists. Set aside for up to {most_items} new pictures "
            f"({sheets} sheet request(s) of up to {sheet_size}, and up to {redraws} single redraw(s))")
    return most_items, Part(what, round(min(exp, most), 4), round(most, 4))


def _count_failed_call(ledger: assets.Ledger, exc: Exception, most: float) -> None:
    """Every sent attempt is written to the ledger. A charged failure was already counted by the call wrapper; a sent
    failure whose charge is not known to be zero (a dropped connection, a server error) is counted at its ceiling.
    An error the API answered with a 4xx status (bad key, no credit, rate limit) is not billed by Anthropic."""
    import anthropic

    cause = exc.__cause__
    charged = bool(getattr(exc, "charged", False))
    sent = charged or isinstance(cause, anthropic.AnthropicError)
    if not sent:
        return
    if not charged:
        free = isinstance(cause, anthropic.APIStatusError) and 400 <= int(getattr(cause, "status_code", 0) or 0) < 500
        if not free:
            ledger.add(round(most, 4), storyboards=1)
            print(f"  The failed call was counted as ${most:.2f}, the most it could have cost, so the budget stays on "
                  "the safe side. Your Anthropic bill shows the exact figure.")
    ledger.add(0.0, failed_attempts=1)


# ---------------------------------------------------------------- review state

def composition_key(board: bp.ResolvedBoard, layout: Any) -> str:
    """A hash of what a board asserts: its labels, links, patterns, strikes and counters, what every element shows
    and the slot each element occupies. Any change makes the board unreviewed again."""
    slots = {}
    for blk in getattr(layout, "blocks", []) or []:
        for i in blk.ids:
            slots[i] = [blk.region, blk.row]
    els = []
    for e in sorted(board.elements, key=lambda e: e.id):
        d = {"id": e.id, "kind": e.kind, "shows": e.shows, "role": e.role, "slot": slots.get(e.id)}
        for f in ("text", "names", "said_of", "emphasis", "source", "target", "spans", "count", "counts", "strikes", "subject",
                  "variant"):
            if hasattr(e, f):
                d[f] = getattr(e, f)
        els.append(d)
    rels = [{k: v for k, v in asdict(r).items() if k != "state"} for r in board.relations]
    data = {"elements": els, "relations": rels, "patterns": [asdict(p) for p in board.patterns]}
    return "b-" + hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


def load_boards(lib: L.Library) -> dict:
    path = lib.folder / BOARDS_INDEX
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 - unreadable: every board counts as unreviewed
            pass
    return {"version": 1, "boards": {}}


def save_boards(lib: L.Library, data: dict) -> None:
    if not lib.locked:
        raise RuntimeError("the picture library must be opened with `with` (it takes the lock) before it is changed")
    L._write_atomic(lib.folder / BOARDS_INDEX, json.dumps(data, indent=1, ensure_ascii=False).encode("utf-8"))


def _resolve_keys(keys: list[str], known: list[str], what: str) -> list[str]:
    out = []
    for k in keys:
        if k in known:
            out.append(k)
            continue
        hits = [x for x in known if len(k) >= 6 and x.startswith(k)]
        if len(hits) != 1:
            raise KeyError(f"no {what} {k!r}" if not hits else f"{k!r} matches {len(hits)} {what}s; give more of the key")
        out.append(hits[0])
    return out


def library_command(cfg: Config, action: str, keys: list[str], drawing: str | None = None) -> int:
    """`library approve|strike|redraw|restore <keys>` and `library review`. Keys are picture keys (8 or more
    characters are enough) or board keys ("b-..."), as the review pages print them. Nothing here is paid: `redraw`
    only marks pictures (with an optional corrected description) so the next board run of a clip that uses them
    draws them again, through that run's one estimate, question, caps and the clip's own ledger."""
    lib = open_library(cfg)
    with lib:
        if action == "review":
            page = L.write_review_page(lib)
            print(f"Picture review page: {page}")
            boards = load_boards(lib)["boards"]
            waiting = [k for k, v in boards.items() if v.get("state") != "approved"]
            print(f"{len(waiting)} board(s) not yet approved; each clip folder's {REVIEW_NAME} shows them.")
            return 0
        if not keys:
            print(f"Name the pictures or boards to {action}, e.g. `library {action} 1a2b3c4d b-5e6f7a8b`.")
            return 2
        if drawing is not None and action != "redraw":
            print("--drawing goes with `library redraw` only. Nothing was changed.")
            return 2
        if action in ("redraw", "restore"):
            return _redraw_or_restore(lib, action, keys, drawing)
        board_keys = [k for k in keys if k.startswith("b-")]
        item_keys = [k for k in keys if not k.startswith("b-")]
        data = load_boards(lib)
        try:
            items = _resolve_keys(item_keys, list(lib.items), "picture")
            boards = _resolve_keys(board_keys, list(data["boards"]), "board")
        except KeyError as exc:
            print(f"Nothing was changed: {exc.args[0]}.")
            return 1
        if boards and action == "strike":
            print("Boards are not struck. To change a board, plan its part again with --replan-window N (priced and "
                  "asked first), or strike the picture that is wrong. Nothing was changed.")
            return 1
        changed = (lib.approve(items) if action == "approve" else lib.strike(items)) if items else []
        for k in changed:
            it = lib.items[k]
            print(f"  {it.state}: picture {k[:8]} {it.subject}")
        for k in boards:
            data["boards"][k]["state"] = "approved"
            data["boards"][k]["approved"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            v = data["boards"][k]
            print(f"  approved: board {k[:10]} ({v.get('clip', '')} {v.get('board', '')})")
        if boards:
            save_boards(lib, data)
        if action == "strike" and changed:
            print("Struck pictures are never used again; the next run that needs one draws it again (priced and asked).")
        return 0


def _redraw_or_restore(lib: L.Library, action: str, keys: list[str], drawing: str | None) -> int:
    if any(k.startswith("b-") for k in keys):
        print("Boards are not drawn again. To change a board, plan its part again with --replan-window N (priced and "
              "asked first). Nothing was changed.")
        return 1
    try:
        items = _resolve_keys(keys, list(lib.items), "picture")
    except KeyError as exc:
        print(f"Nothing was changed: {exc.args[0]}.")
        return 1
    if action == "restore":
        if len(items) != 1:
            print("Bring back one picture at a time. Nothing was changed.")
            return 2
        try:
            it = lib.restore(items[0])
        except ValueError as exc:
            print(f"Nothing was changed: {exc}.")
            return 1
        print(f"  brought back: the earlier picture of {it.key[:8]} {it.subject} ({it.file}); the newer one is kept.")
        print(f"  It is marked new: look at it, then approve it (python -m sermon_visuals library approve {it.key[:8]}).")
        return 0
    if drawing is not None and not drawing.strip():
        print("--drawing is empty. Say what the picture should show, or leave --drawing out. Nothing was changed.")
        return 2
    if drawing is not None and len(items) != 1:
        print("A corrected description (--drawing) is for one picture at a time: run `library redraw` once per "
              "picture. Nothing was changed.")
        return 2
    changed = lib.redraw(items, drawing)
    for k in changed:
        it = lib.items[k]
        print(f"  to be drawn again: picture {k[:8]} {it.subject}")
        told = it.redraw_as or it.drawn_as
        if told:
            print(f"    it will be drawn as: {told}")
    print("The old picture is kept (python -m sermon_visuals library restore <key> brings it back). Nothing was spent.")
    print("Now run the same studio command again for the clip that uses it. That run draws only the pictures marked "
          "here (pictures marked together share one sheet), shows the price and asks before spending anything.")
    return 0


# ---------------------------------------------------------------- the run

def run_board(cfg: Config, stem: str, *, level: int | None = None, start: float = 0.0, minutes: float | None = None,
              assume_yes: bool = False, plan_only: bool = False, replan: bool = False,
              replan_window: int | None = None, draft: bool = False, preview: bool = False,
              provider: ImageProvider | None = None, words: list[plan.Word] | None = None, confirm=input,
              max_spend: float | None = None, redraw: list[int] | None = None, client=None) -> dict:
    st = cfg.studio
    if not is_whiteboard(st.style):
        raise RuntimeError('Board mode draws in the ink style only; set style = "ink" under [studio]. Nothing was spent.')
    if redraw:
        raise ValueError("--redraw takes beat numbers, which board mode does not have. To draw a board picture again, "
                         "mark it (python -m sermon_visuals library redraw <key>, keys are on the review page; add "
                         "--drawing \"...\" to describe it better) and run again; it is priced and asked first. "
                         "Nothing was spent.")
    if max_spend is not None and not max_spend > 0:
        raise ValueError(f"--max-spend must be more than 0 (got {max_spend}). Nothing was spent.")
    if replan_window is not None and replan_window < 1:
        raise ValueError(f"--replan-window counts from 1 (got {replan_window}). Nothing was spent.")
    settings = run_settings(cfg)
    audio = find_audio(cfg.paths.input_dir, stem)
    if audio is None:
        raise FileNotFoundError(f"No audio named {stem}.* in {cfg.paths.input_dir}")
    work = studio_dir(cfg, stem, start, minutes)
    work.mkdir(parents=True, exist_ok=True)
    full = _duration(audio)
    start = min(max(start, 0.0), max(full - 5, 0))
    length = min(minutes * 60, full - start) if minutes else full - start
    print(f"\nStudio: {stem}  ·  {length / 60:.1f} min from {start / 60:.1f} min  ·  board mode (the filling board)")
    if level is not None:
        print("  Note: --level is ignored in board mode (it has its own fixed layers: scripture band and progress bar).")
    with clip_lock(work):
        return _run(cfg, stem, audio, work, start, length, full, settings, assume_yes=assume_yes, plan_only=plan_only,
                    replan=replan, replan_window=replan_window, draft=draft, preview=preview, provider=provider,
                    words=words, confirm=confirm, max_spend=max_spend, client=client)


def _run(cfg: Config, stem: str, audio: Path, work: Path, start: float, length: float, full: float,
         settings: RunSettings, *, assume_yes: bool, plan_only: bool, replan: bool, replan_window: int | None,
         draft: bool, preview: bool, provider, words, confirm, max_spend: float | None, client) -> dict:
    st = cfg.studio
    bsettings = bp.BoardSettings(max_pictures=settings.max_pictures, max_elements=settings.max_elements,
                                 avoid=bp.settings_from_config(cfg).avoid)

    # 1. word timings (free: local Whisper), exactly as a level run gets them
    words_path = work / "words.json"
    if words is None:
        if words_path.exists():
            words = plan.load_words(words_path)
        else:
            wav = work / "audio.wav"
            plan.cut_audio(audio, wav, start, length)
            words = plan.align_words(wav, st.whisper_model)
            plan.save_words(words, words_path)
    else:
        plan.save_words(words, words_path)
    words = [w for w in words if w.s < length]
    sentences = plan.sentences_from_words(words)
    if not sentences:
        raise RuntimeError("No words were heard in this stretch, so there is nothing to plan. Nothing was spent.")

    # 2. the reference transcript and attribution spans (free: never transcribes)
    edited = edited_transcript(cfg, stem)
    spans = attribution.split_transcript(edited) if edited is not None else None
    cached = cfg.paths.output_dir / stem / "transcript.txt"
    reference = edited or (cached.read_text(encoding="utf-8") if cached.exists() else "")

    # 3. readings, fixed before the board plan
    readings, source = bp.fix_readings(work, sentences)
    need_readings = False
    if readings is None:
        carried = carry_readings(work, start, length, full, sentences)
        if carried is not None:
            readings, source = carried
            bp.save_readings(readings, work / "readings.json")
            source = f"carried over from {source}"
        else:
            need_readings, readings, source = True, [], ""
    if not need_readings:
        print(f"  Scripture readings: {len(readings)} ({source}; edit readings.json in the clip folder to correct them).")

    # 4. the library (read only here) and the windows
    lib = open_library(cfg)
    names = lib.offered_names()
    raw = load_raw(work)
    windows = bp.plan_windows(sentences, readings)
    if replan_window is not None and replan_window > len(windows):
        raise ValueError(f"There is no part {replan_window} to plan again: this stretch is planned in {len(windows)} "
                         f"part(s), numbered 1 to {len(windows)}. Nothing was spent.")
    works = window_work(windows, raw, sentences, readings, replan, replan_window)
    to_ask = [w for ww in works for w in ww.ask]

    # 5. one estimate, one question
    ledger = assets.Ledger(work / "spend.json")
    spent_before = ledger.data["usd"]
    budget = max(3.0, st.budget_usd * length / max(full, 1.0))
    left = budget - spent_before
    cap = min(left, max_spend) if max_spend is not None else left
    parts: list[Part] = []
    if need_readings:
        parts.append(Part("Scripture readings (Claude, 1 small call; none were found in this clip folder or another "
                          "covering it)", bp.readings_estimate(st, length),
                          bp.readings_ceiling(cfg, sentences, reference)))
    ceilings: dict[tuple[int, str], float] = {}
    if to_ask:
        planned = {ww.window.index: ww.done for ww in works}
        for ww in works:
            for w in ww.ask:
                prev_done = planned.get(w.index - 1) if w.part in ("", "a") else None
                prev = prev_done[-1][1].boards[-1] if prev_done and prev_done[-1][1].boards else None
                needs_prev = w.first > sentences[0].id
                ceilings[(w.index, w.part)] = window_ceiling(cfg, w, sentences, reference, prev, needs_prev, readings,
                                                             names, readings_known=not need_readings)
        secs = sum(_window_seconds(w, sentences) for w in to_ask)
        parts.append(Part(f"Plan (Claude, {len(to_ask)} call(s), sentences "
                          + ", ".join(f"{w.first}-{w.last}" for w in to_ask) + ")",
                          bp.board_plan_estimate(st, secs), sum(ceilings.values())))
    resolved = None
    allowance: Part | None = None
    exact: L.ItemEstimate | None = None
    if not to_ask:
        resolved, drops = _resolve(works, words, sentences, readings, spans, bsettings)
        if not draft and not plan_only:
            exact = L.estimate_items(_pictures(resolved), lib, settings.sheet_size, st.image_usd)
            if exact.new_items:
                parts.append(Part(f"Pictures: {exact.new_items} new ({exact.reused} reused, {exact.cached} already in "
                                  f"the library), {exact.sheets} request(s) of up to {settings.sheet_size} and a redraw "
                                  f"reserve of {exact.redraw_reserve}", exact.expected_usd, exact.ceiling_usd))
    elif not draft and not plan_only:
        _, allowance = picture_allowance(length / 60, settings.sheet_size, st.image_usd)
        parts.append(allowance)
    expected = round(sum(p.expected for p in parts), 2)
    worst = _up(sum(p.most for p in parts))  # rounded up to the cent: the run may spend up to exactly this
    if parts:
        print("  Estimate before anything is sent:")
        for p in parts:
            print(f"    {p.what}: about ${p.expected:.2f}, at most ${_up(p.most):.2f}.")
        if draft and to_ask:
            print("    Pictures: free in a draft (grey placeholder shapes); none are asked for.")
        print(f"    Total: about ${expected:.2f}, at most ${worst:.2f}. These are estimates; the exact figures are on "
              "your Anthropic and Google bills.")
        print(f"  Spent so far on this clip: ${spent_before:.2f}.  Budget left for this stretch: ${max(left, 0):.2f} "
              f"(${st.budget_usd:.0f} per full program, pro-rated)"
              + (f";  --max-spend for this run: ${max_spend:.2f}." if max_spend is not None else "."))
        if worst > cap + assets.PENNY_FRACTION:
            why = (f"--max-spend is ${max_spend:.2f}" if max_spend is not None and max_spend <= left
                   else f"only ${max(left, 0):.2f} is left of the ${budget:.2f} budget for this stretch "
                        f"(${st.budget_usd:.0f} per full program, pro-rated)")
            raise RuntimeError(
                f"This run could cost up to ${worst:.2f}, and {why}. Nothing was spent. To go ahead, raise --max-spend "
                f"(or budget_usd under [studio] in config.toml), choose a shorter stretch with --minutes, or use "
                "--draft (the plan only, with free placeholder pictures).")
        if allowance is not None:
            question = (f"  Spend about ${expected:.2f}, at most ${worst:.2f}? The pictures are not known until the "
                        f"plan exists, so ${_up(allowance.most):.2f} is set aside for them and this run will not spend more "
                        f"than ${worst:.2f} in all. [y/N] ")
        else:
            question = f"  Spend about ${expected:.2f} (at most ${worst:.2f})? [y/N] "
        if not assume_yes and confirm(question).strip().lower() not in ("y", "yes"):
            print("  Stopped before spending. Nothing was charged.")
            return {"work": str(work), "stopped": "not approved", "estimate": expected, "most": worst}
    run_cap = min(cap, worst) if parts else 0.0

    def spent_run() -> float:
        return ledger.data["usd"] - spent_before

    # 6. paid: readings, then the plan windows
    if need_readings or to_ask:
        client = client or bp._client(None)   # max_retries=0
    if need_readings:
        most = parts[0].most
        try:
            got, usd = bp.make_readings(cfg, sentences, reference, client=client)
        except bp.StoryboardFailed as exc:
            if exc.charged:
                ledger.add(round(exc.usd if exc.usd is not None else most, 4), readings_calls=1)
            _count_failed_call(ledger, exc, most)
            raise RuntimeError(f"{exc} Spent on this clip so far: ${ledger.data['usd']:.2f}.") from None
        ledger.add(round(usd if usd is not None else most, 4), readings_calls=1)
        readings = got
        bp.save_readings(readings, work / "readings.json")
        print(f"  Scripture readings: {len(readings)} found by Claude and saved to readings.json (edit it to correct them).")
        windows = bp.plan_windows(sentences, readings)
        works = window_work(windows, raw, sentences, readings, replan, replan_window)
        if [w for ww in works for w in ww.ask] != to_ask:  # boundaries moved round a reading: ceilings again
            to_ask = [w for ww in works for w in ww.ask]
            ceilings = {(w.index, w.part): window_ceiling(cfg, w, sentences, reference, None, w.first > sentences[0].id,
                                                          readings, names) for w in to_ask}
    if to_ask:
        planned = {ww.window.index: ww.done for ww in works}
        for ww in works:
            new: list[tuple[bp.Window, bp.BoardPlan]] = []
            for w in ww.ask:
                prev_pairs = new or planned.get(w.index - 1) or []
                prev = prev_pairs[-1][1].boards[-1] if prev_pairs and prev_pairs[-1][1].boards else None
                ctx = bp.WindowContext(sentences, reference, prev)
                most = ceilings.get((w.index, w.part), 0.0)
                allowed = min(most, run_cap - spent_run()) + assets.PENNY_FRACTION
                try:
                    got, _ = bp.call_window(cfg, w, ctx, readings, names, ledger, allowed, client=client, confirm=None)
                except bp.BoardPlanFailed as exc:
                    _count_failed_call(ledger, exc, most)
                    if exc.cut_off:
                        raw["cut_off"] = sorted(set(raw.get("cut_off", [])) | {w.index})
                        save_raw(work, raw)
                        exc = RuntimeError(f"{exc} The next run plans part {w.index} as two halves, priced and asked "
                                           "first.")
                    raise RuntimeError(f"{exc} Parts already planned are saved and will not be paid for again. Spent "
                                       f"on this clip so far: ${ledger.data['usd']:.2f}.") from None
                for gw, gp in got:
                    _put_raw(raw, gw, gp)
                    new.append((gw, gp))
                save_raw(work, raw)
            if new:
                ww.done, ww.ask = new, []
                planned[ww.window.index] = new
        print(f"  Plan made in {len(to_ask)} call(s). Spent on this run so far: ${spent_run():.2f}.")
        resolved, drops = _resolve(works, words, sentences, readings, spans, bsettings)
    _report_plan(resolved, drops)
    plan_path = work / PLAN_NAME
    bp.save_plan(resolved, plan_path)
    summary: dict[str, Any] = {"work": str(work), "storyboard": str(plan_path), "boards": len(resolved.boards),
                               "elements": sum(len(b.elements) for b in resolved.boards), "estimate": expected,
                               "most": worst}
    if plan_only:
        print(bp.format_numbers(bp.board_numbers(resolved)))
        print(f"  Plan only. Board plan: {plan_path}")
        summary["spent"] = ledger.data["usd"]
        return summary

    # 7. pictures, through the library
    pics = _pictures(resolved)
    if draft:
        draft_lib = L.Library(work / "draft_library", "draft")
        draft_ledger = assets.Ledger(work / "draft_library" / "spend_draft.json")  # never the clip's ledger
        with draft_lib:
            results = L.ensure_items(cfg, pics, L.DraftSheet(), draft_ledger, 0.0, settings.sheet_size,
                                     library=draft_lib, image_usd=0.0)
        drawon_cache = draft_lib.folder / "drawon"
    else:
        if exact is None:
            exact = L.estimate_items(pics, lib, settings.sheet_size, st.image_usd)
            for line in exact.lines():
                print(f"  {line}")
        limit = allowance.most if allowance is not None else exact.ceiling_usd
        pictures_cap = max(0.0, min(limit, run_cap - spent_run()))
        if exact.ceiling_usd > pictures_cap + assets.PENNY_FRACTION:
            print(f"  Note: the plan's pictures could cost up to ${exact.ceiling_usd:.2f}, more than the "
                  f"${pictures_cap:.2f} this run may still spend on them. Pictures past that are left out and their "
                  "labels stay as free labels; run again to draw the rest (priced and asked first).")
        if exact.new_items and provider is None:
            provider = _no_hidden_retries(make_provider(cfg))
        with lib:
            results = L.ensure_items(cfg, pics, provider or L.DraftSheet(), ledger, pictures_cap,
                                     settings.sheet_size, library=lib, image_usd=st.image_usd)
        drawon_cache = lib.folder / "drawon"
    for line in results.report.lines():
        print(f"  {line}")
    items = {eid: img for eid, img in results.items() if img is not None}

    # a picture that could not be made is dropped; its label stays as a free label
    by_el = {e.id: b.id for b in resolved.boards for e in b.elements}
    for eid, img in results.items():
        if img is None and eid in by_el:
            board_id = next((b.id for b in resolved.boards if b.element(eid) is not None), None)
            if board_id:
                resolved = bp.apply_change(resolved, bp.ChangeRequest("drop", board_id, eid,
                                                                      results.report.dropped.get(eid, "no picture")),
                                           words, bsettings)
    if not items and pics:
        print("  No pictures could be made: the boards show labels and connectors only.")

    # 8. layout, timeline, render
    scale = 0.5 if preview else 1.0
    W, H = int(st.width * scale) // 2 * 2, int(st.height * scale) // 2 * 2
    btl, final = board_render.build_board_timeline(
        resolved, items, words, length, work / f"board_overlays_{W}", W, H, cache_dir=drawon_cache,
        max_words=cfg.verses.max_words, min_page_seconds=cfg.verses.min_page_seconds, chips=settings.chapter_cards,
        settings=bsettings, lettering_font=st.lettering_font, chapter_cards=settings.chapter_cards)
    bp.save_plan(final, plan_path)
    layouts = {b.id: lay for b, lay in btl.boards}
    _write_json(work / LAYOUT_NAME, {"width": W, "height": H, "boards": {k: v.to_dict() for k, v in layouts.items()}})
    _write_json(work / SCHEDULE_NAME, btl.schedule.to_dict())
    for n in btl.notes:
        print(f"  Note: {n}")

    # 9. review state: every new picture and every board must be approved before the name loses "_unreviewed"
    keys = {b.id: composition_key(b, lay) for b, lay in btl.boards if b.id in btl.schedule.shown}
    used_items = sorted({img.key for img in items.values()})
    unreviewed_items = sorted({img.key for img in items.values() if img.state != "approved"})
    unreviewed_boards: list[str] = []
    if not draft:
        with lib:
            data = load_boards(lib)
            tag = f"{stem}/{work.name}"
            for bid, k in keys.items():
                entry = data["boards"].setdefault(k, {"state": "new", "clip": tag, "board": bid})
                entry.update({"clip": tag, "board": bid})
                if entry.get("state") != "approved":
                    unreviewed_boards.append(k)
            save_boards(lib, data)
            item_page = L.write_review_page(lib, keys=used_items) if used_items else None
    else:
        item_page = None
    unreviewed = bool(unreviewed_items or unreviewed_boards) and not draft
    name = f"{stem}_board{'_draft' if draft else ''}{'_preview' if preview else ''}{'_unreviewed' if unreviewed else ''}"
    out = work / f"{name}.mp4"
    sheet = work / f"{name}_contact_sheet.jpg"
    fps = st.fps
    keep = {bid: _review_frame_time(bid, btl, length, fps) for bid in keys}
    out, frames = board_render.render_board(btl, audio, out, audio_start=start, W=W, H=H, fps=fps, sheet=sheet,
                                            keep=list(keep.values()))
    page = _write_board_review(work, stem, final, btl, keys, frames, keep, unreviewed_boards, item_page, draft)

    # 10. report
    nums = bp.board_numbers(final)
    print(bp.format_numbers(nums))
    print(f"  Landing: the largest gap between an element and its word is {btl.schedule.max_error():.2f} s.")
    summary.update({"video": str(out), "contact_sheet": str(sheet), "layout": str(work / LAYOUT_NAME),
                    "schedule": str(work / SCHEDULE_NAME), "review": str(page), "spent": ledger.data["usd"],
                    "spent_this_run": round(spent_run(), 4), "unreviewed_pictures": unreviewed_items,
                    "unreviewed_boards": unreviewed_boards, "board_keys": keys,
                    "picture_failures": dict(results.report.dropped)})
    _write_json(work / "last_run_board.json", summary)
    print(f"\n  Video:          {out}")
    print(f"  Contact sheet:  {sheet}")
    print(f"  Board plan:     {plan_path}")
    print(f"  Review page:    {page}")
    if unreviewed:
        print(f"  Not yet reviewed: {len(unreviewed_items)} picture(s) and {len(unreviewed_boards)} board(s), so the "
              "video is named _unreviewed. Approve them from the review page (python -m sermon_visuals library "
              "approve <keys>) and run again; nothing is paid for again.")
    elif draft:
        print("  Draft: placeholder pictures, not for publishing.")
    print(f"  Spent on this run: ${spent_run():.2f}.  Total spent on this clip so far: ${ledger.data['usd']:.2f}")
    return summary


def _up(usd: float) -> float:
    """Dollars rounded up to the cent, so a figure shown as "at most" is never below the real ceiling."""
    return math.ceil(round(usd * 100, 6)) / 100


def _window_seconds(w: bp.Window, sentences: list[plan.Sentence]) -> float:
    mine = [s for s in sentences if w.first <= s.id <= w.last]
    return (mine[-1].e - mine[0].s) if mine else 0.0


def _resolve(works: list[WindowWork], words, sentences, readings, spans, bsettings):
    pairs = sorted((p for ww in works for p in ww.done), key=lambda wp: (wp[0].first, wp[0].part))
    return bp.resolve_and_check(pairs, words, sentences, readings, spans, bsettings)


def _pictures(p: bp.ResolvedPlan) -> list:
    return [e for b in p.boards for e in b.elements if e.kind == "picture"]


def _report_plan(p: bp.ResolvedPlan, drops: list) -> None:
    n = sum(len(b.elements) for b in p.boards)
    print(f"  Board plan: {len(p.boards)} board(s), {n} element(s) kept, {len(drops)} dropped.")
    for d in drops:
        print(f"    {d}")
    for note in p.notes:
        print(f"  Note: {note}")


def _no_hidden_retries(provider):
    """The OpenAI SDK retries twice by default; board mode counts every attempt itself, so it gets none. (The Gemini
    SDK's synchronous client does not retry unless asked to.)"""
    c = getattr(provider, "client", None)
    if getattr(provider, "name", "") == "openai" and c is not None and hasattr(c, "with_options"):
        provider.client = c.with_options(max_retries=0)
    return provider


def _write_json(path: Path, data) -> None:
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    tmp.replace(path)


def _review_frame_time(bid: str, btl: board_render.BoardTimeline, length: float, fps: int) -> float:
    """Choose a review time with the board finished and the scripture band settled when possible."""
    schedule = btl.schedule
    shown_start, shown_end = schedule.shown[bid]
    clear = next((c for c in schedule.clears if c.board == bid), None)
    frame = 1.0 / fps
    last_frame = max(0.0, length - frame)
    t_default = (clear.start if clear else min(shown_end, length)) - frame
    t_default = max(0.0, min(t_default, last_frame))

    t = t_default
    ov = next((ov for ov in btl.overlays if ov.start <= t_default <= ov.end), None)
    if ov is not None and (t_default > ov.end - 0.30 or t_default < ov.start + 0.30):
        board_ready = max((slot.end for slot in schedule.board_slots(bid)), default=shown_start)
        plateau_start = max(board_ready, ov.start + 0.32)
        plateau_end = min(t_default, ov.end - 0.32)
        if plateau_start <= plateau_end:
            t = plateau_end
        elif ov.start - frame >= board_ready:
            t = max(board_ready, ov.start - frame)
        else:
            t = (max(board_ready, ov.start) + t_default) / 2

    return round(max(0.0, min(t, last_frame)), 4)


def _write_board_review(work: Path, stem: str, p: bp.ResolvedPlan, btl, keys: dict[str, str], frames: dict,
                        keep: dict[str, float], unreviewed: list[str], item_page: Path | None, draft: bool) -> Path:
    """`board_review.html` in the clip folder: each finished board as shown, every drawn link beside the words it
    cites (and the words naming its two ends), the informational numbers, and the command that approves it."""
    import html

    folder = work / "board_review"
    folder.mkdir(exist_ok=True)
    nums = {n.board: n for n in bp.board_numbers(p)}
    by_board = {b.id: b for b, _ in btl.boards}
    cards = []
    for bid, key in keys.items():
        b = by_board[bid]
        img = folder / f"{bid}.jpg"
        f = frames.get(keep.get(bid))
        if f is not None:
            Image.fromarray(f[::2, ::2]).save(img, quality=88)
        ents = {x.id: x.words for x in b.entities} | {x.id: x.words for x in b.claims}
        rels = {r.id: r for r in b.relations}
        links = []
        for e in b.elements:
            if e.kind not in bp.LINK_KINDS:
                continue
            r = rels.get(e.shows)
            if r is not None:
                links.append(f"<li><b>{html.escape(e.kind)}</b> {html.escape(e.id)}: {html.escape(r.type)} "
                             f"({'stated' if r.stated else 'implied'}), cited: “{html.escape(r.words)}”; from "
                             f"“{html.escape(ents.get(r.source, r.source))}” to “{html.escape(ents.get(r.target, r.target))}”</li>")
            else:
                links.append(f"<li><b>{html.escape(e.kind)}</b> {html.escape(e.id)}: shows "
                             f"“{html.escape(ents.get(e.shows, e.shows))}”</li>")
        labels = [f"“{html.escape(e.text)}”" for e in b.elements if isinstance(e, bp.LabelElement)]
        n = nums.get(bid)
        numbers = (f"main claims drawn {n.main_claims_drawn} of {n.main_claims}; speech covered {n.speech_covered:.0%}; "
                   f"aesthetic {n.aesthetic}" if n else "")
        state = "draft" if draft else ("not yet approved" if key in unreviewed else "approved")
        cmd = "" if draft else f"<pre>python -m sermon_visuals library approve {key[:10]}</pre>"
        cards.append(f'<section class="board"><h2>Board {html.escape(bid)} <small>{b.start:.1f}-{b.end:.1f} s · '
                     f'{state} · <code>{key[:10]}</code></small></h2>'
                     + (f'<img src="board_review/{img.name}" alt="board {html.escape(bid)}">' if img.exists() else "")
                     + f"<p>Labels: {', '.join(labels) or 'none'}</p><p>Links:</p><ul>{''.join(links) or '<li>none</li>'}</ul>"
                     + f"<p><small>{numbers}</small></p>{cmd}</section>")
    items = (f'<p>Pictures used in this run: <a href="{html.escape(item_page.as_uri())}">picture review page</a>.</p>'
             if item_page else "")
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Board review</title>
<style>
:root {{ --bg: #fbfaf7; --fg: #222; --muted: #777; --card: #fff; --line: #ddd; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg: #1d1d1f; --fg: #eee; --muted: #aaa; --card: #2a2a2d; --line: #444; }} }}
body {{ background: var(--bg); color: var(--fg); font: 15px/1.4 system-ui, sans-serif; margin: 0; padding: 16px; }}
.board {{ background: var(--card); border: 1px solid var(--line); border-radius: 8px; padding: 12px; margin: 0 0 16px; }}
.board img {{ max-width: 100%; height: auto; border: 1px solid var(--line); }}
small {{ color: var(--muted); }} pre {{ white-space: pre-wrap; word-break: break-all; }}
</style></head><body>
<h1>Board review: {html.escape(stem)} ({html.escape(work.name)})</h1>
<p>Each board as it stands just before it clears, with every drawn link beside the words he said that it rests on.
Approve a board only if every link says what he teaches; to change one, plan its part again with --replan-window N.</p>
{items}
{''.join(cards)}
</body></html>
"""
    out = work / REVIEW_NAME
    out.write_text(page, encoding="utf-8")
    return out
