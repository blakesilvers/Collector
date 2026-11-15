"""Pins of today's behaviour, taken before the board mode is added (work package 0 of the board design).

Each test here records what the existing level path produces and fails if it changes:

1. golden frames of the ink (light paper) theme: drawn build, puff, paper callout, paper card, paper chapter card,
   paper scripture band and progress bar;
2. SHA-256 of the planner prompts (plan.SYSTEM, plan.SYSTEM_WHITEBOARD, STYLES and the rest of what one storyboard
   call sends);
3. an end-to-end level-3 `studio --draft` run on a 20-second fixture (frozen words.json, storyboard and config,
   free draft pictures, every network call stubbed): storyboard, file names, ledger, rendered and decoded frames;
4. the `studio` command-line options and what `cmd_studio` passes on to run_studio;
5. the config defaults, the example config, and loading with and without `[studio] mode = "levels"`.

The expected values live in tests/fixtures/pins/. To re-pin after an intended change, run
    SV_WRITE_PINS=1 python -m pytest -q tests/test_pins.py
and say in the commit why the old values were wrong. Pins that depend on the toolchain (fonts, Pillow, numpy,
OpenCV, scikit-image, SciPy, ffmpeg, Python, pydantic) record it and are skipped, not failed, on a different one.

Rules for later work, so the new board mode can be added without loosening these pins: a new command-line option
or `run_studio` argument is allowed if it is off (None, False, 0 or empty) when not given; a new config field is
allowed, and `[studio] mode` must default to "levels".
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, fields, is_dataclass
from pathlib import Path

import pytest
from PIL import Image

from sermon_visuals import compose
from sermon_visuals.config import load_config

HERE = Path(__file__).resolve().parent
PINS = HERE / "fixtures" / "pins"
EXAMPLE = HERE.parent / "sermon_visuals" / "config.example.toml"
LOCAL_CONFIG = HERE.parent / "config.toml"  # the owner's own config (git-ignored); checked only if present
WRITE = bool(os.environ.get("SV_WRITE_PINS"))


def _sha(data: bytes | str) -> str:
    return hashlib.sha256(data.encode("utf-8") if isinstance(data, str) else data).hexdigest()


def _pin(name: str, actual):
    """Write `actual` as the pin when SV_WRITE_PINS is set; return the stored pin."""
    path = PINS / name
    if WRITE:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(actual, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    if not path.exists():
        pytest.fail(f"missing pin {path.name}; run with SV_WRITE_PINS=1 to create it")
    return json.loads(path.read_text(encoding="utf-8"))


def _skip_unless_same(stored_env: dict, env: dict, what: str) -> None:
    if stored_env != env:
        diff = {k: (stored_env.get(k), env.get(k)) for k in set(stored_env) | set(env) if stored_env.get(k) != env.get(k)}
        pytest.skip(f"{what} were pinned with a different toolchain: {diff}")


def _version(module: str) -> str | None:
    try:
        return __import__(module).__version__
    except Exception:  # noqa: BLE001 - absent or broken: the drawn build falls back, and that is part of the env
        return None


def _render_env() -> dict:
    """Everything outside this repo that changes rendered pixels. Font file names only (never full paths)."""
    import numpy
    import PIL

    from sermon_visuals.studio import drawon, render
    t = render.Type()
    return {
        "fonts": [Path(f).name for f in (t.display, t.bold, t.sans, t.serif, t.hand, compose.Fonts.resolve().serif,
                                         compose.Fonts.resolve().sans)],
        "pillow": PIL.__version__, "numpy": numpy.__version__, "strokes": drawon.strokes_available(),
        "opencv": _version("cv2"), "scikit-image": _version("skimage"), "scipy": _version("scipy"),
    }


def _ffmpeg_version() -> str:
    out = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True, check=True).stdout
    return out.splitlines()[0]


# ---------- 1. golden frames of the ink (light paper) theme ----------

INK_TIMES = [0.5, 1.2, 2.4, 3.9, 4.15, 4.4, 4.8, 5.3, 6.0, 7.0, 8.5, 9.1, 9.35, 9.7, 10.2, 11.0, 12.5, 14.1, 14.4,
             15.0, 16.0, 18.0, 19.8]


def _ink_drawing(path: Path, objects: int, W: int = 1075, H: int = 605) -> Path:
    """A synthetic ink drawing on white paper: separate objects (black outline, grey wash, hatching, one orange patch),
    or with objects=1 one big subject that fills the sheet."""
    from PIL import ImageDraw
    im = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(im)
    if objects == 1:
        d.ellipse((60, 40, W - 60, H - 40), fill=(150, 150, 150), outline=(20, 20, 20), width=8)
        for k in range(100, W - 100, 22):
            d.line((k, 80, k - 40, H - 80), fill=(40, 40, 40), width=3)
    else:
        for j in range(objects):
            cx, cy, r = (0.18 + 0.64 * j / max(objects - 1, 1)) * W, H * (0.5 + 0.08 * (-1) ** j), W * 0.09
            d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(160, 160, 160), outline=(20, 20, 20), width=7)
            d.rectangle((cx - r * 0.4, cy - r * 0.3, cx + r * 0.2, cy + r * 0.1), fill=(225, 120, 40))
            for k in range(-int(r) + 10, int(r) - 10, 14):
                d.line((cx + k, cy - r * 0.6, cx + k - 12, cy + r * 0.6), fill=(30, 30, 30), width=3)
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path)
    return path


def _ink_timeline(tmp: Path, drawon_cache: Path | None = None):
    """20 s in the ink theme: an opening picture under a scripture reading (paper band), a picture drawn on item by
    item with a key phrase that waits for it, a picture that puffs in with a paper card, and a picture drawn on under
    the second chapter's paper chapter card (14 s); progress bar on. (A puff never comes under a chapter card or a
    reading, so those have shots of their own.)"""
    from sermon_visuals.studio import plan, render
    from sermon_visuals.studio.theme import INK
    from sermon_visuals.verses import PAPER_BAND, Scripture, build_overlays
    one = _ink_drawing(tmp / "one.png", 1)
    three = _ink_drawing(tmp / "three.png", 3)
    two = _ink_drawing(tmp / "two.png", 2, W=1200, H=675)
    verses = build_overlays([Scripture(start=1.0, end=3.8, reference="Luke 2:8", version="KJV",
                                       text="And there were in the same country shepherds abiding in the field, keeping "
                                            "watch over their flock by night.")],
                            tmp / "verses", 960, 540, compose.Fonts.resolve(), band=PAPER_BAND)
    card = plan.Card(type="list", title="Three reasons", items=[
        plan.CardItem(label="No date given", detail="Scripture is silent"), plan.CardItem(label="No feast kept", detail=""),
        plan.CardItem(label="Shepherds outdoors", detail="Not in December")])
    return render.Timeline(
        duration=20.0,
        shots=[render.ShotSpec(0.0, 4.0, one), render.ShotSpec(4.0, 9.0, three, onsets=(0.4, 1.3, 2.2)),
               render.ShotSpec(9.0, 14.0, two, entrance="puff", onsets=(0.3, 1.1)),
               render.ShotSpec(14.0, 20.0, three, onsets=(0.5, 1.5))],
        callouts=[render.Callout(words=[("Nobody", 5.0), ("kept", 5.3), ("it", 5.6), ("then.", 5.9)], end=8.7)],
        cards=[render.CardSpec(card=card, start=9.6, end=13.8, item_times=[10.0, 11.0, 12.0])],
        chapters=[render.ChapterMark(1, "A loaded question", 0.0), render.ChapterMark(2, "Counting the months", 14.0)],
        verses=verses, theme=INK, drawon_cache=drawon_cache,
    )


def _ink_frames(tmp: Path, drawon_cache: Path | None = None) -> tuple[dict, list[str]]:
    from sermon_visuals.studio import render
    r = render.Renderer(_ink_timeline(tmp, drawon_cache), 960, 540, 24)
    frames, builds = {}, []
    for t in INK_TIMES:
        frames[f"{t:.2f}"] = _sha(r.frame(t).tobytes())
        if r._build is not None and (not builds or builds[-1] is not r._build):
            builds.append(r._build)  # kept alive, so two builds are never confused by a reused id()
    r.close()
    return frames, ["puff" if b.puff else "draw" for b in builds]


def test_ink_theme_looks_exactly_as_before(tmp_path: Path):
    """Frames of a fixed ink-theme timeline must match, pixel for pixel, what the renderer drew when they were pinned."""
    frames, builds = _ink_frames(tmp_path / "a")
    # the pin is only worth having if it covers both kinds of drawn build
    assert builds == ["draw", "puff", "draw"], builds
    pin = _pin("ink_theme_frames.json", {"env": _render_env(), "frames": frames})
    _skip_unless_same(pin["env"], _render_env(), "the ink-theme frames")
    assert frames == pin["frames"]
    # the drawn build's on-disk analysis cache must not change what is drawn
    cache = tmp_path / "cache"
    assert _ink_frames(tmp_path / "b", cache)[0] == pin["frames"]
    assert _ink_frames(tmp_path / "c", cache)[0] == pin["frames"]  # second time from the cache


# ---------- 2. the planner prompts ----------

class _FakeStream:
    def __init__(self, board):
        self.board = board

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get_final_message(self):
        class Message:
            stop_reason = "end_turn"
            usage = None
            content = []
        m = Message()
        m.parsed_output = self.board
        return m


class _FakeClaude:
    """Stands in for anthropic.Anthropic(): records the arguments of the one streamed call and never sends anything."""

    def __init__(self, board):
        self.calls: list[dict] = []
        outer = self

        class Messages:
            def stream(self, **kw):
                outer.calls.append(kw)
                return _FakeStream(board)
        self.messages = Messages()


def _plan_sentences():
    from sermon_visuals.studio import plan
    words = plan.load_words(PINS / "draft_run" / "words.json")
    return plan.sentences_from_words(words)


def _example_cfg(tmp: Path, style: str | None = None):
    text = EXAMPLE.read_text(encoding="utf-8")
    if style is not None:
        text, n = re.subn(r'^style = "graphic"', f'style = "{style}"', text, count=1, flags=re.M)
        assert n == 1
    (tmp / "config.toml").write_text(text, encoding="utf-8")
    return load_config(tmp / "config.toml")


def _prompt_pins(tmp: Path) -> dict:
    from sermon_visuals import imagegen
    from sermon_visuals.studio import assets, plan
    from sermon_visuals.studio.levels import LEVEL_BLURBS, LEVELS, STYLES, layers_for
    sentences = _plan_sentences()
    out = {
        "plan.SYSTEM": _sha(plan.SYSTEM),
        "plan.SYSTEM_WHITEBOARD": _sha(plan.SYSTEM_WHITEBOARD),
        "plan.WHITEBOARD_SCENE": _sha(plan.WHITEBOARD_SCENE),
        "levels.STYLES": _sha(json.dumps(STYLES, sort_keys=True)),
        "levels.STYLES[name]": {k: _sha(v) for k, v in STYLES.items()},
        "levels.LEVELS": _sha(json.dumps({k: asdict(v) for k, v in LEVELS.items()}, sort_keys=True)),
        "levels.LEVEL_BLURBS": _sha(json.dumps(LEVEL_BLURBS, sort_keys=True)),
        "plan.MAX_TOKENS": plan.MAX_TOKENS,
        "plan.REFERENCE_ALLOWANCE": plan.REFERENCE_ALLOWANCE,
        "plan.REQUEST_OVERHEAD_TOKENS": plan.REQUEST_OVERHEAD_TOKENS,
        "system_for": {s: _sha(plan.system_for(s)) for s in ("graphic", "ink", "woodcut", "painterly", "Ink ", "my own style")},
        "storyboard_model": {s: plan.storyboard_model(s).__name__ for s in ("graphic", "ink", "my own style")},
        "requests": {}, "calls": {}, "guards": {}, "image_prompts": {},
    }
    for style in ("graphic", "ink"):
        d = tmp / style
        d.mkdir()
        cfg = _example_cfg(d, style)
        for level in (1, 3, 5):
            layers = layers_for(level, {})
            req = plan._request(cfg, sentences, "A reference transcript.\nWith two lines.", layers, cfg.studio.direction)
            out["requests"][f"{style}/L{level}"] = _sha(req)
        board = plan.Storyboard.model_validate_json((PINS / "draft_run" / "storyboard_L3.json").read_text(encoding="utf-8"))
        fake = _FakeClaude(plan.storyboard_model(style).model_validate(board.model_dump()))
        made, usd = plan.make_storyboard(cfg, sentences, "A reference transcript.", layers_for(3, {}), "Keep it plain.", client=fake)
        assert type(made) is plan.Storyboard and made == board and usd is None and len(fake.calls) == 1
        kw = dict(fake.calls[0])
        out["calls"][style] = {
            "keys": sorted(kw), "model": kw["model"], "max_tokens": kw["max_tokens"], "output_config": kw["output_config"],
            "system": _sha(json.dumps(kw["system"], sort_keys=True)), "messages": _sha(json.dumps(kw["messages"], sort_keys=True)),
            "output_format": kw["output_format"].__name__,
        }
        guard = imagegen.content_guard(cfg)
        out["guards"][style] = _sha(guard)
        out["image_prompts"][style] = _sha(assets.image_prompt(STYLES[style], "A scroll on a table.", guard))
    return out


def test_planner_prompts_are_unchanged(tmp_path: Path):
    """The exact text every storyboard call sends (system prompt, request, call arguments), the style sentences and the
    level presets. A change here changes every plan, and every picture's file name."""
    actual = _prompt_pins(tmp_path)
    assert actual == _pin("planner_prompts.json", actual)


def _schemas() -> dict:
    from sermon_visuals.studio import plan
    return {m.__name__: _sha(json.dumps(m.model_json_schema(), sort_keys=True))
            for m in (plan.Storyboard, plan.WhiteboardStoryboard, plan.Beat, plan.WhiteboardBeat)}


def test_storyboard_reply_schema_is_unchanged():
    """The reply shape Claude is asked for (pydantic's JSON schema of the storyboard models)."""
    import pydantic
    env = {"pydantic": pydantic.VERSION}
    pin = _pin("storyboard_schema.json", {"env": env, "schemas": _schemas()})
    _skip_unless_same(pin["env"], env, "the storyboard schemas")
    assert _schemas() == pin["schemas"]


# ---------- 3. an end-to-end level-3 --draft run, nothing sent anywhere ----------

DRAFT_STEM = "pins_draft"
DRAFT_SECONDS = 20.5


def _sine_wav(path: Path, seconds: float, rate: int = 16000) -> Path:
    """A plain tone written with the standard library (not ffmpeg), so the input audio is the same everywhere."""
    import wave

    import numpy as np
    t = np.arange(int(seconds * rate)) / rate
    pcm = (np.sin(2 * np.pi * 220 * t) * 6000 * (0.6 + 0.4 * np.sin(2 * np.pi * 0.5 * t))).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())
    return path


class _NoNetwork(RuntimeError):
    pass


def _forbid(what: str):
    def refuse(*a, **k):
        raise _NoNetwork(f"the pinned draft run tried to use {what}")
    return refuse


def _draft_run(root: Path, style: str, extra: tuple[str, ...] = ()) -> dict:
    """Run `studio pins_draft --level 3 --draft` (plus `extra`) through the command line, with the frozen fixture in
    the clip folder and every way out to the network replaced by something that raises. Returns what it left behind."""
    import contextlib
    import io
    import socket

    import anthropic

    from sermon_visuals import cli, imagegen, transcribe
    from sermon_visuals.studio import assets, plan, render
    src = PINS / "draft_run"
    cfg_text = (src / "config.fixture.toml").read_text(encoding="utf-8")  # a frozen copy of config.example.toml
    cfg_text, n = re.subn(r'^style = "graphic"', f'style = "{style}"', cfg_text, count=1, flags=re.M)
    assert n == 1
    (root / "config.toml").write_text(cfg_text, encoding="utf-8")
    (root / "programs").mkdir()
    (root / "assets").mkdir()
    _sine_wav(root / "programs" / f"{DRAFT_STEM}.wav", DRAFT_SECONDS)
    shutil.copyfile(src / "transcript.txt", root / "programs" / f"{DRAFT_STEM}.txt")
    work = root / "output" / DRAFT_STEM / "studio" / "full"
    work.mkdir(parents=True)
    for name in ("words.json", "storyboard_L3.json"):
        shutil.copyfile(src / name, work / name)

    rendered = hashlib.sha256()
    count = [0]
    real_frame = render.Renderer.frame

    def frame(self, t):  # observe every frame handed to ffmpeg; changes nothing
        f = real_frame(self, t)
        rendered.update(f.tobytes())
        count[0] += 1
        return f

    with pytest.MonkeyPatch.context() as mp:
        for name in ("connect", "connect_ex", "sendto"):
            mp.setattr(socket.socket, name, _forbid("the network"))
        mp.setattr(socket, "create_connection", _forbid("the network"))
        mp.setattr(anthropic, "Anthropic", _forbid("Claude"))
        mp.setattr(imagegen, "make_provider", _forbid("a paid picture model"))
        mp.setattr(assets, "OmniMotion", _forbid("a paid video model"))
        mp.setattr(plan, "align_words", _forbid("Whisper"))
        mp.setattr(transcribe, "get_transcript", _forbid("transcription"))
        mp.setattr(render.Renderer, "frame", frame)
        for key in ("ANTHROPIC_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY"):
            mp.delenv(key, raising=False)
        mp.setenv("ANTHROPIC_API_KEY", "not-a-real-key")  # cmd_studio asks for it even for a draft
        mp.setattr("builtins.input", _forbid("a question to the owner"))
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            code = cli.main(["-c", str(root / "config.toml"), "studio", DRAFT_STEM, "--level", "3", "--draft", *extra])
    assert code == 0, printed.getvalue()
    report = printed.getvalue().replace(str(work), "<work>").replace("\\", "/").splitlines()
    assert "  Key phrases: 1 will be shown, 0 dropped." in report  # the fixture exercises the key phrase layer

    files = sorted(p.relative_to(work).as_posix() for p in work.rglob("*") if p.is_file())
    hashed = {}
    for name in files:
        if name.endswith(".mp4") or name.endswith(".npz") or name == "last_run.json":
            continue  # container bytes are not promised; npz zips carry a time stamp; last_run.json holds full paths
        hashed[name] = _sha((work / name).read_bytes())
    last = json.loads((work / "last_run.json").read_text(encoding="utf-8"))
    for k, v in list(last.items()):
        if isinstance(v, str) and Path(v).is_absolute():
            last[k] = Path(v).relative_to(work).as_posix() if Path(v) != work else "."
    video = work / f"{DRAFT_STEM}_L3_draft{'_preview' if '--preview' in extra else ''}.mp4"
    assert video.exists()
    decoded = subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-map", "0:v", "-f", "framemd5", "-"],
                             capture_output=True, text=True, check=True).stdout
    audio = subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-map", "0:a", "-f", "md5", "-"],
                           capture_output=True, text=True, check=True).stdout.strip()
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_name,width,height,r_frame_rate,"
                            "pix_fmt,sample_rate,channels", "-of", "json", str(video)], capture_output=True, text=True, check=True)
    frame_lines = [ln for ln in decoded.splitlines() if ln and not ln.startswith("#")]
    return {
        "report": report,
        "files": files,
        "hashes": hashed,
        "storyboard": json.loads((work / "storyboard_L3.json").read_text(encoding="utf-8")),
        "spend": json.loads((work / "spend.json").read_text(encoding="utf-8")) if (work / "spend.json").exists() else None,
        "last_run": last,
        "rendered": {"frames": count[0], "sha256": rendered.hexdigest()},
        "decoded": {"frames": len(frame_lines), "framemd5_sha256": _sha("\n".join(frame_lines)), "audio": audio,
                    "streams": json.loads(probe.stdout)["streams"]},
    }


@pytest.fixture(scope="module")
def draft_runs(tmp_path_factory):
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        pytest.skip("ffmpeg not installed")
    # the house style at full size; the default style as a --preview (half size), which also pins that flag
    return {"graphic": _draft_run(tmp_path_factory.mktemp("draft_graphic"), "graphic", ("--preview",)),
            "ink": _draft_run(tmp_path_factory.mktemp("draft_ink"), "ink")}


def _draft_pin(draft_runs) -> dict:
    return _pin("draft_run_level3.json", {
        "env": {**_render_env(), "python": f"{sys.version_info.major}.{sys.version_info.minor}"},
        "ffmpeg": _ffmpeg_version(), "runs": draft_runs})


@pytest.mark.parametrize("style", ["graphic", "ink"])
def test_level3_draft_run_is_unchanged(draft_runs, style):
    """Storyboard, file names (each picture is named after its exact prompt), ledger, last_run.json, the printed run
    report and every rendered frame of a level-3 draft run, for the house (ink) style at full size and the default
    style as a half-size --preview."""
    run, pin = draft_runs[style], _draft_pin(draft_runs)["runs"][style]
    # toolchain-free parts first: what was planned, the pictures' file names (from their prompts) and what was spent
    assert run["storyboard"] == pin["storyboard"]
    assert [f for f in run["files"] if "/drawon/" not in f] == [f for f in pin["files"] if "/drawon/" not in f]
    assert run["spend"] == pin["spend"]
    assert run["last_run"] == pin["last_run"]
    stored = _draft_pin(draft_runs)
    _skip_unless_same(stored["env"], {**_render_env(), "python": f"{sys.version_info.major}.{sys.version_info.minor}"},
                      "the draft run's pictures and frames")
    assert run["report"] == pin["report"]  # says whether the pen-stroke packages are installed
    assert run["files"] == pin["files"]  # the drawn build's cache is named after the picture's pixels
    assert run["hashes"] == pin["hashes"]
    assert run["rendered"] == pin["rendered"]


@pytest.mark.parametrize("style", ["graphic", "ink"])
def test_level3_draft_video_decodes_as_before(draft_runs, style):
    """The decoded video frames and audio of the same run, with this machine's ffmpeg."""
    stored = _draft_pin(draft_runs)
    _skip_unless_same({"render": stored["env"], "ffmpeg": stored["ffmpeg"]},
                      {"render": {**_render_env(), "python": f"{sys.version_info.major}.{sys.version_info.minor}"},
                       "ffmpeg": _ffmpeg_version()}, "the decoded video")
    assert draft_runs[style]["decoded"] == stored["runs"][style]["decoded"]


# ---------- 4. the studio command line ----------

def _studio_parser():
    import argparse

    from sermon_visuals.cli import build_parser
    p = build_parser()
    sub = next(a for a in p._actions if isinstance(a, argparse._SubParsersAction))
    return p, sub


def _describe(action) -> dict:
    t = action.type
    return {
        "option_strings": list(action.option_strings), "dest": action.dest, "action": type(action).__name__,
        "default": action.default, "const": action.const, "nargs": action.nargs, "required": action.required,
        "choices": list(action.choices) if action.choices is not None else None, "metavar": action.metavar,
        "help": action.help, "type": getattr(t, "__name__", repr(t)) if t is not None else None,
    }


def _cli_now() -> dict:
    p, sub = _studio_parser()
    studio = sub.choices["studio"]
    return {
        "commands": [{"name": a.dest, "help": a.help} for a in sub._choices_actions],
        "global": [_describe(a) for a in p._actions if a.option_strings],
        "studio": [_describe(a) for a in studio._actions],
        "studio_defaults": {k: v for k, v in sorted(vars(studio.parse_args(["about_christmas"])).items()) if k != "fn"},
    }


def test_studio_command_line_options_are_unchanged():
    """Every existing `studio` option keeps its name, default, type, choices and help. New options may be added (the
    board mode adds some) only if they are off when not given."""
    now = _cli_now()
    pin = _pin("cli_studio.json", now)
    assert [c for c in pin["commands"] if c not in now["commands"]] == []  # new commands may be added
    assert now["global"] == pin["global"]
    pinned = {tuple(a["option_strings"]) or (a["dest"],): a for a in pin["studio"]}
    current = {tuple(a["option_strings"]) or (a["dest"],): a for a in now["studio"]}
    for key, a in pinned.items():
        assert current.get(key) == a, key
    for key in set(current) - set(pinned):
        assert not current[key]["default"], f"new studio option {key} must be off by default"
    for k, v in pin["studio_defaults"].items():
        assert now["studio_defaults"][k] == v, k
    for k in set(now["studio_defaults"]) - set(pin["studio_defaults"]):
        assert not now["studio_defaults"][k], k


def test_studio_help_text_is_unchanged(monkeypatch):
    """`studio --help` exactly as printed today (at 100 columns), minus any option added later (which must be off by
    default: the test above checks that)."""
    monkeypatch.setenv("COLUMNS", "100")
    pin_opts = {tuple(a["option_strings"]) for a in json.loads((PINS / "cli_studio.json").read_text(encoding="utf-8"))["studio"]} \
        if (PINS / "cli_studio.json").exists() and not WRITE else None
    _, sub = _studio_parser()
    studio = sub.choices["studio"]
    if pin_opts is not None:  # leave out options that were not there when this was pinned
        extra = [a for a in studio._actions if a.option_strings and tuple(a.option_strings) not in pin_opts]
        for a in extra:
            studio._remove_action(a)
            for g in studio._action_groups:
                if a in g._group_actions:
                    g._group_actions.remove(a)
    text = studio.format_help()
    env = {"python": f"{sys.version_info.major}.{sys.version_info.minor}"}
    pin = _pin("cli_studio_help.json", {"env": env, "help": text.splitlines()})
    _skip_unless_same(pin["env"], env, "argparse help texts")
    assert text.splitlines() == pin["help"]


def _cmd_studio_calls(tmp: Path, monkeypatch) -> dict:
    from sermon_visuals import cli
    from sermon_visuals.studio import run as studio_run
    (tmp / "config.toml").write_text(EXAMPLE.read_text(encoding="utf-8"), encoding="utf-8")
    calls: list[dict] = []

    def fake_run_studio(cfg, stem, **kw):
        calls.append({"cfg": type(cfg).__name__, "stem": stem, **kw})
        return {}
    monkeypatch.setattr(studio_run, "run_studio", fake_run_studio)
    for key in ("ANTHROPIC_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    cases = {
        "no keys, draft": ["studio", "about_christmas", "--draft"],
        "plain": ["studio", "about_christmas"],
        "draft": ["studio", "about_christmas", "--draft"],
        "every option": ["studio", "about_christmas", "--level", "3", "--minutes", "0.62", "--start", "4.35", "--draft",
                         "--preview", "--plan-only", "--replan", "--redraw", "5, 17", "--yes"],
    }
    out = {}
    for name, argv in cases.items():
        if name == "plain":
            monkeypatch.setenv("ANTHROPIC_API_KEY", "not-a-real-key")
            monkeypatch.setenv("GEMINI_API_KEY", "not-a-real-key")
        calls.clear()
        code = cli.main(["-c", str(tmp / "config.toml"), *argv])
        out[name] = {"code": code, "calls": calls[:]}
    return out


def test_cmd_studio_passes_the_same_arguments(tmp_path: Path, monkeypatch):
    """What `cmd_studio` hands to run_studio for each existing option (run_studio itself replaced; nothing runs). A new
    argument may be passed only with an off value (None, False, 0, empty) when its option is not given."""
    now = _cmd_studio_calls(tmp_path, monkeypatch)
    pin = _pin("cli_studio_calls.json", now)
    assert set(now) == set(pin)
    for name, p in pin.items():
        n = now[name]
        assert n["code"] == p["code"] and len(n["calls"]) == len(p["calls"]), name
        for got, want in zip(n["calls"], p["calls"]):
            for k, v in want.items():
                assert got.get(k, object()) == v, (name, k)
            for k in set(got) - set(want):
                assert not got[k], f"{name}: new run_studio argument {k}={got[k]!r} must be off when not asked for"


# ---------- 5. config defaults and loading ----------

def _plain(value, root: Path | None = None):
    """JSON-ready copy of a config value; paths under `root` become relative, so no machine path is pinned."""
    if is_dataclass(value):
        return {f.name: _plain(getattr(value, f.name), root) for f in fields(value)}
    if isinstance(value, dict):
        return {str(k): _plain(v, root) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v, root) for v in value]
    if isinstance(value, Path):
        if root is not None:
            try:
                return "<root>/" + value.relative_to(root).as_posix()
            except ValueError:
                pass
        return value.as_posix()
    return value


def _defaults() -> dict:
    from sermon_visuals import config as C
    return {cls.__name__: _plain(cls()) for cls in (C.Ministry, C.Style, C.Extract, C.Transcribe, C.Images, C.Compose,
                                                    C.Video, C.Verses, C.Illustrate, C.Studio)}


def _assert_pinned_fields(now: dict, pin: dict, where: str) -> None:
    """Every pinned field keeps its value. New fields may appear; a new `mode` must be "levels"."""
    for section, values in pin.items():
        assert section in now, f"{where}: [{section}] is gone"
        for k, v in values.items():
            assert now[section].get(k, object()) == v, f"{where}: {section}.{k}"
        for k in set(now[section]) - set(values):
            if k == "mode":
                assert now[section][k] == "levels", f"{where}: {section}.mode must default to \"levels\""


def test_config_defaults_are_unchanged():
    """The defaults in code, used when config.toml leaves a setting out."""
    now = _defaults()
    _assert_pinned_fields(now, _pin("config_defaults.json", now), "defaults in code")


def test_example_config_loads_as_before(tmp_path: Path):
    """config.example.toml (what `init` writes) loads to the same settings."""
    (tmp_path / "config.toml").write_text(EXAMPLE.read_text(encoding="utf-8"), encoding="utf-8")
    cfg = load_config(tmp_path / "config.toml")
    now = _plain(cfg, tmp_path)
    _assert_pinned_fields(now, _pin("config_example.json", now), "config.example.toml")


def _load_with_mode(path: Path, monkeypatch, mode: str | None):
    """Load a config file as it is, or as if its [studio] table also said `mode = "<mode>"`, without writing to it."""
    import tomllib

    from sermon_visuals import config as C
    real = tomllib.load

    class WithMode:
        @staticmethod
        def load(f):
            raw = real(f)
            if mode is not None:
                raw.setdefault("studio", {})["mode"] = mode
            return raw
    with monkeypatch.context() as m:
        m.setattr(C, "tomllib", WithMode)
        return C.load_config(path)


@pytest.mark.parametrize("which", ["example", "local"])
def test_config_loads_the_same_with_and_without_levels_mode(tmp_path: Path, monkeypatch, which):
    """Adding `[studio] mode = "levels"` (the board design's switch, at its default) changes no setting, for the
    example config and, when it is present on this machine, the owner's own config.toml (read only)."""
    if which == "example":
        path = tmp_path / "config.toml"
        path.write_text(EXAMPLE.read_text(encoding="utf-8"), encoding="utf-8")
    else:
        path = LOCAL_CONFIG
        if not path.exists():
            pytest.skip("no local config.toml on this machine")
    before = path.read_bytes()
    plain = _plain(_load_with_mode(path, monkeypatch, None))
    with_mode = _plain(_load_with_mode(path, monkeypatch, "levels"))
    assert path.read_bytes() == before
    with_mode["studio"].pop("mode", None)
    plain["studio"].pop("mode", None)
    assert with_mode == plain
