"""Load config.toml into a plain, validated structure."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Paths:
    root: Path
    input_dir: Path
    output_dir: Path
    assets_dir: Path


@dataclass
class Ministry:
    program_name: str = "Program"
    speaker: str = ""
    organization: str = ""
    audience_notes: str = ""
    logo: Path | None = None
    speaker_photo: Path | None = None


@dataclass
class Style:
    prompt: str = ""
    negative: str = "No text, letters, numbers, logos or watermarks anywhere in the image."
    reference_images: list[Path] = field(default_factory=list)
    depict_christ: bool = False
    avoid: list[str] = field(default_factory=list)


@dataclass
class Extract:
    model: str = "claude-opus-5-5"
    effort: str = "medium"
    pull_quotes: int = 3
    visual_concepts: int = 2


@dataclass
class Transcribe:
    provider: str = "gemini"
    model: str = "gemini-3.5-flash-lite"


@dataclass
class Images:
    provider: str = "gemini"
    gemini_model: str = "gemini-3.1-flash-image"
    openai_model: str = "gpt-image-2"
    candidates: int = 2
    image_size: str = "2K"
    recompose: bool = True


@dataclass
class Compose:
    formats: list[str] = field(default_factory=lambda: ["youtube", "square", "vertical"])
    font_serif: str = "auto"
    font_sans: str = "auto"


@dataclass
class Video:
    enabled: bool = True
    burn_captions: bool = True
    show_verses: bool = True


@dataclass
class Verses:
    enabled: bool = True
    max_words: int = 55
    min_page_seconds: float = 4.0


@dataclass
class Illustrate:
    segment_seconds: int = 60
    min_seconds: float = 8.0
    plan_model: str = "gemini-3.6-flash"
    style: str = (
        "Hand-drawn black ink marker sketch on off-white paper, loose confident linework, light cross-hatching, "
        "generous white space, one accent colour (burnt orange) used sparingly, the feel of a whiteboard illustrator's drawing."
    )
    reference_images: list[Path] = field(default_factory=list)
    chain_reference: bool = True
    fps: int = 24
    crossfade: float = 0.6
    push_in: bool = True
    title_seconds: float = 4.0


@dataclass
class Studio:
    level: int = 3
    budget_usd: float = 200.0
    style: str = "graphic"
    direction: str = ""
    lettering_font: str = ""  # hand lettering in the ink style; empty = Segoe Print Bold (see studio.render.LETTERING_FONT)
    # Whiteboard styles (ink) only: a fixed reference kit of pictures (relative to assets_dir) sent with every picture
    # request instead of the first two pictures of the run. Empty = the first two pictures are the style anchors.
    style_refs: list[Path] = field(default_factory=list)
    fps: int = 24
    width: int = 1920
    height: int = 1080
    whisper_model: str = "small.en"
    motion_model: str = "gemini-omni-1.2-flash"
    motion_resolution: str = "720p"
    workers: int = 4
    image_usd: float = 0.10
    video_usd_per_second: float = 0.07
    storyboard_usd: float = 0.60  # rough estimate per half hour of audio, shown before the plan is made
    # Claude prices in US dollars per million tokens, used to record what a storyboard actually cost from the
    # token counts Claude reports. Claude Opus 5.5 (the default extract.model) list prices as of 2026-11-03;
    # the cache-write figure assumes the usual 1.25x of the input price. Update these if the model or prices change.
    claude_input_usd_per_mtok: float = 4.00
    claude_output_usd_per_mtok: float = 20.00
    claude_cache_write_usd_per_mtok: float = 5.00
    claude_cache_read_usd_per_mtok: float = 0.20
    layers: dict = field(default_factory=dict)
    # "levels" (levels 1 to 5, as before) or "board" (the filling board; `studio --board` does the same for one run).
    mode: str = "levels"
    board: dict = field(default_factory=dict)  # the [studio.board] table; read by studio.board_run


@dataclass
class Config:
    paths: Paths
    ministry: Ministry
    style: Style
    extract: Extract
    transcribe: Transcribe
    images: Images
    compose: Compose
    video: Video
    verses: Verses
    illustrate: Illustrate
    studio: Studio


def _asset(assets_dir: Path, name: str | None) -> Path | None:
    if not name:
        return None
    p = assets_dir / name
    return p if p.exists() else None


def load_config(path: str | os.PathLike = "config.toml") -> Config:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python -m sermon_visuals init` to create one from config.example.toml."
        )
    with path.open("rb") as f:
        raw = tomllib.load(f)
    root = path.resolve().parent

    p = raw.get("paths", {})
    paths = Paths(
        root=root,
        input_dir=root / p.get("input_dir", "programs"),
        output_dir=root / p.get("output_dir", "output"),
        assets_dir=root / p.get("assets_dir", "assets"),
    )
    m = raw.get("ministry", {})
    ministry = Ministry(
        program_name=m.get("program_name", "Program"),
        speaker=m.get("speaker", ""),
        organization=m.get("organization", ""),
        audience_notes=" ".join(m.get("audience_notes", "").split()),
        logo=_asset(paths.assets_dir, m.get("logo")),
        speaker_photo=_asset(paths.assets_dir, m.get("speaker_photo")),
    )
    s = raw.get("style", {})
    refs = [paths.assets_dir / r for r in s.get("reference_images", [])]
    missing = [str(r) for r in refs if not r.exists()]
    if missing:
        raise FileNotFoundError(f"style.reference_images not found: {', '.join(missing)}")
    style = Style(
        prompt=" ".join(s.get("prompt", "").split()),
        negative=s.get("negative", Style.negative),
        reference_images=refs,
        depict_christ=bool(s.get("depict_christ", False)),
        avoid=list(s.get("avoid", [])),
    )
    e = raw.get("extract", {})
    extract = Extract(**{k: e[k] for k in Extract.__dataclass_fields__ if k in e})
    t = raw.get("transcribe", {})
    transcribe = Transcribe(**{k: t[k] for k in Transcribe.__dataclass_fields__ if k in t})
    i = raw.get("images", {})
    images = Images(**{k: i[k] for k in Images.__dataclass_fields__ if k in i})
    c = raw.get("compose", {})
    compose = Compose(**{k: c[k] for k in Compose.__dataclass_fields__ if k in c})
    v = raw.get("video", {})
    video = Video(**{k: v[k] for k in Video.__dataclass_fields__ if k in v})
    ve = raw.get("verses", {})
    verses = Verses(**{k: ve[k] for k in Verses.__dataclass_fields__ if k in ve})
    il = raw.get("illustrate", {})
    il_refs = [paths.assets_dir / r for r in il.get("reference_images", [])]
    missing = [str(r) for r in il_refs if not r.exists()]
    if missing:
        raise FileNotFoundError(f"illustrate.reference_images not found: {', '.join(missing)}")
    illustrate = Illustrate(
        **{k: il[k] for k in Illustrate.__dataclass_fields__ if k in il and k not in ("reference_images", "style")},
        reference_images=il_refs,
        style=" ".join(il.get("style", Illustrate.style).split()),
    )

    if images.provider not in ("gemini", "openai"):
        raise ValueError(f"images.provider must be gemini or openai, got {images.provider!r}")
    if transcribe.provider not in ("gemini", "openai", "none"):
        raise ValueError(f"transcribe.provider must be gemini, openai or none, got {transcribe.provider!r}")
    bad = [f for f in compose.formats if f not in ("youtube", "square", "vertical")]
    if bad:
        raise ValueError(f"compose.formats has unknown entries: {bad}")

    sd = raw.get("studio", {})
    studio = Studio(**{k: sd[k] for k in Studio.__dataclass_fields__ if k in sd and k != "style_refs"})
    if studio.lettering_font and not Path(studio.lettering_font).is_absolute():
        for directory in (paths.root, paths.assets_dir):
            candidate = directory / studio.lettering_font
            if candidate.exists():
                studio.lettering_font = str(candidate.resolve())
                break
    studio.direction = " ".join(str(studio.direction).split())
    studio.style_refs = [paths.assets_dir / r for r in sd.get("style_refs", [])]
    missing = [str(r) for r in studio.style_refs if not r.exists()]
    if missing:
        raise FileNotFoundError(f"studio.style_refs not found: {', '.join(missing)}")
    if not 1 <= int(studio.level) <= 5:
        raise ValueError(f"studio.level must be 1 to 5, got {studio.level}")
    if studio.mode not in ("levels", "board"):
        raise ValueError(f'studio.mode must be "levels" or "board", got {studio.mode!r}')
    if not isinstance(studio.board, dict):
        raise ValueError("[studio.board] must be a table of settings (see config.example.toml)")
    return Config(paths, ministry, style, extract, transcribe, images, compose, video, verses, illustrate, studio)
