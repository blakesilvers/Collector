"""Filling-board plan: what is drawn on each board, on which of his words, and why.

Two shapes. Claude writes the flat `BoardPlan` (pydantic; its JSON schema is in the system prompt and the reply is
plain JSON checked by `parse_board_plan`, not a strict structured output, because the API would not compile a
grammar this large): boards made of the
things he names (entities), what he teaches (claims), how they connect (relations, each citing his words), optional
teaching patterns, and the elements to draw. Claude never writes word positions: it names the sentence and copies
the words, and `resolve_and_check` finds them in the word timings. The stored shape (`ResolvedPlan`, dataclasses,
saved as `storyboard_board.json`) carries the resolved word indices and times, one dataclass per element kind, the
inputs' hashes and every drop with a plain reason. That stored shape is the contract with the library, layout and
render modules.

Hard limits, applied to every element whether it teaches or decorates (decoration is welcome and never dropped
for being decorative): no Jesus or God in any form; no writing in pictures; no Christmas or church imagery and
nothing on the avoid list; labels are only his words exactly as timed (or scripture he reads), checked against
the edited transcript; every drawn link cites his words containing a linking word of its type; the scripture band
is not touched (readings are fixed input, never planned here).
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from .. import attribution
from ..config import Config
from . import plan as level_plan
from .plan import Chapter, Reading, Sentence, StoryboardFailed, Word

log = logging.getLogger(__name__)

SCHEMA = "board-plan/1"

# ======================================================================================================== schema
# ---------- what Claude writes (flat; per-kind rules are enforced by the validator) ----------

EntityKind = Literal["person", "group", "object", "place", "time", "quantity"]
ClaimKind = Literal["event", "state", "count", "place", "time", "definition", "negation", "scripture"]
RelationType = Literal["source", "sequence", "cause", "contrast", "part_of", "count", "place", "time", "definition"]
PatternType = Literal["source_flow", "sequence", "contrast", "list", "part_whole", "count", "place", "definition"]
ElementKind = Literal["picture", "arrow", "line", "bracket", "brace", "label", "counter", "timeline", "strike"]
Size = Literal["small", "medium", "large"]


class EntitySpec(BaseModel):
    id: str = Field(description='"n1", "n2"... unique in the plan.')
    sentence: int = Field(description="Id of the sentence where he names it.")
    words: str = Field(description="1 to 8 of his consecutive words naming it, copied exactly.")
    kind: EntityKind


class ClaimSpec(BaseModel):
    id: str = Field(description='"c1", "c2"... unique in the plan.')
    sentence: int = Field(description="Id of the sentence where his words for it start.")
    words: str = Field(description="4 to 30 of his consecutive words stating it, copied exactly (may run into the next sentence).")
    gist: str = Field(description="The claim in your own few words. Internal only; never shown.")
    kind: ClaimKind
    main: bool = Field(description="True for the section's main points (usually 2 to 5 per board).")
    about: str = Field(default="", description="Entity id the claim is said of, when it is said of one person, group "
                       "or thing he names (\"most of whom had seen everything\" is said of the 120 disciples), or empty.")


class RelationSpec(BaseModel):
    id: str = Field(description='"r1", "r2"... unique in the plan.')
    type: RelationType
    source: str = Field(description="Entity or claim id the link comes from.")
    target: str = Field(description="Entity or claim id the link goes to.")
    stated: bool = Field(description="True only if his words say the link outright.")
    sentence: int = Field(description="Id of the sentence where the cited words start.")
    words: str = Field(description="2 to 20 of his consecutive words that state or imply the link, copied exactly; they must contain a linking word of the type.")


class Pattern(BaseModel):
    type: PatternType
    members: list[str] = Field(description="Entity or claim ids it lays out, in order.")
    relations: list[str] = Field(description="Relation ids its arrangement asserts.")


class ElementSpec(BaseModel):
    id: str = Field(description='"e1", "e2"... unique in the plan.')
    kind: ElementKind
    shows: str = Field(description='The entity, claim or relation id it expresses, or "aesthetic" for a decorative item.')
    role: str = Field(default="", description='Its slot in a pattern ("from", "to", "step", "side_a", "side_b", "item", "whole", "part", "term", "meaning") or "".')
    sentence: int = Field(description="Id of the sentence holding the anchor word.")
    anchor: str = Field(description="The one word it lands on, copied exactly as heard.")
    nth: int = Field(default=1, description="Which occurrence of the anchor word in that sentence.")
    subject: str = Field(default="", description="Picture: short noun phrase naming the thing drawn.")
    drawing: str = Field(default="", description="Picture: what to draw, whiteboard rules, no text, no setting.")
    reuse: str = Field(default="", description="Picture: name of a library item to reuse, or empty.")
    size: Size = "medium"
    group: str = Field(default="", description="Pictures that form a set and sit together share a group name.")
    puff: bool = Field(default=False, description="Picture appears under a drawn puff (countable objects only, at most one per board).")
    variant: int = Field(default=0, description="Picture: 0 = the one drawing of this subject and drawing text, reused "
                         "on purpose wherever they repeat; 1, 2, 3... = distinct drawings of the same thing side by side "
                         "(three different scrolls).")
    words: str = Field(default="", description="Label: 1 to 6 of his consecutive words in that sentence, copied exactly.")
    names: str = Field(default="", description="Label: id of the picture or counter it names, or empty for a free label.")
    emphasis: bool = Field(default=False, description="Label: orange underline (at most one per board).")
    source: str = Field(default="", description="Arrow or line: from this element id.")
    target: str = Field(default="", description="Arrow or line: to this element id.")
    spans: list[str] = Field(default_factory=list, description="Bracket, brace or timeline: the element ids it gathers, in order.")
    count: int = Field(default=0, description="Counter: tally marks shown, 2 to 12.")
    counts: str = Field(default="", description="Counter: id of the picture counted.")
    strikes: str = Field(default="", description='Strike: id of the element crossed out; it must show a "negation" claim.')


class BoardSpec(BaseModel):
    first: int = Field(description="Id of the board's first sentence.")
    last: int = Field(description="Id of the board's last sentence.")
    entities: list[EntitySpec]
    claims: list[ClaimSpec]
    relations: list[RelationSpec]
    patterns: list[Pattern] = Field(description="Zero, one or two teaching patterns; none means a free layout.")
    elements: list[ElementSpec] = Field(description="What is drawn, in the order he says it.")


class BoardPlan(BaseModel):
    title: str
    chapters: list[Chapter]
    boards: list[BoardSpec]


# ---------- what is stored (storyboard_board.json) ----------

@dataclass(kw_only=True)
class ResolvedEntity:
    id: str            # global, "w1.n1"
    sentence: int
    words: str         # as the planner wrote them
    kind: str
    word_first: int    # index into the clip's words.json
    word_last: int


@dataclass(kw_only=True)
class ResolvedClaim:
    id: str
    sentence: int
    words: str
    gist: str          # never shown on screen
    kind: str
    main: bool
    word_first: int
    word_last: int
    about: str = ""    # entity id the claim is said of (the planner's `about`), or ""


@dataclass(kw_only=True)
class ResolvedRelation:
    id: str
    type: str
    source: str        # entity or claim id
    target: str
    stated: bool
    sentence: int
    words: str
    word_first: int
    word_last: int
    state: str = "checked"  # "checked" (passed the code) or "approved" (a person agreed on the review page)


@dataclass(kw_only=True)
class ResolvedPattern:
    type: str
    members: list[str]
    relations: list[str]


@dataclass(kw_only=True)
class BoardElement:
    """Fields every element has. `anchor_index` indexes the clip's words.json (after the `w.s < length` filter);
    `anchor_time` is that word's start in clip seconds."""
    id: str
    kind: str
    shows: str         # entity, claim or relation id, or "aesthetic"
    role: str = ""
    sentence: int
    anchor: str
    nth: int = 1
    anchor_index: int
    anchor_time: float


@dataclass(kw_only=True)
class PictureElement(BoardElement):
    subject: str
    drawing: str = ""
    reuse: str = ""
    size: str = "medium"
    group: str = ""
    puff: bool = False
    variant: int = 0   # 0/1: the one drawing of subject + drawing text; 2, 3...: a distinct drawing of the same thing


@dataclass(kw_only=True)
class LabelElement(BoardElement):
    words: str          # as the planner wrote them (never shown)
    names: str = ""
    said_of: str = ""   # a picture showing what this label's claim is said of; the label is set under it, after its
                        # caption (set by validation when a connector would otherwise start at the label: `_label_ends`)
    emphasis: bool = False
    word_first: int
    word_last: int
    text: str           # what is shown: the timed words as heard, trailing punctuation trimmed


@dataclass(kw_only=True)
class ConnectorElement(BoardElement):
    """kind "arrow" (directed, source to target) or "line"."""
    source: str
    target: str


@dataclass(kw_only=True)
class SpanElement(BoardElement):
    """kind "bracket", "brace" or "timeline": gathers `spans` (element ids, in order)."""
    spans: list[str]


@dataclass(kw_only=True)
class CounterElement(BoardElement):
    count: int
    counts: str


@dataclass(kw_only=True)
class StrikeElement(BoardElement):
    strikes: str


ELEMENT_TYPES: dict[str, type[BoardElement]] = {
    "picture": PictureElement, "label": LabelElement, "arrow": ConnectorElement, "line": ConnectorElement,
    "bracket": SpanElement, "brace": SpanElement, "timeline": SpanElement, "counter": CounterElement,
    "strike": StrikeElement,
}
LINK_KINDS = frozenset({"arrow", "line", "bracket", "brace", "timeline", "counter", "strike"})  # never aesthetic
STROKE_KINDS = LINK_KINDS


@dataclass(kw_only=True)
class ResolvedBoard:
    id: str                    # "w1.b2"
    window: str                # "w1"
    first: int                 # sentence ids, inclusive
    last: int
    word_first: int
    word_last: int
    start: float               # clip seconds
    end: float
    entities: list[ResolvedEntity] = field(default_factory=list)
    claims: list[ResolvedClaim] = field(default_factory=list)
    relations: list[ResolvedRelation] = field(default_factory=list)
    patterns: list[ResolvedPattern] = field(default_factory=list)
    elements: list[BoardElement] = field(default_factory=list)   # sorted by anchor_index
    readings: list[tuple[float, float]] = field(default_factory=list)  # scripture band windows on this board
    last_reading_end: float | None = None
    band_top: float | None = None    # filled at layout time
    dropped: list[tuple[str, str]] = field(default_factory=list)  # (id, reason)

    def element(self, eid: str) -> BoardElement | None:
        return next((e for e in self.elements if e.id == eid), None)


@dataclass(kw_only=True)
class ResolvedPlan:
    title: str
    chapters: list[dict]             # {"first": sentence id, "title": str}
    boards: list[ResolvedBoard]
    readings: list[dict]             # Reading fields plus "start" and "end" (the band window, clip seconds)
    sentences: list[dict]            # {"id", "first", "last", "s", "e"}: enough to split boards without words.json
    windows: list[dict]              # {"tag", "index", "part", "first", "last", "plan": BoardPlan as JSON}
    inputs: dict[str, str]           # SHA-256 of words.json, readings and the settings the plan depends on
    notes: list[str] = field(default_factory=list)
    dropped: list[tuple[str, str]] = field(default_factory=list)  # plan-level drops (id, reason)
    schema: str = SCHEMA


@dataclass(frozen=True)
class Drop:
    board: str          # board id, or "" when the item never reached a board
    id: str
    kind: str           # element kind, or "entity" / "claim" / "relation" / "pattern"
    what: str           # a short description: label text, picture subject, cited words
    reason: str

    def __str__(self) -> str:
        where = f"Board {self.board}, " if self.board else ""
        what = f' "{self.what}"' if self.what else ""
        return f"{where}{self.id} {self.kind}{what}: {self.reason}"


@dataclass(frozen=True)
class ChangeRequest:
    """What layout asks of the plan (it never edits the plan itself): "split" board `board` before element
    `element`, or "drop" element `element`."""
    action: Literal["split", "drop"]
    board: str
    element: str
    reason: str = ""


@dataclass(frozen=True)
class Window:
    """A fixed range of sentences planned by one call. `part` is "a"/"b" after a cut-off reply was split."""
    index: int
    first: int
    last: int
    part: str = ""

    @property
    def tag(self) -> str:
        return f"w{self.index}{self.part}"


@dataclass(frozen=True)
class BoardSettings:
    max_pictures: int = 8
    max_elements: int = 18
    min_board_seconds: float = 15.0
    max_board_seconds: float = 120.0
    avoid: tuple[str, ...] = ()


def settings_from_config(cfg: Config) -> BoardSettings:
    """[studio.board] values when that table exists (added with the run work package), the config's avoid list."""
    table = getattr(cfg.studio, "board", None) or {}
    get = table.get if isinstance(table, dict) else (lambda k, d: getattr(table, k, d))
    return BoardSettings(max_pictures=int(get("max_pictures", 8)), max_elements=int(get("max_elements", 18)),
                         avoid=tuple(a for a in cfg.style.avoid if a.strip()))


# ---------- saving and loading ----------

def plan_to_dict(p: ResolvedPlan) -> dict:
    return asdict(p)


def plan_from_dict(d: dict) -> ResolvedPlan:
    boards = []
    for b in d["boards"]:
        b = dict(b)
        b["entities"] = [ResolvedEntity(**x) for x in b.get("entities", [])]
        b["claims"] = [ResolvedClaim(**x) for x in b.get("claims", [])]
        b["relations"] = [ResolvedRelation(**x) for x in b.get("relations", [])]
        b["patterns"] = [ResolvedPattern(**x) for x in b.get("patterns", [])]
        b["elements"] = [ELEMENT_TYPES[x["kind"]](**x) for x in b.get("elements", [])]
        b["readings"] = [tuple(r) for r in b.get("readings", [])]
        b["dropped"] = [tuple(r) for r in b.get("dropped", [])]
        boards.append(ResolvedBoard(**b))
    rest = {k: v for k, v in d.items() if k != "boards"}
    rest["dropped"] = [tuple(r) for r in rest.get("dropped", [])]
    return ResolvedPlan(boards=boards, **rest)


def save_plan(p: ResolvedPlan, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(json.dumps(plan_to_dict(p), indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def load_plan(path: Path) -> ResolvedPlan:
    return plan_from_dict(json.loads(path.read_text(encoding="utf-8")))


def _sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def input_hashes(words: list[Word], readings: list[Reading], settings: BoardSettings) -> dict[str, str]:
    return {"words": _sha([w.model_dump() for w in words]), "readings": _sha([r.model_dump() for r in readings]),
            "settings": _sha(asdict(settings))}


def needs_resolve(p: ResolvedPlan, words: list[Word], readings: list[Reading], settings: BoardSettings) -> bool:
    """True when words.json, the readings or the settings changed since the plan was resolved."""
    return p.inputs != input_hashes(words, readings, settings)


# ======================================================================================================== prompt

SYSTEM_BOARD = """You plan a filling whiteboard for an illustrated teaching video. The audio is a Bible teacher's
radio program; nothing in the audio may be changed. While he speaks, a white board fills up with ink drawings,
labels of his own words and hand-drawn connectors, each appearing on the word where he says it, and staying until
the board clears for the next section. The board must add to what he communicates: draw what he is talking about
as he says it, show the relations in his argument where they exist, and add aesthetic items that fit the subject
and make the board richer.

You receive the program as numbered sentences with times. Refer to sentences only by id, and copy his words
exactly as they appear in the sentences; never write word positions.

Boards. One board per stretch of thought (a section), about 20 to 90 seconds, covering the sentences you are asked
to plan, in order, with no gaps. Scripture readings are listed for you and are fixed: never plan a reading, never
end a board inside one. While a reading is read its band covers the bottom third of the board, so everything on
the board by then must fit above it, and only what is drawn after the reading may use that room. So do not end a
board with a reading: put the board break before it, so the reading opens the board that goes on to explain it
(or keep it inside a board, with more drawn after it), and while it is read draw one to three pictures of what it
names.

Work in order for each board:
1. Entities: the people, groups, things, places, times and quantities he names, each with 1 to 8 of his exact
   consecutive words naming it.
2. Claims: what he teaches in the section, small, one action each, each with 4 to 30 of his exact consecutive
   words stating it ("collected them and set them in order" is two claims). A claim inside a scripture reading
   has kind "scripture". Mark the section's main points with main = true. When a claim is said of one person,
   group or thing he names, give that entity's id as its about ("most of whom had seen everything" is about the
   120 disciples).
3. Relations: how entities and claims connect, each with 2 to 20 of his exact consecutive words that state or
   imply the link. The cited words must contain a linking word of the relation's type: sequence (then, after,
   before, next, later, first, finally, until, when, once); source (from, delivered, handed, passed, received,
   got, gave, wrote down, collected, told); cause (so, therefore, thus, because, since, that's why, as a
   result, hence); contrast (but, not, instead, rather, yet, however, unlike, whereas, although); part_of (of,
   among, one of, part of, all, each, every, both, most); count (a number); place (in, at, to, from, toward,
   near, outside, inside, between); time (a month, day, year, season, hour or feast); definition (means, meant,
   is called, that is; a definition must be stated outright). The one exception: a sequence between two claims
   he says one right after the other needs no linking word. A scripture claim may be linked to another claim
   only as source, sequence or contrast. Never draw a link that goes beyond what he teaches; identity,
   fulfilment and "proves" are not links. When unsure, leave the link out.
4. Patterns: zero, one or two teaching patterns, only where the structure is really there: source_flow (who
   handed what to whom; needs a source relation between neighbours), sequence (steps or dates in order; sequence
   or time relations between neighbours), contrast (two sides, "not X but Y"; a contrast relation), list (several
   things that add up), part_whole (a whole and its parts; part_of from each part to the whole, whole first),
   count, place (places, with place relations), definition (a stated definition). No pattern means a free layout.
5. Elements, in the order he says them. Each lands on one anchor word in its sentence (nth says which occurrence
   if the word is said more than once there); an element shows one entity, claim or relation, or is marked
   shows = "aesthetic".
   - picture: a single self-contained thing or a small group, drawn on white with no background or setting.
     People are simple generic figures. Reuse a library item by name whenever one fits. A picture lands where
     he names what it shows, or within a sentence of it. Pictures with the same subject and drawing text are one
     drawing, shown again wherever they repeat (on purpose: the same scroll every time); when several of the same
     thing stand side by side and should look different (three scrolls in a row), give them variant 1, 2, 3.
     Draw what he affirms, never what he says is absent or did not happen: for "they did not record it" draw no
     scroll (a drawn scroll says the opposite) unless a strike crosses it out, and a strike is only for a thing he
     denies by name; for "they left no record, but they must have known roughly", draw the people who knew.
   - label: only his exact words (1 to 6 consecutive words of that sentence), or the words of scripture he reads
     when used outside the reading itself; never a heading, title or summary of yours. Prefer 1 to 3 words: the
     fewest of his words that carry the point (a name, a number, a key word, "eyewitnesses", "120", "in order"),
     so the board reads as drawing more than text; take a longer phrase only when no shorter run of his words
     says it. No label during a reading: the scripture band already shows those words. A label that says what a
     picture shows names that picture (names = its id) and sits under it as its caption; a label quoting the point
     a picture illustrates shows the same claim as that picture and is set beside it. A label standing alone
     (naming no picture, showing nothing a picture shows) should be rare: at most one for every two pictures on
     the board; extra ones are dropped, the longest first. At most one label per board has emphasis.
   - arrow / line: joins two elements already drawn (or the picture being drawn on that word) and shows one of
     your relations, from the element showing its source to the element showing its target. Join pictures: never
     start an arrow at a label standing alone and point it at a picture (it reads as the label naming that
     picture: "seen everything" with an arrow into a basket of scrolls reads as the basket having seen
     everything). When the source is a claim said of someone or something drawn, start the arrow at that picture
     and give the claim's about as that entity: its label is then set under that picture.
   - bracket / brace / timeline: gathers elements (a timeline 2 to 7) and shows a claim or relation about all of
     them.
   - counter: tally marks (2 to 12 only) for his number word, counting a picture of what he counts; larger
     numbers are a label of his number word.
   - strike: a drawn cross over an element, only for something he denies, showing a claim of kind "negation";
     never for "not all", "not every", "not many" or "not only".
   Aesthetic items are welcome: things that fit the subject and enrich the board (a clay oil lamp beside a
   writer, a ground line under a crowd, a road between two places). They obey every content rule, never take a
   pattern slot, and connectors, brackets, braces, timelines, counters and strikes are never aesthetic.

Content rules for every picture, aesthetic or not: never depict Jesus or God in any form, including as an
infant, as light, glow or rays, or as a figure; no Christmas or church imagery (trees, wreaths, ornaments,
nativity scenes, churches, steeples, stained glass, crosses, halos, angel wings); nothing on the avoid list; no
writing, letters or numbers in a picture (show scrolls, books and signs closed, rolled, blank or turned away).
Never place a person or event somewhere he says they were not. Puffs only on countable objects, at most one per
board, never during a reading and never on a person.

Density like the approved example: 3 to 8 pictures and at most 18 elements per board, roughly one element every
2 to 3 seconds in dense explanation, fewer in narrative or reading. A board is mostly pictures, its labels short
captions under or beside them."""


# ---------- the reply format ----------
# The plan used to be asked for as a strict structured output (`output_format=BoardPlan`). The API compiles that
# schema into a grammar, and the first live call was refused before any charge: "The compiled grammar is too large,
# which would cause performance issues." A probe with every field required and no unions was refused the same way,
# so its 18 optional fields were not the only cause (the API's limits on grammar size are internal and not
# published). The plan is therefore asked for as plain JSON with the schema in the (cached) system prompt, and
# `parse_board_plan` checks the reply at least as strictly as the grammar did. A reply that is not valid fails with
# the plain "cut off or incomplete" message; it is never retried automatically.

def _reply_format() -> str:
    schema = json.dumps(BoardPlan.model_json_schema(), separators=(",", ":"))
    return ("\n\nReply with the plan as one JSON object and nothing else: no code fence and no words before or after "
            "it. It must match this JSON schema exactly, with no other keys; a field that has a default may be left "
            "out when it holds that default.\n" + schema)


SYSTEM_BOARD_JSON = SYSTEM_BOARD + _reply_format()  # what is sent as the system prompt

_NESTED = {"BoardPlan": {"chapters": Chapter, "boards": BoardSpec},
           "BoardSpec": {"entities": EntitySpec, "claims": ClaimSpec, "relations": RelationSpec, "patterns": Pattern,
                         "elements": ElementSpec}}
_ENUM_FIELDS = {"entities": ("kind",), "claims": ("kind",), "relations": ("type",), "patterns": ("type",),
                "elements": ("kind", "size")}


def _json_object(text: str):
    """The JSON value in a reply, allowing only for wrapping: a code fence, or words before the first { and after
    the last }. Raises ValueError when there is none."""
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else ""
        t = t.rsplit("```", 1)[0].strip()
    if not t.startswith("{"):
        a, b = t.find("{"), t.rfind("}")
        if not 0 <= a < b:
            raise ValueError("the reply holds no JSON object")
        t = t[a:b + 1]
    return json.loads(t)


def _unknown_keys(d, model: type[BaseModel], where: str) -> list[str]:
    if not isinstance(d, dict):
        return []
    out = [f"{where}.{k}" for k in d if k not in model.model_fields]
    for name, sub in _NESTED.get(model.__name__, {}).items():
        for i, x in enumerate(d.get(name) if isinstance(d.get(name), list) else []):
            out += _unknown_keys(x, sub, f"{where}.{name}[{i}]")
    return out


def parse_board_plan(text: str) -> BoardPlan:
    """Claude's plain-JSON reply as a BoardPlan, checked at least as strictly as the strict structured output it
    replaces: one JSON object; no key outside the schema; every field of the right JSON type (strict validation,
    no "3" for 3); every enum value one of the schema's, compared without regard to case (the API does not promise
    the case of enum values either). Raises ValueError (pydantic's ValidationError is one) when the reply cannot be
    used."""
    d = _json_object(text)
    if not isinstance(d, dict):
        raise ValueError("the reply is not a JSON object")
    extra = _unknown_keys(d, BoardPlan, "plan")
    if extra:
        raise ValueError("keys outside the schema: " + ", ".join(extra[:5]))
    for b in d.get("boards") if isinstance(d.get("boards"), list) else []:
        for key, names in _ENUM_FIELDS.items():
            for x in (b.get(key) if isinstance(b, dict) and isinstance(b.get(key), list) else []):
                for n in names:
                    if isinstance(x, dict) and isinstance(x.get(n), str):
                        x[n] = x[n].strip().lower()
    return BoardPlan.model_validate_json(json.dumps(d), strict=True)


def _board_rules(cfg: Config) -> list[str]:
    rules = [
        f"Program: {cfg.ministry.program_name}. Speaker: {cfg.ministry.speaker or 'unknown'}.",
        # The owner's ruling holds whatever depict_christ says in the config.
        "depict_christ: false. Never depict Jesus or God in any form, including as an infant; show the setting, the "
        "witnesses, hands, the manger, instead; never use light, glow or rays as a stand-in for Him.",
    ]
    if cfg.style.avoid:
        rules.append("Avoid in pictures: " + "; ".join(cfg.style.avoid) + ".")
    if cfg.ministry.audience_notes:
        rules.append("Audience: " + cfg.ministry.audience_notes)
    if cfg.studio.direction.strip():
        rules.append("Director's notes from the ministry (follow these): " + " ".join(cfg.studio.direction.split()))
    return rules


@dataclass
class WindowContext:
    """Read-only context for one planning call: the whole sentence list, the reference transcript and the previous
    window's last board (as planned), so the board can continue the thought without changing it."""
    sentences: list[Sentence]
    reference: str = ""
    previous: BoardSpec | None = None


def _library_lines(library_names) -> str:
    out = []
    for item in library_names or []:
        if isinstance(item, (tuple, list)):
            name, desc = (list(item) + [""])[:2]
            out.append(f"- {name}: {desc}" if desc else f"- {name}")
        else:
            out.append(f"- {item}")
    return "\n".join(out) if out else "(empty)"


def _reading_lines(readings: list[Reading], sentences: list[Sentence]) -> str:
    by_id = {s.id: s for s in sentences}
    out = []
    for r in readings:
        a, b = by_id.get(r.first), by_id.get(r.last)
        when = f" ({a.s:.1f}-{b.e:.1f}s)" if a and b else ""
        out.append(f"[{r.first}-{r.last}]{when} {r.reference} {r.version}".rstrip())
    return "\n".join(out) if out else "(none)"


def board_request(cfg: Config, window: Window, context: WindowContext, readings: list[Reading],
                  library_names) -> tuple[str, str]:
    """The user message in two parts: the part shared by every window (cached: rules, all sentences as read-only
    context, reference transcript, library names) and the part for this window."""
    sents = context.sentences
    lines = "\n".join(f"[{s.id}] ({s.s:.1f}-{s.e:.1f}s) {s.text}" for s in sents)
    ref = (f"\n\n<reference_transcript>\n{context.reference.strip()}\n</reference_transcript>"
           if context.reference.strip() else "")
    shared = ("\n".join(_board_rules(cfg)) + "\n\n<all_sentences>\n" + lines + "\n</all_sentences>" + ref
              + "\n\n<library>\n" + _library_lines(library_names) + "\n</library>")
    mine = [s for s in sents if window.first <= s.id <= window.last]
    span = f"{mine[-1].e - mine[0].s:.0f}" if mine else "0"
    part = [f"Plan boards for sentences {window.first} to {window.last} only (about {span} seconds). Every board's "
            f"first and last must lie in that range, and every entity, claim, relation and element must use those "
            "sentences. The other sentences are context only.",
            "Scripture readings (fixed; the band shows them; do not plan them):\n" + _reading_lines(readings, sents)]
    if context.previous is not None:
        part.append("The previous part's last board, for context only (do not repeat or change it):\n"
                    + context.previous.model_dump_json())
    return shared, "\n\n".join(part)


# ======================================================================================================== cost

BOARD_PLAN_FACTOR = 4.5   # a board plan writes about 3x a level plan's output, and the structure first adds half again
MAX_TOKENS = level_plan.MAX_TOKENS
READINGS_MAX_TOKENS = 8000


def board_plan_estimate(st, seconds: float) -> float:
    """Expected cost of planning `seconds` of audio as boards (all windows together): the level plan's configured
    half-hour figure, pro-rated, times BOARD_PLAN_FACTOR. Low to moderate confidence until a live plan is run."""
    return round(level_plan.storyboard_estimate(st, seconds) * BOARD_PLAN_FACTOR, 2)


def _ceiling(cfg: Config, text: str, reference_known: bool, max_tokens: int) -> float:
    st = cfg.studio
    tokens = len(text.encode("utf-8")) + level_plan.REQUEST_OVERHEAD_TOKENS
    tokens += 0 if reference_known else level_plan.REFERENCE_ALLOWANCE
    input_rate = max(st.claude_input_usd_per_mtok, st.claude_cache_write_usd_per_mtok)
    return (tokens * input_rate + max_tokens * st.claude_output_usd_per_mtok) / 1e6


def board_plan_ceiling(cfg: Config, window: Window, context: WindowContext, readings: list[Reading],
                       library_names, reference_known: bool = True) -> float:
    """The most one window's call could cost (today's `storyboard_ceiling` rule): every byte of the request a token
    at the dearest input rate, plus a reply running to MAX_TOKENS. Pass reference_known=False before the reference
    transcript is read, to allow for it."""
    shared, mine = board_request(cfg, window, context, readings, library_names)
    return _ceiling(cfg, SYSTEM_BOARD_JSON + shared + mine, reference_known, MAX_TOKENS)


def plan_ceiling(cfg: Config, windows: list[Window], context: WindowContext, readings: list[Reading],
                 library_names, reference_known: bool = True) -> float:
    """Sum of the per-window ceilings: what the spend question and the budget cap use."""
    return sum(board_plan_ceiling(cfg, w, context, readings, library_names, reference_known) for w in windows)


# ======================================================================================================== Claude calls

class BoardPlanFailed(StoryboardFailed):
    """As StoryboardFailed; `cut_off` is True when the reply stopped at MAX_TOKENS (the window may be split once)."""

    def __init__(self, message: str, charged: bool, usd: float | None = None, cut_off: bool = False):
        super().__init__(message, charged, usd)
        self.cut_off = cut_off


SHORTER = "Try a shorter stretch with --minutes, or re-plan one part with --replan-window, then run the same command again."


def _client(client):
    import anthropic
    # max_retries=0: the SDK would otherwise retry up to twice on its own, each retry a possible charge nobody priced.
    return client or anthropic.Anthropic(max_retries=0)


def _structured_call(cfg: Config, client, system: str, content: list[dict], shape: type[BaseModel], max_tokens: int,
                     what: str, parse=None) -> tuple[BaseModel, float | None]:
    """One streamed call, with every failure raised as BoardPlanFailed in plain words (the `make_storyboard`
    pattern). Without `parse` it is a strict structured output of `shape`; with `parse` (text -> shape, raising
    ValueError when the text cannot be used) the reply is plain text and `parse` checks it."""
    import anthropic
    from pydantic import ValidationError

    unreadable = BoardPlanFailed(f"Claude's {what} reply came back cut off or incomplete, so it could not be used. "
                                 "You were probably charged for it. " + SHORTER, True)
    started = False
    strict = {} if parse else {"output_format": shape}
    try:
        client = _client(client)
        with client.messages.stream(
            model=cfg.extract.model,
            max_tokens=max_tokens,
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            output_config={"effort": "high"},
            messages=[{"role": "user", "content": content}],
            **strict,
        ) as stream:
            started = True  # accepted: tokens are being generated and billed from here on
            message = stream.get_final_message()
    except ValidationError:
        raise unreadable from None  # a reply cut off at max_tokens shows up as unparseable JSON
    except anthropic.AnthropicError as exc:
        err = level_plan._explain_api_error(exc, cfg, started)
        raise BoardPlanFailed(str(err).replace("storyboard", what), err.charged, err.usd) from exc
    usd = level_plan.storyboard_cost(getattr(message, "usage", None), cfg.studio)
    if message.stop_reason == "refusal":
        raise BoardPlanFailed(f"Claude declined to make the {what}. You may have been charged a little. Run the same "
                              "command again; if it keeps happening, try a different stretch.", True, usd)
    if message.stop_reason == "max_tokens":
        raise BoardPlanFailed(f"The {what} was cut off because it ran too long. You were charged for it. " + SHORTER,
                              True, usd, cut_off=True)
    if parse is not None:
        try:
            return parse("".join(b.text for b in message.content if b.type == "text")), usd
        except ValueError:
            unreadable.usd = usd
            raise unreadable from None
    parsed = getattr(message, "parsed_output", None)
    if parsed is None:
        text = "".join(b.text for b in message.content if b.type == "text")
        try:
            parsed = shape.model_validate_json(text)
        except ValidationError:
            unreadable.usd = usd
            raise unreadable from None
    if type(parsed) is not shape:
        parsed = shape.model_validate(parsed.model_dump())
    return parsed, usd


def make_board_plan(cfg: Config, window: Window, context: WindowContext, readings: list[Reading], library_names,
                    client=None) -> tuple[BoardPlan, float | None]:
    """One window's board plan. Returns the plan and its cost from the reported token counts (None if not
    reported). Every failure is raised as BoardPlanFailed with a plain message. Price and ask first."""
    shared, mine = board_request(cfg, window, context, readings, library_names)
    content = [{"type": "text", "text": shared, "cache_control": {"type": "ephemeral"}}, {"type": "text", "text": mine}]
    log.info("Planning boards for sentences %d-%d with %s", window.first, window.last, cfg.extract.model)
    return _structured_call(cfg, client, SYSTEM_BOARD_JSON, content, BoardPlan, MAX_TOKENS, "board plan",
                            parse=parse_board_plan)


def split_window(window: Window, sentences: list[Sentence], readings: list[Reading]) -> tuple[Window, Window] | None:
    """Two halves of a window, cut at its middle pause outside a reading (for a cut-off reply); None if it has
    nowhere to cut or was already split once."""
    if window.part:
        return None
    cut = _best_cut(sentences, readings, window.first, window.last, None)
    if cut is None:
        return None
    return Window(window.index, window.first, cut, "a"), Window(window.index, cut + 1, window.last, "b")


def call_window(cfg: Config, window: Window, context: WindowContext, readings: list[Reading], library_names, ledger,
                budget_left: float, client=None, confirm=None) -> tuple[list[tuple[Window, BoardPlan]], float]:
    """One window through the money path: check its ceiling against what is left of the budget, call, record the
    cost in the ledger (the reported cost, or the ceiling when it is unknown, as `run_studio` does). A reply cut off
    at MAX_TOKENS is split once at the middle pause and both halves are asked again, each priced, checked against
    the budget and, when `confirm` is given, asked about first; without `confirm` the cut-off is raised. Returns
    the planned (window, plan) pairs and what was recorded. The run's one spend question is asked by the caller."""
    spent = 0.0

    def one(w: Window) -> BoardPlan:
        nonlocal spent
        most = board_plan_ceiling(cfg, w, context, readings, library_names)
        if most > budget_left - spent:
            raise BoardPlanFailed(f"Planning sentences {w.first}-{w.last} could cost up to ${most:.2f}, and only "
                                  f"${max(budget_left - spent, 0.0):.2f} is left of the budget for this stretch. "
                                  "Nothing was spent on it.", False)
        try:
            got, usd = make_board_plan(cfg, w, context, readings, library_names, client=client)
        except StoryboardFailed as exc:
            if exc.charged:
                charge = exc.usd if exc.usd is not None else most
                ledger.add(round(charge, 4), storyboards=1)
                spent += charge
            raise
        charge = usd if usd is not None else most
        ledger.add(round(charge, 4), storyboards=1)
        spent += charge
        return got

    try:
        return [(window, one(window))], spent
    except BoardPlanFailed as exc:
        halves = split_window(window, context.sentences, readings) if exc.cut_off else None
        if halves is None or confirm is None:
            raise
        most = sum(board_plan_ceiling(cfg, h, context, readings, library_names) for h in halves)
        question = (f"  Part {window.tag} ran too long. Plan it again as two halves for at most ${most:.2f}? [y/N] ")
        if confirm(question).strip().lower() not in ("y", "yes"):
            raise
        return [(h, one(h)) for h in halves], spent


# ======================================================================================================== readings (2.5)

class ReadingsReply(BaseModel):
    readings: list[Reading]


READINGS_SYSTEM = """You list the scripture readings in a Bible teacher's radio program. You receive the program as
numbered sentences with times, and a reference transcript. List every stretch where the speaker reads or quotes
scripture aloud, by sentence ids. Take the reference, version label and wording from the reference transcript
when it has them. Do not list passages he only mentions."""


def _readings_request(sentences: list[Sentence], reference: str) -> str:
    lines = "\n".join(f"[{s.id}] ({s.s:.1f}-{s.e:.1f}s) {s.text}" for s in sentences)
    ref = f"\n\n<reference_transcript>\n{reference.strip()}\n</reference_transcript>" if reference.strip() else ""
    return "<sentences>\n" + lines + "\n</sentences>" + ref


def readings_estimate(st, seconds: float) -> float:
    """About 1,000 output tokens plus the transcript: $0.05-0.20 for a full program."""
    return round(max(0.02, 0.15 * seconds / 1800.0), 2)


def readings_ceiling(cfg: Config, sentences: list[Sentence], reference: str | None = None) -> float:
    return _ceiling(cfg, READINGS_SYSTEM + _readings_request(sentences, reference or ""), reference is not None,
                    READINGS_MAX_TOKENS)


def make_readings(cfg: Config, sentences: list[Sentence], reference: str, client=None) -> tuple[list[Reading], float | None]:
    """The small first call asking for readings only, when no level storyboard or readings.json exists."""
    content = [{"type": "text", "text": _readings_request(sentences, reference)}]
    reply, usd = _structured_call(cfg, client, READINGS_SYSTEM, content, ReadingsReply, READINGS_MAX_TOKENS,
                                  "list of readings")
    return clean_readings(reply.readings, len(sentences)), usd


def clean_readings(readings: list[Reading], n_sentences: int) -> list[Reading]:
    """In range, in order, not overlapping, with a reference and text (the level plan's `repair` rule)."""
    out: list[Reading] = []
    for r in sorted(readings, key=lambda r: r.first):
        first, last = max(0, r.first), min(r.last, n_sentences - 1)
        if out and first <= out[-1].last:
            first = out[-1].last + 1
        if first <= last and r.text.strip() and r.reference.strip():
            out.append(r.model_copy(update={"first": first, "last": last}))
    return out


def save_readings(readings: list[Reading], path: Path) -> None:
    path.write_text(json.dumps([r.model_dump() for r in readings], indent=2, ensure_ascii=False), encoding="utf-8")


def load_readings(path: Path) -> list[Reading]:
    return [Reading.model_validate(d) for d in json.loads(path.read_text(encoding="utf-8"))]


def fix_readings(work: Path, sentences: list[Sentence]) -> tuple[list[Reading] | None, str]:
    """The reading timeline for board mode, fixed before the board plan: `readings.json` in the clip folder if a
    person or an earlier run saved one; else the readings of the newest level storyboard (`storyboard_L*.json`,
    possibly hand-corrected), saved as `readings.json`. Returns (readings, where they came from), or (None, "")
    when a readings call is needed."""
    path = work / "readings.json"
    if path.exists():
        return clean_readings(load_readings(path), len(sentences)), "readings.json"
    boards = sorted(work.glob("storyboard_L*.json"), key=lambda p: (p.stat().st_mtime, p.name))
    for src in reversed(boards):
        try:
            board = level_plan.Storyboard.model_validate_json(src.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 - a damaged storyboard is skipped, never trusted
            continue
        readings = clean_readings(board.readings, len(sentences))
        save_readings(readings, path)
        return readings, src.name
    return None, ""


CROSS_CHECK_WORDS = 8


def unlisted_scripture(readings: list[Reading], words: list[Word], sentences: list[Sentence],
                       spans: list[attribution.Span] | None) -> list[tuple[float, float, str]]:
    """Free cross-check: stretches the edited transcript marks as scripture that are heard in the word timings (8 or
    more consecutive words matching) but fall in no reading. (start, end, heard words) each; a warning, not a stop."""
    if not spans:
        return []
    grams: set[tuple[str, ...]] = set()
    for s in spans:
        if s.kind == attribution.SCRIPTURE:
            toks = attribution.normalize(s.text).split()
            grams.update(tuple(toks[i:i + CROSS_CHECK_WORDS]) for i in range(len(toks) - CROSS_CHECK_WORDS + 1))
    flat: list[tuple[int, str]] = []
    for i, w in enumerate(words):
        flat.extend((i, t) for t in attribution.normalize(w.w).split())
    hit = [False] * len(words)
    for k in range(len(flat) - CROSS_CHECK_WORDS + 1):
        if tuple(t for _, t in flat[k:k + CROSS_CHECK_WORDS]) in grams:
            for i, _ in flat[k:k + CROSS_CHECK_WORDS]:
                hit[i] = True
    by_id = {s.id: s for s in sentences}
    covered = [(by_id[r.first].first, by_id[r.last].last) for r in readings if r.first in by_id and r.last in by_id]
    out, i = [], 0
    while i < len(words):
        if hit[i]:
            j = i
            while j + 1 < len(words) and hit[j + 1]:
                j += 1
            if not any(a <= i and j <= b for a, b in covered):
                out.append((words[i].s, words[j].e, " ".join(w.w for w in words[i:j + 1])))
            i = j + 1
        else:
            i += 1
    return out


# ======================================================================================================== windows

WINDOW_SECONDS = 360.0       # about 6 minutes per call
ONE_CALL_SECONDS = 450.0     # up to 7.5 minutes is planned in one call
CHAPTER_SNAP_SECONDS = 60.0  # a chapter start this close to an ideal cut is used as the cut


def _reading_ids(readings: list[Reading]) -> list[tuple[int, int]]:
    return [(r.first, r.last) for r in readings]


def _inside_reading(sid_a: int, sid_b: int, readings: list[Reading]) -> bool:
    """True if a cut between sentence sid_a and sid_b = sid_a + 1 falls inside a reading."""
    return any(f <= sid_a and sid_b <= l for f, l in _reading_ids(readings))


def _best_cut(sentences: list[Sentence], readings: list[Reading], first: int, last: int, near: float | None,
              chapters: tuple[int, ...] = (), reach: float = 90.0) -> int | None:
    """Sentence id after which to cut [first, last]: a chapter start near `near` (the middle when None), else the
    longest pause outside a reading within `reach` seconds of it, else the nearest boundary outside a reading."""
    by_id = {s.id: s for s in sentences}
    cands = [i for i in range(first, last) if i in by_id and i + 1 in by_id and not _inside_reading(i, i + 1, readings)]
    if not cands:
        return None
    if near is None:
        near = (by_id[first].s + by_id[last].e) / 2
    for c in sorted((c - 1 for c in chapters if c - 1 in cands), key=lambda c: abs(by_id[c].e - near)):
        if abs(by_id[c].e - near) <= CHAPTER_SNAP_SECONDS:
            return c
    close = [c for c in cands if abs(by_id[c].e - near) <= reach]
    if close:
        return max(close, key=lambda c: (round(by_id[c + 1].s - by_id[c].e, 3), -abs(by_id[c].e - near)))
    return min(cands, key=lambda c: abs(by_id[c].e - near))


def plan_windows(sentences: list[Sentence], readings: list[Reading], chapters: tuple[int, ...] = (),
                 target_seconds: float = WINDOW_SECONDS) -> list[Window]:
    """Fixed sentence ranges, one per planning call, chosen before any call. Up to ONE_CALL_SECONDS is one window;
    longer audio is cut about every `target_seconds` at a nearby chapter start (sentence ids in `chapters`) if
    there is one, else at the longest pause outside a reading, so a reading never crosses a seam."""
    if not sentences:
        return []
    total = sentences[-1].e - sentences[0].s
    if total <= max(ONE_CALL_SECONDS, target_seconds):
        return [Window(1, sentences[0].id, sentences[-1].id)]
    n = math.ceil(total / target_seconds)
    cuts: list[int] = []
    for k in range(1, n):
        near = sentences[0].s + k * total / n
        lo = cuts[-1] + 1 if cuts else sentences[0].id
        cut = _best_cut(sentences, readings, lo, sentences[-1].id, near, tuple(chapters))
        if cut is not None and (not cuts or cut > cuts[-1]) and cut < sentences[-1].id:
            cuts.append(cut)
    out, first = [], sentences[0].id
    for i, c in enumerate(cuts, start=1):
        out.append(Window(i, first, c))
        first = c + 1
    out.append(Window(len(out) + 1, first, sentences[-1].id))
    return out


def replace_window(windows: list[tuple[Window, BoardPlan]], index: int,
                   planned: list[tuple[Window, BoardPlan]]) -> list[tuple[Window, BoardPlan]]:
    """`--replan-window N`: swap window N's plan (or its two halves) and keep every other window as it was. Ids are
    made global from the window tag, and nothing may reference across a seam, so the neighbours' ids are unchanged."""
    kept = [(w, p) for w, p in windows if w.index != index]
    return sorted(kept + list(planned), key=lambda wp: wp[0].first)


def windows_of(p: ResolvedPlan) -> list[tuple[Window, BoardPlan]]:
    """The raw (window, plan) pairs a resolved plan was made from, for re-resolving it."""
    return [(Window(w["index"], w["first"], w["last"], w.get("part", "")), BoardPlan.model_validate(w["plan"]))
            for w in p.windows]


# ======================================================================================================== validation

DIVINE = re.compile(r"\b(jesus|christ|god|lord|messiah|holy spirit|the father|saviou?r|deity|divine)\b", re.I)
CHURCH_AND_CHRISTMAS = (
    "christmas", "christmas tree", "fir tree", "evergreen", "wreath", "wreaths", "ornament", "ornaments", "tinsel",
    "stocking", "stockings", "santa", "reindeer", "holly", "mistletoe", "nativity", "church", "churches", "steeple",
    "chapel", "cathedral", "pew", "pews", "stained glass", "crucifix", "a cross", "the cross", "crosses", "halo",
    "halos", "haloes", "angel wings",
)

CUES = {
    "sequence": ("then", "after", "afterward", "afterwards", "before", "next", "later", "first", "second", "finally",
                 "until", "when", "once", "by the time", "and then"),
    "source": ("from", "delivered", "handed", "passed", "received", "got", "gave", "wrote down", "collected", "told"),
    "cause": ("so", "therefore", "thus", "because", "since", "that's why", "as a result", "hence", "for this reason"),
    "contrast": ("but", "not", "instead", "rather", "yet", "however", "unlike", "whereas", "although",
                 "on the other hand"),
    "part_of": ("of", "among", "one of", "part of", "all", "each", "every", "both", "most"),
    "place": ("in", "at", "to", "from", "toward", "towards", "near", "outside", "inside", "between"),
    "definition": ("means", "meant", "is called", "that is"),
}
NUMBER_WORDS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen "
    "eighteen nineteen twenty".split())}
NUMBER_WORDS.update({"thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
                     "hundred": 100, "thousand": 1000, "dozen": 12})
TIME_WORDS = frozenset("""
january february march april may june july august september october november december
monday tuesday wednesday thursday friday saturday sunday sabbath
spring summer autumn fall winter season seasons
day days year years month months week weeks hour hours night nights morning evening
passover pentecost tabernacles trumpets atonement unleavened firstfruits purim hanukkah dedication feast feasts
""".split())
NEGATIONS = frozenset({"not", "no", "never", "nor", "neither", "nothing", "nobody", "none", "without"})
QUANTIFIERS = frozenset({"all", "every", "many", "only", "always", "everyone", "everything", "each", "much"})
# The only words that may stand between a negation word and the thing a strike crosses out ("not in a palace",
# "wasn't even the right month"): articles, possessives and demonstratives, prepositions of place or time, a few
# fillers and auxiliaries. Any other word (a noun, a verb, "of") means the negation may be about something else.
STRIKE_GAP_WORDS = frozenset("""
a an the this that these those his her its their my our your
in at on into inside within during to from
even just exactly really actually quite
be been being have
""".split())

ROLES = {
    "source_flow": {"from", "to"}, "sequence": {"step"}, "contrast": {"side_a", "side_b"}, "list": {"item"},
    "part_whole": {"whole", "part"}, "count": {"item"}, "place": {"step", "item"}, "definition": {"term", "meaning"},
}
PATTERN_MIN = {"source_flow": 2, "sequence": 2, "contrast": 2, "list": 2, "part_whole": 2, "count": 1, "place": 1,
               "definition": 1}
MAX_PATTERN_MEMBERS = 8

# Times from section 7 of the design (the renderer's minimum draw lengths and landing offsets).
LAND = 0.10                 # a drawn element finishes this long after its word starts
LABEL_LEAD = 0.12           # lettering starts this long before its first word
MIN_DRAW = {"picture": 0.8, "label": 0.45, "stroke": 0.35}
NEAR_SECONDS = 0.6          # anchors closer than this are checked for room to draw (step 3)
LINK_LEAD = 1.5             # a picture referred to may land at most this long after the element referring to it
SEQUENCE_GAP = 3            # "one right after the other": at most this many words between two claims
STRIKE_REACH = 6            # a struck thing is named within this many words after the negation word
COUNTER_REACH = 4           # a counted thing is named within this many words of the number word
NO_PUFF_NEAR_READING = 1.0
PUFF_SHARE = 10             # at most one puff in this many pictures in the run (rounded up)
FREE_LABEL_SHARE = 0.5      # labels standing alone: at most this many per picture on the board (at least one)

PRIORITY = {"line": 0, "free_label": 1, "arrow": 2, "bracket": 2, "brace": 2, "timeline": 2, "strike": 2,
            "counter": 2, "label": 3, "picture": 4}  # density drops lowest first


def _tokens(text: str) -> list[str]:
    return level_plan._norm(text).split()


def _flat(words: list[Word], first: int, last: int) -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []
    for i in range(max(first, 0), min(last, len(words) - 1) + 1):
        out.extend((i, t) for t in level_plan._norm(words[i].w).split())
    return out


def occurrences(phrase: str, words: list[Word], first: int, last: int) -> list[tuple[int, int]]:
    """(first, last) word indices of every place the phrase is said, verbatim and consecutively (normalised as
    `plan.phrase_times` does), within words[first..last]."""
    target = _tokens(phrase)
    flat = _flat(words, first, last)
    out = []
    for k in range(len(flat) - len(target) + 1) if target else []:
        if [t for _, t in flat[k:k + len(target)]] == target:
            out.append((flat[k][0], flat[k + len(target) - 1][0]))
    return out


def _has_cue(rtype: str, tokens: list[str]) -> bool:
    joined = " " + " ".join(tokens) + " "
    if rtype == "count":
        return any(t.isdigit() or t in NUMBER_WORDS for t in tokens)
    if rtype == "time":
        return any(t in TIME_WORDS or re.fullmatch(r"\d{3,4}", t) for t in tokens)
    if rtype == "definition" and re.search(r" the word \S+ (?:\S+ )?(?:is|means) ", joined):
        return True
    return any(f" {c} " in joined for c in CUES.get(rtype, ()))


def _number_value(word: str) -> int | None:
    t = level_plan._norm(word)
    if t.isdigit():
        return int(t)
    return NUMBER_WORDS.get(t)


def _phrase_hit(text: str, phrases) -> str | None:
    norm = " " + " ".join(attribution.normalize(text).split()) + " "
    for p in phrases:
        q = " ".join(attribution.normalize(p).split())
        if q and f" {q} " in norm:
            return p
    return None


@dataclass
class _Ctx:
    words: list[Word]
    sentences: list[Sentence]
    readings: list[Reading]
    spans: list[attribution.Span] | None
    settings: BoardSettings
    notes: list[str] = field(default_factory=list)
    drops: list[Drop] = field(default_factory=list)
    gone: dict[str, str] = field(default_factory=dict)  # dropped id -> reason
    emptied: set[str] = field(default_factory=set)  # boards that had elements and lost them all

    def __post_init__(self):
        self.by_id = {s.id: s for s in self.sentences}
        self.bands: list[tuple[int, int, float, float]] = []  # (first sentence, last sentence, start, end)
        for r in self.readings:
            a, b = self.by_id.get(r.first), self.by_id.get(r.last)
            if a and b:
                self.bands.append((r.first, r.last, max(0.0, a.s - 0.2), b.e + 0.6))

    def drop(self, board: str, id_: str, kind: str, what: str, reason: str) -> None:
        self.drops.append(Drop(board, id_, kind, what, reason))
        self.gone[id_] = reason

    def in_band(self, t0: float, t1: float | None = None) -> bool:
        t1 = t0 if t1 is None else t1
        return any(s <= t1 and t0 <= e for _, _, s, e in self.bands)

    def near_band(self, t: float, margin: float) -> bool:
        return any(s - margin <= t <= e + margin for _, _, s, e in self.bands)

    def reading_of(self, sid: int) -> tuple[int, int] | None:
        return next(((f, l) for f, l, _, _ in self.bands if f <= sid <= l), None)


# ---------- step 1: boards ----------

def _repair_ranges(ctx: _Ctx, window: Window, specs: list[BoardSpec], chapters: list[int]) -> list[list[int]]:
    """[first, last] sentence ranges covering the window, contiguous, never cut inside a reading, a board starting at
    every chapter start, none shorter than the minimum (merged) or longer than the maximum (split)."""
    lo, hi = window.first, window.last
    ranges: list[list[int]] = []
    for b in sorted(specs, key=lambda b: b.first):
        first = ranges[-1][1] + 1 if ranges else lo
        if first > hi:
            break
        ranges.append([first, min(max(b.last, first), hi)])
    if not ranges:
        ranges = [[lo, hi]]
    ranges[-1][1] = hi
    # chapter starts begin a board
    for c in sorted(c for c in chapters if lo < c <= hi):
        for r in ranges:
            if r[0] < c <= r[1]:
                ranges.insert(ranges.index(r) + 1, [c, r[1]])
                r[1] = c - 1
                break
    # never end a board inside a reading: move the end to the reading's end
    i = 0
    while i < len(ranges) - 1:
        rd = ctx.reading_of(ranges[i][1])
        if rd and rd[1] > ranges[i][1]:
            ranges[i][1] = min(rd[1], hi)
            ranges[i + 1][0] = ranges[i][1] + 1
            if ranges[i + 1][0] > ranges[i + 1][1]:
                ranges[i][1] = ranges[i + 1][1]
                del ranges[i + 1]
                continue
        i += 1

    def secs(r):
        return ctx.by_id[r[1]].e - ctx.by_id[r[0]].s

    # merge short boards: into the previous one, or the next when this one starts a chapter
    changed = True
    while changed and len(ranges) > 1:
        changed = False
        for i, r in enumerate(ranges):
            if secs(r) >= ctx.settings.min_board_seconds:
                continue
            if i > 0 and r[0] not in chapters:
                ranges[i - 1][1] = r[1]
            elif i + 1 < len(ranges) and ranges[i + 1][0] not in chapters:
                ranges[i + 1][0] = r[0]
            else:
                continue
            del ranges[i]
            changed = True
            break
    # split long boards at the boundary nearest the middle that is outside a reading
    out: list[list[int]] = []
    todo = list(ranges)
    while todo:
        r = todo.pop(0)
        cut = None
        if secs(r) > ctx.settings.max_board_seconds:
            mid = (ctx.by_id[r[0]].s + ctx.by_id[r[1]].e) / 2
            cands = [c for c in range(r[0], r[1]) if not _inside_reading(c, c + 1, ctx.readings)]
            cut = min(cands, key=lambda c: abs(ctx.by_id[c].e - mid), default=None)
        if cut is None:
            out.append(r)
        else:
            todo[0:0] = [[r[0], cut], [cut + 1, r[1]]]
    return out


def _new_board(ctx: _Ctx, window: Window, n: int, first: int, last: int) -> ResolvedBoard:
    a, b = ctx.by_id[first], ctx.by_id[last]
    bands = [(s, e) for f, l, s, e in ctx.bands if first <= f and l <= last]
    return ResolvedBoard(id=f"{window.tag}.b{n}", window=window.tag, first=first, last=last, word_first=a.first,
                         word_last=b.last, start=a.s, end=b.e, readings=bands,
                         last_reading_end=max((e for _, e in bands), default=None))


# ---------- steps 2, 4, 6, 7, 10: one item at a time ----------

def _gid(tag: str, local: str) -> str:
    local = (local or "").strip()
    if not local or local == "aesthetic" or local.startswith(tag + "."):
        return local
    return f"{tag}.{local}"


def _words_in(ctx: _Ctx, window: Window, sid: int, phrase: str, lo_n: int, hi_n: int, what: str,
              into_next: bool = True) -> tuple[int, int] | str:
    """Locate an entity's, claim's or relation's words: starting in sentence `sid` (which must be in the window),
    possibly running into the next sentence. Returns (first, last) word indices or a reason."""
    if not window.first <= sid <= window.last or sid not in ctx.by_id:
        return "its sentence is not in this part of the program"
    n = len(_tokens(phrase))
    if not lo_n <= n <= hi_n:
        return f"{what} must be {lo_n} to {hi_n} of his words (it has {n})"
    s = ctx.by_id[sid]
    nxt = ctx.by_id.get(sid + 1) if into_next and sid + 1 <= window.last else None
    hits = [h for h in occurrences(phrase, ctx.words, s.first, nxt.last if nxt else s.last) if h[0] <= s.last]
    if not hits:
        return "his words for it were not found in that sentence"
    return hits[0]


def _cue_problem(r: ResolvedRelation, ends: dict[str, object]) -> str | None:
    toks = _tokens(r.words)
    if r.type == "definition":
        if not r.stated:
            return "a definition must be stated in his words, not implied"
        return None if _has_cue("definition", toks) else "his cited words have no defining word (means, is called...)"
    a, b = ends.get(r.source), ends.get(r.target)
    if r.type == "sequence" and isinstance(a, ResolvedClaim) and isinstance(b, ResolvedClaim):
        if a.word_last < b.word_first and b.word_first - a.word_last - 1 <= SEQUENCE_GAP:
            return None  # he says them one right after the other, in that order
    if not _has_cue(r.type, toks):
        return f'his cited words "{r.words}" have no linking word for a {r.type.replace("_", " ")} link'
    return None


def _label_window_ok(ctx: _Ctx, first: int, last: int, sent: Sentence) -> str | None:
    """Section 2.4: check a short label through the spoken words around it. Returns None if it may be shown, or
    the reason it may not."""
    if ctx.spans is None:
        return None
    n = len(ctx.words)
    size = last - first + 1

    def windows(k):
        starts = range(max(0, last - k + 1), min(first, n - k) + 1)
        centre = (first + last) / 2
        return sorted(((a, a + k - 1) for a in starts),
                      key=lambda w: (not (sent.first <= w[0] and w[1] <= sent.last), abs((w[0] + w[1]) / 2 - centre)))

    def kind_of(tokens: list[str | None]) -> str | None | bool:
        # As attribution._pattern (a space may be missing in the transcript), except next to the one free word,
        # where the space is required so the free word cannot complete the label's word ("eyewitness" + "es").
        body = ""
        for i, t in enumerate(tokens):
            if i:
                body += " " if t is None or tokens[i - 1] is None else " ?"
            body += re.escape(t) if t else r"[a-z0-9']+"
        pattern = re.compile(r"(?<![a-z0-9'])" + body + r"(?![a-z0-9'])")
        his, other = False, None
        for span in ctx.spans:
            if pattern.search(attribution.normalize(span.text)):
                if span.kind == attribution.SPEAKER:
                    his = True
                else:
                    other = other or span.kind
        return other or (attribution.SPEAKER if his else False)

    def verdict(kind) -> str | None:
        return None if kind in (attribution.SPEAKER, attribution.SCRIPTURE) else attribution.REASONS[kind]

    def toks(a, b):
        return [attribution.normalize(ctx.words[i].w) for i in range(a, b + 1)]

    for k in (8, 6, 5):
        if k < size:
            continue
        for a, b in windows(k):
            kind = kind_of([t for t in toks(a, b) if t])
            if kind is not False:
                return verdict(kind)
    # The editor may have tidied one word next to the label ("set of records" printed as "set a records"): allow one
    # word outside the label's own words to differ. The label's own words must still match exactly, so a mishearing
    # inside the label is still caught.
    for k in (8, 6):
        if k < size + 1:
            continue
        for a, b in windows(k):
            base = toks(a, b)
            for j in range(a, b + 1):
                if first <= j <= last or not base[j - a]:
                    continue
                trial = [None if i == j else base[i - a] for i in range(a, b + 1)]
                kind = kind_of([t for t in trial if t != ""])
                if kind is not False:
                    return verdict(kind)
    return attribution.REASONS[None]


def _resolve_element(ctx: _Ctx, window: Window, e: ElementSpec, tag: str) -> BoardElement | str:
    """Steps 2, 4, 6, 7 for one element. Returns the stored element or the reason it was dropped."""
    sid = e.sentence
    if not window.first <= sid <= window.last or sid not in ctx.by_id:
        return "its sentence is not in this part of the program"
    s = ctx.by_id[sid]
    hits = occurrences(e.anchor, ctx.words, s.first, s.last) if e.anchor.strip() else []
    anchor_index: int | None = None
    if hits:
        if 1 <= e.nth <= len(hits):
            anchor_index = hits[e.nth - 1][0]
        elif len(hits) == 1:
            anchor_index = hits[0][0]
    common = dict(id=_gid(tag, e.id), kind=e.kind, shows=_gid(tag, e.shows.strip()) or "", role=e.role.strip(),
                  sentence=sid, anchor=e.anchor, nth=e.nth)
    if e.kind == "label":
        found = occurrences(e.words, ctx.words, s.first, s.last)
        n = len(_tokens(e.words))
        if not 1 <= n <= 6:
            return f"a label must be 1 to 6 of his words (it has {n})"
        if not found:
            return "not his words as heard in that sentence"
        span = next((h for h in found if anchor_index is not None and h[0] <= anchor_index <= h[1]), found[0])
        if anchor_index is None or not span[0] <= anchor_index <= span[1]:
            anchor_index = span[0]  # the anchor becomes the label's first word
        w0, w1 = span
        if ctx.in_band(ctx.words[w0].s, ctx.words[w1].e):
            return "it falls during a scripture reading (the band already shows those words)"
        why = _label_window_ok(ctx, w0, w1, s)
        if why:
            return why
        text = " ".join(ctx.words[i].w.strip(PHRASE_MARKS) for i in range(w0, w1 + 1)).strip()
        return LabelElement(**common, anchor_index=anchor_index, anchor_time=ctx.words[anchor_index].s,
                            words=e.words, names=_gid(tag, e.names), emphasis=e.emphasis, word_first=w0,
                            word_last=w1, text=text)
    if anchor_index is None:
        if hits:
            return f'"{e.anchor}" is not said {e.nth} times in that sentence'
        return "not heard in that sentence"
    at = dict(common, anchor_index=anchor_index, anchor_time=ctx.words[anchor_index].s)
    if e.kind == "picture":
        if not e.subject.strip():
            return "a picture needs a subject"
        text = f"{e.subject} {e.drawing}"
        if DIVINE.search(text):
            return f'it names a divine figure ("{DIVINE.search(text).group(0)}"); Jesus and God are never drawn'
        hit = _phrase_hit(text, CHURCH_AND_CHRISTMAS + tuple(ctx.settings.avoid))
        if hit:
            return f'"{hit}" is Christmas or church imagery, or on the avoid list'
        return PictureElement(**at, subject=e.subject.strip(), drawing=e.drawing.strip(), reuse=e.reuse.strip(),
                              size=e.size, group=e.group.strip(), puff=e.puff, variant=max(0, int(e.variant)))
    if e.kind in ("arrow", "line"):
        return ConnectorElement(**at, source=_gid(tag, e.source), target=_gid(tag, e.target))
    if e.kind in ("bracket", "brace", "timeline"):
        return SpanElement(**at, spans=[_gid(tag, x) for x in e.spans])
    if e.kind == "counter":
        value = _number_value(ctx.words[anchor_index].w)
        if not 2 <= e.count <= 12:
            return "tallies are only for 2 to 12; a larger number is shown by a label of his number word"
        if value != e.count:
            return f'its word "{ctx.words[anchor_index].w}" is not the number {e.count}'
        return CounterElement(**at, count=e.count, counts=_gid(tag, e.counts))
    if e.kind == "strike":
        return StrikeElement(**at, strikes=_gid(tag, e.strikes))
    return f"unknown kind {e.kind}"


PHRASE_MARKS = ".,;:!?\"“”"  # as render.PHRASE_MARKS: trimmed from shown words


def _describe(e) -> str:
    if isinstance(e, LabelElement):
        return e.text
    if isinstance(e, ElementSpec):
        return e.words if e.kind == "label" else (e.subject or e.anchor)
    if isinstance(e, PictureElement):
        return e.subject
    return getattr(e, "anchor", "")


# ---------- steps 5 and 10: references and structure, to a fixed point ----------

def _ranges(board: ResolvedBoard) -> dict[str, tuple[int, int]]:
    out = {x.id: (x.word_first, x.word_last) for x in board.entities}
    out.update({x.id: (x.word_first, x.word_last) for x in board.claims})
    out.update({x.id: (x.word_first, x.word_last) for x in board.relations})
    return out


def stands_for(board: ResolvedBoard) -> dict[str, set[str]]:
    """What each element stands for: what it shows, what the labels naming it (or set beside it) show, and the
    entities named inside any claim among those (a picture showing "he got his works from eyewitnesses" also stands
    for the eyewitnesses)."""
    claims = {c.id: c for c in board.claims}
    out: dict[str, set[str]] = {}
    for e in board.elements:
        base = {e.shows} if e.shows and e.shows != "aesthetic" else set()
        base |= {x.shows for x in board.elements if isinstance(x, LabelElement) and e.id in (x.names, x.said_of)
                 and x.shows and x.shows != "aesthetic"}
        more = set(base)
        for cid in base & claims.keys():
            c = claims[cid]
            more |= {n.id for n in board.entities if c.word_first <= n.word_first and n.word_last <= c.word_last}
        out[e.id] = more
    return out


def _covered(ids: set[str], target, ranges: dict[str, tuple[int, int]]) -> bool:
    """True if an element standing for `ids` is about something named in the claim's or relation's words."""
    if target.id in ids:
        return True
    if isinstance(target, ResolvedRelation) and ids & {target.source, target.target}:
        return True
    lo, hi = target.word_first, target.word_last
    return any(i in ranges and lo <= ranges[i][0] and ranges[i][1] <= hi for i in ids)


def _referent_problem(board: ResolvedBoard, e: BoardElement, ref: str, kinds: tuple[str, ...], what: str,
                      lead: bool = False) -> str | None:
    if not ref:
        return f"it has no {what}"
    x = board.element(ref)
    if x is None:
        return f"its {what} {ref} was dropped or is not on this board"
    if x.id == e.id:
        return f"it refers to itself as its {what}"
    if x.kind not in kinds:
        return f"its {what} {ref} is a {x.kind}; it must be a {' or '.join(kinds)}"
    if x.anchor_index > e.anchor_index:
        late = x.anchor_time - e.anchor_time
        if not (lead and x.kind == "picture" and late <= LINK_LEAD):
            return f"its {what} {ref} is not drawn yet when it lands"
    return None


def _strike_problem(board: ResolvedBoard, e: StrikeElement, claim: ResolvedClaim, stands: dict[str, set[str]],
                    words: list[str]) -> str | None:
    """The struck element must stand for an entity named inside the negation claim, as the very thing his negation
    word denies: the nearest negation word before it (within STRIKE_REACH words), with nothing between the two but
    articles, possessives, a few prepositions of place and a few fillers (STRIKE_GAP_WORDS). "Not in a palace" and
    "not a palace" license striking the palace; "not an eyewitness of all the events" licenses striking the
    eyewitness but never "the events" (a noun and "of" stand between). A negated quantifier ("not all") never
    licenses a strike. When unsure, the strike is dropped. `words` are the normalised words of the claim's range, by
    index."""
    ents = {n.id: n for n in board.entities}
    problem = "the struck element is not something he denies (named just after his negation word)"
    for nid in sorted(stands.get(e.strikes, set()) & ents.keys()):
        n = ents[nid]
        if not (claim.word_first <= n.word_first and n.word_last <= claim.word_last):
            continue
        for i in range(n.word_first - 1, max(claim.word_first, n.word_first - STRIKE_REACH) - 1, -1):
            w = words[i - claim.word_first]
            if w in NEGATIONS or w.endswith("n't"):
                after = words[i - claim.word_first + 1] if i + 1 <= claim.word_last else ""
                if after in QUANTIFIERS:
                    problem = f'"{w} {after}" negates a quantity, which never licenses a strike'
                    break
                between = [words[k - claim.word_first] for k in range(i + 1, n.word_first)]
                if all(t in STRIKE_GAP_WORDS for t in between if t):
                    return None
                gap = " ".join(t for t in between if t)
                problem = (f'"{gap}" stands between "{w}" and the struck thing, so it is not clearly what he denies '
                           "(when unsure, no strike)")
                break  # only the nearest negation word decides
    return problem


def _element_problem(ctx: _Ctx, board: ResolvedBoard, e: BoardElement, stands: dict[str, set[str]]) -> str | None:
    ents = {x.id: x for x in board.entities}
    claims = {x.id: x for x in board.claims}
    rels = {x.id: x for x in board.relations}
    kept = ents.keys() | claims.keys() | rels.keys()
    if e.shows == "aesthetic":
        if e.kind in LINK_KINDS:
            return "a connector, bracket, brace, timeline, counter or strike must show one of his links, never decoration"
    elif e.shows not in kept:
        why = ctx.gone.get(e.shows)
        return (f"it shows {e.shows}, which was dropped ({why})" if why
                else f"it shows {e.shows or 'nothing'}, which is not on this board")
    ranges = _ranges(board)
    if isinstance(e, ConnectorElement):
        r = rels.get(e.shows)
        if r is None:
            return "an arrow or line must show one of his relations"
        for ref, what in ((e.source, "start"), (e.target, "end")):
            why = _referent_problem(board, e, ref, ("picture", "label"), what, lead=True)
            if why:
                return why
        if e.source == e.target:
            return "it starts and ends on the same element"
        a, b = stands.get(e.source, set()), stands.get(e.target, set())
        forward = r.source in a and r.target in b
        if not (forward or (e.kind == "line" and r.source in b and r.target in a)):
            return (f"its ends do not show the two sides of {r.id} in his direction "
                    f"({r.source} to {r.target})")
    elif isinstance(e, SpanElement):
        target = claims.get(e.shows) or rels.get(e.shows)
        if target is None:
            return f"a {e.kind} must show a claim or relation about what it gathers"
        lo, hi = (2, 7) if e.kind == "timeline" else (2, MAX_PATTERN_MEMBERS * 3)
        if not lo <= len(e.spans) <= hi:
            return f"a {e.kind} gathers {lo} to {hi} elements (it has {len(e.spans)})"
        if len(set(e.spans)) != len(e.spans):
            return f"it gathers the same element twice"
        for ref in e.spans:
            why = _referent_problem(board, e, ref, ("picture", "label"), "member")
            if why:
                return why
            if not _covered(stands.get(ref, set()), target, ranges):
                return f"{ref} is not about anything named in the words of {target.id}"
    elif isinstance(e, CounterElement):
        # "three jars": the number comes before the noun, so the counted picture may still be drawing (LINK_LEAD)
        why = _referent_problem(board, e, e.counts, ("picture",), "counted picture", lead=True)
        if why:
            return why
        if not any(n.kind in ("group", "object") and abs(n.word_first - e.anchor_index) <= COUNTER_REACH
                   for nid in stands.get(e.counts, set()) if (n := ents.get(nid))):
            return "the counted picture does not show a group or object he names next to the number"
    elif isinstance(e, StrikeElement):
        claim = claims.get(e.shows)
        if claim is None or claim.kind != "negation":
            return 'a strike must show a claim of kind "negation"'
        why = _referent_problem(board, e, e.strikes, ("picture", "label"), "struck element")
        if why:
            return why
        if not ctx.words:  # apply_change without word timings: the negation scope was checked when resolved
            return None
        words = [level_plan._norm(ctx.words[i].w) for i in range(claim.word_first, claim.word_last + 1)]
        return _strike_problem(board, e, claim, stands, words)
    return None


def _pattern_problem(board: ResolvedBoard, p: ResolvedPattern) -> str | None:
    ends = {x.id for x in board.entities} | {x.id for x in board.claims}
    rels = {x.id: x for x in board.relations}
    missing = [m for m in p.members if m not in ends]
    if missing:
        return f"its member {missing[0]} was dropped or is on another board"
    if not PATTERN_MIN[p.type] <= len(p.members) <= MAX_PATTERN_MEMBERS:
        return f"a {p.type} pattern lays out {PATTERN_MIN[p.type]} to {MAX_PATTERN_MEMBERS} members"
    gone = [r for r in p.relations if r not in rels]
    if gone:
        return f"its relation {gone[0]} was dropped or is on another board"
    listed = [rels[r] for r in p.relations]

    def joined(a, b, types, directed=False):
        return any(r.type in types and ((r.source, r.target) == (a, b) or (not directed and (r.source, r.target) == (b, a)))
                   for r in listed)

    pairs = list(zip(p.members, p.members[1:]))
    if p.type == "source_flow" and not all(joined(a, b, {"source"}) for a, b in pairs):
        return "a source flow needs a source relation between every pair of neighbours"
    if p.type == "sequence" and not all(joined(a, b, {"sequence", "time"}) for a, b in pairs):
        return "a sequence needs a sequence or time relation between every pair of neighbours"
    if p.type == "contrast" and (len(p.members) != 2 or not joined(p.members[0], p.members[1], {"contrast"})):
        return "a contrast needs exactly two sides joined by a contrast relation"
    if p.type == "part_whole" and not all(joined(m, p.members[0], {"part_of"}, directed=True) for m in p.members[1:]):
        return "a part and whole pattern needs a part_of relation from each part to the whole (listed first)"
    if p.type == "place" and (not listed or any(r.type != "place" for r in listed)):
        return "a place pattern needs place relations"
    if p.type == "definition" and not any(r.type == "definition" and r.stated for r in listed):
        return "a definition pattern needs a stated definition"
    return None


def _drop_element(ctx: _Ctx, board: ResolvedBoard, e: BoardElement, reason: str) -> None:
    board.elements = [x for x in board.elements if x.id != e.id]
    board.dropped.append((e.id, reason))
    ctx.drop(board.id, e.id, e.kind, _describe(e), reason)


def close(ctx: _Ctx, board: ResolvedBoard) -> None:
    """Dependency closure over the whole structure, run to a fixed point: relations whose end is gone, patterns
    whose relation or member is gone or whose arrangement is not backed, labels whose picture is gone (they become
    free labels), and elements whose `shows`, ends, members, counted or struck element is gone or does not fit."""
    while True:
        changed = False
        ends = {x.id: x for x in board.entities} | {x.id: x for x in board.claims}
        for r in list(board.relations):
            why = None
            for end in (r.source, r.target):
                if end not in ends:
                    why = (f"its end {end} was dropped ({ctx.gone[end]})" if end in ctx.gone
                           else f"its end {end} is not on this board")
                    break
            if why:
                board.relations.remove(r)
                board.dropped.append((r.id, why))
                ctx.drop(board.id, r.id, "relation", r.words, why)
                changed = True
        for p in list(board.patterns):
            why = _pattern_problem(board, p)
            if why:
                board.patterns.remove(p)
                board.dropped.append((f"pattern {p.type}", why))
                ctx.drops.append(Drop(board.id, f"pattern {p.type}", "pattern", ", ".join(p.members),
                                      why + "; its members fall back to the free layout"))
                changed = True
        for e in board.elements:
            if isinstance(e, LabelElement) and e.names:
                why = _referent_problem(board, e, e.names, ("picture", "counter"), "picture", lead=True)
                if why:
                    ctx.notes.append(f"Board {board.id}, {e.id} label \"{e.text}\" now stands alone: {why}.")
                    e.names = ""
                    changed = True
            if isinstance(e, LabelElement) and e.said_of:
                why = _referent_problem(board, e, e.said_of, ("picture",), "picture", lead=True)
                if why:
                    ctx.notes.append(f"Board {board.id}, {e.id} label \"{e.text}\" now stands alone: {why}.")
                    e.said_of = ""
                    changed = True
        stands = stands_for(board)
        bad = [(e, why) for e in board.elements if (why := _element_problem(ctx, board, e, stands))]
        for e, why in bad:
            _drop_element(ctx, board, e, why)
            changed = True
        if not changed:
            break
    # roles: only in a declared pattern that lays out what the element stands for; aesthetic items take no slot
    stands = stands_for(board)
    for e in board.elements:
        if not e.role:
            continue
        ok = e.shows != "aesthetic" and any(e.role in ROLES[p.type] and stands.get(e.id, set()) & set(p.members)
                                            for p in board.patterns)
        if not ok:
            e.role = ""


# ---------- steps 3, 8, 9: time order, puffs, density ----------

def _draw_window(e: BoardElement, words: list[Word]) -> tuple[float, float]:
    if isinstance(e, LabelElement):
        t = words[e.word_first].s - LABEL_LEAD
        return t, t + MIN_DRAW["label"]
    end = e.anchor_time + LAND
    return end - MIN_DRAW["picture" if e.kind == "picture" else "stroke"], end


def _priority(e: BoardElement) -> int:
    if isinstance(e, LabelElement):
        return PRIORITY["label"] if e.names else PRIORITY["free_label"]
    if isinstance(e, PictureElement) and e.shows == "aesthetic":
        return PRIORITY["picture"] - 0.5
    return PRIORITY[e.kind]


def _clash(ctx: _Ctx, board: ResolvedBoard) -> tuple[BoardElement, str] | None:
    """Step 3: two elements on one word only for a label and what it names; anchors under NEAR_SECONDS apart keep
    their words only if their shortest draw-ons fit (at most two at once, a label and its picture counting as one)."""
    els = board.elements
    for i, a in enumerate(els):
        for b in els[i + 1:]:
            if a.anchor_index != b.anchor_index:
                continue
            pair = (isinstance(a, LabelElement) and a.names == b.id) or (isinstance(b, LabelElement) and b.names == a.id)
            if not pair:
                lose = min((a, b), key=lambda x: (_priority(x), -els.index(x)))
                return lose, f'it lands on the same word ("{ctx.words[a.anchor_index].w}") as {(b if lose is a else a).id}'
    spans = {x.id: _draw_window(x, ctx.words) for x in els}
    unit = {x.id: (x.names if isinstance(x, LabelElement) and x.names in spans else x.id) for x in els}
    for i, b in enumerate(els):
        if not any(0 <= b.anchor_time - a.anchor_time < NEAR_SECONDS for a in els[:i]):
            continue  # only an element landing close after another needs its room checked
        b0, b1 = spans[b.id]
        for t in sorted({b0} | {s for s, _ in spans.values() if b0 <= s < b1}):
            live = {unit[x] for x, (s, e) in spans.items() if s <= t < e}
            if len(live) > 2:
                cands = [x for x in els if unit[x.id] in live]
                lose = min(cands, key=lambda x: (_priority(x), -els.index(x)))
                return lose, "no room to draw it on its word: too many items land at once"
    return None


def _density(board: ResolvedBoard, settings: BoardSettings) -> tuple[BoardElement, str] | None:
    pics = [e for e in board.elements if e.kind == "picture"]
    if len(pics) > settings.max_pictures:  # aesthetic pictures go first, then the latest
        lose = min(pics, key=lambda e: (_priority(e), -e.anchor_index))
        return lose, f"more than {settings.max_pictures} pictures on one board"
    if len(board.elements) > settings.max_elements:
        lose = min(board.elements, key=lambda e: (_priority(e), -e.anchor_index))
        return lose, f"more than {settings.max_elements} elements on one board"
    return None


def standing_alone(board: ResolvedBoard) -> list[LabelElement]:
    """The labels that stand alone on a board: they name no picture and no picture on the board shows what they
    show (a label showing the same entity or claim as a picture, or quoting a claim said of what a picture shows,
    is set under or beside it)."""
    pictured = {e.shows for e in board.elements if e.kind == "picture" and e.shows and e.shows != "aesthetic"}
    return [e for e in board.elements if isinstance(e, LabelElement) and not e.names and not e.said_of
            and e.shows not in pictured]


def free_label_cap(board: ResolvedBoard) -> int:
    """How many labels may stand alone on a board: FREE_LABEL_SHARE of its pictures, at least one."""
    return max(1, int(FREE_LABEL_SHARE * sum(1 for e in board.elements if e.kind == "picture")))


def _free_labels(board: ResolvedBoard) -> tuple[BoardElement, str] | None:
    """A board is mostly pictures: past `free_label_cap` labels standing alone, the least needed goes. A label a
    connector, bracket, brace, timeline, counter or strike refers to, one with emphasis and one with a pattern role
    are kept before others; then the shorter; then the earlier."""
    alone = standing_alone(board)
    cap = free_label_cap(board)
    if len(alone) <= cap:
        return None
    refs: set[str] = set()
    for e in board.elements:
        refs |= {getattr(e, k, "") for k in ("source", "target", "strikes", "counts")} | set(getattr(e, "spans", []))
    lose = min(alone, key=lambda e: (int(e.id in refs) + int(e.emphasis) + int(bool(e.role)),
                                     -len(e.text.split()), -e.anchor_index))
    n = sum(1 for e in board.elements if e.kind == "picture")
    return lose, (f"more labels standing alone than this board allows ({len(alone)}; at most {cap} with {n} "
                  "picture(s)): a board is mostly pictures")


RELATIVE_WORDS = frozenset({"who", "whom", "whose"})   # a claim opening with one of these is said of the person or
RELATIVE_REACH = 3                                       # group named just before it (within its first few words)


def claim_subject(ctx: _Ctx, board: ResolvedBoard, claim: ResolvedClaim) -> ResolvedEntity | None:
    """The entity on this board a claim is said of: the planner's `about`; failing that, for a claim opening with
    "who", "whom" or "whose" ("most of whom had seen everything"), the person or group he names last before it in the
    same sentence. None when neither applies (never guessed from anything looser)."""
    ents = {n.id: n for n in board.entities}
    if claim.about:
        return ents.get(claim.about)
    if not ctx.words:
        return None
    head = range(claim.word_first, min(claim.word_first + RELATIVE_REACH, claim.word_last + 1))
    if not any(level_plan._norm(ctx.words[i].w) in RELATIVE_WORDS for i in head):
        return None
    before = [n for n in board.entities if n.kind in ("person", "group") and n.sentence == claim.sentence
              and n.word_last < claim.word_first]
    return max(before, key=lambda n: n.word_last) if before else None


def _label_ends(ctx: _Ctx, board: ResolvedBoard) -> None:
    """A label quoting a claim said of someone or something drawn on the board (`claim_subject`: "most of whom had
    seen everything", said of the 120 disciples) goes with that picture: it is set under it, after its caption
    (`said_of`), and a connector that started at the label starts from the picture instead. An arrow from a label
    standing alone into a picture reads as the label naming that picture ("seen everything" with an arrow into a
    basket of scrolls reads as the basket having seen everything); from the crowd the link runs between the two
    things drawn. A label quoting a claim said of nothing drawn keeps its own place and its connectors. Each change
    is noted for the run report."""
    claims = {c.id: c for c in board.claims}
    stands = stands_for(board)
    conns = [c for c in board.elements if isinstance(c, ConnectorElement)]
    tie: dict[str, tuple[PictureElement, ResolvedEntity]] = {}
    for lab in board.elements:
        if not (isinstance(lab, LabelElement) and not lab.names and not lab.said_of and lab.shows in claims):
            continue
        ent = claim_subject(ctx, board, claims[lab.shows])
        if ent is None:
            continue
        pics = [p for p in board.elements if isinstance(p, PictureElement) and p.shows != "aesthetic"
                and ent.id in stands.get(p.id, set())
                and (p.anchor_index <= lab.anchor_index or p.anchor_time - lab.anchor_time <= LINK_LEAD)]
        if len(pics) != 1:
            continue                         # nothing drawn of it, or more than one picture: it keeps its place
        pic = pics[0]
        if any({c.source, c.target} == {lab.id, pic.id} for c in conns):
            continue                         # a connector already joins the label to that very picture
        tie[lab.id] = (pic, ent)
    for lid, (pic, ent) in tie.items():
        lab = board.element(lid)
        lab.said_of = pic.id
        moved = []
        for c in conns:
            for side in ("source", "target"):
                if getattr(c, side) == lid:
                    setattr(c, side, pic.id)
                    far = board.element(c.target if side == "source" else c.source)
                    moved.append(f'{c.id} {c.kind} now {"starts from" if side == "source" else "ends at"} that '
                                 f'picture (from the label it read as naming {far.id} '
                                 f'"{getattr(far, "subject", "") or getattr(far, "text", "")}")'
                                 if far is not None else f"{c.id} {c.kind} now joins that picture")
        ctx.notes.append(f'Board {board.id}, {lid} label "{lab.text}" is said of {ent.words}, so it is set under '
                         f'{pic.id} "{pic.subject}"' + ("; " + "; ".join(moved) if moved else "") + ".")


def _negation_notes(ctx: _Ctx, board: ResolvedBoard) -> None:
    """A picture showing what he says is absent or did not happen, with no strike over it, draws the opposite of his
    point (a tied scroll for "they did not record it"). It is not dropped (his plan may lean on it), but the run
    report says so, so it can be planned again."""
    neg = {c.id for c in board.claims if c.kind == "negation"}
    struck = {e.strikes for e in board.elements if isinstance(e, StrikeElement)}
    for e in board.elements:
        if isinstance(e, PictureElement) and e.shows in neg and e.id not in struck:
            ctx.notes.append(f'Board {board.id}, {e.id} picture "{e.subject}" shows what he says did not happen '
                             f"({e.shows}, a negation) with no strike over it, so it draws the opposite of his "
                             "point; re-plan this window to draw what he affirms instead.")


def _settle(ctx: _Ctx, board: ResolvedBoard) -> None:
    close(ctx, board)
    while True:
        hit = _clash(ctx, board) or _density(board, ctx.settings) or _free_labels(board)
        if hit is None:
            break
        _drop_element(ctx, board, *hit)
        close(ctx, board)


def _puffs(ctx: _Ctx, boards: list[ResolvedBoard]) -> None:
    """Step 8: a puff only on a countable object that drawon.may_puff allows, not within a second of a reading, not
    the board's first element, one per board, one in PUFF_SHARE pictures in the run. Otherwise drawn on instead."""
    from .drawon import BeatFacts, may_puff

    n_pictures = sum(1 for b in boards for e in b.elements if e.kind == "picture")
    allowed = math.ceil(n_pictures / PUFF_SHARE)
    used = 0
    for b in boards:
        on_board = 0
        for i, e in enumerate(b.elements):
            if not (isinstance(e, PictureElement) and e.puff):
                continue
            s = ctx.by_id[e.sentence]
            spoken = " ".join(w.w for w in ctx.words[s.first:s.last + 1])
            # the subject is a bare noun phrase; "A" in front keeps may_puff from reading its first word as a name
            facts = BeatFacts(scene=f"A {e.subject}. {e.drawing}", spoken=spoken)
            why = ("it is the board's first item" if i == 0
                   else "it is near a scripture reading" if ctx.near_band(e.anchor_time, NO_PUFF_NEAR_READING)
                   else "only one puff per board" if on_board
                   else f"only one puff in {PUFF_SHARE} pictures" if used >= allowed
                   else None if may_puff(facts) else "puffs are only for countable objects, never people or solemn things")
            if why:
                e.puff = False
                ctx.notes.append(f"Board {b.id}, {e.id} picture \"{e.subject}\" is drawn on instead of puffed: {why}.")
            else:
                on_board += 1
                used += 1


def _one_emphasis(ctx: _Ctx, board: ResolvedBoard) -> None:
    seen = False
    for e in board.elements:
        if isinstance(e, LabelElement) and e.emphasis:
            if seen:
                e.emphasis = False
                ctx.notes.append(f"Board {board.id}, {e.id} label \"{e.text}\": only one underline per board.")
            seen = True


# ---------- the whole pass ----------

def _as_windows(plan, sentences: list[Sentence]) -> list[tuple[Window, BoardPlan]]:
    if isinstance(plan, ResolvedPlan):
        return windows_of(plan)
    if isinstance(plan, BoardPlan):
        return [(Window(1, sentences[0].id, sentences[-1].id), plan)]
    return list(plan)


def _resolve_window(ctx: _Ctx, window: Window, bp: BoardPlan, chapters: list[int]) -> list[ResolvedBoard]:
    tag = window.tag
    ranges = _repair_ranges(ctx, window, bp.boards, chapters)
    boards = [_new_board(ctx, window, n, a, b) for n, (a, b) in enumerate(ranges, start=1)]

    def board_at(word_index: int) -> ResolvedBoard | None:
        return next((b for b in boards if b.word_first <= word_index <= b.word_last), None)

    # ids: one namespace per window; a repeated id is renamed, and dropped if anything refers to it (ambiguous)
    refs: set[str] = set()
    for spec in bp.boards:
        for r in spec.relations:
            refs |= {r.source, r.target}
        for p in spec.patterns:
            refs |= set(p.members) | set(p.relations)
        for e in spec.elements:
            refs |= {e.shows, e.names, e.source, e.target, e.counts, e.strikes} | set(e.spans)
    seen: set[str] = set()

    def unique(local: str, kind: str, what: str) -> str | None:
        if local in seen:
            if local in refs:
                ctx.drop("", _gid(tag, local), kind, what, "its id is used twice, so references to it are ambiguous")
                return None
            n = 2
            while f"{local}~{n}" in seen:
                n += 1
            local = f"{local}~{n}"
        seen.add(local)
        return local

    pending_rel: list[tuple[ResolvedRelation, BoardPlan]] = []
    for spec in bp.boards:
        for x in spec.entities:
            local = unique(x.id, "entity", x.words)
            if local is None:
                continue
            got = _words_in(ctx, window, x.sentence, x.words, 1, 8, "an entity")
            if isinstance(got, str):
                ctx.drop("", _gid(tag, local), "entity", x.words, got)
                continue
            b = board_at(got[0])
            b.entities.append(ResolvedEntity(id=_gid(tag, local), sentence=x.sentence, words=x.words, kind=x.kind,
                                             word_first=got[0], word_last=got[1]))
        for x in spec.claims:
            local = unique(x.id, "claim", x.words)
            if local is None:
                continue
            got = _words_in(ctx, window, x.sentence, x.words, 4, 30, "a claim")
            if isinstance(got, str):
                ctx.drop("", _gid(tag, local), "claim", x.words, got)
                continue
            kind = x.kind
            if any(ctx.by_id[f].first <= got[0] <= ctx.by_id[l].last for f, l, _, _ in ctx.bands):
                kind = "scripture"  # a claim inside a reading is scripture, which narrows how it may be linked
            board_at(got[0]).claims.append(ResolvedClaim(id=_gid(tag, local), sentence=x.sentence, words=x.words,
                                                         gist=x.gist, kind=kind, main=x.main, word_first=got[0],
                                                         word_last=got[1],
                                                         about=_gid(tag, x.about) if x.about.strip() else ""))
    for spec in bp.boards:
        for x in spec.relations:
            local = unique(x.id, "relation", x.words)
            if local is None:
                continue
            got = _words_in(ctx, window, x.sentence, x.words, 2, 20, "a relation")
            if isinstance(got, str):
                ctx.drop("", _gid(tag, local), "relation", x.words, got)
                continue
            rel = ResolvedRelation(id=_gid(tag, local), type=x.type, source=_gid(tag, x.source),
                                   target=_gid(tag, x.target), stated=x.stated, sentence=x.sentence, words=x.words,
                                   word_first=got[0], word_last=got[1])
            b = board_at(got[0])
            ends = {n.id: n for n in b.entities} | {c.id: c for c in b.claims}
            everywhere = {n.id for bb in boards for n in bb.entities} | {c.id for bb in boards for c in bb.claims}
            if rel.source == rel.target:
                why = "it links a thing to itself"
            elif any(end in everywhere and end not in ends for end in (rel.source, rel.target)):
                why = "its two ends and its words are on different boards"
            else:
                why = _cue_problem(rel, ends)
                ca, cb = ends.get(rel.source), ends.get(rel.target)
                if not why and isinstance(ca, ResolvedClaim) and isinstance(cb, ResolvedClaim) \
                        and "scripture" in (ca.kind, cb.kind) and rel.type not in ("source", "sequence", "contrast"):
                    why = "a scripture claim may be linked to another claim only as source, sequence or contrast"
            if why:
                ctx.drop(b.id, rel.id, "relation", rel.words, why)
                continue
            b.relations.append(rel)
    for spec in bp.boards:
        for p in spec.patterns:
            members = [_gid(tag, m) for m in p.members]
            home = next((b for b in boards for m in members if m in {x.id for x in b.entities + b.claims}), None)
            if home is None:
                ctx.drops.append(Drop("", f"pattern {p.type}", "pattern", ", ".join(p.members),
                                      "none of its members was kept; the free layout is used"))
                continue
            if len(home.patterns) >= 2:
                ctx.drops.append(Drop(home.id, f"pattern {p.type}", "pattern", ", ".join(p.members),
                                      "at most two patterns per board"))
                continue
            home.patterns.append(ResolvedPattern(type=p.type, members=members,
                                                 relations=[_gid(tag, r) for r in p.relations]))
        for x in spec.elements:
            local = unique(x.id, x.kind, _describe(x))
            if local is None:
                continue
            got = _resolve_element(ctx, window, x.model_copy(update={"id": local}), tag)
            if isinstance(got, str):
                ctx.drop("", _gid(tag, local), x.kind, _describe(x), got)
                continue
            if isinstance(got, PictureElement):
                for w in level_plan.lint_scene(f"{got.subject}. {got.drawing}"):
                    ctx.notes.append(f"{got.id} picture \"{got.subject}\": \"{w}\" tends to be drawn with writing on it; "
                                     "the no-text guard is added to its prompt.")
            board_at(got.anchor_index).elements.append(got)
    for b in boards:
        b.elements.sort(key=lambda e: (e.anchor_index, 0 if not isinstance(e, LabelElement) else 1))
        had = bool(b.elements)
        shown: set[str] = set()
        for e in list(b.elements):  # step 4: the same words twice on one board are dropped the second time
            if isinstance(e, LabelElement):
                key = level_plan._norm(e.text)
                if key in shown:
                    _drop_element(ctx, b, e, "the same words are already on this board")
                shown.add(key)
        _label_ends(ctx, b)
        _settle(ctx, b)
        _negation_notes(ctx, b)
        if had and not b.elements:
            ctx.emptied.add(b.id)
        _one_emphasis(ctx, b)
    return boards


def _merge_empty(ctx: _Ctx, boards: list[ResolvedBoard], chapters: set[int]) -> list[ResolvedBoard]:
    """Everything on a board dropped (section 8): the board merges into its neighbour in the same window, the
    previous one, or the next one for a window's first board. A board that starts a chapter is kept, and so is a
    board the planner left empty (the just-in-time clear keeps the previous board up)."""
    def absorb(into: ResolvedBoard, b: ResolvedBoard) -> None:
        if into.first > b.first:
            into.first, into.word_first, into.start = b.first, b.word_first, b.start
        else:
            into.last, into.word_last, into.end = b.last, b.word_last, b.end
        into.entities = sorted(into.entities + b.entities, key=lambda x: x.word_first)
        into.claims = sorted(into.claims + b.claims, key=lambda x: x.word_first)
        into.relations = sorted(into.relations + b.relations, key=lambda x: x.word_first)
        into.readings = sorted(into.readings + b.readings)
        into.last_reading_end = max((e for _, e in into.readings), default=None)
        into.dropped += b.dropped
        ctx.notes.append(f"Board {b.id} had nothing left on it and was merged into {into.id}.")

    out: list[ResolvedBoard] = []
    for i, b in enumerate(boards):
        if b.id in ctx.emptied and not b.elements and b.first not in chapters:
            prev = out[-1] if out else None
            nxt = boards[i + 1] if i + 1 < len(boards) else None
            if prev is not None and prev.window == b.window:
                absorb(prev, b)
                continue
            if nxt is not None and nxt.window == b.window and nxt.first not in chapters:
                absorb(nxt, b)
                continue
        out.append(b)
    return out


def resolve_and_check(plan, words: list[Word], sentences: list[Sentence], readings: list[Reading],
                      spans: list[attribution.Span] | None,
                      settings: BoardSettings | None = None) -> tuple[ResolvedPlan, list[Drop]]:
    """Resolve the planner's words to word indices and times and apply every rule of section 2.3, dropping what
    fails with a plain reason, with dependency closure to a fixed point. `plan` is one BoardPlan (planned over all
    `sentences`), a list of (Window, BoardPlan) pairs, or an earlier ResolvedPlan (re-resolved from its saved raw
    plan, e.g. after words.json changed). `words` are the clip's word timings after the `w.s < length` filter;
    `spans` the edited transcript split by attribution.split_transcript, or None when there is none."""
    settings = settings or BoardSettings()
    pairs = _as_windows(plan, sentences)
    ctx = _Ctx(words, sentences, readings, spans, settings)
    if spans is None:
        ctx.notes.append("There is no edited transcript, so labels were checked against the audio only.")
    title = pairs[0][1].title if pairs else ""
    chapters: list[dict] = []
    for _, bp in pairs:
        for c in bp.chapters:
            if c.title.strip() and all(x["first"] != c.first for x in chapters):
                chapters.append({"first": c.first, "title": c.title.strip()})
    chapters.sort(key=lambda c: c["first"])
    boards: list[ResolvedBoard] = []
    for window, bp in pairs:
        boards += _resolve_window(ctx, window, bp, [c["first"] for c in chapters])
    _puffs(ctx, boards)
    boards = _merge_empty(ctx, boards, {c["first"] for c in chapters})
    for b in boards:
        a, z = b.start, b.end
        if any(not (a <= e.anchor_time <= z + 1e-6) for e in b.elements):
            raise AssertionError(f"element outside board {b.id}")  # assignment is by word range; cannot happen
    for s, e, text in unlisted_scripture(readings, words, sentences, spans):
        ctx.notes.append(f"Scripture heard at {s:.1f}-{e:.1f}s is in no reading, so the band will not show it: {text}")
    by_id = {s.id: s for s in sentences}
    resolved = ResolvedPlan(
        title=title, chapters=chapters, boards=boards,
        readings=[dict(r.model_dump(), start=st, end=en) for r, (_, _, st, en) in
                  zip([r for r in readings if r.first in by_id and r.last in by_id], ctx.bands)],
        sentences=[{"id": s.id, "first": s.first, "last": s.last, "s": s.s, "e": s.e} for s in sentences],
        windows=[{"tag": w.tag, "index": w.index, "part": w.part, "first": w.first, "last": w.last,
                  "plan": bp.model_dump()} for w, bp in pairs],
        inputs=input_hashes(words, readings, settings), notes=ctx.notes,
        dropped=[(d.id, d.reason) for d in ctx.drops if not d.board])
    return resolved, ctx.drops


# ======================================================================================================== layout requests

def apply_change(plan: ResolvedPlan, request: ChangeRequest, words: list[Word] | None = None,
                 settings: BoardSettings | None = None) -> ResolvedPlan:
    """Apply one layout request to the resolved plan and re-run the closure on the affected boards only. "drop"
    removes the element (and whatever depends on it). "split" cuts the board at the sentence boundary before the
    element (moved before a reading it would fall inside); if a part would be shorter than the minimum board or have
    no picture, the element is dropped instead. Entities, claims and elements follow their words; a relation whose
    ends land on different parts is dropped with its connectors. Returns a new plan; the input is not changed."""
    import copy

    settings = settings or BoardSettings()
    new = copy.deepcopy(plan)
    sents = [Sentence(id=s["id"], first=s["first"], last=s["last"], s=s["s"], e=s["e"], text="") for s in new.sentences]
    readings = [Reading(first=r["first"], last=r["last"], reference=r.get("reference", ""),
                        version=r.get("version", ""), text=r.get("text", "")) for r in new.readings]
    ctx = _Ctx(list(words or []), sents, readings, None, settings)
    board = next((b for b in new.boards if b.id == request.board), None)
    if board is None:
        raise KeyError(f"no board {request.board}")
    # Read by attribute, so layout's own request shape (kind / before / drops) works as well as ChangeRequest.
    action = getattr(request, "action", None) or getattr(request, "kind", "")
    reason = getattr(request, "reason", "") or ""
    targets = list(getattr(request, "drops", None) or [])
    one = getattr(request, "element", None) or getattr(request, "before", None)
    if one and one not in targets:
        targets.insert(0, one)
    el = board.element(targets[0]) if targets else None
    if el is None and action != "drop":
        return new
    if action == "drop":
        for eid in targets:
            x = board.element(eid)
            if x is not None:
                _drop_element(ctx, board, x, reason or "the layout could not fit it")
        close(ctx, board)
    elif action == "split":
        cut = el.sentence  # first sentence of the second part
        rd = ctx.reading_of(cut)
        if rd and rd[0] < cut:
            cut = rd[0]
        by_id = ctx.by_id
        ok = board.first < cut <= board.last
        if ok:
            a = by_id[cut - 1].e - by_id[board.first].s
            z = by_id[board.last].e - by_id[cut].s
            lo, hi = by_id[cut].first, board.word_last
            pics_a = any(e.kind == "picture" and e.anchor_index < lo for e in board.elements)
            pics_b = any(e.kind == "picture" and e.anchor_index >= lo for e in board.elements)
            ok = min(a, z) >= settings.min_board_seconds and pics_a and pics_b
        if not ok:
            _drop_element(ctx, board, el, reason or "the layout could not fit it and the board could not be split")
            close(ctx, board)
        else:
            second = ResolvedBoard(id=board.id + ".2", window=board.window, first=cut, last=board.last,
                                   word_first=by_id[cut].first, word_last=board.word_last, start=by_id[cut].s,
                                   end=board.end, band_top=board.band_top)
            board.id, board.last = board.id + ".1", cut - 1
            board.word_last, board.end = by_id[cut - 1].last, by_id[cut - 1].e
            for name in ("entities", "claims", "relations"):
                items = getattr(board, name)
                setattr(board, name, [x for x in items if x.word_first <= board.word_last])
                setattr(second, name, [x for x in items if x.word_first > board.word_last])
            second.elements = [e for e in board.elements if e.anchor_index > board.word_last]
            board.elements = [e for e in board.elements if e.anchor_index <= board.word_last]
            second.patterns = [replace(p) for p in board.patterns]
            for part in (board, second):
                part.readings = [(s, e) for f, l, s, e in ctx.bands if part.first <= f and l <= part.last]
                part.last_reading_end = max((e for _, e in part.readings), default=None)
            for part in (board, second):
                close(ctx, part)
            i = new.boards.index(board)
            new.boards.insert(i + 1, second)
    else:
        raise ValueError(f"unknown change {action!r}")
    new.notes += ctx.notes
    for d in ctx.drops:
        new.notes.append(f"After layout: {d}")
    return new


def parts_of(p: ResolvedPlan, board_id: str) -> list[ResolvedBoard]:
    """The board `board_id` after apply_change: itself, or the parts it was split into (ids "<id>.1", "<id>.2"),
    in order; empty if it was merged away."""
    return [b for b in p.boards if b.id == board_id or b.id.startswith(board_id + ".")]


# ======================================================================================================== numbers (9.1)

@dataclass(frozen=True)
class BoardNumbers:
    board: str
    main_claims: int
    main_claims_drawn: int
    speech_covered: float     # share of the board's spoken words outside readings inside some claim's words
    showing_claim: int
    showing_entity: int
    showing_relation: int
    aesthetic: int
    links_stated: int
    links_implied: int


def board_numbers(p: ResolvedPlan) -> list[BoardNumbers]:
    """Informational numbers of section 9.1, per board. Printed every run; never used to drop anything. (The
    landing error needs the rendered video and is measured by the render step.)"""
    out = []
    sent_words = {s["id"]: (s["first"], s["last"]) for s in p.sentences}
    reading_sids = {sid for r in p.readings for sid in range(r["first"], r["last"] + 1)}
    for b in p.boards:
        stands = stands_for(b)
        drawn = set().union(*stands.values()) if stands else set()
        rels = {r.id: r for r in b.relations}
        drawn |= {x for e in b.elements if e.shows in rels for x in (rels[e.shows].source, rels[e.shows].target)}
        mains = [c for c in b.claims if c.main]
        ranges = [(c.word_first, c.word_last) for c in b.claims]
        outside = [i for sid in range(b.first, b.last + 1) if sid not in reading_sids
                   for i in range(sent_words[sid][0], sent_words[sid][1] + 1)]
        covered = sum(1 for i in outside if any(f <= i <= l for f, l in ranges))
        kinds = {x.id: "entity" for x in b.entities} | {x.id: "claim" for x in b.claims} | {x: "relation" for x in rels}
        shown = [kinds.get(e.shows, "aesthetic") for e in b.elements]
        linked = {e.shows for e in b.elements if e.shows in rels}
        out.append(BoardNumbers(
            board=b.id, main_claims=len(mains), main_claims_drawn=sum(1 for c in mains if c.id in drawn),
            speech_covered=round(covered / len(outside), 3) if outside else 0.0,
            showing_claim=shown.count("claim"), showing_entity=shown.count("entity"),
            showing_relation=shown.count("relation"), aesthetic=shown.count("aesthetic"),
            links_stated=sum(1 for r in linked if rels[r].stated), links_implied=sum(1 for r in linked if not rels[r].stated)))
    return out


def format_numbers(nums: list[BoardNumbers]) -> str:
    lines = []
    for n in nums:
        lines.append(f"Board {n.board}: main claims drawn {n.main_claims_drawn} of {n.main_claims}; speech covered by "
                     f"claims {n.speech_covered:.0%}; elements showing a claim {n.showing_claim}, an entity "
                     f"{n.showing_entity}, a relation {n.showing_relation}, aesthetic {n.aesthetic}; links drawn "
                     f"{n.links_stated} stated, {n.links_implied} implied.")
    return "\n".join(lines)
