# sermon-visuals

Turns archived sermon or radio-program audio into artwork, quote cards, a YouTube thumbnail and a
ready-to-upload video, one folder per program. Built for the Born to Win archive but nothing in it is
specific to that program; every name, style rule and guardrail lives in `config.toml`.

The design rule that matters most: **the image model never renders words.** It paints a text-free
background in a fixed house style; this tool overlays the title, the speaker's quote and the
scripture reference with Pillow. That removes the misspelled-verse failure mode and keeps every
card on brand. Pull quotes are checked verbatim against the transcript, and a quote that is not
found word-for-word never makes it onto a card.

## Quick start (from zero)

You need a terminal (Terminal on Mac, PowerShell on Windows), Python 3.11 or newer, git, and ffmpeg.

- Python: https://www.python.org/downloads/ (on Windows tick "Add python.exe to PATH" in the installer)
- git: https://git-scm.com/downloads
- ffmpeg: Mac `brew install ffmpeg`; Windows `winget install ffmpeg`; Ubuntu `sudo apt install ffmpeg`

**No git?** Download the code as a ZIP instead:
https://github.com/blakesilvers/Collector/archive/refs/heads/claude/serene-mendel-0btcz1.zip
Unzip it, open a terminal inside the `sermon_visuals` folder, and skip to `pip install -e .` below.

With git, paste these one at a time. The first three fetch the code; the rest set it up.

```bash
git clone https://github.com/blakesilvers/Collector.git
```

```bash
cd Collector
```

```bash
git checkout claude/serene-mendel-0btcz1
```

```bash
cd sermon_visuals
```

```bash
pip install -e .
```

```bash
python -m sermon_visuals init
```

`init` writes two files next to each other: `config.toml` (names, house style, guardrails) and `.env`
(API keys). Open `.env` in any text editor and paste your keys after the `=` signs:

- `ANTHROPIC_API_KEY` from https://console.anthropic.com/settings/keys (the brief)
- `GEMINI_API_KEY` from https://aistudio.google.com/apikey (the paintings)
- `OPENAI_API_KEY` only if you switch `images.provider` or `transcribe.provider` to `openai`

Put one MP3 in `programs/` and, if you have one, its transcript as a `.txt` or `.pdf` with the same name (the ministry's edited program transcripts work as-is). Then:

```bash
python -m sermon_visuals doctor
```

`doctor` prints OK or FIX for Python, ffmpeg, fonts, keys and inputs, and says what to do about each
FIX. When everything is OK:

```bash
python -m sermon_visuals run
```

Open `output/review.html` in a browser. Everything the program made is in `output/<name>/`.

On Windows, if `python` is not found, try `py` in place of `python`. If `pip` is not found, use `python -m pip`.

## Pipeline

| Stage | What happens | Service |
|---|---|---|
| `transcript` | Uses `<stem>.txt` or `<stem>.pdf` next to the audio if present, else transcribes | Gemini (default) or OpenAI |
| `brief` | Transcript -> title, summary, scripture refs, pull quotes, two image concepts, thumbnail hook, review flags | Claude (structured output) |
| `images` | Each concept -> N candidate paintings in 16:9, house style + optional reference images | Gemini (Nano Banana) or OpenAI Images |
| `compose` | Chosen art + text -> YouTube frame, thumbnail, square and vertical quote cards | Pillow |
| `video` | Frame + audio (+ optional `.srt` burned in) -> MP4 | ffmpeg |

Everything is idempotent. A `manifest.json` in each program folder records what is done; re-running
skips finished stages, and `--force` redoes them.

Taking the project over, or briefing another session? Read `sermon_visuals/docs/HANDOVER.md`.

## Updating

```bash
python -m sermon_visuals update
```

Downloads the current code from GitHub and replaces it in place, then installs any new
dependencies. `config.toml`, `.env`, `programs/`, `assets/` and `output/` are left alone. New
settings show up in `sermon_visuals/config.example.toml`; copy the ones you want into `config.toml`.

## Configuration

`config.toml` holds the program name, speaker, house-style prompt, the `avoid` list and
`depict_christ`. Put the ministry logo, a speaker photo and (optionally) one or two style reference
images in `assets/` and name them in the config. Fonts are found automatically (Georgia, DejaVu
Serif or Liberation Serif); set `compose.font_serif` to a `.ttf` path to use something else.

Keys live in `.env` next to the config. Environment variables with the same names take precedence,
so the tool also works in CI or on a server without the file.

## Daily use

```bash
# drop audio (and transcripts / captions if you have them) into programs/
#   programs/btw-2024-03-11.mp3
#   programs/btw-2024-03-11.txt   (optional, skips transcription; a .pdf works too)
#   programs/btw-2024-03-11.srt   (optional, burned into the video)

python -m sermon_visuals run                      # all programs, all stages
python -m sermon_visuals run --only btw-2024-03-11 --stages brief,images
python -m sermon_visuals list                     # progress and errors per program
```

`run` writes `output/review.html`. Open it, look at the candidate paintings and the quotes, then pick
the painting you want on the cards:

```bash
python -m sermon_visuals choose btw-2024-03-11 concept2_1.png
python -m sermon_visuals run --only btw-2024-03-11 --stages compose,video
```

Output per program:

```
output/btw-2024-03-11/
  transcript.txt            (only if transcribed here)
  brief.json
  manifest.json
  art/concept1_1.png ...    candidate paintings, no text
  cards/youtube_frame.png   1920x1080 title frame used in the video
  cards/thumbnail.png       1920x1080 with the short hook instead of the title
  cards/quote1_square.png   1080x1080
  cards/quote1_vertical.png 1080x1920
  btw-2024-03-11.mp4
```

## Illustrated version (whiteboard-illustrator style)

```bash
python -m sermon_visuals illustrate --only btw-2024-03-11
```

This produces a second video in which the program is illustrated as it goes, in the manner of a
whiteboard illustrator drawing what the narrator is saying. Gemini listens to the audio and splits
it into idea-sized segments (about a minute each, shorter where the idea changes); one ink sketch is
drawn per segment in a fixed hand-drawn style, each request carrying the previous sketch as a style
reference so the hand stays consistent; the sketches are assembled over the audio with a slow push-in
and a dissolve at each change of idea. The YouTube title frame opens the video if the `compose` stage
has run.

Output lands in `output/<stem>/illustrated/`: `segments.json` (the plan, editable; delete a sketch
and re-run to redraw it, edit a scene description and delete its sketch to change it), `segments.srt`
(the gists as captions, useful to check sync in a player), `sketches/`, and the MP4. A half-hour
program is about 30 sketches, roughly $2, and a few minutes of rendering.

**Scripture on screen.** In both videos, whenever the speaker reads a passage aloud, its reference
and the words appear in a band for the length of the reading (long passages page through). Gemini
hears the timings and words from the audio and saves them to `output/<stem>/illustrated/verses.json`;
the review page lists them so they can be checked, and the file can be corrected and the video
re-rendered with `--stages video --force` (or `illustrate --force`). Turn off with
`verses.enabled = false`, or for the still-frame video alone with `video.show_verses = false`.

What this is not: a single continuous canvas with a visible drawing hand. That remains an
illustrator's job. A stroke-by-stroke draw-on reveal of each sketch is the natural next step.

## Studio: the intensity dial

```bash
python -m sermon_visuals studio about_christmas --minutes 5 --level 3
```

Studio mode builds a densely illustrated, layered video and lets you turn the amount of visual
activity up or down. Start with a five-minute clip, look at it, change the level, and run again.

| Level | What you get | About, for 5 min | About, for a 28-min program |
|---|---|---|---|
| 1 | new picture every 40 s, chapter titles, scripture on screen | $1 | $5 |
| 2 | picture every 20 s, key phrases pop on screen word by word as spoken, progress bar, pictures ink in over each other | $2 | $9 |
| 3 | picture every 12 s, plus info cards: lists, timelines, definitions that build as he speaks | $3 | $15 |
| 4 | picture every 9 s, word-highlighted captions, about 30% of the time AI-animated | $10 | $55 |
| 5 | picture every 7 s, about 70% of the time AI-animated | $20 | $110 |

How it works:

1. **Word timing.** Whisper runs on your computer (free; the first run downloads the model) and
   timestamps every word. Every cut, key phrase and card item is placed on those timestamps.
2. **Storyboard.** Claude reads the timed sentences and your edited transcript and plans the
   chapters, a picture for every beat, the key phrases (which must be the speaker's exact words or
   they are not shown), info cards where he lists, dates or defines, and every scripture reading.
   This is a paid call, so first you see its estimated cost and are asked
   `Spend about $X on the plan? [y/N]` (it is refused outright if it would go over the budget).
3. **Budget.** The plan is priced before anything is generated, trimmed to fit `studio.budget_usd`
   (pro-rated for a clip), and you are asked `Spend about $X? [y/N]`. Animations are dropped
   before pictures, least important first.
4. **Art.** Pictures are drawn in parallel in one fixed style; chosen shots are then animated from
   their own picture, so the animation matches the still.
5. **Render.** Every frame is composed in Python: picture, camera move, ink-in transition, then
   the text layers.

Everything is cached by content. Re-running at the same level costs nothing. Editing one scene in
`storyboard_L3.json` redraws only that picture. Outputs are in `output/<stem>/studio/<clip>/`: the
MP4, the storyboard, `spend.json`, and a **contact sheet**: one JPEG showing 24 frames across the
clip. Send that image to Claude to get specific feedback and changes.

Useful switches: `--draft` (free placeholder pictures, to judge pacing before paying for art),
`--preview` (half-size, faster), `--plan-only` (storyboard and estimate, no spend), `--start 12`
(begin at minute 12), `--replan` (new storyboard), `--redraw 5,17` (draw beats 5 and 17 again; priced
and asked first, and the old pictures are kept beside the new ones as `...before-redraw.png`).

With `style = "ink"`, each run ends its picture step with a short **picture check**: beats whose
picture has heavy grey shading, edges that are not clean paper, orange that may read as a halo, or
stray colour (anything but black, grey and the orange accent over more than about 1% of the picture
as drawn; the video shows it in grey), each with the reason. It is a warning only; use `--redraw` on the ones you agree with.

With `style = "ink"`, each new picture is **drawn on** rather than dissolved in: the page clears, then
the picture is built item by item (lines, then grey wash, then orange) before the camera starts to
move; key phrases and cards wait until it is finished. A few pictures of plain countable objects (at
most about one shot in four, never during a reading, never with people in them) puff in instead. No
drawing hand is ever shown. For pen-stroke order rather than the simpler ink flow, install the optional
extra once (the run works without it and says so):

```bash
pip install -e ".[strokes]"
```

The drawing analysis is cached beside the pictures (`assets/drawon/`), so a second render is quick.
The lettering font for the ink style is one setting, `lettering_font` under `[studio]` (empty means
Segoe Print Bold).

To keep the ink look steady across a whole program, give it a fixed **reference kit**: up to three
ink pictures you like, saved under `assets/` and listed as `style_refs` under `[studio]`. Every
picture is then drawn with the kit as its style references (the model is told to copy only their
drawing style, not their objects, people or layout), in place of the first two pictures of the run. Other configured reference images are sent after the
kit, and no more than three references go with any one picture. Without a kit, the first two
pictures of the run are the style references, after any configured reference images. Changing the
kit does not redraw pictures already made; use `--redraw` for that.

Taste lives in three settings under `[studio]` in `config.toml`: `style` (graphic, ink, woodcut,
painterly, or your own sentence), `direction` (plain-English director's notes the storyboard must
follow, e.g. "more maps and journeys, fewer interiors; show contrasts side by side"), and
`[studio.layers]` to force any single layer on or off whatever the level.

### Board mode (the filling board)

```
python -m sermon_visuals studio about_christmas --start 3 --minutes 2 --board --max-spend 3
```

Instead of one picture at a time, a white board fills up while he speaks: ink drawings of what he is
talking about, labels of his own words, and drawn links (arrows, brackets, braces, timelines, strikes,
tally marks), each landing on the word where he says it; the board clears for the next section. The
scripture band is shown exactly as in the level videos. Ink style only (`style = "ink"`).
`--board` switches it on for one run; `mode = "board"` under `[studio]` makes it the default
(`mode = "levels"`, the default, keeps the level dial). `--level` is ignored in board mode. Settings
are under `[studio.board]`: `sheet_size` (new pictures asked for this many to a picture and cut
apart; 1 = one picture per request), `max_pictures` and `max_elements` per board, `chapter_cards`.

Money. Before anything is sent the run prints one estimate (the plan, a readings call if no level
storyboard or `readings.json` covers the stretch, the pictures), each with an expected and a
most-it-could-cost figure, and asks one question. Before the plan exists the pictures are not known,
so an allowance is set aside for them and the question says the run will not spend more than the
stated total; pictures past it are left out (their labels stay). The run refuses before any call if
the worst case passes what is left of the budget, or `--max-spend`. Every request sent is counted
in the clip's `spend.json`, failed ones too. Plan parts already made, readings and pictures are
always reused, so a re-run after a crash or an approval pays for nothing again. `--draft` pays for
the plan only (free placeholder pictures); `--plan-only` stops after the plan;
`--replan-window N` plans part N of a long stretch again (about six minutes per part).

Files in the clip folder: `board_windows.json` (Claude's replies), `readings.json` (edit to correct
a reading), `storyboard_board.json` (the plan as drawn, with every dropped item and its reason),
`board_layout.json`, `board_schedule.json`, `board_review.html`, and
`<stem>_board.mp4`. Pictures live in a library shared by all programs
(`output/board_library/<style key>/`), so the same scroll is drawn once and reused.

Review. A video is named `<stem>_board_unreviewed.mp4` until every new picture and every board in it
is approved. `board_review.html` shows each finished board with every drawn link beside the words he
said that it rests on; the library's `review.html` shows the pictures. Approve with
`python -m sermon_visuals library approve <keys>` (keys as the pages print them; board keys start
with `b-`), strike a wrong picture with `library strike <key>` (it is drawn again next run, priced
and asked first), and rebuild the picture page with `library review`. Then run the same command
again: nothing is paid for, and the video is named `<stem>_board.mp4`.

Drawing a picture again. If a picture is wrong, mark it to be drawn again. The key is the short code
under the picture on the library's `review.html`. You can say what it should look like instead; the
drawing model is then told your words, not the plan's. Mark one picture per command:

```
python -m sermon_visuals library redraw a197aecd --drawing "a hinged wooden wax tablet with a plain reed stylus lying across it"
```

Marking costs nothing. Then run the same studio command as before. It draws only the marked
pictures (pictures marked together share one request), shows the price and asks first:

```
python -m sermon_visuals studio about_christmas --start 3 --minutes 2 --board
```

The old picture is kept. To bring it back:

```
python -m sermon_visuals library restore a197aecd
```

A picture drawn again starts as not yet reviewed, so approve it when it looks right. Every picture
request also tells the drawing model to keep to things of Bible times (no tablet computers, modern
pens, clocks or glasses); this does not change or redraw pictures already in the library.

## Review before publishing

The review page flags, per program:

- quotes not found verbatim in the transcript (red; they are also excluded from cards);
- `content_flags` from the brief: anything the extractor thought a human should check;
- any stage that failed and why.

Look at every painting before it goes out. Models still produce odd hands, mangled symbols and
accidental lettering. The `negative` prompt reduces that; it does not eliminate it.

## Switching providers and models

`images.provider` is `gemini` or `openai`. Model IDs are plain strings in the config so they can be
changed without touching code. Reference images, when given, are sent with every request so the
look stays consistent across hundreds of programs; generate a few paintings you like, drop them in
`assets/`, list them under `style.reference_images`.

Adding a provider means implementing one method,
`generate(prompt, aspect, references, *, scene_reference=False) -> bytes`, in
`sermon_visuals/imagegen.py` and adding it to `make_provider`. Put `imagegen.reference_preamble(scene_reference)`
before the reference images and always send the whole prompt (it carries the content guard). Reference
images are style-only by default: the model is told to copy their drawing style, not their objects,
people or layout. `scene_reference=True` is used only when re-framing the chosen painting.

## Rough cost per program

Figures from the vendors' pricing pages on 2026-11-06; check them before budgeting.

- Brief: one Claude call over a ~30-minute transcript, a few cents.
- Images: 2 concepts x 2 candidates = 4 images. Nano Banana 2 at 2K is about $0.10 per image,
  so roughly $0.40. GPT Image 2 at medium quality is in the same range.
- Transcription (only when no transcript exists): a few cents per program on Gemini Flash-Lite; under $0.01 per minute on OpenAI's mini model.
- Compose and video: free, local.

## Tests

```bash
pip install pytest
python -m pytest tests
```

The tests stub Claude and the image providers, so they run with no keys and no network. The video
test is skipped when ffmpeg is absent.
