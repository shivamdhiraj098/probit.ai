"""25-Beat Word-Synced Storyboard & Script Generator for Probit Videos.

Uses a **Write-Whole-Then-Slice** pipeline built for 1-take continuous voiceover:
1. Picks 50% Format A ("The Everyday Moment") / 50% Format B ("The A/B Quiz") across the week.
2. Anchors every paper to ONE concrete real-world moment/object (coffee shop, checkout page,
   Instagram ad, restaurant menu) — banning dry academic jargon ("consumers", "firms", etc.).
3. Hooks the viewer FIRST, then credits the study year & researchers naturally in 1 quick beat
   mid-story (never sentence 1).
4. Writes ONE continuous ~130-word conversational spoken script FIRST, then slices that exact
   script sequentially into **25 rapid visual beats** (~4-7 words per beat) for seamless 1-take
   continuous TTS snapped to exact word timestamps.
"""

import json
import logging
import os
import re
import time
from typing import Any, Dict, List, Tuple

from pydantic import BaseModel, Field

from tools.video_pipeline.skill_loader import get_script_skill_context
from tools.video_pipeline.styles import ANIMATION_STYLES

logger = logging.getLogger("probit.video.script")

STANDARD_OUTRO = "Follow for more videos like this."
SCRIPT_MODELS = [
    "gemini-4-hydrogen",
    "gemini-3.6-flash",
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.5-flash-lite",
]


class PopCue(BaseModel):
    triggerWord: str = Field(..., description="Exact word in narration that triggers this pop-in visual & SFX")
    label: str = Field(..., description="Short symbol or 1-2 word badge (e.g. '1', '✓', '✕', '♥', '2023', 'AI')")
    sfx: str = Field(default="pop", description="pop | ding | cross | whoosh")


class StoryScene(BaseModel):
    sceneNumber: int
    role: str = Field(..., description="intro | what_happened | findings | takeaway | outro")
    headline: str = Field(..., description="Short 2-4 word visual chapter title")
    topStamp: str = Field(default="", description="Bold 1-3 word top banner stamp (e.g. '4 STUDIES', 'IN 2012')")
    visualCue: str = Field(default="human_chat")
    visualAction: str = Field(
        default="",
        description="Literal visual action describing the exact human figures, costumes, props, and pop-in motion matching the spoken words",
    )
    statCallout: str = Field(default="")
    popCues: List[PopCue] = Field(default_factory=list)
    narration: str = Field(..., description="Short 6-14 word spoken phrase in simple English")


class VideoStoryboard(BaseModel):
    conceptId: str
    title: str
    styleIndex: int
    styleName: str
    dayNumber: int
    totalStyles: int = len(ANIMATION_STYLES)
    scriptFormat: str = Field(
        default="everyday_moment",
        description="everyday_moment (Format A, 50%) | ab_quiz (Format B, 50%) | sunday_trend",
    )
    concreteExample: str = Field(
        default="",
        description="Concrete real-world moment/object anchoring the entire script",
    )
    fullScript: str = Field(
        default="",
        description="Continuous ~130-word spoken script recorded in 1 seamless TTS take",
    )
    citation: str
    youtubeTitle: str
    captionDescription: str
    hashtags: List[str] = Field(default_factory=list)
    scenes: List[StoryScene]


def select_script_format(day_number: int) -> str:
    """Alternate cleanly 50% Format A (Everyday Moment) / 50% Format B (A/B Quiz) every week."""
    return "everyday_moment" if (int(day_number) % 2 == 1) else "ab_quiz"


def _finalize_continuous_beats(scenes: List[StoryScene]) -> Tuple[List[StoryScene], str]:
    """Normalize 25 beat slices so joining them produces one seamless continuous spoken script."""
    cleaned: List[StoryScene] = []
    for idx, sc in enumerate(scenes, start=1):
        nar = re.sub(r"\s+", " ", (sc.narration or "").strip())
        cleaned.append(sc.model_copy(update={"sceneNumber": idx, "narration": nar}))

    if cleaned:
        cleaned[-1].role = "outro"
        cleaned[-1].narration = STANDARD_OUTRO
        if len(cleaned) >= 2:
            prev_nar = cleaned[-2].narration.rstrip()
            if prev_nar and prev_nar[-1] not in ".!?":
                cleaned[-2].narration = prev_nar + "."

    joined = " ".join(s.narration for s in cleaned if s.narration)
    return cleaned, joined


def _primary_source(concept: Dict[str, Any]) -> Dict[str, Any]:
    sources = concept.get("sources") or []
    if sources and isinstance(sources[0], dict):
        return sources[0]
    return {}


def _extract_citation(concept: Dict[str, Any]) -> str:
    src = _primary_source(concept)
    if src.get("title"):
        return str(src["title"])[:90]
    if src.get("url"):
        return str(src["url"])
    return str(concept.get("title", "Peer-Reviewed Marketing Study"))[:90]


def _research_facts(concept: Dict[str, Any]) -> Dict[str, str]:
    src = _primary_source(concept)
    authors = [a for a in (src.get("authors") or []) if isinstance(a, str) and a.strip()]
    authors = [a for a in authors if a.strip().lower() not in ("author", "lead researcher", "unknown")]
    if len(authors) > 2:
        researchers = f"{authors[0]} and colleagues"
    elif len(authors) == 2:
        researchers = f"{authors[0]} and {authors[1]}"
    elif len(authors) == 1:
        researchers = authors[0]
    else:
        researchers = "a team of researchers"

    year = str(src.get("publicationYear") or "").strip()
    if not year:
        blob = f"{src.get('title', '')} {concept.get('summary', '')}"
        m = re.search(r"\b(19[5-9]\d|20[0-2]\d)\b", blob)
        if m:
            year = m.group(1)

    return {
        "researchers": researchers,
        "authors": ", ".join(authors) or "Not specified",
        "journal": str(src.get("journal") or "").strip(),
        "year": year,
    }


def _split_into_short_phrases(text: str, max_words: int = 12) -> List[str]:
    """Split prose into crisp 6-12 word spoken phrases for rapid visual beats."""
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if not clean:
        return []
    raw_clauses = [c.strip() for c in re.split(r"(?<=[.!?;])\s+", clean) if c.strip()]
    phrases: List[str] = []
    for clause in raw_clauses:
        words = clause.split()
        if len(words) <= max_words:
            phrases.append(clause)
        else:
            for i in range(0, len(words), max_words):
                chunk = " ".join(words[i : i + max_words]).strip()
                if chunk:
                    phrases.append(chunk)
    return phrases


def _expand_to_25_beats(scenes: List[StoryScene], target: int = 25) -> List[StoryScene]:
    """Expand fallback micro-beats into exactly `target` (25) crisp rapid visual beats."""
    cue_cycle = [
        "human_chat", "crowd_row", "split_compare", "meter_rise",
        "experiment_lab", "lightbulb_action", "cross_out", "crowd_celebrate", "badge_stamp",
    ]
    out = list(scenes)
    while len(out) < target:
        # Split the longest non-outro beat into two snappy rapid beats
        best_idx = -1
        best_words = 0
        for i, sc in enumerate(out[:-1]):
            wc = len(sc.narration.split())
            if wc > best_words:
                best_words = wc
                best_idx = i
        if best_idx == -1 or best_words < 6:
            # Add a crisp visual transition beat right before outro
            pos = len(out) - 1
            out.insert(
                pos,
                StoryScene(
                    sceneNumber=pos + 1,
                    role="takeaway",
                    headline="Try This Today",
                    topStamp="TEST IT",
                    visualCue=cue_cycle[pos % len(cue_cycle)],
                    visualAction="A smiling creator tests a bold new idea on a glowing screen while an audience nods.",
                    popCues=[PopCue(triggerWord="test", label="✓", sfx="pop")],
                    narration="Test this simple shift right away.",
                ),
            )
            continue

        orig = out[best_idx]
        words = orig.narration.split()
        mid = len(words) // 2
        left_text = " ".join(words[:mid]).strip()
        right_text = " ".join(words[mid:]).strip()
        right_trigger = re.sub(r"[^A-Za-z0-9]", "", words[mid]) or "now"
        next_cue = cue_cycle[(best_idx + len(out)) % len(cue_cycle)]

        left_sc = orig.model_copy(update={"narration": left_text})
        right_sc = StoryScene(
            sceneNumber=orig.sceneNumber + 1,
            role=orig.role,
            headline=orig.headline,
            topStamp=orig.topStamp,
            visualCue=next_cue,
            visualAction=orig.visualAction + " Camera punches in as the human character reacts energetically.",
            popCues=[PopCue(triggerWord=right_trigger, label="✦", sfx="pop")],
            narration=right_text,
        )
        out[best_idx : best_idx + 1] = [left_sc, right_sc]

    for idx, sc in enumerate(out[:target], start=1):
        sc.sceneNumber = idx
    return out[:target]


def _build_fallback_storyboard(
    concept: Dict[str, Any],
    style: Dict[str, Any],
    day_number: int,
) -> VideoStoryboard:
    """Deterministic 25-beat micro-storyboard (50% Format A / 50% Format B) used in dry-run or fallback."""
    title = concept.get("title") or "How Simple Brand Choices Shape Decisions"
    summary = (concept.get("summary") or "").strip()
    takeaway = (concept.get("takeaway") or "Use clear, human details in your next message.").strip()
    evidence = (concept.get("evidenceSummary") or "").strip()
    citation = _extract_citation(concept)
    facts = _research_facts(concept)
    total_styles = len(ANIMATION_STYLES)
    fmt = select_script_format(day_number)
    year_label = facts["year"] or f"DAY {day_number}"
    study_credit = (
        f"A {facts['year']} study by {facts['researchers']} put this to the test."
        if facts["year"]
        else f"{facts['researchers']} ran real tests to find out why."
    )

    ev_phrases = _split_into_short_phrases(evidence, 11)
    sum_phrases = _split_into_short_phrases(summary, 11)
    tk_phrases = _split_into_short_phrases(takeaway, 11)

    p_ev1 = ev_phrases[0] if len(ev_phrases) > 0 else "They watched how real shoppers reacted to two different experiences."
    p_ev2 = ev_phrases[1] if len(ev_phrases) > 1 else "Half saw the cold usual version, while the other half saw the human version."
    p_ev3 = ev_phrases[2] if len(ev_phrases) > 2 else "Then they tracked trust, clicks, and who actually came back."

    p_f1 = sum_phrases[0] if len(sum_phrases) > 0 else "Small human details completely flipped how people decided."
    p_f2 = sum_phrases[1] if len(sum_phrases) > 1 else "The cold, stiff option lost people in just seconds."
    p_f3 = sum_phrases[2] if len(sum_phrases) > 2 else "Meanwhile, the warm, clear option won way more loyalty."

    p_t1 = tk_phrases[0] if tk_phrases else takeaway
    p_t2 = tk_phrases[1] if len(tk_phrases) > 1 else "Try this tiny shift on your very next page or message."

    if fmt == "ab_quiz":
        concrete = "Two brands facing the exact same checkout-page customer moment"
        opening_scenes = [
            StoryScene(
                sceneNumber=1, role="intro", headline="Quick Quiz", topStamp="OPTION A OR B?",
                visualCue="split_compare",
                visualAction="A curious shopper looks at two glowing phone screens labeled A and B floating side by side.",
                popCues=[PopCue(triggerWord="Two", label="A vs B", sfx="whoosh")],
                narration="Two shops show you the exact same product on your phone.",
            ),
            StoryScene(
                sceneNumber=2, role="intro", headline="Option A vs B", topStamp="WHICH WINS?",
                visualCue="human_chat",
                visualAction="Left side shows a stiff corporate clerk holding a grey sign; right side shows a smiling barista holding a warm sign.",
                popCues=[
                    PopCue(triggerWord="formal", label="A", sfx="pop"),
                    PopCue(triggerWord="human", label="B", sfx="pop"),
                ],
                narration="Shop A sounds super formal, while Shop B sounds warm and human.",
            ),
            StoryScene(
                sceneNumber=3, role="intro", headline="The Surprise", topStamp="PLOT TWIST",
                visualCue="lightbulb_action",
                visualAction="A surprised person taps their chin as a bold checkmark bursts over Option B and a red cross hits A.",
                popCues=[PopCue(triggerWord="guess", label="?", sfx="pop"), PopCue(triggerWord="wrong", label="✕", sfx="cross")],
                narration="Most marketers guess A wins, yet they are completely wrong.",
            ),
        ]
    else:
        concrete = "Scrolling an Instagram ad and tapping into a brand's checkout page"
        opening_scenes = [
            StoryScene(
                sceneNumber=1, role="intro", headline="Picture This", topStamp="PICTURE THIS",
                visualCue="human_chat",
                visualAction="An everyday shopper scrolls their glowing phone at a cozy coffee shop counter, pausing on an ad.",
                popCues=[PopCue(triggerWord="Imagine", label="★", sfx="pop")],
                narration="Imagine you are scrolling your phone and a brand catches your eye.",
            ),
            StoryScene(
                sceneNumber=2, role="intro", headline="The Instant Gut Check", topStamp="IN 2 SECONDS",
                visualCue="crowd_row",
                visualAction="Three everyday shoppers react instantly—two frown and swipe away while one smiles and leans closer.",
                popCues=[PopCue(triggerWord="seconds", label="2s", sfx="pop")],
                narration="Within two seconds, your brain decides whether to trust them or swipe away.",
            ),
            StoryScene(
                sceneNumber=3, role="intro", headline="The Hidden Trigger", topStamp="WHY IT HAPPENS",
                visualCue="lightbulb_action",
                visualAction="A glowing lightbulb pops above a shopper's head as floating hearts and red warning flags split apart.",
                popCues=[PopCue(triggerWord="tiny", label="!", sfx="ding")],
                narration="And the tiny trigger behind that choice surprises almost every marketer.",
            ),
        ]

    scenes = opening_scenes + [
        StoryScene(
            sceneNumber=4, role="what_happened", headline="The Study Credit", topStamp=year_label,
            visualCue="badge_stamp",
            visualAction="A researcher steps beside the shopper holding a bright notebook as a crisp year badge stamps in.",
            popCues=[PopCue(triggerWord=facts["year"] or "study", label=year_label, sfx="pop")],
            narration=study_credit,
        ),
        StoryScene(
            sceneNumber=5, role="what_happened", headline="Inside The Test", topStamp="THE TEST",
            visualCue="experiment_lab",
            visualAction="Four differently dressed shoppers step up to a test counter as numbered bubbles pop over them.",
            popCues=[PopCue(triggerWord="shoppers", label="1", sfx="pop")],
            narration=p_ev1,
        ),
        StoryScene(
            sceneNumber=6, role="what_happened", headline="Two Versions", topStamp="SIDE BY SIDE",
            visualCue="split_compare",
            visualAction="Split screen: left group sees a stiff grey card; right group lights up at a friendly colorful card.",
            popCues=[PopCue(triggerWord="half", label="50/50", sfx="whoosh")],
            narration=p_ev2,
        ),
        StoryScene(
            sceneNumber=7, role="what_happened", headline="What They Tracked", topStamp="TRACKED",
            visualCue="meter_rise",
            visualAction="A researcher with a clipboard watches a live trust gauge climb while shoppers tap their phones.",
            popCues=[PopCue(triggerWord="trust", label="♥", sfx="ding")],
            narration=p_ev3,
        ),
        StoryScene(
            sceneNumber=8, role="findings", headline="The Big Discovery", topStamp="THE RESULT",
            visualCue="lightbulb_action",
            visualAction="A bright discovery burst lights up behind a smiling shopper as a green checkmark stamps in.",
            popCues=[PopCue(triggerWord="flipped", label="✓", sfx="ding")],
            narration=p_f1,
        ),
        StoryScene(
            sceneNumber=9, role="findings", headline="What Flopped", topStamp="WHAT FAILED",
            visualCue="cross_out",
            visualAction="A bored shopper walks away from a cold grey storefront as a bold red cross stamps overhead.",
            popCues=[PopCue(triggerWord="cold", label="✕", sfx="cross")],
            narration=p_f2,
        ),
        StoryScene(
            sceneNumber=10, role="findings", headline="What Won", topStamp="BIG WINNER",
            visualCue="crowd_celebrate",
            visualAction="A crowd of four happy shoppers cheer as a golden loyalty meter rockets to the top.",
            popCues=[PopCue(triggerWord="loyalty", label="↑", sfx="ding")],
            narration=p_f3,
        ),
        StoryScene(
            sceneNumber=11, role="takeaway", headline="Use It Today", topStamp="STEAL THIS",
            visualCue="lightbulb_action",
            visualAction="A smiling creator tweaks a checkout screen on their laptop while a customer gives a thumbs up.",
            popCues=[PopCue(triggerWord="shift", label="✦", sfx="ding")],
            narration=f"{p_t1} {p_t2}",
        ),
        StoryScene(
            sceneNumber=12, role="outro", headline="See You Tomorrow", topStamp=f"DAY {day_number}/{total_styles}",
            visualCue="outro_wave",
            visualAction="The friendly host waves cheerfully to the viewer as glowing stars rise and a follow button pulses below.",
            popCues=[PopCue(triggerWord="Follow", label="FOLLOW", sfx="ding")],
            narration=STANDARD_OUTRO,
        ),
    ]

    final_scenes, joined_script = _finalize_continuous_beats(_expand_to_25_beats(scenes, target=25))

    return VideoStoryboard(
        conceptId=concept.get("id", "unknown"),
        title=title,
        styleIndex=style["index"],
        styleName=style["name"],
        dayNumber=day_number,
        totalStyles=total_styles,
        scriptFormat=fmt,
        concreteExample=concrete,
        fullScript=joined_script,
        citation=citation,
        youtubeTitle=f"{title[:70]} #Shorts",
        captionDescription=(
            f"{title}\n\nBy {facts['authors']}"
            f"{' (' + facts['year'] + ')' if facts['year'] else ''}.\n"
            f"Source: {citation}\nDay {day_number}/{total_styles} • {style['name']} Animation Style"
        ),
        hashtags=["#MarketingScience", "#ConsumerPsychology", "#Shorts", "#Reels", "#Probit"],
        scenes=final_scenes,
    )


def generate_storyboard(
    concept: Dict[str, Any],
    style: Dict[str, Any],
    day_number: int,
    dry_run: bool = False,
) -> VideoStoryboard:
    """Generate a 25-beat simple-English storyboard with literal visual-action sync."""
    if dry_run:
        logger.info("[Dry-Run] Generating deterministic 25-beat storyboard without Gemini API call.")
        return _build_fallback_storyboard(concept, style, day_number)

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        logger.warning("GEMINI_API_KEY not found; using deterministic 12-beat fallback.")
        return _build_fallback_storyboard(concept, style, day_number)

    citation = _extract_citation(concept)
    facts = _research_facts(concept)
    total_styles = len(ANIMATION_STYLES)
    script_format = select_script_format(day_number)
    extra_fields = {
        k: concept.get(k)
        for k in ("keyFindings", "findings", "limitations", "evidenceLevel", "professionalApplications")
        if concept.get(k)
    }

    skill_context = get_script_skill_context(style)
    skill_block = f"\n{skill_context}\n" if skill_context else ""

    if script_format == "ab_quiz":
        format_block = f"""TODAY'S MANDATORY SCRIPT FORMAT — **FORMAT B: THE A/B QUIZ ("Which One Wins?")**:
- **Beats 1-5 (`role="intro"`)**: Drop the viewer straight into a vivid, everyday 2-choice game anchored to your concrete real-world object/moment! Show Option A vs. Option B side by side, ask "Which one wins?", and reveal the surprising winner. **DO NOT mention researchers, studies, or the publication year in Beats 1-5!**
- **Beats 6-11 (`role="what_happened"`)**: NOW (after the viewer is hooked!) naturally drop the study credit in ONE quick beat (mentioning {facts['researchers']}{', ' + facts['year'] if facts['year'] else ''}) and show how they tested Option A vs. Option B on real people (strictly from PAPER DATA).
- **Beats 12-19 (`role="findings"`)**: Explain **WHY** the winning option beat the losing option in dead-simple everyday English, contrasting how our brains react to A vs. B.
- **Beats 20-24 (`role="takeaway"`)**: One crystal-clear rule viewers can steal for their next ad, store, menu, or page—ending Beat 24 with a clean period.
- **Beat 25 (`role="outro"`)**: `narration` MUST be exactly: "{STANDARD_OUTRO}" """
    else:
        format_block = f"""TODAY'S MANDATORY SCRIPT FORMAT — **FORMAT A: THE EVERYDAY MOMENT ("Picture This…")**:
- **Beats 1-5 (`role="intro"`)**: Drop the viewer straight into a 1-second relatable real-life moment (e.g., ordering coffee, staring at a checkout page, scrolling an Instagram ad, reading a restaurant menu) + the surprising human reaction that happens right there. **DO NOT mention researchers, studies, or the publication year in Beats 1-5!**
- **Beats 6-11 (`role="what_happened"`)**: NOW (after the viewer is hooked!) naturally drop the study credit in ONE quick beat (mentioning {facts['researchers']}{', ' + facts['year'] if facts['year'] else ''}) and show how they put this everyday moment to the test (strictly from PAPER DATA).
- **Beats 12-19 (`role="findings"`)**: Explain what the test proved and **WHY** it happens in crystal-clear everyday English—always staying anchored to your concrete real-world example!
- **Beats 20-24 (`role="takeaway"`)**: One practical, immediately usable tip viewers can apply today—ending Beat 24 with a clean period.
- **Beat 25 (`role="outro"`)**: `narration` MUST be exactly: "{STANDARD_OUTRO}" """

    prompt = f"""You are an elite viral animated explainer writer & director whose Shorts feel effortless to follow—like a smart friend telling you a mind-blowing story over coffee while 25 crisp visual cuts pop in sync with every phrase.
{skill_block}
PAPER DATA (ONLY use facts & numbers grounded here — never invent fake statistics!):
- Title: {concept.get('title')}
- Researchers / authors: {facts['authors']}
- Published Year: {facts['year'] or 'Not specified'}
- Journal: {facts['journal'] or 'Not specified'}
- Summary: {concept.get('summary')}
- Study Details / Evidence: {concept.get('evidenceSummary')}
- Takeaway: {concept.get('takeaway')}
- Other fields: {json.dumps(extra_fields, default=str)[:1500]}
- Animation style today: Day {day_number}/{total_styles} - {style['name']} ({style['category']}, engine={style.get('engine', 'canvas2d')})

=====================================================================
3-STEP WRITE-WHOLE-THEN-SLICE PROCESS (STRICTLY FOLLOW IN ORDER!)
=====================================================================
**STEP 1 — MANDATORY CONCRETE REAL-WORLD EXAMPLE (`concreteExample`)**:
- Before writing a single word of script, anchor this paper to ONE specific everyday real-world object or moment (a coffee shop counter, an online checkout page, an Instagram ad, a restaurant menu, a sneaker shelf, a support chat, a movie ticket screen, etc.).
- NEVER talk about abstract "consumers", "firms", "entities", or "stimuli"! Always say "you", "shoppers", "a coffee shop", "a checkout page", "a brand", or "people".
- STRICTLY BANNED JARGON: `consumers`, `firms`, `empirical`, `methodology`, `statistically significant`, `cognitive fluency`, `moderating effect`, `construct`, `utilize`, `subsequent`, `post-failure`, `hedonic`, `utilitarian`, `heterogeneity`. Translate every academic concept into plain 6th-grade everyday words!

**STEP 2 — WRITE ONE CONTINUOUS ~130-WORD SPOKEN SCRIPT FIRST (`fullScript`)**:
- Write the ENTIRE spoken voiceover as ONE smooth, natural, connected paragraph (120–145 words total, ending with `"{STANDARD_OUTRO}"`).
- Every sentence MUST logically flow into the next when read aloud in ONE continuous take! No robotic bullet-point fragments!
- Keep sentences short, punchy, and crystal clear so anyone half-asleep scrolling Shorts understands the entire point on the first listen.
- **CRITICAL**: Do NOT start sentence 1 with "In 2023, researchers..."! Hook the viewer first inside the Everyday Moment or A/B Quiz, and drop the study year/researchers naturally in ONE brief sentence mid-story!

**STEP 3 — SLICE `fullScript` INTO EXACTLY 25 RAPID VISUAL BEATS (`scenes`)**:
- Slice your exact `fullScript` sequentially from start to finish into **EXACTLY 25 beats** (4–7 words per beat = ~1.8–2.4 seconds per beat!).
- **CRITICAL FOR 1-TAKE CONTINUOUS VOICEOVER**: Joining all 25 `scenes[i].narration` strings with spaces MUST reproduce your smooth `fullScript` in exact word order!
- Do NOT put artificial periods at the end of mid-sentence beat slices (only keep natural punctuation from `fullScript`). Beat 24 MUST end with `.` / `?` / `!`, and Beat 25 MUST be `"{STANDARD_OUTRO}"`.

{format_block}

NON-NEGOTIABLE VISUAL & WORD-SYNC RULES:
1. **MANDATORY HUMAN FIGURES + OTHER ELEMENTS IN EVERY SINGLE BEAT**:
   - EVERY beat's `visualAction` MUST feature **at least one expressive human figure** (shopper, barista, founder, researcher, friend, crowd) **actively interacting with concrete story props** from your `concreteExample` (phones, coffee cups, checkout screens, menus, storefronts, speech bubbles, giant stamps, meters, clocks).
   - NEVER write an abstract-only beat without human characters!
2. Every beat MUST have ONE specific, literal `visualAction` acting out the exact words spoken in THAT beat!
3. Every beat MUST have a bold 1-3 word `topStamp` in ALL CAPS (e.g. "OPTION A OR B?", "PICTURE THIS", "IN 2023", "WHAT FAILED", "TRUST ↑", "STEAL THIS").
4. Every beat MUST include 1 to 3 `popCues`:
   - `triggerWord`: an EXACT word that appears in that beat's `narration` (case-insensitive)
   - `label`: short 1-word or symbol pop-in badge ("A", "B", "✓", "✕", "♥", "2023", "+")
   - `sfx`: `"pop"` | `"ding"` | `"cross"` | `"whoosh"`
5. Choose `visualCue` from: `human_chat`, `crowd_row`, `split_compare`, `cross_out`, `meter_rise`, `experiment_lab`, `lightbulb_action`, `crowd_celebrate`, `badge_stamp`, `outro_wave`.

Return ONLY valid JSON (notice `concreteExample` and `fullScript` come FIRST before `scenes`!):
{{
  "concreteExample": "One vivid everyday object/moment anchoring the story",
  "fullScript": "One smooth, connected 120-145 word spoken script ending with {STANDARD_OUTRO}",
  "youtubeTitle": "Clear catchy title under 75 chars ending with #Shorts",
  "captionDescription": "2-3 simple sentences naming researchers, year, and source",
  "hashtags": ["#MarketingScience", "#ConsumerPsychology", "#Shorts", "#Reels", "#Probit"],
  "scenes": [
    {{
      "sceneNumber": 1,
      "role": "intro",
      "headline": "...",
      "topStamp": "PICTURE THIS",
      "visualCue": "human_chat",
      "visualAction": "...",
      "statCallout": "",
      "popCues": [{{"triggerWord": "...", "label": "★", "sfx": "pop"}}],
      "narration": "..."
    }}
  ]
}}"""

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key, http_options={"timeout": 90000})
    except Exception as exc:
        logger.warning(f"Gemini client unavailable ({exc}); using deterministic 25-beat fallback.")
        return _build_fallback_storyboard(concept, style, day_number)

    for model_id in SCRIPT_MODELS:
        for attempt in (1, 2):
            try:
                response = client.models.generate_content(
                    model=model_id,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=0.55,
                    ),
                )
                raw = json.loads(response.text)
                scenes = [StoryScene(**s) for s in raw["scenes"]]
                if len(scenes) < 20 or len(scenes) > 28:
                    raise ValueError(f"Expected ~25 rapid visual beats (20-28), got {len(scenes)}")
                final_scenes, joined_script = _finalize_continuous_beats(scenes)
                logger.info(
                    f"Generated {len(final_scenes)}-beat continuous storyboard "
                    f"(format={script_format}, words={len(joined_script.split())}) with {model_id}."
                )
                return VideoStoryboard(
                    conceptId=concept.get("id", "unknown"),
                    title=concept.get("title", "Marketing Research"),
                    styleIndex=style["index"],
                    styleName=style["name"],
                    dayNumber=day_number,
                    totalStyles=total_styles,
                    scriptFormat=script_format,
                    concreteExample=str(raw.get("concreteExample") or "").strip(),
                    fullScript=joined_script,
                    citation=citation,
                    youtubeTitle=raw.get("youtubeTitle", f"{concept.get('title', 'Marketing Study')[:70]} #Shorts"),
                    captionDescription=raw.get("captionDescription", ""),
                    hashtags=raw.get("hashtags", ["#MarketingScience", "#Shorts", "#Reels", "#Probit"]),
                    scenes=final_scenes,
                )
            except Exception as exc:
                logger.warning(
                    f"Micro-beat storyboard with {model_id} (attempt {attempt}/2) failed ({exc})."
                )
                if attempt == 1 and ("503" in str(exc) or "UNAVAILABLE" in str(exc)):
                    time.sleep(2.5)
                    continue
                break

    logger.warning("All Gemini models failed; using deterministic 25-beat fallback storyboard.")
    return _build_fallback_storyboard(concept, style, day_number)


def _build_fallback_trend_storyboard(
    idea: Dict[str, Any],
    style: Dict[str, Any],
    day_number: int,
) -> VideoStoryboard:
    """Deterministic 12-beat fallback storyboard for Sunday Wildcard Trend Videos."""
    title = str(idea.get("title") or "Why Everyone Is Talking About This Marketing Trend")
    source_name = str(idea.get("subSource") or idea.get("source") or "Viral Internet Trend")
    why_popular = str(idea.get("whyPopular") or "Trending across the internet this week")
    angle = str(idea.get("unconventionalAngle") or idea.get("pitch") or "There is a surprising psychological twist behind why this works.")
    summary = str(idea.get("summary") or title)
    takeaway = str(idea.get("takeaway") or "Spot unconventional audience patterns early and test them in your own work.")
    citation = f"Sunday Trend Pick • {source_name}"[:90]
    total_styles = len(ANIMATION_STYLES)

    sum_phrases = _split_into_short_phrases(summary, 11)
    ang_phrases = _split_into_short_phrases(angle, 11)
    tk_phrases = _split_into_short_phrases(takeaway, 11)

    p1 = ang_phrases[0] if ang_phrases else "Everyone online has been debating this surprising idea all week."
    p2 = sum_phrases[0] if len(sum_phrases) > 0 else "Most people assume the obvious approach wins every single time."
    p3 = sum_phrases[1] if len(sum_phrases) > 1 else "Yet real people online kept sharing the exact opposite experience."
    p4 = sum_phrases[2] if len(sum_phrases) > 2 else "Look closer and the hidden human psychology becomes crystal clear."
    pt1 = tk_phrases[0] if tk_phrases else takeaway

    scenes = [
        StoryScene(
            sceneNumber=1, role="intro", headline="Sunday Wildcard", topStamp="SUNDAY TREND",
            visualCue="human_chat",
            visualAction="A surprised everyday person scrolls a glowing phone as viral fire and star icons burst outward.",
            popCues=[PopCue(triggerWord="week", label="HOT", sfx="pop")],
            narration=f"This week, one unconventional idea blew up on {source_name}.",
        ),
        StoryScene(
            sceneNumber=2, role="intro", headline="The Viral Hook", topStamp="VIRAL PICK",
            visualCue="crowd_row",
            visualAction="Three curious people lean in pointing at a glowing headline card popping up above them.",
            popCues=[PopCue(triggerWord="everyone", label="★", sfx="pop")],
            narration=f"Everyone is talking about {title.rstrip('.!?').lower()}.",
        ),
        StoryScene(
            sceneNumber=3, role="intro", headline="Why It Blew Up", topStamp="TRENDING",
            visualCue="badge_stamp",
            visualAction="A presenter holds up an engagement counter jumping upward while onlookers nod excitedly.",
            popCues=[PopCue(triggerWord="people", label="↑", sfx="ding")],
            narration=f"Thousands of people reacted because {why_popular[:70].rstrip('.')}.",
        ),
        StoryScene(
            sceneNumber=4, role="what_happened", headline="The Old Assumption", topStamp="OLD MYTH",
            visualCue="cross_out",
            visualAction="Two stiff figures follow an outdated checklist as bold red X marks stamp over it.",
            popCues=[PopCue(triggerWord="obvious", label="✕", sfx="cross")],
            narration=p2,
        ),
        StoryScene(
            sceneNumber=5, role="what_happened", headline="The Real Twist", topStamp="THE TWIST",
            visualCue="split_compare",
            visualAction="Split screen: left crowd yawns at generic ads while right crowd lights up around a bold new idea.",
            popCues=[PopCue(triggerWord="opposite", label="A vs B", sfx="whoosh")],
            narration=p3,
        ),
        StoryScene(
            sceneNumber=6, role="what_happened", headline="Unconventional Angle", topStamp="PLOT TWIST",
            visualCue="experiment_lab",
            visualAction="A thinker draws a glowing arrow on a board connecting human faces to a pulsing lightbulb.",
            popCues=[PopCue(triggerWord="surprising", label="!", sfx="pop")],
            narration=p1,
        ),
        StoryScene(
            sceneNumber=7, role="findings", headline="Why It Works", topStamp="WHY IT WORKS",
            visualCue="meter_rise",
            visualAction="A smiling human stands beside a rising attention meter as sparks shoot upward.",
            popCues=[PopCue(triggerWord="psychology", label="✓", sfx="ding")],
            narration=p4,
        ),
        StoryScene(
            sceneNumber=8, role="findings", headline="Human Behavior", topStamp="ATTENTION ↑",
            visualCue="human_chat",
            visualAction="A customer smiles at a friendly glowing message while floating hearts drift upward.",
            popCues=[PopCue(triggerWord="real", label="♥", sfx="pop")],
            narration="People immediately notice anything that breaks the boring everyday pattern.",
        ),
        StoryScene(
            sceneNumber=9, role="findings", headline="What Fails", topStamp="SKIP THIS",
            visualCue="cross_out",
            visualAction="Three copycat characters hold identical grey signs as red X crosses stamp above them.",
            popCues=[PopCue(triggerWord="copying", label="✕", sfx="cross")],
            narration="Blindly copying what everyone else already posts loses attention fast.",
        ),
        StoryScene(
            sceneNumber=10, role="findings", headline="Winning Move", topStamp="STAND OUT",
            visualCue="crowd_celebrate",
            visualAction="A crowd of four happy people cheers under a bright gold trophy and checkmark badge.",
            popCues=[PopCue(triggerWord="curiosity", label="100%", sfx="ding")],
            narration="Fresh angles win because curiosity beats repetition every single time.",
        ),
        StoryScene(
            sceneNumber=11, role="takeaway", headline="Sunday Takeaway", topStamp="TAKEAWAY",
            visualCue="lightbulb_action",
            visualAction="A confident creator points up to a glowing golden lightbulb above two nodding listeners.",
            popCues=[PopCue(triggerWord="takeaway", label="✦", sfx="ding")],
            narration=f"The simple takeaway: {pt1}",
        ),
        StoryScene(
            sceneNumber=12, role="outro", headline="See You Tomorrow", topStamp=f"SUNDAY • DAY {day_number}",
            visualCue="outro_wave",
            visualAction="The friendly host waves cheerfully to the viewer as glowing stars rise and a follow badge pops in.",
            popCues=[PopCue(triggerWord="Follow", label="FOLLOW", sfx="ding")],
            narration=STANDARD_OUTRO,
        ),
    ]

    final_scenes, joined_script = _finalize_continuous_beats(_expand_to_25_beats(scenes, target=25))

    return VideoStoryboard(
        conceptId=str(idea.get("id") or "sunday_trend"),
        title=title,
        styleIndex=style["index"],
        styleName=style["name"],
        dayNumber=day_number,
        totalStyles=total_styles,
        scriptFormat="sunday_trend",
        concreteExample=f"A creator filming a 60-second Reel inspired by {source_name}",
        fullScript=joined_script,
        citation=citation,
        youtubeTitle=f"{title[:70]} #Shorts",
        captionDescription=(
            f"Sunday Wildcard Pick: {title}\n\n"
            f"Spotted on {source_name} ({why_popular}).\n"
            f"Day {day_number}/{total_styles} • {style['name']} Animation Style"
        ),
        hashtags=["#MarketingTrends", "#ConsumerPsychology", "#SundayWildcard", "#Shorts", "#Reels", "#Probit"],
        scenes=final_scenes,
    )


def generate_trend_storyboard(
    idea: Dict[str, Any],
    style: Dict[str, Any],
    day_number: int,
    dry_run: bool = False,
) -> VideoStoryboard:
    """Generate a 25-beat rapid visual storyboard for Sunday's greenlit Viral/Unconventional Trend Idea."""
    if dry_run:
        logger.info("[Dry-Run] Generating deterministic 25-beat Sunday Trend storyboard without Gemini API call.")
        return _build_fallback_trend_storyboard(idea, style, day_number)

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        logger.warning("GEMINI_API_KEY not found; using deterministic 25-beat Sunday Trend fallback.")
        return _build_fallback_trend_storyboard(idea, style, day_number)

    source_name = str(idea.get("subSource") or idea.get("source") or "Viral Trend")
    citation = f"Sunday Trend Pick • {source_name}"[:90]
    total_styles = len(ANIMATION_STYLES)
    skill_context = get_script_skill_context(style)
    skill_block = f"\n{skill_context}\n" if skill_context else ""

    prompt = f"""You are a viral animated explainer & creative director creating Probit's **Sunday Wildcard Video** (a 60-second animated breakdown of the week's #1 unconventional idea in **video direction, reelography, cuts/angles/scripts for a predetermined vibe — funny, motivational, sales/buy, or likes/comments/virality — content strategy, ad campaigns, filmography, storytelling & creativity**).
{skill_block}
GREENLIT SUNDAY TREND IDEA (ONLY use facts grounded here — never invent fake statistics!):
- Title: {idea.get('title')}
- Vibe / Craft Category: {idea.get('vibeCategory') or 'Video Direction & Storytelling'}
- Source: {idea.get('source')} ({source_name})
- Why Popular / Engagement Proof: {idea.get('whyPopular')}
- Unconventional Angle / Pitch: {idea.get('pitch') or idea.get('unconventionalAngle')}
- Summary: {idea.get('summary')}
- Key Grounded Facts / Techniques: {json.dumps(idea.get('keyFacts') or [], default=str)}
- Takeaway: {idea.get('takeaway')}
- Animation style today: Day {day_number}/{total_styles} - {style['name']} ({style['category']}, engine={style.get('engine', 'canvas2d')})

3-STEP WRITE-WHOLE-THEN-SLICE PROCESS (STRICTLY FOLLOW IN ORDER!):
1. **`concreteExample`**: Pick ONE vivid real-world shoot/reel/ad scene (e.g., a creator setting up a tripod in a bedroom, a founder filming a product hook, an editor cutting a 3-second intro) that anchors the entire script.
2. **`fullScript`**: Write ONE smooth, natural, connected ~130-word spoken script (120–145 words total, ending with `"{STANDARD_OUTRO}"`) written like explaining to a creative friend over coffee. Hook the viewer inside the creative problem FIRST (do NOT open sentence 1 with "This week on Reddit..."), then naturally credit `{source_name}` in ONE brief beat mid-story!
3. **`scenes`**: Slice that EXACT `fullScript` sequentially in exact word order into **EXACTLY 25 rapid visual beats** (4–7 words per beat = ~1.8–2.4 seconds per beat) WITHOUT adding periods mid-sentence, so a 1-take continuous voiceover flows effortlessly across all 25 rapid visual cuts!

MANDATORY SIMPLE-ENGLISH STORY FLOW (across EXACTLY 25 rapid beats):
- Beats 1-5 (`role="intro"`): Ultra-snappy scroll-stopping hook naming the target vibe/creative problem inside your concrete scene.
- Beats 6-11 (`role="what_happened"`): Naturally credit `{source_name}` in 1 quick beat, then break down the exact unconventional video structure, cuts, camera angles, script formula, or campaign move!
- Beats 12-19 (`role="findings"`): Show WHY it works psychologically (fast visual contrasts between the boring default vs. the winning creative/direction choice!).
- Beats 20-24 (`role="takeaway"`): Clear, immediately usable blueprint creators can copy on their very next shoot/reel/campaign (Beat 24 ends with `.`).
- Beat 25 (`role="outro"`): `narration` MUST be exactly: "{STANDARD_OUTRO}"

NON-NEGOTIABLE VISUAL & WORD-SYNC RULES:
1. **MANDATORY HUMAN FIGURES + OTHER ELEMENTS IN EVERY SINGLE BEAT**:
   - EVERY beat's `visualAction` MUST feature **at least one expressive human figure** (creator, director, shopper, everyday person, founder, crowd) **actively interacting with concrete story props/elements** (phones, cameras, tripods, storefronts, editing timelines, speech bubbles, giant stamps, meters, clocks, icons).
   - NEVER write an abstract-only beat without human characters!
2. Every beat MUST have ONE specific, literal `visualAction` acting out the exact words spoken in THAT beat.
3. Every beat MUST have a bold 1-3 word `topStamp` in ALL CAPS (e.g. "SUNDAY PICK", "PLOT TWIST", "WHY IT WORKS", "STEAL THIS").
4. Every beat MUST include 1 to 3 `popCues`:
   - `triggerWord`: an EXACT word appearing in that beat's `narration` (case-insensitive)
   - `label`: short 1-word or symbol badge ("1", "✓", "✕", "♥", "HOT", "↑")
   - `sfx`: `"pop"` | `"ding"` | `"cross"` | `"whoosh"`
5. Choose `visualCue` from: `human_chat`, `crowd_row`, `split_compare`, `cross_out`, `meter_rise`, `experiment_lab`, `lightbulb_action`, `crowd_celebrate`, `badge_stamp`, `outro_wave`.

Return ONLY valid JSON (`concreteExample` and `fullScript` FIRST before `scenes`!):
{{
  "concreteExample": "One vivid real-world shoot/reel/campaign scene anchoring the video",
  "fullScript": "One smooth, connected 120-145 word spoken script ending with {STANDARD_OUTRO}",
  "youtubeTitle": "Punchy viral title under 75 chars ending with #Shorts",
  "captionDescription": "2-3 crisp sentences crediting the trend source and unconventional takeaway",
  "hashtags": ["#MarketingTrends", "#ConsumerPsychology", "#SundayWildcard", "#Shorts", "#Reels", "#Probit"],
  "scenes": [
    {{
      "sceneNumber": 1,
      "role": "intro",
      "headline": "...",
      "topStamp": "SUNDAY PICK",
      "visualCue": "human_chat",
      "visualAction": "...",
      "statCallout": "",
      "popCues": [{{"triggerWord": "...", "label": "HOT", "sfx": "pop"}}],
      "narration": "..."
    }}
  ]
}}"""

    try:
        from google import genai
        from google.genai import types
        client = genai.Client(api_key=api_key, http_options={"timeout": 90000})
    except Exception as exc:
        logger.warning(f"Gemini client unavailable ({exc}); using deterministic 25-beat Sunday Trend fallback.")
        return _build_fallback_trend_storyboard(idea, style, day_number)

    for model_id in SCRIPT_MODELS:
        for attempt in (1, 2):
            try:
                response = client.models.generate_content(
                    model=model_id,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=0.6,
                    ),
                )
                raw = json.loads(response.text)
                scenes = [StoryScene(**s) for s in raw["scenes"]]
                if len(scenes) < 20 or len(scenes) > 28:
                    raise ValueError(f"Expected ~25 rapid visual beats (20-28), got {len(scenes)}")
                final_scenes, joined_script = _finalize_continuous_beats(scenes)
                logger.info(
                    f"Generated {len(final_scenes)}-beat continuous Sunday Trend storyboard "
                    f"(words={len(joined_script.split())}) with {model_id}."
                )
                return VideoStoryboard(
                    conceptId=str(idea.get("id") or "sunday_trend"),
                    title=str(idea.get("title") or "Sunday Trend Breakdown"),
                    styleIndex=style["index"],
                    styleName=style["name"],
                    dayNumber=day_number,
                    totalStyles=total_styles,
                    scriptFormat="sunday_trend",
                    concreteExample=str(raw.get("concreteExample") or "").strip(),
                    fullScript=joined_script,
                    citation=citation,
                    youtubeTitle=raw.get("youtubeTitle", f"{str(idea.get('title', 'Sunday Trend'))[:70]} #Shorts"),
                    captionDescription=raw.get("captionDescription", ""),
                    hashtags=raw.get("hashtags", ["#MarketingTrends", "#SundayWildcard", "#Shorts", "#Reels", "#Probit"]),
                    scenes=final_scenes,
                )
            except Exception as exc:
                logger.warning(f"Sunday Trend storyboard with {model_id} (attempt {attempt}/2) failed ({exc}).")
                if attempt == 1 and ("503" in str(exc) or "UNAVAILABLE" in str(exc)):
                    time.sleep(2.5)
                    continue
                break

    logger.warning("All Gemini models failed for Sunday Trend storyboard; using deterministic 25-beat fallback.")
    return _build_fallback_trend_storyboard(idea, style, day_number)
