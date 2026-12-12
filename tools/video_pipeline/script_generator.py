"""25-Beat Word-Synced Storyboard & Script Generator for Probit Videos.

Breaks every 48-58 second simple-English research story (Mon-Sat) or Sunday Wildcard
Trend Idea into **25 rapid visual beats** (~1.8-2.4 seconds each, 4-8 words per beat)
where EVERY phrase has:
- A bold top keyword stamp (`topStamp`, e.g., "IN 2023", "4 STUDIES", "TRUST +")
- Literal visual action (`visualAction`) showing human figures & props matching the exact words
- Timed pop-in cues (`popCues`) tied to specific trigger words in the narration, driving both
  visual reveals (symbols, crosses, checkmarks, counters) and synced pop/ding/whoosh SFX.
"""

import json
import logging
import os
import re
import time
from typing import Any, Dict, List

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
    citation: str
    youtubeTitle: str
    captionDescription: str
    hashtags: List[str] = Field(default_factory=list)
    scenes: List[StoryScene]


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
    """Deterministic 25-beat micro-storyboard used in dry-run or if Gemini fails."""
    title = concept.get("title") or "How Simple Brand Choices Shape Decisions"
    summary = (concept.get("summary") or "").strip()
    takeaway = (concept.get("takeaway") or "Use clear, human, research-backed ideas in your marketing.").strip()
    evidence = (concept.get("evidenceSummary") or "").strip()
    citation = _extract_citation(concept)
    facts = _research_facts(concept)
    total_styles = len(ANIMATION_STYLES)
    year_label = facts["year"] or f"DAY {day_number}"

    ev_phrases = _split_into_short_phrases(evidence, 11)
    sum_phrases = _split_into_short_phrases(summary, 11)
    tk_phrases = _split_into_short_phrases(takeaway, 11)

    p_ev1 = ev_phrases[0] if len(ev_phrases) > 0 else "They tested how real people react to different brand experiences."
    p_ev2 = ev_phrases[1] if len(ev_phrases) > 1 else "Each group saw a carefully controlled version of the interaction."
    p_ev3 = ev_phrases[2] if len(ev_phrases) > 2 else "Then researchers measured trust, feelings, and real buying actions."

    p_f1 = sum_phrases[0] if len(sum_phrases) > 0 else title
    p_f2 = sum_phrases[1] if len(sum_phrases) > 1 else "Small human details created a huge difference in how people responded."
    p_f3 = sum_phrases[2] if len(sum_phrases) > 2 else "The cold, robotic approach lost attention almost immediately."
    p_f4 = sum_phrases[3] if len(sum_phrases) > 3 else "Meanwhile, the warm, responsive version built much stronger brand loyalty."

    p_t1 = tk_phrases[0] if len(tk_phrases) > 0 else takeaway
    p_t2 = tk_phrases[1] if len(tk_phrases) > 1 else "Apply this simple shift to your brand starting today."

    scenes = [
        StoryScene(
            sceneNumber=1, role="intro", headline="Meet The Paper", topStamp=year_label,
            visualCue="human_chat",
            visualAction="A curious everyday person holds up a glowing research journal as sparkles burst outward.",
            popCues=[PopCue(triggerWord=facts["year"] or "study", label=year_label, sfx="pop")],
            narration=f"In {facts['year']}, a groundbreaking marketing study changed how brands think." if facts["year"] else "A groundbreaking marketing study changed how brands think.",
        ),
        StoryScene(
            sceneNumber=2, role="intro", headline="Who Did It", topStamp="THE RESEARCHERS",
            visualCue="crowd_row",
            visualAction="Three distinctly dressed researchers step forward one by one holding notebooks and clipboards.",
            popCues=[
                PopCue(triggerWord="researchers", label="★", sfx="pop"),
                PopCue(triggerWord="study", label="PAPER", sfx="ding"),
            ],
            narration=f"{facts['researchers']} ran this study on {title.rstrip('.!?').lower()}.",
        ),
        StoryScene(
            sceneNumber=3, role="intro", headline="Published In", topStamp=facts["journal"][:18].upper() if facts["journal"] else "PEER REVIEWED",
            visualCue="badge_stamp",
            visualAction="A golden seal stamps onto an illustrated academic journal while two observers nod in approval.",
            popCues=[PopCue(triggerWord="published", label="✓", sfx="ding")],
            narration=f"Their work was published in the {facts['journal']}." if facts["journal"] else "Their findings passed strict academic peer review.",
        ),
        StoryScene(
            sceneNumber=4, role="what_happened", headline="Inside The Study", topStamp="WHAT HAPPENED",
            visualCue="experiment_lab",
            visualAction="Four differently dressed participants walk into a bright study room one by one as numbered bubbles pop above their heads.",
            popCues=[
                PopCue(triggerWord="tested", label="1", sfx="pop"),
                PopCue(triggerWord="people", label="2", sfx="pop"),
            ],
            narration=f"Here is what happened in the study. {p_ev1}",
        ),
        StoryScene(
            sceneNumber=5, role="what_happened", headline="Two Groups Tested", topStamp="THE TEST",
            visualCue="split_compare",
            visualAction="Split screen: left group stares at a cold grey screen; right group chats excitedly with a warm glowing interface.",
            popCues=[
                PopCue(triggerWord="group", label="A vs B", sfx="whoosh"),
            ],
            narration=p_ev2,
        ),
        StoryScene(
            sceneNumber=6, role="what_happened", headline="Measuring Reactions", topStamp="MEASURED",
            visualCue="meter_rise",
            visualAction="A researcher with a clipboard watches a clock tick while three live gauge bars pulse upward.",
            popCues=[
                PopCue(triggerWord="measured", label="DATA", sfx="pop"),
                PopCue(triggerWord="trust", label="♥", sfx="ding"),
            ],
            narration=p_ev3,
        ),
        StoryScene(
            sceneNumber=7, role="findings", headline="What They Proved", topStamp="THE RESULT",
            visualCue="lightbulb_action",
            visualAction="A bright discovery burst radiates behind the main character as a bold checkmark stamps into place.",
            popCues=[PopCue(triggerWord="proved", label="✓", sfx="ding")],
            narration=f"And here is what they proved. {p_f1}",
        ),
        StoryScene(
            sceneNumber=8, role="findings", headline="Why It Worked", topStamp="KEY DISCOVERY",
            visualCue="human_chat",
            visualAction="A smiling customer leans toward their glowing phone as floating hearts and connection rings drift between them and a brand mascot.",
            popCues=[PopCue(triggerWord="difference", label="↑", sfx="pop")],
            narration=p_f2,
        ),
        StoryScene(
            sceneNumber=9, role="findings", headline="What Failed", topStamp="WHAT FAILED",
            visualCue="cross_out",
            visualAction="Three stiff robotic figures appear in a row and bold red X crosses stamp over them one by one with crisp pops.",
            popCues=[
                PopCue(triggerWord="cold", label="✕", sfx="cross"),
                PopCue(triggerWord="lost", label="✕", sfx="cross"),
            ],
            narration=p_f3,
        ),
        StoryScene(
            sceneNumber=10, role="findings", headline="The Winning Way", topStamp="LOYALTY ↑",
            visualCue="crowd_celebrate",
            visualAction="A crowd of four diverse happy customers cheer as a golden trust meter shoots to the top.",
            popCues=[
                PopCue(triggerWord="warm", label="♥", sfx="pop"),
                PopCue(triggerWord="loyalty", label="100%", sfx="ding"),
            ],
            narration=p_f4,
        ),
        StoryScene(
            sceneNumber=11, role="takeaway", headline="Simple Takeaway", topStamp="TAKEAWAY",
            visualCue="lightbulb_action",
            visualAction="A confident creator points up to a glowing golden lightbulb illuminating ideas above nodding listeners.",
            popCues=[PopCue(triggerWord="takeaway", label="✦", sfx="ding")],
            narration=f"The simple takeaway: {p_t1}",
        ),
        StoryScene(
            sceneNumber=12, role="outro", headline="See You Tomorrow", topStamp=f"DAY {day_number}/{total_styles}",
            visualCue="outro_wave",
            visualAction="The friendly host waves cheerfully to the viewer as glowing stars rise and a follow button pulses below.",
            popCues=[PopCue(triggerWord="Follow", label="FOLLOW", sfx="ding")],
            narration=f"{p_t2} {STANDARD_OUTRO}" if len(p_t2.split()) <= 8 else STANDARD_OUTRO,
        ),
    ]

    return VideoStoryboard(
        conceptId=concept.get("id", "unknown"),
        title=title,
        styleIndex=style["index"],
        styleName=style["name"],
        dayNumber=day_number,
        totalStyles=total_styles,
        citation=citation,
        youtubeTitle=f"{title[:70]} #Shorts",
        captionDescription=(
            f"{title}\n\nBy {facts['authors']}"
            f"{' (' + facts['year'] + ')' if facts['year'] else ''}.\n"
            f"Source: {citation}\nDay {day_number}/{total_styles} • {style['name']} Animation Style"
        ),
        hashtags=["#MarketingScience", "#ConsumerPsychology", "#Shorts", "#Reels", "#Probit"],
        scenes=_expand_to_25_beats(scenes, target=25),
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
    extra_fields = {
        k: concept.get(k)
        for k in ("keyFindings", "findings", "limitations", "evidenceLevel", "professionalApplications")
        if concept.get(k)
    }

    skill_context = get_script_skill_context(style)
    skill_block = f"\n{skill_context}\n" if skill_context else ""

    prompt = f"""You are a viral animated explainer director (like the creators of ultra-fast rapid-cut animated Shorts where EVERY 2-second spoken phrase has a literal matching visual gag & pop-in SFX).
Break this research paper into **EXACTLY 25 rapid visual beats** (total 125-155 words across all 25 beats, **4-7 words per beat = 1.8-2.4 seconds per beat!**).
{skill_block}
PAPER DATA (ONLY use facts from here — never invent numbers or fake studies):
- Title: {concept.get('title')}
- Researchers / authors: {facts['authors']}
- Published Year: {facts['year'] or 'Not specified'}
- Journal: {facts['journal'] or 'Not specified'}
- Summary: {concept.get('summary')}
- Study Details / Evidence: {concept.get('evidenceSummary')}
- Takeaway: {concept.get('takeaway')}
- Other fields: {json.dumps(extra_fields, default=str)[:1500]}
- Animation style today: Day {day_number}/{total_styles} - {style['name']} ({style['category']}, engine={style.get('engine', 'canvas2d')})

MANDATORY SIMPLE-ENGLISH STORY FLOW (across EXACTLY 25 rapid beats):
- Beats 1-5 (`role="intro"`): Ultra-snappy hook + simple-English intro of the paper + WHO did it + WHEN (year published).
- Beats 6-11 (`role="what_happened"`): WHAT HAPPENED in the paper/study (what the researchers did, tested, or counted — strictly from PAPER DATA).
- Beats 12-19 (`role="findings"`): WHAT WAS PROVED / FOUND in crystal-clear everyday English (fast punchy contrasts!).
- Beats 20-24 (`role="takeaway"`): Simple, practical real-world takeaway broken into crisp punchy steps.
- Beat 25 (`role="outro"`): `narration` MUST be exactly: "{STANDARD_OUTRO}"

NON-NEGOTIABLE VISUAL & WORD-SYNC RULES:
1. **MANDATORY HUMAN FIGURES + OTHER ELEMENTS IN EVERY SINGLE BEAT**:
   - EVERY beat's `visualAction` MUST feature **at least one expressive human figure** (researcher, shopper, everyday person, presenter, crowd) **actively interacting with concrete story elements & props** (storefronts, phones, charts, glowing orbs, speech bubbles, notebooks, giant stamps, meters, clocks, icons).
   - NEVER write an abstract-only beat with just floating boxes, shapes, or symbols without human characters!
2. Every beat MUST have ONE specific, literal `visualAction` directly illustrating the exact words spoken in THAT beat!
   - Example: If narration says "4 studies tested this", `visualAction` MUST show a researcher plus 4 distinct human participants/props popping in one by one!
   - Example: If narration says "cold robotic replies failed", `visualAction` MUST show a frustrated customer next to a cold bot with a red cross (✕) stamping above it!
   - Example: If narration says "trust went up", `visualAction` MUST show smiling humans with a rising trust meter & glowing hearts!
3. Every beat MUST have a bold 1-3 word `topStamp` in ALL CAPS (e.g. "IN 2012", "4 STUDIES", "WHAT FAILED", "TRUST ↑", "TAKEAWAY").
4. Every beat MUST include 1 to 3 `popCues`:
   - `triggerWord`: an EXACT word that appears in that beat's `narration` (case-insensitive)
   - `label`: short 1-word or symbol pop-in badge ("1", "2", "✓", "✕", "♥", "2023", "+")
   - `sfx`: `"pop"` (element appears), `"ding"` (positive proof/result), `"cross"` (rejected/failed/X mark), or `"whoosh"` (comparison/transition)
5. Choose `visualCue` from: `human_chat`, `crowd_row`, `split_compare`, `cross_out`, `meter_rise`, `experiment_lab`, `lightbulb_action`, `crowd_celebrate`, `badge_stamp`, `outro_wave`.

Return ONLY valid JSON:
{{
  "youtubeTitle": "Clear catchy title under 75 chars ending with #Shorts",
  "captionDescription": "2-3 simple sentences naming researchers, year, and source",
  "hashtags": ["#MarketingScience", "#ConsumerPsychology", "#Shorts", "#Reels", "#Probit"],
  "scenes": [
    {{
      "sceneNumber": 1,
      "role": "intro",
      "headline": "...",
      "topStamp": "IN 2023",
      "visualCue": "human_chat",
      "visualAction": "...",
      "statCallout": "",
      "popCues": [{{"triggerWord": "2023", "label": "2023", "sfx": "pop"}}],
      "narration": "..."
    }}
  ]
}}"""

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key, http_options={"timeout": 90000})
    except Exception as exc:
        logger.warning(f"Gemini client unavailable ({exc}); using deterministic 12-beat fallback.")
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
                # Ensure numbering & exact outro narration
                for idx, sc in enumerate(scenes, start=1):
                    sc.sceneNumber = idx
                scenes[-1].role = "outro"
                scenes[-1].narration = STANDARD_OUTRO
                logger.info(f"Generated {len(scenes)}-beat word-synced storyboard with {model_id}.")
                return VideoStoryboard(
                    conceptId=concept.get("id", "unknown"),
                    title=concept.get("title", "Marketing Research"),
                    styleIndex=style["index"],
                    styleName=style["name"],
                    dayNumber=day_number,
                    totalStyles=total_styles,
                    citation=citation,
                    youtubeTitle=raw.get("youtubeTitle", f"{concept.get('title', 'Marketing Study')[:70]} #Shorts"),
                    captionDescription=raw.get("captionDescription", ""),
                    hashtags=raw.get("hashtags", ["#MarketingScience", "#Shorts", "#Reels", "#Probit"]),
                    scenes=scenes,
                )
            except Exception as exc:
                logger.warning(
                    f"Micro-beat storyboard with {model_id} (attempt {attempt}/2) failed ({exc})."
                )
                if attempt == 1 and ("503" in str(exc) or "UNAVAILABLE" in str(exc)):
                    time.sleep(2.5)
                    continue
                break

    logger.warning("All Gemini models failed; using deterministic 12-beat fallback storyboard.")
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

    return VideoStoryboard(
        conceptId=str(idea.get("id") or "sunday_trend"),
        title=title,
        styleIndex=style["index"],
        styleName=style["name"],
        dayNumber=day_number,
        totalStyles=total_styles,
        citation=citation,
        youtubeTitle=f"{title[:70]} #Shorts",
        captionDescription=(
            f"Sunday Wildcard Pick: {title}\n\n"
            f"Spotted on {source_name} ({why_popular}).\n"
            f"Day {day_number}/{total_styles} • {style['name']} Animation Style"
        ),
        hashtags=["#MarketingTrends", "#ConsumerPsychology", "#SundayWildcard", "#Shorts", "#Reels", "#Probit"],
        scenes=_expand_to_25_beats(scenes, target=25),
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
        logger.warning("GEMINI_API_KEY not found; using deterministic 12-beat Sunday Trend fallback.")
        return _build_fallback_trend_storyboard(idea, style, day_number)

    source_name = str(idea.get("subSource") or idea.get("source") or "Viral Trend")
    citation = f"Sunday Trend Pick • {source_name}"[:90]
    total_styles = len(ANIMATION_STYLES)
    skill_context = get_script_skill_context(style)
    skill_block = f"\n{skill_context}\n" if skill_context else ""

    prompt = f"""You are a viral animated explainer & creative director creating Probit's **Sunday Wildcard Video** (a 60-second animated breakdown of the week's #1 unconventional idea in **video direction, reelography, cuts/angles/scripts for a predetermined vibe — funny, motivational, sales/buy, or likes/comments/virality — content strategy, ad campaigns, filmography, storytelling & creativity**).
Break this greenlit trend idea into **EXACTLY 25 rapid visual beats** (total 125-155 words across all 25 beats, **4-7 words per beat = 1.8-2.4 seconds per beat!**).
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

MANDATORY SIMPLE-ENGLISH STORY FLOW (across EXACTLY 25 rapid beats):
- Beats 1-5 (`role="intro"`): Ultra-snappy scroll-stopping hook naming the target vibe/creative problem + crediting where creators/marketers are talking about this ({source_name}).
- Beats 6-11 (`role="what_happened"`): Break down the exact unconventional video structure, cuts, camera angles, script formula, or campaign move beat by beat!
- Beats 12-19 (`role="findings"`): Show WHY it works psychologically (fast visual contrasts between the boring default vs. the winning creative/direction choice!).
- Beats 20-24 (`role="takeaway"`): Clear, immediately usable blueprint creators can copy on their very next shoot/reel/campaign.
- Beat 25 (`role="outro"`): `narration` MUST be exactly: "{STANDARD_OUTRO}"

NON-NEGOTIABLE VISUAL & WORD-SYNC RULES:
1. **MANDATORY HUMAN FIGURES + OTHER ELEMENTS IN EVERY SINGLE BEAT**:
   - EVERY beat's `visualAction` MUST feature **at least one expressive human figure** (creator, shopper, everyday person, founder, crowd) **actively interacting with concrete story props/elements** (phones, storefronts, charts, glowing orbs, speech bubbles, giant stamps, meters, clocks, icons).
   - NEVER write an abstract-only beat without human characters!
2. Every beat MUST have ONE specific, literal `visualAction` acting out the exact words spoken in THAT beat.
3. Every beat MUST have a bold 1-3 word `topStamp` in ALL CAPS (e.g. "SUNDAY PICK", "PLOT TWIST", "WHY IT WORKS", "TAKEAWAY").
4. Every beat MUST include 1 to 3 `popCues`:
   - `triggerWord`: an EXACT word appearing in that beat's `narration` (case-insensitive)
   - `label`: short 1-word or symbol badge ("1", "✓", "✕", "♥", "HOT", "↑")
   - `sfx`: `"pop"` | `"ding"` | `"cross"` | `"whoosh"`
5. Choose `visualCue` from: `human_chat`, `crowd_row`, `split_compare`, `cross_out`, `meter_rise`, `experiment_lab`, `lightbulb_action`, `crowd_celebrate`, `badge_stamp`, `outro_wave`.

Return ONLY valid JSON:
{{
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
        logger.warning(f"Gemini client unavailable ({exc}); using deterministic 12-beat Sunday Trend fallback.")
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
                for idx, sc in enumerate(scenes, start=1):
                    sc.sceneNumber = idx
                scenes[-1].role = "outro"
                scenes[-1].narration = STANDARD_OUTRO
                logger.info(f"Generated {len(scenes)}-beat Sunday Trend storyboard with {model_id}.")
                return VideoStoryboard(
                    conceptId=str(idea.get("id") or "sunday_trend"),
                    title=str(idea.get("title") or "Sunday Trend Breakdown"),
                    styleIndex=style["index"],
                    styleName=style["name"],
                    dayNumber=day_number,
                    totalStyles=total_styles,
                    citation=citation,
                    youtubeTitle=raw.get("youtubeTitle", f"{str(idea.get('title', 'Sunday Trend'))[:70]} #Shorts"),
                    captionDescription=raw.get("captionDescription", ""),
                    hashtags=raw.get("hashtags", ["#MarketingTrends", "#SundayWildcard", "#Shorts", "#Reels", "#Probit"]),
                    scenes=scenes,
                )
            except Exception as exc:
                logger.warning(f"Sunday Trend storyboard with {model_id} (attempt {attempt}/2) failed ({exc}).")
                if attempt == 1 and ("503" in str(exc) or "UNAVAILABLE" in str(exc)):
                    time.sleep(2.5)
                    continue
                break

    logger.warning("All Gemini models failed for Sunday Trend storyboard; using deterministic 12-beat fallback.")
    return _build_fallback_trend_storyboard(idea, style, day_number)
