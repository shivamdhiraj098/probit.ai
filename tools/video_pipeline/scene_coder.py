"""Beat-Synced AI-Coded Full-Screen Animation Generator (Canvas 2D + Three.js 3D).

Receives ~25 rapid visual beats WITH exact millisecond durations and resolved
`popCues` timestamps (from edge-tts WordBoundary events) and codes them in clean
batches (up to 13 beats per Gemini call to avoid token truncation & timeouts),
guaranteeing mandatory human figures + concrete story elements in 100% of beats.
"""

import json
import logging
import os
import re
import time
from typing import Any, Dict, List, Optional

from tools.video_pipeline.script_generator import VideoStoryboard
from tools.video_pipeline.skill_loader import get_animation_skill_context

logger = logging.getLogger("probit.video.scene_coder")


def _strip_code_fences(code: str) -> str:
    text = (code or "").strip()
    text = re.sub(r"^```(?:javascript|js)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _sanitize_js_typos(code: str) -> str:
    """Fix common LLM JS typos like `cues0` -> `cues[0]`."""
    return re.sub(r"\bcues(\d+)\b", r"cues[\1]", code)


def _is_safe_js_body(code: str) -> bool:
    if not code or len(code) < 35:
        return False
    forbidden = ["fetch(", "XMLHttpRequest", "window.location", "document.cookie", "eval("]
    if any(tok in code for tok in forbidden):
        return False
    if code.count("{") != code.count("}"):
        return False
    if code.count("(") != code.count(")"):
        return False
    return True


def _ensure_human_and_elements(code: str, is_threejs: bool, role: str, idx: int) -> tuple[str, bool]:
    """Guarantee EVERY beat contains human figure(s) AND other visual elements.

    Returns (final_code, was_injected).
    """
    if not code:
        return "", False

    if is_threejs:
        has_human = "buildThreeHuman" in code
        if has_human:
            return code, False
        pose = (
            "wave" if role == "outro"
            else "celebrate" if role == "findings"
            else "point_up" if role in ("takeaway", "intro")
            else "walk"
        )
        side_x = -1.75 if idx % 2 == 0 else 1.75
        rot_y = 0.45 if side_x < 0 else -0.45
        inject = (
            f"\n// Guaranteed human figure interacting with 3D elements\n"
            f"scene.add(helpers.buildThreeHuman(THREE, {{ x: {side_x}, y: -0.6, z: 0.4, scale: 0.92, rotY: {rot_y}, pose: '{pose}', color: style.primary, accent: style.accent, t, slug: style.slug }}));"
        )
        return code + inject, True

    has_human = ("drawHuman" in code) or ("drawCrowd" in code)
    if has_human:
        return code, False
    pose = (
        "wave" if role == "outro"
        else "celebrate" if role == "findings"
        else "point_up" if role in ("takeaway", "intro")
        else "phone"
    )
    mood = "happy" if role in ("outro", "findings", "takeaway") else "curious"
    side_x = 290 if idx % 2 == 0 else 790
    facing = 1 if side_x < 540 else -1
    inject = (
        f"\n// Guaranteed expressive human figure + ambient elements\n"
        f"helpers.drawParticles(ctx, W, H, t, style.accent, 'star', 10);\n"
        f"helpers.drawHuman(ctx, {{ x: {side_x}, y: 1340, scale: 1.04, facing: {facing}, mood: '{mood}', pose: '{pose}', outfitColor: style.primary, accentColor: style.accent, t, style, prop: '{'phone' if pose == 'phone' else 'none'}' }});"
    )
    return code + inject, True


def generate_scene_renderers(
    storyboard: VideoStoryboard,
    style: Dict[str, Any],
    dry_run: bool = False,
    beat_timings: Optional[List[Dict[str, Any]]] = None,
) -> List[str]:
    """Generate one JS function body per beat with exact word-synced `cues` timings."""
    num_scenes = len(storyboard.scenes)
    if dry_run:
        logger.info("[Dry-Run] Using built-in beat-synced procedural character scenes (no Gemini call).")
        return [""] * num_scenes

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        logger.warning("GEMINI_API_KEY not found; using built-in beat-synced character scenes.")
        return [""] * num_scenes

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key, http_options={"timeout": 120000})

        scenes_spec = []
        for i, s in enumerate(storyboard.scenes):
            bt = beat_timings[i] if (beat_timings and i < len(beat_timings)) else {}
            scenes_spec.append({
                "sceneNumber": s.sceneNumber,
                "role": s.role,
                "topStamp": s.topStamp,
                "visualCue": s.visualCue,
                "visualAction": s.visualAction,
                "narration": s.narration,
                "durationSec": round(float(bt.get("duration", 3.5)), 2),
                "timedCues": bt.get("cues", []),
            })

        is_threejs = style.get("engine") == "threejs"
        skill_context = get_animation_skill_context(style)
        skill_block = f"\n{skill_context}\n" if skill_context else ""

        if is_threejs:
            engine_spec = """RENDERING ENGINE: THREE.JS WEBGL 3D (THREE r147 + HDR Studio EnvMap pre-attached to `scene.environment` + GSAP available)
ARGUMENTS IN EVERY BEAT FUNCTION BODY:
- `THREE`, `scene` (fresh THREE.Scene with studio envMap), `camera` (pre-positioned at (0, 1.9, 8.2) looking at (0, 1.1, 0)), `renderer`, `t` (local sec), `progress` (0..1), `style`, `helpers`, `cues`
- `cues` is an array of `{ triggerWord, label, sfx, triggerTime, active, age }` (where `active = t >= triggerTime`, `age = Math.max(0, t - triggerTime)`).
- ALWAYS call `helpers.setupThreeLights(THREE, scene, style, t)` FIRST!
- ALWAYS use `helpers.createStyleMaterial(THREE, style, colorHex)` for your 3D meshes so Glass & Refraction 3D gets real refractive crystal glass, Chrome gets liquid metal, Low Poly gets flat shading, etc.!
- `helpers.buildThreeHuman(THREE, { x, y, z, scale, rotY, pose, color, accent, t, slug: style.slug })`
- Keep 3D subjects nicely framed in x=-2.2..2.2, y=0..3.0, z=-1.5..1.5.
- Pop 3D meshes/prisms/characters/symbols in using `helpers.springPop(cue.age)` at the exact `cue.active` moment!
- NEVER reference `ctx` or call 2D helpers (`drawCuePop`, `drawHuman`, `drawStyleBackdrop`) in Three.js beats — 2D cue badges are automatically overlaid on top!"""
        else:
            engine_spec = """RENDERING ENGINE: HTML5 CANVAS 2D (GSAP 3.12 available)
ARGUMENTS IN EVERY BEAT FUNCTION BODY:
- `ctx` (1080x1920), `W` (1080), `H` (1920), `t` (local sec), `progress` (0..1), `style`, `helpers`, `cues`
- `cues` is an array of `{ triggerWord, label, sfx, triggerTime, active, age }` (where `active = t >= triggerTime`, `age = Math.max(0, t - triggerTime)`).
- `helpers.drawStyleBackdrop(ctx, W, H, t, style)` -> ALWAYS call first!
- `helpers.springPop(age)` -> crisp elastic bounce scale (0 -> 1.18 -> 1.0 over 0.25s)
- `helpers.drawHuman(ctx, { x, y, scale, facing, mood, pose, outfitColor, accentColor, t, style, prop })`
- `helpers.drawCrowd(ctx, count, y, style, t, cues)` -> draws `count` differently dressed humans in a row & pops each cue symbol/cross/check above their heads one by one right on `cue.triggerTime`!
- `helpers.drawCuePop(ctx, x, y, cue, t, style)` -> springs a crisp icon/symbol/cross/check badge at `(x, y)` ONLY when `cue.active` is true!
- `helpers.drawCrossMark(ctx, x, y, size, age)` -> bold animated red X stamp
- `helpers.drawCheckMark(ctx, x, y, size, age)` -> bold animated green checkmark stamp
- `helpers.drawBubble(ctx, x, y, r, color, symbol, t)`
- `helpers.drawStorefront(ctx, x, y, scale, style, t)`
- `helpers.drawBotOrb(ctx, x, y, r, style, t, friendly)`
- `helpers.drawTrustMeter(ctx, x, y, w, h, ratio, style, label)`
- `helpers.drawParticles(ctx, W, H, t, color, shape, count)`"""

        batch_size = 13
        all_raw_funcs: List[str] = []
        total_batches = (num_scenes + batch_size - 1) // batch_size

        for b_idx in range(0, num_scenes, batch_size):
            batch_spec = scenes_spec[b_idx : b_idx + batch_size]
            batch_num = (b_idx // batch_size) + 1
            batch_len = len(batch_spec)

            prompt = f"""You are an elite viral animated-explainer coder.
Write custom, LITERAL, WORD-SYNCED full-screen animation code for this batch of {batch_len} rapid visual beats (batch {batch_num}/{total_batches} of a {num_scenes}-beat high-paced Short, ~1.8-2.4 seconds per beat!).
{skill_block}
ART STYLE TODAY:
- Style Name: {style['name']} ({style['category']})
- Engine: {style.get('engine', 'canvas2d')}
- Art Direction: {style['art_direction']}
- Palette: bg={style['bg']}, surface={style['surface']}, primary={style['primary']}, secondary={style['secondary']}, accent={style['accent']}, text={style['text']}

BEATS IN THIS BATCH WITH EXACT WORD-BOUNDARY CUE TIMESTAMPS:
{json.dumps(batch_spec, indent=2)}

{engine_spec}

CRITICAL LITERAL-SYNC & HUMAN-PRESENCE RULES (NON-NEGOTIABLE):
1. **HUMAN FIGURES + OTHER ELEMENTS ARE MANDATORY IN EVERY SINGLE BEAT**:
   - In Canvas 2D: EVERY beat MUST call `helpers.drawHuman(...)` or `helpers.drawCrowd(...)` AND combine them with rich story elements/props (`drawStorefront`, `drawBotOrb`, `drawTrustMeter`, `drawBubble`, `drawParticles`, `drawCuePop`, `drawCrossMark`, `drawCheckMark`, charts, phones, notebooks, clocks, icons)!
   - In Three.js 3D: EVERY beat MUST call `helpers.buildThreeHuman(...)` AND combine the 3D human figure(s) with rich 3D story elements/props (glowing screens, bars, prisms, orbs, pedestals, floating icons)!
   - NEVER output an abstract-only beat without human figures + concrete world props!
2. Each beat MUST visually act out the EXACT words in `narration` & `visualAction` — NEVER generic filler!
3. Whenever `cues` has items, use `if (cues[k] && cues[k].active)` + `helpers.springPop(cues[k].age)` or `helpers.drawCuePop(...)` / `helpers.drawCrowd(...)` so symbols, characters, crosses (`✕`), or checkmarks (`✓`) pop in at the EXACT millisecond the narrator says `triggerWord`!
4. Keep main character artwork inside y=340..1360 (top 0..320 is reserved for the bold topStamp banner, bottom 1420..1920 is reserved for synced subtitles).
5. Pure synchronous JavaScript (no external images, no async, no DOM). Keep each beat's function crisp and concise (12-30 lines) so all {batch_len} beats in this batch fit cleanly in valid JSON!

Return ONLY valid JSON with EXACTLY {batch_len} items in `sceneFunctions`:
{{
  "sceneFunctions": [
    "// JS body for beat {batch_spec[0]['sceneNumber']}",
    ...
  ]
}}"""

            raw = None
            for model_id in (
                "gemini-4-hydrogen",
                "gemini-3.6-flash",
                "gemini-3.8-flash",
                "gemini-3.7-flash",
                "gemini-3.5-flash-lite",
            ):
                for attempt in (1, 2):
                    try:
                        response = client.models.generate_content(
                            model=model_id,
                            contents=prompt,
                            config=types.GenerateContentConfig(
                                response_mime_type="application/json",
                                temperature=0.5,
                            ),
                        )
                        parsed = json.loads(response.text)
                        parsed_funcs = (parsed.get("sceneFunctions") or []) if isinstance(parsed, dict) else []
                        if len(parsed_funcs) < max(1, batch_len - 2):
                            raise ValueError(
                                f"Expected ~{batch_len} sceneFunctions in batch {batch_num}/{total_batches}, got {len(parsed_funcs)}"
                            )
                        raw = parsed
                        logger.info(
                            f"Coded batch {batch_num}/{total_batches} ({len(parsed_funcs)}/{batch_len} beat-synced scenes) using {model_id}."
                        )
                        break
                    except Exception as model_exc:
                        logger.warning(
                            f"Scene coding batch {batch_num}/{total_batches} with {model_id} (attempt {attempt}/2) failed ({model_exc})."
                        )
                        if attempt == 1 and ("503" in str(model_exc) or "UNAVAILABLE" in str(model_exc)):
                            time.sleep(2.5)
                            continue
                        break
                if raw is not None:
                    break

            batch_funcs = (raw.get("sceneFunctions") or []) if isinstance(raw, dict) else []
            for local_i in range(batch_len):
                fn_code = batch_funcs[local_i] if local_i < len(batch_funcs) and isinstance(batch_funcs[local_i], str) else ""
                all_raw_funcs.append(fn_code)

        validated: List[str] = []
        injected_count = 0
        for idx in range(num_scenes):
            body = _strip_code_fences(all_raw_funcs[idx]) if idx < len(all_raw_funcs) else ""
            body = _sanitize_js_typos(body)
            if _is_safe_js_body(body):
                role = storyboard.scenes[idx].role if idx < len(storyboard.scenes) else "findings"
                body, was_injected = _ensure_human_and_elements(body, is_threejs=is_threejs, role=role, idx=idx)
                if was_injected:
                    injected_count += 1
                validated.append(body)
            else:
                validated.append("")
        logger.info(
            f"Validated beat-synced animations for {sum(1 for x in validated if x)}/{num_scenes} beat(s) "
            f"in '{style['name']}' (human figures guaranteed in 100% of beats; auto-injected on {injected_count})."
        )
        return validated
    except Exception as exc:
        logger.warning(f"AI scene coding failed ({exc}); using built-in beat-synced character scenes.")
        return [""] * num_scenes
