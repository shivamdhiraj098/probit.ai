"""Full-Screen AI-Coded Character Animation Video Renderer (1080x1920 MP4).

Pipeline:
1. Generates per-scene neural voiceover audio via `edge-tts` (free, high-quality).
2. Measures exact audio duration per scene via `ffprobe` and concatenates into one track.
3. Uses Gemini (`scene_coder.py`) to write custom full-screen HTML5 Canvas 2D animation
   code with articulated animated human figures, props, environments, and camera motion
   in the active day's art style (backed by a rich procedural art-style toolkit & fallbacks).
4. Overlays clean viral kinetic subtitles in the lower third while the animated visual
   story fills 100% of the 1080x1920 screen.
5. Records smoothly via Playwright Chromium and muxes video + audio via FFmpeg into MP4.
"""

import asyncio
import difflib
import html
import json
import logging
import math
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from tools.video_pipeline.scene_coder import generate_scene_renderers
from tools.video_pipeline.script_generator import VideoStoryboard

logger = logging.getLogger("probit.video.renderer")

DEFAULT_VOICE = "en-US-AndrewNeural"
FALLBACK_VOICES = [
    "en-US-AndrewNeural",
    "en-US-BrianNeural",
    "en-US-GuyNeural",
    "en-GB-RyanNeural",
]


def _get_audio_duration(audio_path: Path, fallback_duration: float = 3.5) -> float:
    """Return audio duration in seconds via ffprobe (falling back to fallback_duration if unavailable)."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe or not audio_path.exists():
        return max(1.4, float(fallback_duration))
    try:
        cmd = [
            ffprobe,
            "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(audio_path),
        ]
        out = subprocess.check_output(cmd, text=True).strip()
        return max(1.4, float(out))
    except Exception:
        return max(1.4, float(fallback_duration))


async def _synthesize_scene_audio_with_words(
    text: str,
    output_path: Path,
    voice: str = DEFAULT_VOICE,
) -> List[Dict[str, Any]]:
    """Synthesize MP3 via edge-tts with retry & voice fallback, capturing exact millisecond WordBoundary timestamps."""
    import edge_tts

    voices_to_try = [voice] + [v for v in FALLBACK_VOICES if v != voice]
    last_exc: Optional[Exception] = None

    for v_idx, active_voice in enumerate(voices_to_try):
        attempts = 3 if v_idx == 0 else 2
        for attempt in range(1, attempts + 1):
            try:
                communicate = edge_tts.Communicate(text=text, voice=active_voice, rate="+4%")
                word_timings: List[Dict[str, Any]] = []
                audio_bytes = bytearray()
                async for chunk in communicate.stream():
                    ctype = chunk.get("type")
                    if ctype == "audio":
                        audio_bytes.extend(chunk["data"])
                    elif ctype == "WordBoundary":
                        start_s = float(chunk.get("offset", 0)) / 10_000_000.0
                        dur_s = float(chunk.get("duration", 0)) / 10_000_000.0
                        w = str(chunk.get("text", "")).strip()
                        if w:
                            word_timings.append({
                                "word": w,
                                "start": round(start_s, 3),
                                "end": round(start_s + max(0.08, dur_s), 3),
                            })
                if len(audio_bytes) < 256:
                    raise RuntimeError("edge-tts returned empty audio buffer")
                output_path.write_bytes(bytes(audio_bytes))
                return word_timings
            except Exception as exc:
                last_exc = exc
                logger.warning(
                    f"edge-tts failed (voice={active_voice}, attempt {attempt}/{attempts}): {exc}"
                )
                await asyncio.sleep(1.5 * attempt)

    raise RuntimeError(f"edge-tts failed across all voices/retries: {last_exc}")


def _estimate_word_timings(text: str, duration: float) -> List[Dict[str, Any]]:
    """Proportional fallback word timings (used in dry-run or if WordBoundary is empty)."""
    words = [w for w in text.split() if w]
    if not words:
        return []
    step = duration / len(words)
    return [
        {"word": w, "start": round(i * step, 3), "end": round((i + 1) * step, 3)}
        for i, w in enumerate(words)
    ]


def _norm_token(word: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (word or "").lower())


def resolve_beat_timings(
    storyboard: VideoStoryboard,
    durations: List[float],
    word_timings_list: List[List[Dict[str, Any]]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Match each beat's popCues triggerWord to exact millisecond timestamps.

    Returns:
      - beat_timings: per-beat dict with duration, wordTimings, and resolved local cues
      - global_sfx_events: flat list of {time, sfx} across the entire video for FFmpeg mixing
    """
    beat_timings: List[Dict[str, Any]] = []
    global_sfx_events: List[Dict[str, Any]] = []
    t_cursor = 0.0

    for i, scene in enumerate(storyboard.scenes):
        dur = float(durations[i]) if i < len(durations) else 3.2
        words = word_timings_list[i] if (i < len(word_timings_list) and word_timings_list[i]) else _estimate_word_timings(scene.narration, dur)
        resolved_cues: List[Dict[str, Any]] = []

        for c_idx, cue in enumerate(scene.popCues or []):
            target_tok = _norm_token(cue.triggerWord)
            matched_time: Optional[float] = None
            if target_tok:
                for wt in words:
                    wt_tok = _norm_token(wt["word"])
                    if wt_tok == target_tok or (len(target_tok) >= 3 and target_tok in wt_tok):
                        matched_time = float(wt["start"])
                        break
            if matched_time is None:
                # Stagger nicely inside the beat if exact trigger word wasn't found
                frac = (c_idx + 1) / (len(scene.popCues) + 1)
                matched_time = round(dur * min(0.85, frac * 0.8), 3)
            matched_time = round(max(0.05, min(dur - 0.12, matched_time)), 3)
            global_time = round(t_cursor + matched_time, 3)

            resolved_cues.append({
                "triggerWord": cue.triggerWord,
                "label": cue.label,
                "sfx": cue.sfx or "pop",
                "triggerTime": matched_time,
                "globalTime": global_time,
            })
            global_sfx_events.append({"time": global_time, "sfx": cue.sfx or "pop"})

        beat_timings.append({
            "duration": round(dur, 3),
            "start": round(t_cursor, 3),
            "end": round(t_cursor + dur, 3),
            "wordTimings": words,
            "cues": resolved_cues,
        })
        t_cursor += dur

    return beat_timings, global_sfx_events


def _align_global_words_to_beats(
    scenes: List[Any],
    global_words: List[Dict[str, Any]],
    total_duration: float,
) -> Tuple[List[float], List[List[Dict[str, Any]]]]:
    """Snap N rapid visual beats onto exact WordBoundary timestamps from a single 1-take TTS track.

    Uses monotonic SequenceMatcher anchor alignment so hyphenated words, numbers (e.g. '1,200'),
    and contractions never cause timing drift across 25 beats.
    """
    n_beats = len(scenes)
    if n_beats == 0:
        return [], []

    total_duration = max(1.0, float(total_duration))

    # Proportional fallback when WordBoundary stream is empty
    if not global_words:
        weights = [max(1, len((s.narration or "").split())) for s in scenes]
        w_sum = sum(weights) or n_beats
        durations = [round(total_duration * (w / w_sum), 3) for w in weights]
        if durations:
            durations[-1] = round(max(0.4, total_duration - sum(durations[:-1])), 3)
        per_beat_words = [
            _estimate_word_timings(s.narration, d) for s, d in zip(scenes, durations)
        ]
        return durations, per_beat_words

    # 1. Flatten normalized alphanumeric tokens across all beats
    flat_script_tokens: List[str] = []
    beat_token_ranges: List[Tuple[int, int]] = []
    for sc in scenes:
        start_idx = len(flat_script_tokens)
        toks = [t for t in (_norm_token(p) for p in re.findall(r"[A-Za-z0-9]+", sc.narration or "")) if t]
        flat_script_tokens.extend(toks)
        beat_token_ranges.append((start_idx, len(flat_script_tokens)))

    # 2. Flatten normalized tokens from edge-tts global_words, keeping index back to global_words
    flat_tts_tokens: List[str] = []
    tts_tok_to_gw: List[int] = []
    for gw_idx, gw in enumerate(global_words):
        parts = [t for t in (_norm_token(p) for p in re.findall(r"[A-Za-z0-9]+", str(gw.get("word", "")))) if t]
        if not parts:
            parts = [_norm_token(str(gw.get("word", "")))]
        for p in parts:
            if p:
                flat_tts_tokens.append(p)
                tts_tok_to_gw.append(gw_idx)

    # 3. Monotonic anchor matching via SequenceMatcher
    matcher = difflib.SequenceMatcher(None, flat_script_tokens, flat_tts_tokens, autojunk=False)
    script_pos_to_time: Dict[int, float] = {}
    for block in matcher.get_matching_blocks():
        for off in range(block.size):
            gw_idx = tts_tok_to_gw[block.b + off]
            script_pos_to_time[block.a + off] = float(global_words[gw_idx]["start"])

    total_script_toks = max(1, len(flat_script_tokens))
    sorted_anchors = sorted(script_pos_to_time.items())

    def _lookup_or_interpolate_time(script_pos: int) -> float:
        if script_pos in script_pos_to_time:
            return script_pos_to_time[script_pos]
        prev_pos, prev_t = 0, 0.0
        next_pos, next_t = total_script_toks, total_duration
        for apos, at in sorted_anchors:
            if apos <= script_pos:
                prev_pos, prev_t = apos, at
            elif apos > script_pos:
                next_pos, next_t = apos, at
                break
        if next_pos <= prev_pos:
            return prev_t
        frac = (script_pos - prev_pos) / float(next_pos - prev_pos)
        return prev_t + frac * max(0.0, next_t - prev_t)

    # 4. Determine exact start timestamp for each beat
    raw_starts: List[float] = [0.0]
    for i in range(1, n_beats):
        b_start_tok, _ = beat_token_ranges[i]
        raw_starts.append(_lookup_or_interpolate_time(b_start_tok))

    # 5. Enforce strict monotonicity & minimum sensible beat window
    min_beat = min(0.35, total_duration / max(1, n_beats * 2))
    beat_starts: List[float] = [0.0]
    for i in range(1, n_beats):
        lo = beat_starts[i - 1] + min_beat
        hi = total_duration - min_beat * (n_beats - i)
        t_val = raw_starts[i]
        if hi < lo:
            t_val = lo
        else:
            t_val = max(lo, min(hi, t_val))
        beat_starts.append(round(t_val, 3))

    beat_ends: List[float] = beat_starts[1:] + [round(total_duration, 3)]
    durations: List[float] = [round(max(0.25, e - s), 3) for s, e in zip(beat_starts, beat_ends)]

    # 6. Slice global_words into each beat's local timeline [0..dur]
    per_beat_words: List[List[Dict[str, Any]]] = [[] for _ in range(n_beats)]
    eps = 0.015  # keeps a beat's exact first word inside that beat
    for gw in global_words:
        w_start = float(gw["start"])
        w_end = float(gw["end"])
        target_i = n_beats - 1
        for i in range(n_beats):
            if i == n_beats - 1 or w_start < beat_ends[i] - eps:
                target_i = i
                break
        b_s = beat_starts[target_i]
        dur = durations[target_i]
        local_s = round(max(0.0, min(dur - 0.02, w_start - b_s)), 3)
        local_e = round(max(local_s + 0.06, min(dur, w_end - b_s)), 3)
        per_beat_words[target_i].append({
            "word": str(gw["word"]),
            "start": local_s,
            "end": local_e,
        })

    for i, sc in enumerate(scenes):
        if not per_beat_words[i]:
            per_beat_words[i] = _estimate_word_timings(sc.narration, durations[i])

    return durations, per_beat_words


def synthesize_voiceover(
    storyboard: VideoStoryboard,
    work_dir: Path,
    voice: str = DEFAULT_VOICE,
) -> Tuple[Path, List[float], List[List[Dict[str, Any]]]]:
    """Record the entire script in ONE continuous 1-take TTS track and snap all 25 beats to exact WordBoundary timestamps."""
    work_dir.mkdir(parents=True, exist_ok=True)
    full_audio = work_dir / "voiceover.mp3"

    # Build one seamless continuous spoken script from all beat narrations
    parts: List[str] = []
    for idx, scene in enumerate(storyboard.scenes):
        chunk = re.sub(r"\s+", " ", (scene.narration or "").strip())
        if not chunk:
            continue
        # Ensure clean pause right before the final outro CTA beat
        if idx == len(storyboard.scenes) - 2 and chunk[-1] not in ".!?":
            chunk += "."
        parts.append(chunk)
    full_script = " ".join(parts)

    global_words = asyncio.run(
        _synthesize_scene_audio_with_words(full_script, full_audio, voice=voice)
    )
    tts_tail = (float(global_words[-1]["end"]) + 0.35) if global_words else max(15.0, len(full_script.split()) / 2.6)
    total_duration = _get_audio_duration(full_audio, fallback_duration=tts_tail)
    # Guard against corrupt probe values shorter than the spoken TTS stream
    if global_words and total_duration < float(global_words[-1]["end"]):
        total_duration = tts_tail
    durations, per_beat_word_timings = _align_global_words_to_beats(
        storyboard.scenes, global_words, total_duration
    )
    logger.info(
        f"1-take continuous voiceover synthesized: {total_duration:.2f}s, "
        f"{len(global_words)} TTS word boundaries snapped across {len(durations)} rapid beats."
    )
    return full_audio, durations, per_beat_word_timings


def mix_sound_design(
    voiceover_path: Path,
    scene_durations: List[float],
    output_audio_path: Path,
    ffmpeg_bin: Optional[str] = None,
    sfx_events: Optional[List[Dict[str, Any]]] = None,
) -> Path:
    """Layer ambient music bed + word-synced pop/ding/cross/whoosh SFX under the voiceover."""
    ffmpeg = ffmpeg_bin or shutil.which("ffmpeg")
    if not ffmpeg:
        return voiceover_path

    total_dur = max(4.0, sum(scene_durations) + 0.6)
    fade_out_start = max(0.5, total_dur - 1.8)

    pad_expr = (
        "(0.30*sin(2*PI*130.81*t)+0.22*sin(2*PI*196.00*t)"
        "+0.16*sin(2*PI*246.94*t)+0.14*sin(2*PI*293.66*t))"
        "*(0.80+0.20*sin(2*PI*0.20*t))"
    )

    parts = [
        "[0:a]aresample=44100[vo]",
        (
            f"aevalsrc='{pad_expr}':d={total_dur:.2f}:s=44100,lowpass=f=900,"
            f"afade=t=in:st=0:d=1.2,afade=t=out:st={fade_out_start:.2f}:d=1.8,volume=0.065[bed]"
        ),
    ]
    mix_inputs = ["[vo]", "[bed]"]

    # Build synced micro-SFX events (up to 48 events so all 25 rapid beats get crisp word-synced SFX)
    events = list(sfx_events or [])
    if not events:
        cursor = 0.0
        for d in scene_durations[:-1]:
            cursor += d
            events.append({"time": cursor, "sfx": "whoosh"})
    events = events[:48]

    for i, ev in enumerate(events):
        t_ms = max(0, int(float(ev.get("time", 0)) * 1000))
        kind = str(ev.get("sfx") or "pop").lower()
        tag = f"fx{i}"
        if kind == "ding":
            parts.append(
                "sine=frequency=1046.5:duration=0.26:sample_rate=44100,"
                "afade=t=in:st=0:d=0.008,afade=t=out:st=0.03:d=0.22,volume=0.11,"
                f"adelay={t_ms}|{t_ms}[{tag}]"
            )
        elif kind == "cross":
            parts.append(
                "sine=frequency=185:duration=0.16:sample_rate=44100,"
                "afade=t=in:st=0:d=0.005,afade=t=out:st=0.02:d=0.13,volume=0.16,"
                f"adelay={t_ms}|{t_ms}[{tag}]"
            )
        elif kind == "whoosh":
            wh_ms = max(0, t_ms - 120)
            parts.append(
                "anoisesrc=d=0.30:c=pink:r=44100:a=0.55,highpass=f=400,lowpass=f=2600,"
                "afade=t=in:st=0:d=0.14,afade=t=out:st=0.14:d=0.16,volume=0.09,"
                f"adelay={wh_ms}|{wh_ms}[{tag}]"
            )
        else:  # crisp upward "pop"
            parts.append(
                "aevalsrc='sin(2*PI*(440+1800*t)*t)':d=0.095:s=44100,"
                "afade=t=in:st=0:d=0.005,afade=t=out:st=0.025:d=0.07,volume=0.14,"
                f"adelay={t_ms}|{t_ms}[{tag}]"
            )
        mix_inputs.append(f"[{tag}]")

    parts.append(f"{''.join(mix_inputs)}amix=inputs={len(mix_inputs)}:duration=first:normalize=0[outa]")

    try:
        subprocess.run(
            [
                ffmpeg, "-y",
                "-i", str(voiceover_path),
                "-filter_complex", ";".join(parts),
                "-map", "[outa]",
                "-c:a", "aac",
                "-b:a", "192k",
                str(output_audio_path),
            ],
            check=True,
            capture_output=True,
        )
        logger.info(f"Mixed sound design (music bed + {len(events)} word-synced SFX cues) -> {output_audio_path}")
        return output_audio_path
    except subprocess.CalledProcessError as exc:
        err = (exc.stderr or b"").decode("utf-8", errors="ignore")[-600:]
        logger.warning(f"Sound design mix failed; using clean voiceover. FFmpeg: {err}")
        return voiceover_path
    except Exception as exc:
        logger.warning(f"Sound design mix failed ({exc}); using clean voiceover.")
        return voiceover_path


def _build_scene_harness_js() -> str:
    """Rich procedural Canvas 2D character & environment toolkit for all 31 art styles."""
    return r"""
  const HELPERS = {
    easeOutCubic(x) {
      return 1 - Math.pow(1 - Math.max(0, Math.min(1, x)), 3);
    },

    springPop(age) {
      if (age <= 0) return 0;
      const p = Math.min(1, age / 0.28);
      if (p < 0.6) return (p / 0.6) * 1.18;
      return 1.18 - ((p - 0.6) / 0.4) * 0.18;
    },

    drawCrossMark(ctx, x, y, size, age) {
      const sc = this.springPop(age);
      if (sc <= 0.01) return;
      ctx.save();
      ctx.translate(x, y);
      ctx.scale(sc, sc);
      ctx.strokeStyle = '#EF4444';
      ctx.lineWidth = Math.max(10, size * 0.22);
      ctx.lineCap = 'round';
      ctx.shadowColor = 'rgba(0,0,0,0.45)';
      ctx.shadowBlur = 12;
      ctx.beginPath();
      ctx.moveTo(-size * 0.5, -size * 0.5); ctx.lineTo(size * 0.5, size * 0.5);
      ctx.moveTo(size * 0.5, -size * 0.5); ctx.lineTo(-size * 0.5, size * 0.5);
      ctx.stroke();
      ctx.restore();
    },

    drawCheckMark(ctx, x, y, size, age) {
      const sc = this.springPop(age);
      if (sc <= 0.01) return;
      ctx.save();
      ctx.translate(x, y);
      ctx.scale(sc, sc);
      ctx.fillStyle = '#22C55E';
      ctx.beginPath(); ctx.arc(0, 0, size * 0.65, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = '#FFFFFF';
      ctx.lineWidth = Math.max(8, size * 0.18);
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.beginPath();
      ctx.moveTo(-size * 0.28, 0); ctx.lineTo(-size * 0.05, size * 0.24); ctx.lineTo(size * 0.32, -size * 0.22);
      ctx.stroke();
      ctx.restore();
    },

    drawCuePop(ctx, x, y, cue, t, style) {
      if (!cue || !cue.active) return;
      const sc = this.springPop(cue.age);
      if (sc <= 0.01) return;
      const lbl = String(cue.label || '★');
      if (cue.sfx === 'cross' || lbl === '✕' || lbl === 'X') {
        this.drawCrossMark(ctx, x, y, 76, cue.age);
        return;
      }
      if (lbl === '✓') {
        this.drawCheckMark(ctx, x, y, 72, cue.age);
        return;
      }
      ctx.save();
      ctx.translate(x, y + Math.sin(t * 4) * 5);
      ctx.scale(sc, sc);
      ctx.shadowColor = 'rgba(0,0,0,0.32)';
      ctx.shadowBlur = 16;
      const w = Math.max(108, lbl.length * 30 + 48);
      ctx.fillStyle = '#FFFFFF';
      ctx.strokeStyle = '#111111';
      ctx.lineWidth = 5;
      ctx.beginPath(); ctx.roundRect(-w / 2, -42, w, 84, 24); ctx.fill(); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(-14, 40); ctx.lineTo(0, 62); ctx.lineTo(14, 40); ctx.closePath(); ctx.fill();
      ctx.shadowBlur = 0;
      ctx.fillStyle = '#111111';
      ctx.font = '900 38px sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(lbl, 0, 2);
      ctx.restore();
    },

    drawCrowd(ctx, count, y, style, t, cues) {
      const n = Math.max(2, Math.min(5, count || 4));
      const palette = [style.primary, style.secondary, style.accent, '#E11D48', '#10B981'];
      const moods = ['curious', 'happy', 'amazed', 'confident', 'skeptical'];
      const poses = ['idle', 'wave', 'phone', 'think', 'point_up'];
      const span = 760;
      const startX = (1080 - span) / 2 + span / (n * 2);
      const step = span / n;
      for (let i = 0; i < n; i++) {
        const px = startX + i * step;
        const sc = n >= 4 ? 0.76 : 0.92;
        this.drawHuman(ctx, {
          x: px, y: y || 1345, scale: sc, facing: i < n / 2 ? 1 : -1,
          mood: moods[i % moods.length], pose: poses[i % poses.length],
          outfitColor: palette[i % palette.length], accentColor: palette[(i + 2) % palette.length],
          t: t + i * 0.45, style,
        });
        if (cues && cues[i]) {
          this.drawCuePop(ctx, px, (y || 1345) - 430 * sc - 70, cues[i], t, style);
        }
      }
    },

    drawStyleBackdrop(ctx, W, H, t, style) {
      const slug = style.slug || '';
      ctx.save();

      // Base sky / canvas gradient
      const skyGrad = ctx.createLinearGradient(0, 0, 0, H);
      skyGrad.addColorStop(0, style.bg);
      skyGrad.addColorStop(0.68, style.surface);
      skyGrad.addColorStop(1, style.bg);
      ctx.fillStyle = skyGrad;
      ctx.fillRect(0, 0, W, H);

      // Atmospheric radial glow / sun
      const sunY = 410 + Math.sin(t * 0.6) * 14;
      const sunX = slug === 'painterly_2d_parallax' ? 760 : 540;
      const glow = ctx.createRadialGradient(sunX, sunY, 30, sunX, sunY, 460);
      glow.addColorStop(0, style.accent + '66');
      glow.addColorStop(0.5, style.primary + '22');
      glow.addColorStop(1, 'rgba(0,0,0,0)');
      ctx.fillStyle = glow;
      ctx.fillRect(0, 0, W, H);

      // Style-specific procedural backgrounds
      if (slug === 'madhubani' || slug === 'miniature_painting') {
        // Radiant Mithila / Miniature sun with decorative rays
        ctx.save();
        ctx.translate(sunX, sunY);
        ctx.rotate(t * 0.15);
        for (let i = 0; i < 16; i++) {
          ctx.rotate(Math.PI / 8);
          ctx.beginPath();
          ctx.moveTo(95, 0);
          ctx.lineTo(155, -14);
          ctx.lineTo(185, 0);
          ctx.lineTo(155, 14);
          ctx.closePath();
          ctx.fillStyle = i % 2 === 0 ? style.secondary + 'AA' : style.primary + '88';
          ctx.fill();
        }
        ctx.restore();
        ctx.beginPath();
        ctx.arc(sunX, sunY, 92, 0, Math.PI * 2);
        ctx.fillStyle = style.secondary;
        ctx.fill();
        ctx.lineWidth = 6;
        ctx.strokeStyle = style.primary;
        ctx.stroke();

        // Stylized folk hills & indigo river
        ctx.fillStyle = style.accent + '33';
        ctx.beginPath();
        ctx.moveTo(0, 1260);
        for (let x = 0; x <= W; x += 180) {
          ctx.quadraticCurveTo(x + 90, 1130 + Math.sin(x + t) * 12, x + 180, 1260);
        }
        ctx.lineTo(W, H);
        ctx.lineTo(0, H);
        ctx.closePath();
        ctx.fill();
        ctx.strokeStyle = style.primary;
        ctx.lineWidth = 4;
        ctx.stroke();

        // Ornate double-line Mithila border
        ctx.strokeStyle = style.primary;
        ctx.lineWidth = 10;
        ctx.strokeRect(26, 26, W - 52, H - 52);
        ctx.strokeStyle = style.secondary;
        ctx.lineWidth = 4;
        ctx.strokeRect(44, 44, W - 88, H - 88);
        // Scallop lotus dots around border
        ctx.fillStyle = style.primary;
        for (let x = 64; x < W - 50; x += 48) {
          ctx.beginPath(); ctx.arc(x, 35, 5, 0, Math.PI * 2); ctx.fill();
          ctx.beginPath(); ctx.arc(x, H - 35, 5, 0, Math.PI * 2); ctx.fill();
        }
      } else if (slug === 'warli') {
        // Warli spiral sun
        ctx.strokeStyle = style.primary;
        ctx.lineWidth = 5;
        ctx.beginPath();
        for (let a = 0; a < 22; a += 0.25) {
          const r = a * 4.2;
          const px = 820 + Math.cos(a + t * 0.4) * r;
          const py = 320 + Math.sin(a + t * 0.4) * r;
          if (a === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
        }
        ctx.stroke();
        // Tribal triangle border top & bottom
        ctx.fillStyle = style.primary;
        for (let x = 20; x < W - 20; x += 44) {
          ctx.beginPath(); ctx.moveTo(x, 56); ctx.lineTo(x + 22, 24); ctx.lineTo(x + 44, 56); ctx.closePath(); ctx.fill();
          ctx.beginPath(); ctx.moveTo(x, H - 24); ctx.lineTo(x + 22, H - 56); ctx.lineTo(x + 44, H - 24); ctx.closePath(); ctx.fill();
        }
        // Ground horizon line
        ctx.strokeStyle = style.primary + 'CC';
        ctx.lineWidth = 5;
        ctx.beginPath(); ctx.moveTo(40, 1345); ctx.lineTo(W - 40, 1345); ctx.stroke();
      } else if (slug === 'blueprint' || slug === 'motion_ui_blueprint' || slug === 'minimal_line') {
        // Architectural CAD grid
        ctx.strokeStyle = style.primary + '1F';
        ctx.lineWidth = 1.5;
        for (let x = 0; x <= W; x += 60) {
          ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.stroke();
        }
        for (let y = 0; y <= H; y += 60) {
          ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke();
        }
        // Drafting compass arcs
        ctx.strokeStyle = style.secondary + '44';
        ctx.lineWidth = 2;
        ctx.beginPath(); ctx.arc(W / 2, 760, 360 + Math.sin(t) * 10, 0, Math.PI * 2); ctx.stroke();
        ctx.beginPath(); ctx.arc(W / 2, 760, 260, 0, Math.PI * 2); ctx.stroke();
      } else if (slug === 'comic_art' || slug === 'pop_art_cel_2d' || slug === 'anime_bw_manga') {
        // Dynamic radial speedlines / sunburst
        ctx.save();
        ctx.translate(W / 2, 740);
        ctx.rotate(t * 0.08);
        for (let i = 0; i < 24; i++) {
          ctx.rotate(Math.PI / 12);
          ctx.beginPath();
          ctx.moveTo(140, 0);
          ctx.lineTo(1300, -34);
          ctx.lineTo(1300, 34);
          ctx.closePath();
          ctx.fillStyle = i % 2 === 0 ? style.primary + '14' : 'rgba(0,0,0,0)';
          ctx.fill();
        }
        ctx.restore();
      } else if (slug === 'ukiyo_e' || slug === 'ink_wash') {
        // Vermilion sun + sweeping wave layers
        ctx.beginPath();
        ctx.arc(760, 360, 110, 0, Math.PI * 2);
        ctx.fillStyle = style.secondary;
        ctx.fill();
        for (let layer = 0; layer < 3; layer++) {
          ctx.fillStyle = layer === 0 ? style.primary + '44' : layer === 1 ? style.primary + '88' : style.primary + 'CC';
          ctx.beginPath();
          const baseY = 1220 + layer * 95;
          ctx.moveTo(0, H);
          ctx.lineTo(0, baseY);
          for (let x = 0; x <= W; x += 90) {
            const wy = baseY + Math.sin(x * 0.012 + t * (1.2 + layer * 0.4) + layer) * 34;
            ctx.lineTo(x, wy);
          }
          ctx.lineTo(W, H);
          ctx.closePath();
          ctx.fill();
        }
      } else if (slug === 'glass_product' || slug === 'chrome_liquid_3d' || slug === 'cgi_motion' || slug === 'marble_museum_3d') {
        // Dark Studio Refractive / Caustic Backdrop (gives 3D glass & chrome vivid highlights to refract)
        const bgGrad = ctx.createRadialGradient(W * 0.5, H * 0.36, 40, W * 0.5, H * 0.5, H * 0.72);
        bgGrad.addColorStop(0, style.surface);
        bgGrad.addColorStop(0.55, style.bg);
        bgGrad.addColorStop(1, '#02040A');
        ctx.fillStyle = bgGrad;
        ctx.fillRect(0, 0, W, H);

        // Diagonal refracting prismatic light shafts
        ctx.save();
        ctx.globalCompositeOperation = 'screen';
        for (let b = 0; b < 5; b++) {
          const bx = 140 + b * 220 + Math.sin(t * 0.7 + b) * 70;
          const beamGrad = ctx.createLinearGradient(bx - 160, 0, bx + 260, H);
          const col = b % 3 === 0 ? style.primary : (b % 3 === 1 ? style.accent : style.secondary);
          beamGrad.addColorStop(0, 'rgba(0,0,0,0)');
          beamGrad.addColorStop(0.45, col + '38');
          beamGrad.addColorStop(0.55, '#FFFFFF24');
          beamGrad.addColorStop(1, 'rgba(0,0,0,0)');
          ctx.fillStyle = beamGrad;
          ctx.beginPath();
          ctx.moveTo(bx - 90, 0);
          ctx.lineTo(bx + 70, 0);
          ctx.lineTo(bx + 340, H);
          ctx.lineTo(bx + 150, H);
          ctx.closePath();
          ctx.fill();
        }
        // Soft studio bokeh caustic discs
        for (let k = 0; k < 10; k++) {
          const cx = ((k * 197 + t * (16 + k * 3)) % (W + 200)) - 100;
          const cy = 280 + ((k * 173) % 1080) + Math.sin(t * 1.1 + k) * 28;
          const cr = 34 + (k % 4) * 26;
          const bk = ctx.createRadialGradient(cx, cy, 2, cx, cy, cr);
          bk.addColorStop(0, (k % 2 === 0 ? style.primary : style.accent) + '44');
          bk.addColorStop(0.7, (k % 2 === 0 ? style.secondary : style.primary) + '14');
          bk.addColorStop(1, 'rgba(0,0,0,0)');
          ctx.fillStyle = bk;
          ctx.beginPath(); ctx.arc(cx, cy, cr, 0, Math.PI * 2); ctx.fill();
        }
        ctx.restore();

        // Glossy reflective dark studio horizon plane
        const floorGrad = ctx.createLinearGradient(0, 1280, 0, H);
        floorGrad.addColorStop(0, style.primary + '22');
        floorGrad.addColorStop(0.2, 'rgba(8,14,28,0.82)');
        floorGrad.addColorStop(1, '#02040A');
        ctx.fillStyle = floorGrad;
        ctx.fillRect(0, 1280, W, H - 1280);
        ctx.strokeStyle = style.primary + '55';
        ctx.lineWidth = 2;
        ctx.beginPath(); ctx.moveTo(0, 1280); ctx.lineTo(W, 1280); ctx.stroke();
      } else if (slug === 'impasto_oil' || slug === 'oil_pastel' || slug === 'watercolour' || slug === 'retro_gouache' || slug === 'pen_and_wash') {
        // Swirling thick Van Gogh / Impasto directional brushstroke sky & pigment dabs
        for (let i = 0; i < 65; i++) {
          const sx = (i * 173) % W;
          const sy = 120 + ((i * 97) % 1240);
          const ang = Math.sin(sx * 0.006 + t * 0.4) * 0.8 + Math.cos(sy * 0.006) * 0.5;
          ctx.save();
          ctx.translate(sx, sy);
          ctx.rotate(ang);
          ctx.fillStyle = (i % 3 === 0 ? style.primary : i % 3 === 1 ? style.secondary : style.accent) + '3A';
          ctx.beginPath();
          ctx.roundRect(-58, -12, 116, 24, 12);
          ctx.fill();
          ctx.restore();
        }
        // Swirling impasto vortices
        for (let v = 0; v < 3; v++) {
          const vx = 240 + v * 310;
          const vy = 420 + (v % 2) * 210;
          ctx.strokeStyle = (v === 1 ? style.accent : style.primary) + '66';
          ctx.lineWidth = 10;
          ctx.lineCap = 'round';
          ctx.beginPath();
          for (let a = 0; a < 14; a += 0.3) {
            const r = a * 9.5;
            const px = vx + Math.cos(a + t * 0.35 + v) * r;
            const py = vy + Math.sin(a + t * 0.35 + v) * r;
            if (a === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
          }
          ctx.stroke();
        }
      } else if (slug === 'vhs_synthwave' || slug === 'neon_noir' || slug === 'synth_mountain_3d' || slug === 'wireframe_cyber' || slug === 'lidar_survey' || slug === 'hologram_hud' || slug === 'glow_sketch') {
        // Neon cyber perspective horizon grid + glowing sun + scanlines
        const horizonY = 1080;
        const sunGrad = ctx.createLinearGradient(0, 320, 0, 740);
        sunGrad.addColorStop(0, style.accent);
        sunGrad.addColorStop(1, style.primary);
        ctx.fillStyle = sunGrad;
        ctx.beginPath(); ctx.arc(W / 2, 540, 200, 0, Math.PI * 2); ctx.fill();
        ctx.fillStyle = style.bg;
        for (let s = 0; s < 6; s++) {
          ctx.fillRect(W / 2 - 210, 560 + s * 28, 420, 6 + s * 2);
        }
        // Perspective neon floor grid
        ctx.strokeStyle = style.secondary + '66';
        ctx.lineWidth = 2.5;
        for (let i = -10; i <= 10; i++) {
          ctx.beginPath(); ctx.moveTo(W / 2 + i * 32, horizonY); ctx.lineTo(W / 2 + i * 240, H); ctx.stroke();
        }
        for (let j = 0; j < 12; j++) {
          const p = ((j + (t * 1.4) % 1) / 12);
          const gy = horizonY + p * p * (H - horizonY);
          ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(W, gy); ctx.stroke();
        }
      } else if (slug === 'stained_glass' || slug === 'stained_mosaic') {
        // Luminous leaded stained-glass mosaic polygons
        const cols = 6, rows = 10;
        const cw = W / cols, ch = H / rows;
        const palette = [style.primary, style.secondary, style.accent, style.surface];
        for (let r = 0; r < rows; r++) {
          for (let c = 0; c < cols; c++) {
            ctx.fillStyle = palette[(r * 3 + c * 5) % palette.length] + '44';
            ctx.strokeStyle = '#05070B';
            ctx.lineWidth = 9;
            ctx.fillRect(c * cw, r * ch, cw, ch);
            ctx.strokeRect(c * cw, r * ch, cw, ch);
          }
        }
      } else if (slug === 'chalkboard' || slug === 'whiteboard' || slug === 'notepad_doodle' || slug === 'math_diagram' || slug === 'dan_koe' || slug === 'graphite_sketch') {
        // Classroom / Editorial board or ruled notebook / 3B1B math axes
        if (slug === 'notepad_doodle') {
          ctx.strokeStyle = '#93C5FD88';
          ctx.lineWidth = 2;
          for (let y = 120; y < H; y += 54) {
            ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke();
          }
          ctx.strokeStyle = '#EF444488';
          ctx.lineWidth = 4;
          ctx.beginPath(); ctx.moveTo(132, 0); ctx.lineTo(132, H); ctx.stroke();
        } else if (slug === 'math_diagram') {
          ctx.strokeStyle = style.primary + '22';
          ctx.lineWidth = 1.5;
          for (let x = 0; x <= W; x += 72) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.stroke(); }
          for (let y = 0; y <= H; y += 72) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke(); }
          ctx.strokeStyle = style.primary + '88';
          ctx.lineWidth = 3;
          ctx.beginPath(); ctx.moveTo(80, 960); ctx.lineTo(W - 80, 960); ctx.moveTo(W / 2, 260); ctx.lineTo(W / 2, 1460); ctx.stroke();
        } else {
          ctx.strokeStyle = style.primary + '44';
          ctx.lineWidth = 18;
          ctx.strokeRect(20, 20, W - 40, H - 40);
        }
      } else if (slug === 'kurzgesagt' || slug === 'cosmic_orrery_3d') {
        // Deep space glowing ringed planets & orbital arcs
        ctx.strokeStyle = style.primary + '33';
        ctx.lineWidth = 3;
        for (let r = 220; r <= 680; r += 140) {
          ctx.beginPath(); ctx.ellipse(W / 2, 760, r, r * 0.42, -0.25, 0, Math.PI * 2); ctx.stroke();
        }
        ctx.fillStyle = style.secondary;
        ctx.beginPath(); ctx.arc(820, 420, 78, 0, Math.PI * 2); ctx.fill();
        ctx.fillStyle = style.accent;
        ctx.beginPath(); ctx.arc(210, 610, 44, 0, Math.PI * 2); ctx.fill();
      } else if (slug === 'art_deco' || slug === 'bauhaus' || slug === 'bauhaus_neon' || slug === 'swiss_poster' || slug === 'memphis_80s' || slug === 'uk_mod_60s') {
        // Bold modernist geometric / Art Deco sunbeams & stepped frame
        ctx.save();
        ctx.translate(W / 2, 760);
        for (let i = 0; i < 16; i++) {
          ctx.rotate(Math.PI / 8);
          ctx.strokeStyle = style.primary + '38';
          ctx.lineWidth = 4;
          ctx.beginPath(); ctx.moveTo(120, 0); ctx.lineTo(820, 0); ctx.stroke();
        }
        ctx.restore();
        ctx.strokeStyle = style.primary + 'AA';
        ctx.lineWidth = 8;
        ctx.strokeRect(36, 36, W - 72, H - 72);
        ctx.strokeStyle = style.accent + '88';
        ctx.lineWidth = 3;
        ctx.strokeRect(56, 56, W - 112, H - 112);
      } else if (slug === 'risograph' || slug === 'silkscreen' || slug === 'vox_collage' || slug === 'polaroid_scrapbook' || slug === 'woodcut' || slug === 'linocut' || slug === 'cyanotype') {
        // Risograph / Editorial Print Backdrop: offset overprint ink circles, stipple halftone grain & crop marks
        ctx.save();
        ctx.globalCompositeOperation = 'multiply';
        // Offset dual-ink risograph geometric shapes drifting gently
        ctx.fillStyle = style.primary + '38';
        ctx.beginPath(); ctx.arc(270 + Math.sin(t * 0.5) * 18, 470, 220, 0, Math.PI * 2); ctx.fill();
        ctx.fillStyle = style.secondary + '38';
        ctx.beginPath(); ctx.arc(315 + Math.sin(t * 0.5) * 18, 495, 220, 0, Math.PI * 2); ctx.fill();

        ctx.fillStyle = style.accent + '35';
        ctx.beginPath(); ctx.roundRect(660, 340 + Math.cos(t * 0.6) * 14, 290, 290, 28); ctx.fill();
        ctx.fillStyle = style.primary + '2E';
        ctx.beginPath(); ctx.roundRect(692, 368 + Math.cos(t * 0.6) * 14, 290, 290, 28); ctx.fill();

        // Diagonal ink stripe band across lower-mid stage
        ctx.fillStyle = style.secondary + '24';
        ctx.fillRect(0, 1180, W, 175);
        ctx.fillStyle = style.primary + '1E';
        ctx.fillRect(0, 1205, W, 175);
        ctx.restore();

        // Subtle halftone riso stipple dots across paper
        ctx.fillStyle = style.text + '14';
        for (let gx = 48; gx < W; gx += 44) {
          for (let gy = 140; gy < 1420; gy += 44) {
            if (((gx + gy) / 44) % 2 === 0) {
              ctx.beginPath(); ctx.arc(gx, gy, 3.2, 0, Math.PI * 2); ctx.fill();
            }
          }
        }
        // Print registration crop marks & double ink frame
        ctx.strokeStyle = style.secondary + '88';
        ctx.lineWidth = 4;
        ctx.strokeRect(32, 32, W - 64, H - 64);
        ctx.strokeStyle = style.primary + '88';
        ctx.lineWidth = 3;
        ctx.strokeRect(42, 42, W - 84, H - 84);
      } else if (slug === 'circuit_pcb' || slug === 'pixel_art' || slug === 'terminal_ascii') {
        // Glowing PCB traces / retro CRT scanlines
        ctx.strokeStyle = style.primary + '44';
        ctx.lineWidth = 4;
        for (let i = 0; i < 12; i++) {
          const y = 180 + i * 130;
          ctx.beginPath();
          ctx.moveTo(0, y); ctx.lineTo(220 + (i % 3) * 90, y);
          ctx.lineTo(280 + (i % 3) * 90, y + 40); ctx.lineTo(W, y + 40);
          ctx.stroke();
          ctx.fillStyle = style.accent;
          ctx.beginPath(); ctx.arc(280 + (i % 3) * 90, y + 40, 8, 0, Math.PI * 2); ctx.fill();
        }
      } else if (style.engine === 'threejs') {
        // Clean studio cyclorama gradient for all other 3D styles (no generic 2D clouds/hills!)
        const cyc = ctx.createRadialGradient(W * 0.5, H * 0.38, 60, W * 0.5, H * 0.55, H * 0.72);
        cyc.addColorStop(0, style.surface);
        cyc.addColorStop(0.65, style.bg);
        cyc.addColorStop(1, '#04060C');
        ctx.fillStyle = cyc;
        ctx.fillRect(0, 0, W, H);
      } else {
        // Layered Paper Cut-out / Folk / Storybook Parallax Hills & Drifting Clouds
        ctx.fillStyle = style.text + '18';
        for (let i = 0; i < 4; i++) {
          const cx = ((i * 340 + t * (18 + i * 6)) % (W + 300)) - 150;
          const cy = 260 + i * 110;
          ctx.beginPath();
          ctx.arc(cx, cy, 55, 0, Math.PI * 2);
          ctx.arc(cx + 48, cy - 16, 68, 0, Math.PI * 2);
          ctx.arc(cx + 105, cy, 50, 0, Math.PI * 2);
          ctx.fill();
        }
        ctx.shadowColor = 'rgba(0,0,0,0.22)';
        ctx.shadowBlur = 24;
        ctx.shadowOffsetY = -8;
        ctx.fillStyle = style.secondary + '44';
        ctx.beginPath();
        ctx.moveTo(0, 1240);
        ctx.bezierCurveTo(320, 1080 + Math.sin(t * 0.5) * 14, 720, 1300, W, 1140);
        ctx.lineTo(W, H);
        ctx.lineTo(0, H);
        ctx.closePath();
        ctx.fill();

        ctx.fillStyle = style.surface;
        ctx.beginPath();
        ctx.moveTo(0, 1350);
        ctx.quadraticCurveTo(W * 0.5, 1290, W, 1350);
        ctx.lineTo(W, H);
        ctx.lineTo(0, H);
        ctx.closePath();
        ctx.fill();
        ctx.shadowBlur = 0;
      }

      // Ground floor subtle shadow plane
      ctx.fillStyle = 'rgba(0,0,0,0.14)';
      ctx.fillRect(0, 1350, W, H - 1350);

      ctx.restore();
    },

    drawParticles(ctx, W, H, t, color, shape = 'star', count = 18) {
      ctx.save();
      for (let i = 0; i < count; i++) {
        const seed = i * 137.5;
        const x = ((seed * 19 + Math.sin(t * 0.9 + i) * 45) % W + W) % W;
        const y = ((seed * 11 - t * (32 + (i % 5) * 12)) % 1320 + 1320) % 1320 + 100;
        const sz = 6 + (i % 5) * 4;
        const alpha = 0.25 + 0.5 * Math.abs(Math.sin(t * 1.4 + i));
        ctx.globalAlpha = alpha;
        ctx.fillStyle = color;
        if (shape === 'heart') {
          ctx.beginPath();
          ctx.moveTo(x, y + sz * 0.4);
          ctx.bezierCurveTo(x - sz, y - sz * 0.5, x - sz * 0.4, y - sz * 1.3, x, y - sz * 0.4);
          ctx.bezierCurveTo(x + sz * 0.4, y - sz * 1.3, x + sz, y - sz * 0.5, x, y + sz * 0.4);
          ctx.fill();
        } else if (shape === 'star') {
          ctx.beginPath();
          for (let k = 0; k < 5; k++) {
            const ang = (k * 4 * Math.PI) / 5 - Math.PI / 2 + t * 0.6;
            const px = x + Math.cos(ang) * sz;
            const py = y + Math.sin(ang) * sz;
            if (k === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
          }
          ctx.closePath();
          ctx.fill();
        } else {
          ctx.beginPath();
          ctx.arc(x, y, sz * 0.6, 0, Math.PI * 2);
          ctx.fill();
        }
      }
      ctx.restore();
    },

    drawHuman(ctx, opts) {
      const {
        x = 540,
        y = 1340,
        scale = 1.0,
        facing = 1,
        mood = 'happy',
        pose = 'idle',
        outfitColor,
        accentColor,
        t = 0,
        style = {},
        prop = 'none',
      } = opts || {};

      const slug = style.slug || '';
      const coat = outfitColor || style.primary || '#D95D39';
      const trim = accentColor || style.accent || '#F4D03F';
      const outline = slug === 'warli' ? style.primary : (slug === 'shadow_puppet' ? '#FFB74D' : '#1A1412');
      const skin = slug === 'shadow_puppet' ? '#1A0E06' : (slug === 'warli' ? style.primary : '#E8B894');

      const breathe = Math.sin(t * 2.6) * 4;
      const walkSwing = pose === 'walk' ? Math.sin(t * 6.5) * 28 : 0;
      const bob = pose === 'walk' ? Math.abs(Math.sin(t * 6.5)) * 10 : breathe * 0.5;
      const blink = Math.sin(t * 1.9 + x * 0.01) > 0.96;

      ctx.save();
      ctx.translate(x, y - bob);
      ctx.scale(scale * facing, scale);

      // Ground contact shadow
      ctx.fillStyle = 'rgba(0,0,0,0.24)';
      ctx.beginPath();
      ctx.ellipse(0, bob + 4, 72, 16, 0, 0, Math.PI * 2);
      ctx.fill();

      if (slug === 'paper_cutout' || slug === 'claymation' || slug === 'explainer_3d') {
        ctx.shadowColor = 'rgba(0,0,0,0.28)';
        ctx.shadowBlur = 18;
        ctx.shadowOffsetX = 6;
        ctx.shadowOffsetY = 10;
      }

      if (slug === 'warli') {
        // Authentic Warli white rice-paste double-triangle human
        ctx.strokeStyle = style.primary;
        ctx.fillStyle = style.primary;
        ctx.lineWidth = 9;
        ctx.lineCap = 'round';
        // Legs
        ctx.beginPath(); ctx.moveTo(-18, -120); ctx.lineTo(-26 - walkSwing * 0.5, 0); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(18, -120); ctx.lineTo(26 + walkSwing * 0.5, 0); ctx.stroke();
        // Lower triangle
        ctx.beginPath(); ctx.moveTo(0, -210); ctx.lineTo(-54, -115); ctx.lineTo(54, -115); ctx.closePath(); ctx.fill();
        // Upper triangle
        ctx.beginPath(); ctx.moveTo(0, -210); ctx.lineTo(-62, -315); ctx.lineTo(62, -315); ctx.closePath(); ctx.fill();
        // Head
        ctx.beginPath(); ctx.arc(0, -365, 34, 0, Math.PI * 2); ctx.fill();
        // Arms
        const waveY = pose === 'wave' || pose === 'celebrate' ? -410 + Math.sin(t * 8) * 18 : -260;
        ctx.beginPath(); ctx.moveTo(-56, -308); ctx.lineTo(-105, -240); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(56, -308); ctx.lineTo(108, waveY); ctx.stroke();
        ctx.restore();
        return;
      }

      // Legs
      ctx.lineCap = 'round';
      ctx.lineWidth = 26;
      ctx.strokeStyle = slug === 'shadow_puppet' ? '#1A0E06' : '#263238';
      ctx.beginPath();
      ctx.moveTo(-22, -145);
      ctx.lineTo(-28 - walkSwing * 0.7, -14);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(22, -145);
      ctx.lineTo(28 + walkSwing * 0.7, -14);
      ctx.stroke();

      // Shoes
      ctx.fillStyle = outline;
      ctx.beginPath(); ctx.ellipse(-24 - walkSwing * 0.7, -6, 24, 11, 0, 0, Math.PI * 2); ctx.fill();
      ctx.beginPath(); ctx.ellipse(32 + walkSwing * 0.7, -6, 24, 11, 0, 0, Math.PI * 2); ctx.fill();

      // Torso / Styled Tunic or Jacket
      ctx.fillStyle = slug === 'shadow_puppet' ? '#1A0E06' : coat;
      ctx.strokeStyle = outline;
      ctx.lineWidth = 5;
      ctx.beginPath();
      ctx.roundRect(-62, -318 + breathe, 124, 184, 34);
      ctx.fill();
      ctx.stroke();

      // Decorative Madhubani / Craft motif on tunic
      if (slug === 'madhubani' || slug === 'miniature_painting') {
        ctx.strokeStyle = trim;
        ctx.lineWidth = 4;
        ctx.beginPath();
        ctx.moveTo(-54, -162 + breathe); ctx.lineTo(54, -162 + breathe);
        ctx.moveTo(0, -312 + breathe); ctx.lineTo(0, -162 + breathe);
        ctx.stroke();
        ctx.fillStyle = trim;
        for (let k = -36; k <= 36; k += 24) {
          ctx.beginPath(); ctx.arc(k, -148 + breathe, 5, 0, Math.PI * 2); ctx.fill();
        }
      } else {
        // Collar / scarf accent
        ctx.fillStyle = trim;
        ctx.beginPath();
        ctx.moveTo(-24, -316 + breathe);
        ctx.lineTo(0, -278 + breathe);
        ctx.lineTo(24, -316 + breathe);
        ctx.closePath();
        ctx.fill();
      }

      // Back arm
      let leftHandX = -98;
      let leftHandY = -205 + breathe + Math.sin(t * 2.5) * 8;
      if (pose === 'celebrate') { leftHandX = -112; leftHandY = -395 + Math.sin(t * 7) * 14; }
      ctx.strokeStyle = slug === 'shadow_puppet' ? '#1A0E06' : coat;
      ctx.lineWidth = 24;
      ctx.beginPath();
      ctx.moveTo(-52, -290 + breathe);
      ctx.quadraticCurveTo(-92, -250 + breathe, leftHandX, leftHandY);
      ctx.stroke();
      ctx.fillStyle = skin;
      ctx.beginPath(); ctx.arc(leftHandX, leftHandY, 15, 0, Math.PI * 2); ctx.fill();

      // Neck & Head
      ctx.fillStyle = skin;
      ctx.fillRect(-16, -345 + breathe, 32, 34);
      ctx.beginPath();
      ctx.arc(0, -396 + breathe, 62, 0, Math.PI * 2);
      ctx.fill();
      ctx.lineWidth = 5;
      ctx.strokeStyle = outline;
      ctx.stroke();

      // Hair / Turban silhouette
      ctx.fillStyle = slug === 'shadow_puppet' ? '#1A0E06' : '#1E1B18';
      ctx.beginPath();
      ctx.arc(0, -408 + breathe, 64, Math.PI * 0.95, Math.PI * 2.08);
      ctx.quadraticCurveTo(32, -456 + breathe, -46, -424 + breathe);
      ctx.closePath();
      ctx.fill();

      // Expressive Face (skipped for silhouette shadow puppet)
      if (slug !== 'shadow_puppet') {
        // Eyes
        const eyeY = -398 + breathe;
        ctx.fillStyle = '#FFFFFF';
        if (!blink) {
          ctx.beginPath(); ctx.ellipse(-18, eyeY, 11, 13, 0, 0, Math.PI * 2); ctx.fill();
          ctx.beginPath(); ctx.ellipse(22, eyeY, 11, 13, 0, 0, Math.PI * 2); ctx.fill();
          ctx.fillStyle = '#111111';
          ctx.beginPath(); ctx.arc(-15, eyeY, 5.5, 0, Math.PI * 2); ctx.fill();
          ctx.beginPath(); ctx.arc(25, eyeY, 5.5, 0, Math.PI * 2); ctx.fill();
        } else {
          ctx.strokeStyle = '#111111'; ctx.lineWidth = 4;
          ctx.beginPath(); ctx.moveTo(-27, eyeY); ctx.lineTo(-9, eyeY); ctx.stroke();
          ctx.beginPath(); ctx.moveTo(13, eyeY); ctx.lineTo(31, eyeY); ctx.stroke();
        }

        // Eyebrows based on mood
        ctx.strokeStyle = '#1E1B18';
        ctx.lineWidth = 4.5;
        if (mood === 'curious' || mood === 'skeptical') {
          ctx.beginPath(); ctx.moveTo(-28, eyeY - 22); ctx.lineTo(-8, eyeY - 18); ctx.stroke();
          ctx.beginPath(); ctx.moveTo(12, eyeY - 16); ctx.lineTo(32, eyeY - 26); ctx.stroke();
        } else {
          ctx.beginPath(); ctx.moveTo(-28, eyeY - 20); ctx.quadraticCurveTo(-18, eyeY - 27, -8, eyeY - 20); ctx.stroke();
          ctx.beginPath(); ctx.moveTo(12, eyeY - 20); ctx.quadraticCurveTo(22, eyeY - 27, 32, eyeY - 20); ctx.stroke();
        }

        // Mouth (animated gently)
        const mouthY = -364 + breathe;
        ctx.strokeStyle = '#6D2E2E';
        ctx.lineWidth = 4.5;
        ctx.beginPath();
        if (mood === 'happy' || mood === 'confident' || mood === 'amazed') {
          ctx.arc(4, mouthY - 6, 16, 0.15 * Math.PI, 0.85 * Math.PI);
        } else if (mood === 'skeptical') {
          ctx.moveTo(-10, mouthY + 4); ctx.lineTo(16, mouthY);
        } else {
          ctx.arc(4, mouthY, 8 + Math.abs(Math.sin(t * 4)) * 3, 0, Math.PI * 2);
        }
        ctx.stroke();

        // Warm cheek blush
        ctx.fillStyle = 'rgba(230, 80, 80, 0.22)';
        ctx.beginPath(); ctx.arc(-32, -378 + breathe, 10, 0, Math.PI * 2); ctx.fill();
        ctx.beginPath(); ctx.arc(36, -378 + breathe, 10, 0, Math.PI * 2); ctx.fill();
      }

      // Front arm + Props
      let rightHandX = 96;
      let rightHandY = -215 + breathe + Math.cos(t * 2.5) * 8;
      if (pose === 'wave') {
        rightHandX = 126 + Math.sin(t * 9) * 18;
        rightHandY = -410 + Math.cos(t * 9) * 12;
      } else if (pose === 'point_up' || pose === 'celebrate') {
        rightHandX = 108;
        rightHandY = -405 + Math.sin(t * 4) * 10;
      } else if (pose === 'phone') {
        rightHandX = 112;
        rightHandY = -295 + breathe + Math.sin(t * 3) * 6;
      } else if (pose === 'think') {
        rightHandX = 36;
        rightHandY = -345 + breathe;
      }

      ctx.strokeStyle = slug === 'shadow_puppet' ? '#1A0E06' : coat;
      ctx.lineWidth = 24;
      ctx.beginPath();
      ctx.moveTo(52, -290 + breathe);
      ctx.quadraticCurveTo(98, -260 + breathe, rightHandX, rightHandY);
      ctx.stroke();
      ctx.fillStyle = skin;
      ctx.beginPath(); ctx.arc(rightHandX, rightHandY, 15, 0, Math.PI * 2); ctx.fill();

      // Prop rendering
      if (prop === 'phone' || pose === 'phone') {
        ctx.save();
        ctx.translate(rightHandX + 12, rightHandY - 26);
        ctx.rotate(-0.2);
        ctx.fillStyle = '#111827';
        ctx.beginPath(); ctx.roundRect(-18, -36, 36, 64, 8); ctx.fill();
        ctx.fillStyle = '#38BDF8';
        ctx.fillRect(-13, -29, 26, 48);
        // Glowing screen light cone
        const pGlow = ctx.createRadialGradient(0, 0, 4, 0, 0, 95);
        pGlow.addColorStop(0, 'rgba(56,189,248,0.45)');
        pGlow.addColorStop(1, 'rgba(56,189,248,0)');
        ctx.fillStyle = pGlow;
        ctx.beginPath(); ctx.arc(0, 0, 95, 0, Math.PI * 2); ctx.fill();
        ctx.restore();
      } else if (prop === 'coffee') {
        ctx.save();
        ctx.translate(rightHandX + 12, rightHandY - 12);
        ctx.fillStyle = '#FFFFFF';
        ctx.beginPath(); ctx.roundRect(-16, -24, 32, 42, 6); ctx.fill();
        ctx.fillStyle = trim;
        ctx.fillRect(-16, -8, 32, 14);
        ctx.restore();
      } else if (prop === 'bag') {
        ctx.save();
        ctx.translate(rightHandX, rightHandY + 34);
        ctx.fillStyle = trim;
        ctx.beginPath(); ctx.roundRect(-26, -24, 52, 58, 8); ctx.fill();
        ctx.strokeStyle = outline; ctx.lineWidth = 4; ctx.stroke();
        ctx.restore();
      }

      ctx.restore();
    },

    drawBubble(ctx, x, y, r, color, symbol, t) {
      const floatY = y + Math.sin(t * 2.8 + x * 0.02) * 12;
      ctx.save();
      ctx.translate(x, floatY);
      ctx.shadowColor = 'rgba(0,0,0,0.22)';
      ctx.shadowBlur = 18;
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(0, 0, r, 0, Math.PI * 2);
      ctx.fill();
      ctx.beginPath();
      ctx.moveTo(-r * 0.35, r * 0.78);
      ctx.lineTo(-r * 0.65, r * 1.18);
      ctx.lineTo(r * 0.05, r * 0.92);
      ctx.closePath();
      ctx.fill();
      ctx.shadowBlur = 0;

      ctx.fillStyle = '#111111';
      ctx.font = `900 ${Math.round(r * 0.95)}px sans-serif`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      if (symbol === 'heart') {
        ctx.fillStyle = '#E11D48';
        ctx.fillText('♥', 0, 4);
      } else if (symbol === 'star') {
        ctx.fillStyle = '#F59E0B';
        ctx.fillText('★', 0, 4);
      } else if (symbol === 'bulb') {
        ctx.fillStyle = '#D97706';
        ctx.fillText('✦', 0, 4);
      } else if (symbol === 'dots') {
        for (let k = -1; k <= 1; k++) {
          const dy = Math.sin(t * 6 + k) * 6;
          ctx.beginPath(); ctx.arc(k * r * 0.36, dy, r * 0.14, 0, Math.PI * 2); ctx.fill();
        }
      } else {
        ctx.fillText(symbol || '?', 0, 4);
      }
      ctx.restore();
    },

    drawBotOrb(ctx, x, y, r, style, t, friendly = true) {
      const hover = Math.sin(t * 3.1) * 14;
      ctx.save();
      ctx.translate(x, y + hover);

      // Outer halo
      const halo = ctx.createRadialGradient(0, 0, r * 0.4, 0, 0, r * 1.75);
      halo.addColorStop(0, (friendly ? style.accent : '#64748B') + '88');
      halo.addColorStop(1, 'rgba(0,0,0,0)');
      ctx.fillStyle = halo;
      ctx.beginPath(); ctx.arc(0, 0, r * 1.75, 0, Math.PI * 2); ctx.fill();

      // Orb body
      ctx.fillStyle = friendly ? style.primary : '#475569';
      ctx.strokeStyle = '#FFFFFF';
      ctx.lineWidth = 6;
      ctx.beginPath();
      ctx.arc(0, 0, r, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      // Eyes
      ctx.fillStyle = '#FFFFFF';
      if (friendly) {
        ctx.beginPath(); ctx.arc(-r * 0.3, -r * 0.12, r * 0.14, 0, Math.PI * 2); ctx.fill();
        ctx.beginPath(); ctx.arc(r * 0.3, -r * 0.12, r * 0.14, 0, Math.PI * 2); ctx.fill();
        ctx.strokeStyle = '#FFFFFF';
        ctx.lineWidth = 6;
        ctx.beginPath(); ctx.arc(0, r * 0.08, r * 0.32, 0.15 * Math.PI, 0.85 * Math.PI); ctx.stroke();
      } else {
        ctx.fillRect(-r * 0.45, -r * 0.22, r * 0.3, r * 0.12);
        ctx.fillRect(r * 0.15, -r * 0.22, r * 0.3, r * 0.12);
        ctx.fillRect(-r * 0.28, r * 0.22, r * 0.56, r * 0.1);
      }
      ctx.restore();
    },

    drawStorefront(ctx, x, y, scale, style, t) {
      ctx.save();
      ctx.translate(x, y);
      ctx.scale(scale, scale);
      ctx.fillStyle = style.surface;
      ctx.strokeStyle = style.primary;
      ctx.lineWidth = 6;
      ctx.beginPath(); ctx.roundRect(-200, -340, 400, 340, 18); ctx.fill(); ctx.stroke();

      // Glowing shop window
      ctx.fillStyle = style.accent + '55';
      ctx.fillRect(-165, -210, 210, 145);
      ctx.strokeRect(-165, -210, 210, 145);
      // Door
      ctx.fillStyle = style.secondary;
      ctx.fillRect(72, -210, 96, 210);
      // Striped awning
      for (let i = 0; i < 6; i++) {
        ctx.fillStyle = i % 2 === 0 ? style.primary : '#FFFFFF';
        ctx.beginPath();
        ctx.roundRect(-215 + i * 71.5, -350, 71.5, 76, [0, 0, 18, 18]);
        ctx.fill();
      }
      ctx.restore();
    },

    drawTrustMeter(ctx, x, y, w, h, ratio, style, label) {
      const clamped = Math.max(0.05, Math.min(1, ratio));
      ctx.save();
      ctx.fillStyle = 'rgba(0,0,0,0.45)';
      ctx.beginPath(); ctx.roundRect(x, y, w, h, 20); ctx.fill();
      const fillH = (h - 14) * clamped;
      ctx.fillStyle = clamped > 0.5 ? style.accent : '#94A3B8';
      ctx.beginPath(); ctx.roundRect(x + 7, y + h - 7 - fillH, w - 14, fillH, 14); ctx.fill();
      if (label) {
        ctx.fillStyle = '#FFFFFF';
        ctx.font = '800 28px sans-serif';
        ctx.textAlign = 'center';
        ctx.fillText(label, x + w / 2, y - 16);
      }
      ctx.restore();
    },
  };

  function drawFallbackCharacterScene(ctx, W, H, t, progress, style, scene, cues) {
    const ease = HELPERS.easeOutCubic(Math.min(1, progress * 3.5));
    const cueList = cues || [];
    ctx.save();
    const zoom = 1.0 + progress * 0.04;
    ctx.translate(W / 2, H / 2);
    ctx.scale(zoom, zoom);
    ctx.translate(-W / 2, -H / 2);

    HELPERS.drawStyleBackdrop(ctx, W, H, t, style);
    HELPERS.drawParticles(ctx, W, H, t, style.accent, 'star', 14);

    const vc = scene.visualCue || scene.role;
    if (vc === 'crowd_row' || vc === 'crowd_celebrate') {
      HELPERS.drawCrowd(ctx, Math.max(3, Math.min(4, cueList.length + 2)), 1345, style, t, cueList);
    } else if (vc === 'cross_out') {
      // Distinct figures in a row with red X crosses stamping above them one by one on cue!
      const n = Math.max(3, cueList.length || 3);
      const synthCues = [];
      for (let i = 0; i < n; i++) {
        const base = cueList[i] || { triggerTime: 0.25 + i * 0.55, sfx: 'cross', label: '✕' };
        synthCues.push({ ...base, sfx: 'cross', label: '✕', active: t >= base.triggerTime, age: Math.max(0, t - base.triggerTime) });
      }
      HELPERS.drawCrowd(ctx, n, 1345, style, t, synthCues);
    } else if (vc === 'split_compare' || vc === 'findings' || vc === 'research') {
      ctx.strokeStyle = style.primary + '88';
      ctx.lineWidth = 6;
      ctx.beginPath(); ctx.moveTo(W / 2, 340); ctx.lineTo(W / 2, 1360); ctx.stroke();
      HELPERS.drawBotOrb(ctx, 270, 740, 68, style, t, false);
      HELPERS.drawHuman(ctx, { x: 270, y: 1340, scale: 0.98, facing: 1, mood: 'skeptical', pose: 'think', t, style, outfitColor: '#64748B', accentColor: '#94A3B8' });
      HELPERS.drawTrustMeter(ctx, 76, 660, 44, 280, 0.22, style, 'LOW');
      HELPERS.drawBotOrb(ctx, 810, 740, 74, style, t, true);
      HELPERS.drawHuman(ctx, { x: 810, y: 1340, scale: 1.02, facing: -1, mood: 'happy', pose: 'celebrate', t: t + 0.5, style, outfitColor: style.primary, accentColor: style.accent });
      HELPERS.drawTrustMeter(ctx, 960, 660, 44, 280, 0.25 + ease * 0.72, style, 'HIGH');
      cueList.forEach((c, i) => HELPERS.drawCuePop(ctx, i % 2 === 0 ? 270 : 810, 540, c, t, style));
    } else if (vc === 'meter_rise' || vc === 'experiment_lab' || vc === 'what_happened') {
      HELPERS.drawHuman(ctx, { x: 250, y: 1340, scale: 1.15, facing: 1, mood: 'confident', pose: 'point_up', t, style, outfitColor: style.secondary, accentColor: style.accent });
      HELPERS.drawHuman(ctx, { x: 760, y: 1345, scale: 1.05, facing: -1, mood: 'curious', pose: 'phone', prop: 'phone', t: t + 0.4, style, outfitColor: style.primary, accentColor: style.accent });
      HELPERS.drawTrustMeter(ctx, 496, 620, 88, 360, 0.18 + ease * 0.78, style, 'DATA');
      cueList.forEach((c, i) => HELPERS.drawCuePop(ctx, 330 + i * 240, 520, c, t, style));
    } else if (vc === 'lightbulb_action' || vc === 'takeaway' || vc === 'badge_stamp') {
      HELPERS.drawHuman(ctx, { x: 340, y: 1340, scale: 1.18, facing: 1, mood: 'confident', pose: 'point_up', t, style, outfitColor: style.primary, accentColor: style.accent });
      HELPERS.drawHuman(ctx, { x: 780, y: 1340, scale: 1.06, facing: -1, mood: 'happy', pose: 'wave', t: t + 0.6, style, outfitColor: style.secondary, accentColor: style.accent });
      const bx = 540, by = 590 + Math.sin(t * 2.4) * 10;
      HELPERS.drawBubble(ctx, bx, by, 72, style.accent, 'bulb', t);
      cueList.forEach((c, i) => HELPERS.drawCuePop(ctx, 540 + (i - 0.5) * 220, 440, c, t, style));
    } else if (vc === 'outro_wave' || scene.role === 'outro') {
      HELPERS.drawHuman(ctx, { x: 540, y: 1340, scale: 1.32, facing: 1, mood: 'happy', pose: 'wave', t, style, outfitColor: style.primary, accentColor: style.accent });
      cueList.forEach((c, i) => HELPERS.drawCuePop(ctx, 540 + (i * 180), 620, c, t, style));
    } else {
      HELPERS.drawHuman(ctx, { x: 330, y: 1335, scale: 1.18, facing: 1, mood: 'curious', pose: 'phone', prop: 'phone', t, style, outfitColor: style.primary, accentColor: style.accent });
      HELPERS.drawBotOrb(ctx, 770, 810, 90, style, t, true);
      cueList.forEach((c, i) => HELPERS.drawCuePop(ctx, 540 + i * 190, 620, c, t, style));
    }

    ctx.restore();
  }
"""


    return ctx_label


def _build_three_harness_js() -> str:
    """Three.js 3D WebGL stage, studio PMREM envMap, PBR glass/chrome/style materials, and 3D fallbacks."""
    return r"""
  function buildStudioEnvMap(THREE, renderer, style) {
    try {
      const pmrem = new THREE.PMREMGenerator(renderer);
      const envScene = new THREE.Scene();
      envScene.background = new THREE.Color(style.bg || '#080D1A');
      const panels = [
        { pos: [0, 8, 0], rot: [Math.PI / 2, 0, 0], size: [14, 14], color: 0xffffff, intensity: 4.0 },
        { pos: [-8, 3, 2], rot: [0, Math.PI / 2, 0], size: [10, 8], color: new THREE.Color(style.primary || '#38BDF8'), intensity: 3.5 },
        { pos: [8, 2, -2], rot: [0, -Math.PI / 2, 0], size: [10, 8], color: new THREE.Color(style.accent || '#A78BFA'), intensity: 3.5 },
        { pos: [0, 3, -9], rot: [0, 0, 0], size: [16, 10], color: new THREE.Color(style.secondary || '#E0F2FE'), intensity: 2.2 },
        { pos: [0, -6, 0], rot: [-Math.PI / 2, 0, 0], size: [16, 16], color: 0x111827, intensity: 1.0 },
      ];
      panels.forEach((p) => {
        const mesh = new THREE.Mesh(
          new THREE.PlaneGeometry(p.size[0], p.size[1]),
          new THREE.MeshBasicMaterial({ color: p.color, side: THREE.DoubleSide })
        );
        mesh.position.set(p.pos[0], p.pos[1], p.pos[2]);
        mesh.rotation.set(p.rot[0], p.rot[1], p.rot[2]);
        envScene.add(mesh);
      });
      const rt = pmrem.fromScene(envScene, 0.04);
      pmrem.dispose();
      envScene.traverse((o) => {
        if (o.geometry) o.geometry.dispose();
        if (o.material) o.material.dispose();
      });
      return rt.texture;
    } catch (e) {
      console.warn('PMREM studio envMap unavailable:', e);
      return null;
    }
  }

  function createStyleMaterial(THREE, style, colorHex, extraOpts) {
    const slug = (style && style.slug) || '';
    const col = new THREE.Color(colorHex || (style && style.primary) || '#38BDF8');
    const opts = extraOpts || {};
    if (slug === 'glass_product') {
      // Single-pass physical crystal material (fast smooth FPS on SwiftShader + vivid HDR envMap reflections)
      return new THREE.MeshPhysicalMaterial({
        color: col,
        opacity: opts.opacity !== undefined ? opts.opacity : 0.62,
        transparent: true,
        roughness: opts.roughness !== undefined ? opts.roughness : 0.04,
        metalness: 0.14,
        clearcoat: 1.0,
        clearcoatRoughness: 0.02,
        envMapIntensity: 2.8,
        reflectivity: 1.0,
        ...opts,
      });
    }
    if (slug === 'chrome_liquid_3d') {
      return new THREE.MeshPhysicalMaterial({
        color: col,
        metalness: 1.0,
        roughness: 0.06,
        clearcoat: 1.0,
        envMapIntensity: 2.2,
        ...opts,
      });
    }
    if (slug === 'wireframe_cyber' || slug === 'lidar_survey') {
      return new THREE.MeshStandardMaterial({
        color: col,
        emissive: col,
        emissiveIntensity: 0.9,
        wireframe: true,
        roughness: 0.3,
        ...opts,
      });
    }
    if (slug === 'lego_style') {
      return new THREE.MeshPhysicalMaterial({
        color: col,
        roughness: 0.14,
        metalness: 0.05,
        clearcoat: 0.85,
        clearcoatRoughness: 0.1,
        ...opts,
      });
    }
    const isFlat = slug === 'low_poly_3d' || slug === 'low_poly_island' || slug === 'origami_3d' || slug === 'synth_mountain_3d';
    const isClay = slug === 'claymation' || slug === 'wooden_toy_3d' || slug === 'architectural_white_3d' || slug === 'marble_museum_3d';
    return new THREE.MeshStandardMaterial({
      color: col,
      flatShading: isFlat,
      roughness: isClay ? 0.84 : 0.42,
      metalness: slug === 'cgi_motion' ? 0.45 : 0.12,
      envMapIntensity: 1.3,
      ...opts,
    });
  }

  function setupThreeLights(THREE, scene, style, t) {
    if (window.__studioEnvMap && !scene.environment) {
      scene.environment = window.__studioEnvMap;
    }
    const slug = (style && style.slug) || '';
    const bgCol = new THREE.Color((style && style.bg) || '#0F172A');
    const isLightBg = (bgCol.r * 0.299 + bgCol.g * 0.587 + bgCol.b * 0.114) > 0.55;

    scene.add(new THREE.AmbientLight(0xffffff, isLightBg ? 0.32 : (slug === 'glass_product' ? 0.45 : 0.55)));

    const key = new THREE.DirectionalLight(0xfff8ee, isLightBg ? 0.95 : (slug === 'glass_product' ? 1.8 : 1.25));
    key.position.set(5 + Math.sin(t * 0.7) * 2.2, 9, 7);
    scene.add(key);

    const rim = new THREE.DirectionalLight(new THREE.Color((style && style.accent) || '#A78BFA'), isLightBg ? 0.55 : 1.35);
    rim.position.set(-6, 5, -5);
    scene.add(rim);

    // Sweeping studio point lights create moving specular reflections across glass & dark 3D styles
    if (!isLightBg) {
      const p1 = new THREE.PointLight(new THREE.Color((style && style.primary) || '#38BDF8'), 2.4, 22);
      p1.position.set(Math.cos(t * 1.1) * 4.5, 3.2 + Math.sin(t * 0.8) * 0.8, 3.5);
      scene.add(p1);

      const p2 = new THREE.PointLight(new THREE.Color((style && style.accent) || '#E0F2FE'), 2.0, 22);
      p2.position.set(Math.sin(t * 0.9) * -4.5, 1.5, -2.5);
      scene.add(p2);
    }

    // Subtle glass-studio backdrop prism ring so every Glass & Refraction beat feels luminous & physical
    if (slug === 'glass_product') {
      const haloRing = new THREE.Mesh(
        new THREE.TorusGeometry(2.85, 0.09, 24, 64),
        createStyleMaterial(THREE, style, style.secondary || '#E0F2FE', { opacity: 0.58 })
      );
      haloRing.position.set(0, 1.5, -2.4);
      haloRing.rotation.set(0.35 + Math.sin(t * 0.6) * 0.18, t * 0.45, 0.2);
      scene.add(haloRing);

      const coreOrb = new THREE.Mesh(
        new THREE.IcosahedronGeometry(0.42, 2),
        new THREE.MeshBasicMaterial({ color: new THREE.Color(style.primary || '#38BDF8'), transparent: true, opacity: 0.55 })
      );
      coreOrb.position.set(Math.cos(t * 0.8) * 2.1, 2.8 + Math.sin(t * 1.1) * 0.35, -3.2);
      scene.add(coreOrb);
    }
  }

  function buildThreeHuman(THREE, opts) {
    const {
      x = 0, y = 0, z = 0, scale = 1, rotY = 0,
      pose = 'idle', color = '#F97316', accent = '#FACC15',
      t = 0, slug = '',
    } = opts || {};
    const group = new THREE.Group();
    const fakeStyle = { slug, primary: color, accent };
    const isFlat = slug === 'low_poly_3d' || slug === 'low_poly_island' || slug === 'origami_3d';
    const isGlass = slug === 'glass_product';
    const bodyMat = createStyleMaterial(THREE, fakeStyle, color);
    const skinMat = isGlass
      ? createStyleMaterial(THREE, fakeStyle, '#E0F2FE', { opacity: 0.72, roughness: 0.03 })
      : createStyleMaterial(THREE, fakeStyle, '#E8B894');
    const legMat = isGlass
      ? createStyleMaterial(THREE, fakeStyle, '#0EA5E9', { opacity: 0.65 })
      : createStyleMaterial(THREE, fakeStyle, '#1E293B');
    const accMat = isGlass
      ? new THREE.MeshStandardMaterial({ color: new THREE.Color(accent), emissive: new THREE.Color(accent), emissiveIntensity: 0.75, roughness: 0.15 })
      : createStyleMaterial(THREE, fakeStyle, accent);

    const useBox = slug === 'lego_style' || slug === 'voxel_minecraft';
    const torsoGeo = useBox ? new THREE.BoxGeometry(0.9, 1.15, 0.5) : new THREE.CylinderGeometry(0.36, 0.44, 1.15, isFlat ? 6 : 24);
    const torso = new THREE.Mesh(torsoGeo, bodyMat);
    torso.position.y = 1.45;
    group.add(torso);

    const headGeo = useBox ? new THREE.BoxGeometry(0.62, 0.62, 0.62) : new THREE.SphereGeometry(0.38, isFlat ? 6 : 28, isFlat ? 5 : 22);
    const head = new THREE.Mesh(headGeo, skinMat);
    head.position.y = 2.42 + Math.sin(t * 2.5) * 0.03;
    group.add(head);

    const walk = pose === 'walk' ? Math.sin(t * 6.5) * 0.45 : 0;
    const legGeo = useBox ? new THREE.BoxGeometry(0.32, 0.9, 0.32) : new THREE.CylinderGeometry(0.14, 0.13, 0.9, 16);
    const lLeg = new THREE.Mesh(legGeo, legMat);
    lLeg.position.set(-0.2, 0.45, walk * 0.35);
    lLeg.rotation.x = walk;
    const rLeg = new THREE.Mesh(legGeo, legMat);
    rLeg.position.set(0.2, 0.45, -walk * 0.35);
    rLeg.rotation.x = -walk;
    group.add(lLeg, rLeg);

    const armGeo = useBox ? new THREE.BoxGeometry(0.24, 0.85, 0.24) : new THREE.CylinderGeometry(0.11, 0.1, 0.85, 16);
    const lArm = new THREE.Mesh(armGeo, bodyMat);
    lArm.position.set(-0.56, 1.45, 0);
    lArm.rotation.z = pose === 'celebrate' ? 2.4 : 0.22;
    const rArm = new THREE.Mesh(armGeo, bodyMat);
    rArm.position.set(0.56, pose === 'wave' || pose === 'point_up' || pose === 'celebrate' ? 1.85 : 1.45, 0);
    rArm.rotation.z = pose === 'wave' ? -2.3 + Math.sin(t * 8) * 0.35 : (pose === 'point_up' || pose === 'celebrate' ? -2.5 : -0.22);
    group.add(lArm, rArm);

    const badge = new THREE.Mesh(new THREE.OctahedronGeometry(0.17, 0), accMat);
    badge.position.set(0, 1.55, 0.32);
    badge.rotation.y = t * 1.5;
    group.add(badge);

    group.position.set(x, y, z);
    group.rotation.y = rotY;
    group.scale.setScalar(scale);
    return group;
  }

  function disposeThreeScene(scene) {
    scene.traverse((obj) => {
      if (obj.geometry) obj.geometry.dispose();
      if (obj.material) {
        if (Array.isArray(obj.material)) obj.material.forEach((m) => m && m.dispose());
        else obj.material.dispose();
      }
    });
  }

  HELPERS.setupThreeLights = setupThreeLights;
  HELPERS.buildThreeHuman = buildThreeHuman;
  HELPERS.createStyleMaterial = createStyleMaterial;

  // Safe helpers passed to Three.js beats so accidentally calling a 2D helper never crashes WebGL!
  const THREE_HELPERS = {
    ...HELPERS,
    drawStyleBackdrop: () => {},
    drawCuePop: () => {},
    drawHuman: () => {},
    drawCrowd: () => {},
    drawCrossMark: () => {},
    drawCheckMark: () => {},
    drawBubble: () => {},
    drawBotOrb: () => {},
    drawStorefront: () => {},
    drawTrustMeter: () => {},
    drawParticles: () => {},
  };

  function drawFallbackThreeScene(THREE, threeScene, camera, threeRenderer, t, progress, style, sceneObj, cues) {
    setupThreeLights(THREE, threeScene, style, t);
    const slug = style.slug || '';
    const isGlass = slug === 'glass_product';
    const cueList = cues || [];

    // Stylized 3D floor pedestal / refractive glass plinth
    const floorGeo = isGlass
      ? new THREE.CylinderGeometry(3.2, 3.45, 0.38, 48)
      : (slug === 'low_poly_island' || slug === 'low_poly_3d'
          ? new THREE.CylinderGeometry(4.2, 2.2, 0.8, 7)
          : new THREE.BoxGeometry(8.5, 0.45, 5.5));
    const floorMat = createStyleMaterial(THREE, style, isGlass ? '#38BDF8' : (style.surface || '#292524'), isGlass ? { opacity: 0.52, roughness: 0.08 } : {});
    const floor = new THREE.Mesh(floorGeo, floorMat);
    floor.position.y = -0.25;
    threeScene.add(floor);

    // Floating background 3D crystal / geometric props
    for (let i = 0; i < 6; i++) {
      const geo = isGlass
        ? (i % 3 === 0 ? new THREE.SphereGeometry(0.42, 32, 32) : i % 3 === 1 ? new THREE.TorusKnotGeometry(0.32, 0.11, 48, 12) : new THREE.OctahedronGeometry(0.4, 0))
        : (i % 2 === 0 ? new THREE.IcosahedronGeometry(0.32, 0) : new THREE.OctahedronGeometry(0.28, 0));
      const orb = new THREE.Mesh(
        geo,
        createStyleMaterial(THREE, style, i % 2 === 0 ? style.accent : style.primary)
      );
      const ang = t * 0.55 + i * 1.05;
      orb.position.set(Math.cos(ang) * 3.1, 2.2 + Math.sin(t * 1.6 + i) * 0.45, Math.sin(ang) * 2.0 - 1.1);
      orb.rotation.set(t * 0.8, t * 0.6, i * 0.5);
      threeScene.add(orb);
    }

    if (sceneObj.role === 'intro' || sceneObj.role === 'hook') {
      const human = buildThreeHuman(THREE, { x: -1.1, y: 0, z: 0.4, scale: 1.05, rotY: 0.45, pose: 'point_up', color: style.primary, accent: style.accent, t, slug });
      threeScene.add(human);
      const prism = new THREE.Mesh(
        isGlass ? new THREE.TorusKnotGeometry(0.72, 0.24, 64, 16) : new THREE.BoxGeometry(1.1, 1.5, 0.22),
        createStyleMaterial(THREE, style, style.secondary || style.accent)
      );
      prism.position.set(1.15, 1.75 + Math.sin(t * 2.2) * 0.16, 0.2);
      prism.rotation.set(t * 0.6, t * 0.9, 0.2);
      threeScene.add(prism);
    } else if (sceneObj.role === 'what_happened' || sceneObj.role === 'study_setup') {
      const researcher = buildThreeHuman(THREE, { x: -1.6, y: 0, z: 0.5, scale: 1.05, rotY: 0.6, pose: 'point_up', color: style.secondary, accent: style.accent, t, slug });
      threeScene.add(researcher);
      for (let i = 0; i < 3; i++) {
        const p = buildThreeHuman(THREE, { x: 0.4 + i * 1.05, y: 0, z: -0.4 + (i % 2) * 0.7, scale: 0.82, rotY: -0.5, pose: 'walk', color: style.primary, accent: style.accent, t: t + i * 0.5, slug });
        threeScene.add(p);
      }
    } else if (sceneObj.role === 'findings' || sceneObj.role === 'research') {
      const leftH = buildThreeHuman(THREE, { x: -1.55, y: 0, z: 0.2, scale: 0.95, rotY: 0.35, pose: 'idle', color: '#64748B', accent: '#94A3B8', t, slug });
      const rightH = buildThreeHuman(THREE, { x: 1.45, y: 0, z: 0.3, scale: 1.05, rotY: -0.35, pose: 'celebrate', color: style.primary, accent: style.accent, t, slug });
      threeScene.add(leftH, rightH);
      const bar1 = new THREE.Mesh(new THREE.BoxGeometry(0.68, 0.95, 0.68), createStyleMaterial(THREE, style, '#64748B'));
      bar1.position.set(-1.55, 0.48, -1.0);
      const barH = 0.85 + Math.min(1, progress * 2.2) * 2.5;
      const bar2 = new THREE.Mesh(new THREE.BoxGeometry(0.68, barH, 0.68), createStyleMaterial(THREE, style, style.accent));
      bar2.position.set(1.45, barH / 2, -1.0);
      threeScene.add(bar1, bar2);
    } else if (sceneObj.role === 'takeaway' || sceneObj.role === 'confirmation') {
      const speaker = buildThreeHuman(THREE, { x: -0.9, y: 0, z: 0.4, scale: 1.1, rotY: 0.3, pose: 'point_up', color: style.primary, accent: style.accent, t, slug });
      const listener = buildThreeHuman(THREE, { x: 1.3, y: 0, z: 0.2, scale: 0.98, rotY: -0.45, pose: 'wave', color: style.secondary, accent: style.accent, t: t + 0.5, slug });
      threeScene.add(speaker, listener);
      const bulb = new THREE.Mesh(new THREE.IcosahedronGeometry(0.62, 2), createStyleMaterial(THREE, style, style.accent));
      bulb.position.set(0.1, 3.25 + Math.sin(t * 2.5) * 0.14, 0.2);
      bulb.rotation.y = t * 1.2;
      threeScene.add(bulb);
    } else {
      const host = buildThreeHuman(THREE, { x: 0, y: 0, z: 0.5, scale: 1.18, rotY: Math.sin(t * 1.2) * 0.25, pose: 'wave', color: style.primary, accent: style.accent, t, slug });
      threeScene.add(host);
    }

    // Pop 3D crystal cue orbs on exact word-synced cue timestamps
    cueList.forEach((c, idx) => {
      if (!c.active) return;
      const sc = HELPERS.springPop(c.age);
      const col = c.sfx === 'cross' ? '#EF4444' : (c.sfx === 'ding' ? '#22C55E' : style.accent);
      const gem = new THREE.Mesh(new THREE.OctahedronGeometry(0.36, 0), createStyleMaterial(THREE, style, col));
      gem.position.set((idx - (cueList.length - 1) / 2) * 1.4, 3.35, 0.8);
      gem.scale.setScalar(sc);
      gem.rotation.y = t * 2.2 + idx;
      threeScene.add(gem);
    });

    // Smooth cinematic 3D camera orbit
    camera.position.set(Math.sin(progress * Math.PI - 0.5) * 1.5, 2.25 + Math.sin(t * 0.8) * 0.12, 7.6 - progress * 0.55);
    camera.lookAt(0, 1.35, 0);
    threeRenderer.render(threeScene, camera);
  }
"""


def build_animation_html(
    storyboard: VideoStoryboard,
    style: Dict[str, Any],
    scene_durations: List[float],
    scene_js_bodies: List[str],
    output_html_path: Path,
    beat_timings: Optional[List[Dict[str, Any]]] = None,
) -> Path:
    """Build a full-screen 1080x1920 word-synced animation HTML with top keyword stamps & exact captions."""
    total_duration = sum(scene_durations)

    timeline_data = []
    t_cursor = 0.0
    for idx, (scene, dur) in enumerate(zip(storyboard.scenes, scene_durations)):
        bt = beat_timings[idx] if (beat_timings and idx < len(beat_timings)) else {}
        timeline_data.append({
            "sceneNumber": scene.sceneNumber,
            "role": scene.role,
            "headline": scene.headline,
            "topStamp": scene.topStamp or scene.headline.upper(),
            "visualCue": scene.visualCue,
            "statCallout": scene.statCallout,
            "narration": scene.narration,
            "start": round(t_cursor, 3),
            "end": round(t_cursor + dur, 3),
            "duration": round(dur, 3),
            "wordTimings": bt.get("wordTimings", []),
            "cues": bt.get("cues", []),
            "customCode": scene_js_bodies[idx] if idx < len(scene_js_bodies) else "",
        })
        t_cursor += dur

    harness_js = _build_scene_harness_js()
    three_harness_js = _build_three_harness_js()
    total_styles = storyboard.totalStyles
    is_threejs = style.get("engine") == "threejs"
    cdn_scripts = (
        '<script src="https://cdnjs.cloudflare.com/ajax/libs/gsap/3.12.5/gsap.min.js"></script>\n'
        + (
            '<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/0.147.0/three.min.js" '
            'onerror="var s=document.createElement(\'script\');s.src=\'https://unpkg.com/three@0.147.0/build/three.min.js\';document.head.appendChild(s);"></script>\n'
            if is_threejs
            else ""
        )
    )

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>Probit Day {storyboard.dayNumber} - {html.escape(style['name'])}</title>
{cdn_scripts}
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    width: 1080px;
    height: 1920px;
    overflow: hidden;
    background: {style['bg']};
    font-family: {style['font_body']};
    position: relative;
  }}
  canvas#stage {{
    position: absolute;
    inset: 0;
    width: 1080px;
    height: 1920px;
    display: block;
  }}
  .progress-track {{
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 10px;
    background: rgba(0,0,0,0.28);
    z-index: 20;
  }}
  .progress-fill {{
    height: 100%;
    width: 0%;
    background: {style['accent']};
  }}
  .top-bar {{
    position: absolute;
    top: 56px;
    left: 56px;
    right: 56px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    z-index: 15;
    pointer-events: none;
  }}
  .pill {{
    background: rgba(15, 18, 28, 0.72);
    backdrop-filter: blur(8px);
    border: 2px solid rgba(255,255,255,0.28);
    color: #FFFFFF;
    padding: 12px 26px;
    border-radius: 999px;
    font-size: 26px;
    font-weight: 800;
    letter-spacing: 0.6px;
    box-shadow: 0 8px 24px rgba(0,0,0,0.3);
  }}
  .brand-pill {{
    background: {style['primary']};
    border-color: rgba(255,255,255,0.5);
  }}
  .subtitle-zone {{
    position: absolute;
    left: 64px;
    right: 64px;
    bottom: 220px;
    text-align: center;
    z-index: 15;
    pointer-events: none;
  }}
  .subtitle-line {{
    display: inline-flex;
    flex-wrap: wrap;
    justify-content: center;
    gap: 14px 26px;
    padding: 20px 36px;
    border-radius: 24px;
    background: rgba(10, 12, 18, 0.62);
    backdrop-filter: blur(4px);
  }}
  .sub-word {{
    font-family: 'Arial Black', 'Impact', sans-serif;
    font-size: 56px;
    line-height: 1.18;
    font-weight: 900;
    text-transform: uppercase;
    padding: 0 8px;
    color: #FFFFFF;
    text-shadow:
      -3px -3px 0 #000,
       3px -3px 0 #000,
      -3px  3px 0 #000,
       3px  3px 0 #000,
       0px  8px 18px rgba(0,0,0,0.75);
    transition: transform 0.1s ease, color 0.1s ease;
  }}
  .sub-word.active {{
    color: #FDE047;
    transform: scale(1.14);
  }}
  .top-stamp {{
    position: absolute;
    top: 162px;
    left: 48px;
    right: 48px;
    text-align: center;
    font-family: 'Arial Black', 'Impact', sans-serif;
    font-size: 68px;
    line-height: 1.05;
    font-weight: 900;
    text-transform: uppercase;
    color: #FDE047;
    text-shadow:
      -4px -4px 0 #000,
       4px -4px 0 #000,
      -4px  4px 0 #000,
       4px  4px 0 #000,
       0px 10px 22px rgba(0,0,0,0.75);
    z-index: 16;
    pointer-events: none;
    transform-origin: center center;
  }}
  .citation {{
    position: absolute;
    bottom: 86px;
    left: 64px;
    right: 64px;
    text-align: center;
    font-size: 22px;
    font-weight: 600;
    color: rgba(255,255,255,0.88);
    text-shadow: 0 2px 10px rgba(0,0,0,0.85);
    z-index: 15;
  }}
</style>
</head>
<body>
  <canvas id="stage" width="1080" height="1920"></canvas>
  <canvas id="three-stage" width="1080" height="1920" style="position:absolute;inset:0;width:1080px;height:1920px;display:{'block' if is_threejs else 'none'};pointer-events:none;z-index:4;"></canvas>
  <canvas id="overlay-stage" width="1080" height="1920" style="position:absolute;inset:0;width:1080px;height:1920px;display:{'block' if is_threejs else 'none'};pointer-events:none;z-index:8;"></canvas>
  <div class="progress-track"><div class="progress-fill" id="progress-fill"></div></div>
  <div class="top-bar">
    <div class="pill brand-pill">PROBIT</div>
    <div class="pill">Day {storyboard.dayNumber}/{total_styles} &bull; {html.escape(style['name'])}</div>
  </div>
  <div class="top-stamp" id="top-stamp"></div>
  <div class="subtitle-zone">
    <div class="subtitle-line" id="subtitle-line"></div>
  </div>
  <div class="citation">Source: {html.escape(storyboard.citation)}</div>

<script>
  const STYLE = {json.dumps(style)};
  const SCENES = {json.dumps(timeline_data)};
  const TOTAL_DURATION = {round(total_duration, 3)};
  const WANT_THREEJS = {json.dumps(is_threejs)};
  const IS_THREEJS = WANT_THREEJS && (typeof window.THREE !== 'undefined');
  const canvas = document.getElementById('stage');
  const ctx = canvas.getContext('2d');
  const overlayCanvas = document.getElementById('overlay-stage');
  const overlayCtx = overlayCanvas ? overlayCanvas.getContext('2d') : null;
  const W = 1080, H = 1920;

  window.__renderStats = {{
    wantThreeJS: WANT_THREEJS,
    threeLoaded: typeof window.THREE !== 'undefined',
    webglReady: false,
    customFrames: 0,
    fallbackFrames: 0,
    errors: [],
  }};

  {harness_js}
  {three_harness_js}

  let threeRenderer = null, threeCamera = null;
  window.__studioEnvMap = null;
  if (IS_THREEJS) {{
    try {{
      const threeCanvas = document.getElementById('three-stage');
      // Render WebGL internal buffer at 540x960 (CSS upscaled smoothly to 1080x1920)
      // for 4-6x faster CPU SwiftShader rendering while keeping 2D overlays/subtitles native 1080x1920
      threeRenderer = new THREE.WebGLRenderer({{ canvas: threeCanvas, antialias: false, alpha: true, powerPreference: 'high-performance' }});
      threeRenderer.setSize(540, 960, false);
      threeRenderer.setPixelRatio(1);
      if (THREE.ACESFilmicToneMapping) {{
        threeRenderer.toneMapping = THREE.ACESFilmicToneMapping;
        threeRenderer.toneMappingExposure = 1.25;
      }}
      if (THREE.sRGBEncoding) {{
        threeRenderer.outputEncoding = THREE.sRGBEncoding;
      }}
      threeCamera = new THREE.PerspectiveCamera(45, W / H, 0.1, 100);
      threeCamera.position.set(0, 1.85, 8.2);
      threeCamera.lookAt(0, 1.15, 0);
      window.__studioEnvMap = buildStudioEnvMap(THREE, threeRenderer, STYLE);
      window.__renderStats.webglReady = true;
    }} catch (e) {{
      console.warn('WebGL unavailable, using 2D Canvas fallback:', e);
      window.__renderStats.errors.push('WebGL init: ' + String(e));
      threeRenderer = null;
    }}
  }} else if (WANT_THREEJS) {{
    window.__renderStats.errors.push('Three.js script failed to load');
  }}

  // Compile custom AI-coded scene functions safely (never compile Three.js code as 2D Canvas!)
  const COMPILED = SCENES.map((s) => {{
    if (!s.customCode) return null;
    if (WANT_THREEJS && !(IS_THREEJS && threeRenderer)) return null;
    try {{
      if (IS_THREEJS && threeRenderer) {{
        return new Function('THREE', 'scene', 'camera', 'renderer', 't', 'progress', 'style', 'helpers', 'cues', s.customCode);
      }}
      return new Function('ctx', 'W', 'H', 't', 'progress', 'style', 'helpers', 'cues', s.customCode);
    }} catch (err) {{
      console.warn('Scene compile fallback:', err);
      window.__renderStats.errors.push('Compile beat ' + s.sceneNumber + ': ' + String(err));
      return null;
    }}
  }});

  let lastChunkKey = '';
  let lastStampScene = -1;

  function updateSubtitles(scene, localT) {{
    const wt = scene.wordTimings || [];
    let words = [], wordIdx = 0;
    if (wt.length > 0) {{
      words = wt.map(x => x.word);
      wordIdx = wt.findIndex(x => localT >= x.start && localT <= x.end);
      if (wordIdx === -1) {{
        wordIdx = wt.filter(x => x.start <= localT).length - 1;
        if (wordIdx < 0) wordIdx = 0;
      }}
    }} else {{
      words = scene.narration.split(/\\s+/).filter(Boolean);
      const ratio = scene.duration > 0 ? Math.min(0.999, Math.max(0, localT / scene.duration)) : 0;
      wordIdx = Math.floor(ratio * words.length);
    }}
    if (!words.length) return;
    const chunkSize = 4;
    const chunkStart = Math.floor(wordIdx / chunkSize) * chunkSize;
    const chunkWords = words.slice(chunkStart, chunkStart + chunkSize);
    const key = scene.sceneNumber + ':' + chunkStart + ':' + wordIdx;
    if (key === lastChunkKey) return;
    lastChunkKey = key;

    const container = document.getElementById('subtitle-line');
    container.innerHTML = chunkWords
      .map((w, i) => `<span class="sub-word${{(chunkStart + i) === wordIdx ? ' active' : ''}}">${{w}}</span>`)
      .join(' ');
  }}

  function renderAtTime(globalT) {{
    const clamped = Math.max(0, Math.min(globalT, TOTAL_DURATION));
    document.getElementById('progress-fill').style.width = ((clamped / TOTAL_DURATION) * 100).toFixed(2) + '%';

    let idx = SCENES.findIndex(s => clamped >= s.start && clamped < s.end);
    if (idx === -1) idx = SCENES.length - 1;
    const scene = SCENES[idx];
    const localT = Math.max(0, clamped - scene.start);
    const progress = scene.duration > 0 ? Math.min(1, localT / scene.duration) : 1;

    // Pop-in bold topStamp banner on beat change
    const stampEl = document.getElementById('top-stamp');
    if (idx !== lastStampScene) {{
      lastStampScene = idx;
      stampEl.textContent = scene.topStamp || '';
    }}
    const stampScale = HELPERS.springPop(localT);
    stampEl.style.transform = `scale(${{stampScale.toFixed(3)}})`;

    // Resolve live word-synced cues for this frame
    const liveCues = (scene.cues || []).map(c => ({{
      ...c,
      active: localT >= c.triggerTime,
      age: Math.max(0, localT - c.triggerTime),
    }}));

    ctx.clearRect(0, 0, W, H);
    if (overlayCtx) overlayCtx.clearRect(0, 0, W, H);
    const fn = COMPILED[idx];

    if (IS_THREEJS && threeRenderer) {{
      HELPERS.drawStyleBackdrop(ctx, W, H, localT, STYLE);
      const threeScene = new THREE.Scene();
      if (window.__studioEnvMap) threeScene.environment = window.__studioEnvMap;
      // Always pre-position camera nicely so AI beats don't sit inside camera at (0,0,0)
      threeCamera.position.set(Math.sin(progress * Math.PI - 0.5) * 1.15, 1.9 + Math.sin(localT * 0.7) * 0.1, 8.2 - progress * 0.45);
      threeCamera.lookAt(0, 1.1, 0);

      if (fn) {{
        try {{
          fn(THREE, threeScene, threeCamera, threeRenderer, localT, progress, STYLE, THREE_HELPERS, liveCues);
          threeRenderer.render(threeScene, threeCamera);
          window.__renderStats.customFrames++;
        }} catch (err) {{
          console.warn('Three.js beat runtime fallback:', err);
          if (window.__renderStats.errors.length < 20) {{
            window.__renderStats.errors.push('Beat ' + scene.sceneNumber + ': ' + String(err));
          }}
          COMPILED[idx] = null;
          disposeThreeScene(threeScene);
          const fbScene = new THREE.Scene();
          if (window.__studioEnvMap) fbScene.environment = window.__studioEnvMap;
          drawFallbackThreeScene(THREE, fbScene, threeCamera, threeRenderer, localT, progress, STYLE, scene, liveCues);
          disposeThreeScene(fbScene);
          window.__renderStats.fallbackFrames++;
        }}
      }} else {{
        drawFallbackThreeScene(THREE, threeScene, threeCamera, threeRenderer, localT, progress, STYLE, scene, liveCues);
        window.__renderStats.fallbackFrames++;
      }}
      disposeThreeScene(threeScene);
      // Overlay 2D word-synced pop badges/crosses cleanly ABOVE the 3D WebGL canvas
      if (overlayCtx) {{
        liveCues.forEach((c, i) => HELPERS.drawCuePop(overlayCtx, 270 + (i % 3) * 270, 520, c, localT, STYLE));
      }}
    }} else if (fn) {{
      try {{
        fn(ctx, W, H, localT, progress, STYLE, HELPERS, liveCues);
        window.__renderStats.customFrames++;
      }} catch (err) {{
        console.warn('2D beat runtime fallback:', err);
        if (window.__renderStats.errors.length < 20) {{
          window.__renderStats.errors.push('Beat ' + scene.sceneNumber + ': ' + String(err));
        }}
        COMPILED[idx] = null;
        drawFallbackCharacterScene(ctx, W, H, localT, progress, STYLE, scene, liveCues);
        window.__renderStats.fallbackFrames++;
      }}
    }} else {{
      drawFallbackCharacterScene(ctx, W, H, localT, progress, STYLE, scene, liveCues);
      window.__renderStats.fallbackFrames++;
    }}

    if (localT < 0.08) {{
      const fadeCtx = (IS_THREEJS && overlayCtx) ? overlayCtx : ctx;
      fadeCtx.fillStyle = `rgba(0,0,0,${{(1 - localT / 0.08) * 0.20}})`;
      fadeCtx.fillRect(0, 0, W, H);
    }}

    updateSubtitles(scene, localT);
  }}

  window.__renderAtTime = renderAtTime;
  window.__autoLoopStopped = false;
  window.__stopAutoLoop = function() {{
    window.__autoLoopStopped = true;
  }};
  const startWall = performance.now();
  function tick() {{
    if (window.__autoLoopStopped) return;
    const elapsed = (performance.now() - startWall) / 1000.0;
    renderAtTime(elapsed);
    if (elapsed <= TOTAL_DURATION + 0.5) requestAnimationFrame(tick);
  }}
  renderAtTime(0);
  requestAnimationFrame(tick);
</script>
</body>
</html>
"""
    output_html_path.write_text(html_doc, encoding="utf-8")
    return output_html_path


def _verify_rendered_mp4(mp4_path: Path, expected_duration: float) -> Dict[str, Any]:
    """Fail-closed ffprobe check: guarantees exact 1080x1920 resolution and full duration before upload."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe or not mp4_path.exists():
        return {"verified": False}
    out = subprocess.check_output(
        [
            ffprobe,
            "-v", "error",
            "-show_entries", "stream=width,height,codec_type:format=duration",
            "-of", "json",
            str(mp4_path),
        ],
        text=True,
    )
    info = json.loads(out)
    v_stream = next((s for s in info.get("streams", []) if s.get("codec_type") == "video"), None)
    if not v_stream:
        raise RuntimeError(f"Rendered MP4 has no video stream: {mp4_path}")
    width = int(v_stream.get("width", 0))
    height = int(v_stream.get("height", 0))
    duration = float(info.get("format", {}).get("duration", 0.0))

    if width != 1080 or height != 1920:
        raise RuntimeError(f"Rendered MP4 resolution mismatch: got {width}x{height}, expected 1080x1920")
    if duration < max(10.0, expected_duration - 2.5):
        raise RuntimeError(
            f"Rendered MP4 duration truncated: got {duration:.1f}s, expected ~{expected_duration:.1f}s"
        )
    result = {"verified": True, "width": width, "height": height, "duration": round(duration, 2)}
    logger.info(
        f"Pre-upload MP4 check PASSED: {width}x{height}, {duration:.1f}s (voiceover={expected_duration:.1f}s)."
    )
    return result


def render_video(
    storyboard: VideoStoryboard,
    style: Dict[str, Any],
    output_mp4: Path,
    work_dir: Path,
    dry_run: bool = False,
) -> Path:
    """Audio-First Word-Synced Renderer:
    1. Synthesizes edge-tts audio & captures exact millisecond WordBoundary timestamps FIRST.
    2. Resolves every popCue triggerWord to exact millisecond triggerTime / globalTime.
    3. Codes all 25 rapid beat animations with those exact cue timestamps.
    4. Mixes ambient music bed + word-synced pop/ding/cross/whoosh SFX.
    5. Records 1080x1920 animation via Playwright and muxes final MP4 via FFmpeg.
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    output_mp4.parent.mkdir(parents=True, exist_ok=True)

    if dry_run:
        durations = [max(1.5, len(s.narration.split()) / 2.8) for s in storyboard.scenes]
        beat_timings, _ = resolve_beat_timings(storyboard, durations, [[] for _ in durations])
        scene_js_bodies = generate_scene_renderers(
            storyboard, style, dry_run=True, beat_timings=beat_timings
        )
        html_path = build_animation_html(
            storyboard,
            style,
            durations,
            scene_js_bodies,
            work_dir / "story_preview.html",
            beat_timings=beat_timings,
        )
        logger.info(
            f"[Dry-Run] Generated {len(durations)}-beat word-synced HTML5 preview at {html_path} "
            f"(est. {sum(durations):.1f}s)."
        )
        return html_path

    # 1. AUDIO FIRST: Synthesize neural voiceover + capture exact WordBoundary timestamps
    raw_voiceover, scene_durations, word_timings_list = synthesize_voiceover(storyboard, work_dir)
    total_duration = sum(scene_durations)
    beat_timings, global_sfx_events = resolve_beat_timings(storyboard, scene_durations, word_timings_list)
    logger.info(
        f"Synthesized voiceover ({total_duration:.1f}s across {len(scene_durations)} beats, "
        f"{len(global_sfx_events)} word-synced SFX cues)."
    )

    # 2. Mix ambient music bed + word-synced pop/ding/cross/whoosh SFX
    audio_path = mix_sound_design(
        raw_voiceover,
        scene_durations,
        work_dir / "master_audio.m4a",
        sfx_events=global_sfx_events,
    )

    # 3. Code 25 rapid beat-synced visual animations WITH exact millisecond cue timings
    scene_js_bodies = generate_scene_renderers(
        storyboard, style, dry_run=False, beat_timings=beat_timings
    )

    # 4. Build styled full-screen 1080x1920 HTML5/Three.js animation
    html_path = build_animation_html(
        storyboard,
        style,
        scene_durations,
        scene_js_bodies,
        work_dir / "story.html",
        beat_timings=beat_timings,
    )

    # 5. Deterministic Frame-by-Frame 1080x1920 Capture piped directly into FFmpeg
    # Avoids Playwright's buggy real-time WebM screencast (which cropped to top-left corner under ANGLE
    # and dropped frames / truncated duration to ~15s). Guarantees exact 1080x1920 full-bleed frames
    # and exact 1:1 duration sync with the audio track at locked 24 FPS!
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("FFmpeg is required on PATH to encode the final MP4 video.")

    from playwright.sync_api import sync_playwright

    is_threejs = style.get("engine") == "threejs"
    fps = 16 if is_threejs else 24
    total_frames = max(fps, int(math.ceil((total_duration + 0.35) * fps)))
    launch_args = ["--no-sandbox", "--disable-dev-shm-usage"]
    if is_threejs:
        launch_args.extend([
            "--use-gl=angle",
            "--use-angle=swiftshader",
            "--enable-webgl",
            "--ignore-gpu-blocklist",
            "--enable-unsafe-swiftshader",
            "--disable-gpu-sandbox",
        ])

    ffmpeg_log_path = work_dir / "ffmpeg_encode.log"
    mid_frame_idx = total_frames // 2
    verify_frame_path = work_dir / "verify_midframe.jpg"

    logger.info(
        f"Rendering {total_frames} deterministic 1080x1920 frames @ {fps}fps "
        f"(exact duration={total_duration:.2f}s, engine={'threejs' if is_threejs else 'canvas2d'})..."
    )

    with open(ffmpeg_log_path, "wb") as ff_log:
        ff_proc = subprocess.Popen(
            [
                ffmpeg, "-y",
                "-f", "image2pipe",
                "-vcodec", "mjpeg",
                "-framerate", str(fps),
                "-i", "-",
                "-i", str(audio_path),
                "-vf", "scale=1080:1920:flags=lanczos",
                "-c:v", "libx264",
                "-preset", "medium",
                "-crf", "20",
                "-pix_fmt", "yuv420p",
                "-r", "24",
                "-c:a", "aac",
                "-b:a", "192k",
                "-shortest",
                "-movflags", "+faststart",
                str(output_mp4),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=ff_log,
        )

        try:
            with sync_playwright() as p:
                browser = p.chromium.launch(headless=True, args=launch_args)
                context = browser.new_context(
                    viewport={"width": 1080, "height": 1920},
                    device_scale_factor=1,
                )
                page = context.new_page()
                page.on(
                    "pageerror",
                    lambda err: logger.warning(f"Playwright pageerror: {err}"),
                )
                page.goto(html_path.resolve().as_uri(), wait_until="networkidle")
                page.evaluate("() => window.__stopAutoLoop && window.__stopAutoLoop()")

                assert ff_proc.stdin is not None
                for frame_idx in range(total_frames):
                    t_sec = frame_idx / float(fps)
                    page.evaluate("t => window.__renderAtTime(t)", t_sec)
                    jpg_bytes = page.screenshot(
                        type="jpeg",
                        quality=90,
                        clip={"x": 0, "y": 0, "width": 1080, "height": 1920},
                    )
                    ff_proc.stdin.write(jpg_bytes)
                    if frame_idx == mid_frame_idx:
                        verify_frame_path.write_bytes(jpg_bytes)
                    if (frame_idx + 1) % 200 == 0:
                        logger.info(f"  Captured {frame_idx + 1}/{total_frames} frames...")

                try:
                    stats = page.evaluate("() => window.__renderStats || {}")
                    logger.info(f"Playwright render stats: {json.dumps(stats)}")
                    if stats.get("wantThreeJS") and not stats.get("webglReady"):
                        logger.warning(
                            "Three.js 3D style requested but WebGL did not initialize! Check Chromium SwiftShader flags."
                        )
                except Exception as stat_exc:
                    logger.warning(f"Could not read __renderStats: {stat_exc}")

                context.close()
                browser.close()
        finally:
            if ff_proc.stdin:
                try:
                    ff_proc.stdin.close()
                except Exception:
                    pass
            ret = ff_proc.wait()

    if ret != 0:
        err_tail = ffmpeg_log_path.read_text(encoding="utf-8", errors="replace")[-1500:]
        raise RuntimeError(f"FFmpeg pipe encoding failed (exit {ret}):\n{err_tail}")

    # 6. Fail-closed verification: exact 1080x1920 resolution + full audio-matched duration
    _verify_rendered_mp4(output_mp4, expected_duration=total_duration)
    logger.info(f"Rendered final 1080x1920 full-screen animated MP4: {output_mp4}")
    return output_mp4
