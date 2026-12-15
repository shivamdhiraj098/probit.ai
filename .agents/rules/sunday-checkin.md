---
trigger: always_on
description: Probit Sunday Wildcard Trend Video check-in & greenlight protocol plus non-negotiable video standards.
---

# Probit Autonomous Video & Sunday Check-In Rules

1. **When the user says `checking in` (or `checcking in`, `check in`, `sunday ideas`)**:
   - Immediately run `python -m tools.trend_scout.checkin --json` in the workspace.
   - Present ALL ranked new & unconventional ideas collected throughout the week from Substack, Quora, Exploding Topics, AnswerThePublic, Google Trends, Reddit, and viral comments in a clean numbered list (`#1`..`#8`), showing for each:
     - **Source** (`Reddit`, `Substack`, `Quora`, `Exploding Topics`, `AnswerThePublic`, `Google Trends`, `Comments`)
     - **Title** & **Why It's Popular** (real engagement/traffic proof)
     - **Unconventional Video Angle / Pitch**
   - Ask the user which idea number they want to **greenlight** for Sunday's video (and whether to schedule it for Sunday 09:30 AM IST or generate immediately).

2. **When the user greenlights an idea (e.g. `greenlight #3`, `go with 2`, `pick #1`)**:
   - Run `python -m tools.trend_scout.greenlight --pick <N> --json` (adding `--trigger-now` if today is already Sunday IST or the user asks to generate it right away).
   - Confirm the chosen idea is locked into Firestore `app_config/sunday_greenlight` for Sunday's automated video run.

3. **Sunday Trend Topic Niche (Strict Focus)**:
   - Every scouted/ranked Sunday idea MUST focus on **Video Direction, Reelography** (exact video/reel structures, cuts, camera angles & scripts for predetermined vibes: **funny**, **motivational**, **sales/buy**, **likes/comments/virality**), **Content Strategy**, **Advertisements & Campaigns**, **Filmography**, **Storytelling**, **Creativity**, and **Unconventional Ideas**.

4. **Non-Negotiable Video Standards (Never Break)**:
   - Monday–Saturday = Research paper summary videos; **Sunday = User-greenlit Trend Idea video** (never post a research paper on Sunday).
   - Every single video (Mon–Sun) MUST maintain: **25 Rapid Visual Beats**, **1-Take Continuous TTS Voiceover** snapped onto exact word timestamps, **Write-Whole-Then-Slice** (~130-word conversational script written first, then sliced into 25 beats), **50% Format A (Everyday Moment) / 50% Format B (A/B Quiz)** per week on Mon–Sat, **Mandatory Concrete Real-World Example** (zero academic jargon), **Study Credit Mid-Story** (after hook, never sentence 1), **Cue-Synced AI Animation Coding**, and **mandatory human figures + concrete story elements in every beat**, rendered full-bleed `1080×1920` via deterministic frame capture.
