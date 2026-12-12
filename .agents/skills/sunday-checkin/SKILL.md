---
name: sunday-checkin
description: Run Probit's Day-6 (Saturday) Sunday Wildcard Trend check-in, present all ranked unconventional ideas collected across Substack, Quora, Exploding Topics, AnswerThePublic, Google Trends, Reddit & comments, and greenlight the user's chosen idea for Sunday's video.
---

# Probit Sunday Wildcard Check-In & Greenlight Skill

## Step 1: When the User Says "checking in"
Run:
```powershell
python -m tools.trend_scout.checkin --json
```
This reads Firestore `app_config/sunday_candidates` and `trend_ideas` for the current ISO week, automatically ranks all ideas collected throughout the week using `gemini-4-hydrogen` if new ideas arrived, and returns the Top 8 ranked unconventional picks.

Present every pick cleanly numbered `#1` through `#8` with:
- Title
- Source & exact popularity/engagement signal
- Unconventional angle / 60-second video pitch
- Source link

Then ask the user which `#` to **greenlight** for Sunday's video.

## Step 2: When the User Greenlights an Idea
Run:
```powershell
python -m tools.trend_scout.greenlight --pick <NUMBER> --json
```
Add `--trigger-now` if today is already Sunday IST or if the user asks to generate & upload it immediately.
Otherwise, Sunday's automated 09:30 AM IST run (`daily_video_pipeline.yml`) will automatically pick up `app_config/sunday_greenlight`, generate the 25-beat cue-synced video with human figures + props, upload it, and mark it `published: true`.
