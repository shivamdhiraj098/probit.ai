# Probit — Daily Marketing Research & Autonomous 60s Video Engine

Probit turns peer-reviewed marketing research papers into daily bite-sized insights and **100% autonomously** produces and publishes a 60-second animated vertical video every morning to **YouTube Shorts**, **Instagram Reels**, and **LinkedIn**—running on **$0/month** infrastructure via GitHub Actions.

---

## Autonomous Pipeline Architecture

```text
Weekly Research Refresh (Mondays, GitHub Actions)
  └─ Fetches & verifies peer-reviewed marketing papers → Firebase Firestore
        │
        ▼
Daily Concept Rotation (Daily 05:43 AM IST, GitHub Actions)
  └─ Picks 1 fresh paper for `today` & retires yesterday's DOI
        │
        ▼  (auto-triggered via workflow_run)
Daily 60s Video & Social Pipeline (GitHub Actions)
  ├─ 1. Audio-first narration (Edge-TTS) with millisecond WordBoundary timestamps
  ├─ 2. 12–16 micro-beat storyboard + word-synced SFX (`pop`, `ding`, `cross`, `whoosh`)
  ├─ 3. Procedural HTML5 animation (100 rotating styles: Canvas 2D, Three.js 3D, GSAP)
  ├─ 4. 1080×1920 headless recording (Playwright) + audio mixing (FFmpeg)
  └─ 5. Auto-publish → YouTube Shorts + Make.com Webhook (Instagram Reels & LinkedIn)
```

---

## Key Features

- **100 Rotating Visual Styles:** 80 Canvas 2D + 20 Three.js WebGL 3D styles with GSAP choreography, rotating daily.
- **Word-Synced Micro-Beats:** Narration is synthesized first; visual beats and sound effects snap to exact word timestamps.
- **Zero-Cost Automation:** Powered by GitHub Actions, Firebase Firestore (free tier), Edge-TTS, Gemini Flash, and Make.com.
- **Self-Healing & Idempotent:** Off-peak cron scheduling, `workflow_run` chaining, and same-day Firestore idempotency.

---

## Tech Stack

- **Mobile / Web App:** Flutter, Firebase Firestore
- **Video & AI Engine:** Python, Gemini Flash, Edge-TTS, Playwright, Three.js, Canvas 2D, GSAP, FFmpeg
- **Automation & Publishing:** GitHub Actions, YouTube Data API v3, Make.com (Instagram Reels & LinkedIn)

---

## Repository Structure

```text
lib/                          # Flutter app (daily concept reader)
tools/research_ingestion/     # Weekly paper fetcher & Firestore sync
tools/video_pipeline/         # Audio-first 60s video generator & publishers
.github/workflows/            # Autonomous weekly & daily GitHub Actions
```
