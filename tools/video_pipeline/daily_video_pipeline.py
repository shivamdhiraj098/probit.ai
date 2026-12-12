"""Daily Automated 60-Second Story Video Pipeline for Probit.

Flow:
1. Reads Today's active concept from Firestore (`app_config/today` -> `concepts/{id}`).
2. Reads `currentStyleIndex` (0..30) from `app_config/video_pipeline` so each day uses
   the next animation style from the 31-style sequence without repeating.
3. Generates a 60-second storyboard (curiosity hook + punchy intro + pop-culture example
   + research proof + actionable takeaway + "Follow for more videos like this.").
4. Renders the 1080x1920 vertical MP4 video (neural voiceover + styled HTML5 animation + FFmpeg).
5. Publishes automatically to YouTube Shorts and Instagram Reels (when credentials are set).
6. Advances `currentStyleIndex` in Firestore for tomorrow's style.
"""

import argparse
from datetime import datetime, timedelta, timezone
import json
import logging
import os
from pathlib import Path
import sys
from typing import Any, Dict, Optional

from tools.research_ingestion.config import load_env
from tools.research_ingestion.storage import IngestionStorage
from tools.video_pipeline.publishers.instagram import publish_to_instagram_reels
from tools.video_pipeline.publishers.make_webhook import publish_to_make_webhook
from tools.video_pipeline.publishers.video_host import upload_video_for_social
from tools.video_pipeline.publishers.youtube import publish_to_youtube_shorts
from tools.video_pipeline.renderer import render_video
from tools.video_pipeline.script_generator import generate_storyboard, generate_trend_storyboard
from tools.video_pipeline.styles import ANIMATION_STYLES, get_style_by_index

logger = logging.getLogger("probit.video.daily")
load_env()
IST = timezone(timedelta(hours=5, minutes=30))


def _get_video_pipeline_state(storage: IngestionStorage) -> Dict[str, Any]:
    if storage.dry_run:
        return dict(storage.app_config_cache.get("video_pipeline", {"currentStyleIndex": 0}))
    try:
        doc = storage.db.collection("app_config").document("video_pipeline").get()
        if doc.exists:
            return doc.to_dict() or {"currentStyleIndex": 0}
        return {"currentStyleIndex": 0}
    except Exception as exc:
        logger.warning(f"Could not read app_config/video_pipeline: {exc}")
        return {"currentStyleIndex": 0}


def _advance_video_pipeline_state(
    storage: IngestionStorage,
    next_index: int,
    last_concept_id: str,
    last_style_name: str,
    run_date: str,
) -> None:
    payload = {
        "currentStyleIndex": next_index % len(ANIMATION_STYLES),
        "lastConceptId": last_concept_id,
        "lastStyleName": last_style_name,
        "lastRunDate": run_date,
        "updatedAt": datetime.now(timezone.utc).isoformat(),
    }
    if storage.dry_run:
        storage.app_config_cache["video_pipeline"] = payload
        return
    storage.db.collection("app_config").document("video_pipeline").set(payload, merge=True)


def _get_sunday_greenlight(storage: IngestionStorage) -> Optional[Dict[str, Any]]:
    if storage.dry_run:
        return {
            "ideaId": "trend_dry_run_sample",
            "sundayDate": datetime.now(IST).strftime("%Y-%m-%d"),
            "published": False,
            "idea": {
                "id": "trend_dry_run_sample",
                "title": "Why Anti-Marketing Campaigns Are Outperforming Polished Ads",
                "source": "reddit",
                "subSource": "r/marketing",
                "whyPopular": "1.8k upvotes & 340 comments this week on r/marketing",
                "unconventionalAngle": "Brands deliberately looking imperfect trigger higher authenticity trust than slick studio ads.",
                "summary": "Marketers on Reddit compared polished studio ads with raw, self-aware anti-marketing posts and noticed audiences engaged far more with unscripted honesty.",
                "takeaway": "Drop over-polished corporate scripts and test one honest, behind-the-scenes hook this week.",
                "keyFacts": ["Raw human stories outperformed corporate templates in community polls."],
            },
        }
    doc = storage.db.collection("app_config").document("sunday_greenlight").get()
    if not doc.exists:
        return None
    return doc.to_dict() or None


def run_daily_video_pipeline(
    dry_run: bool = False,
    style_index_override: Optional[int] = None,
    output_dir: str = "output/videos",
    skip_publish: bool = False,
    force: bool = False,
    content_mode: str = "auto",
) -> Dict[str, Any]:
    """Execute the daily 60-second video generation and publishing pipeline.

    - Mon-Sat (`content_mode='auto'` or `'research'`): Research Paper summary video.
    - Sunday (`content_mode='auto'` on Sunday IST, or `'sunday_trend'`): User-greenlit
      Sunday Wildcard Trend Video (never posts a research paper on Sunday!).
    """
    now = datetime.now(timezone.utc)
    now_ist = datetime.now(IST)
    date_slug = now.strftime("%Y-%m-%d")
    is_sunday_trend = (content_mode == "sunday_trend") or (
        content_mode == "auto" and now_ist.weekday() == 6
    )
    storage = IngestionStorage(dry_run=dry_run)

    state = _get_video_pipeline_state(storage)
    if not dry_run and not force and state.get("lastRunDate") == date_slug:
        logger.info(f"Idempotent skip: Today's video was already published for '{date_slug}'.")
        return {
            "date": date_slug,
            "mode": "live",
            "status": "skipped_already_published_today",
            "lastConceptId": state.get("lastConceptId"),
            "lastStyleName": state.get("lastStyleName"),
        }

    # 1. Fetch Today's content (Sunday Wildcard Trend Idea vs. Mon-Sat Research Paper)
    greenlight_doc: Optional[Dict[str, Any]] = None
    concept: Dict[str, Any] = {}
    sunday_idea: Optional[Dict[str, Any]] = None

    if is_sunday_trend:
        greenlight_doc = _get_sunday_greenlight(storage)
        has_active_greenlight = bool(
            greenlight_doc
            and greenlight_doc.get("idea")
            and (dry_run or force or not greenlight_doc.get("published"))
        )
        if not has_active_greenlight:
            logger.info(
                "Sunday Trend Day: waiting for user greenlight in chat ('checking in'). "
                "Skipping cleanly without generating a research paper video."
            )
            return {
                "date": date_slug,
                "mode": "dry_run" if dry_run else "live",
                "contentType": "sunday_trend",
                "status": "waiting_for_sunday_greenlight",
                "message": "No greenlit Sunday idea found in app_config/sunday_greenlight. Message 'checking in' in chat to review & greenlight one!",
            }
        sunday_idea = dict(greenlight_doc["idea"])
        content_id = str(greenlight_doc.get("ideaId") or sunday_idea.get("id") or "sunday_trend")
    else:
        if dry_run:
            concept = {
                "id": "concept_doi_10_1093_jcr_ucad014",
                "title": "How Human-Like AI Dialogue Builds Stronger Brand Relationships",
                "summary": "Researchers tested four experiments on conversational AI and found that human-like turn-taking and grounding make consumers feel genuine intimacy with a brand.",
                "takeaway": "Design brand chatbots to ask natural follow-up questions and acknowledge previous answers.",
                "evidenceLevel": "randomized_experiment",
                "evidenceSummary": "Four controlled experiments published in the Journal of Consumer Research.",
                "sources": [{"title": "Journal of Consumer Research (2023)", "url": "https://doi.org/10.1093/jcr/ucad014"}],
            }
        else:
            today_id = storage.get_today_concept_id()
            if not today_id:
                raise RuntimeError("No active conceptId found in app_config/today.")
            doc = storage.db.collection("concepts").document(today_id).get()
            if not doc.exists:
                raise RuntimeError(f"Active concept '{today_id}' not found in 'concepts' collection.")
            concept = doc.to_dict() or {}
            concept["id"] = doc.id
        content_id = str(concept["id"])

    # 2. Pick today's animation style (0..len(ANIMATION_STYLES)-1 in shuffled sequence)
    total_styles = len(ANIMATION_STYLES)
    style_idx = (
        style_index_override
        if style_index_override is not None
        else int(state.get("currentStyleIndex", 0))
    ) % total_styles
    style = get_style_by_index(style_idx)
    day_number = style_idx + 1
    logger.info(
        f"Today's video ({'SUNDAY TREND' if is_sunday_trend else 'RESEARCH PAPER'}): "
        f"id='{content_id}', Day {day_number}/{total_styles}, "
        f"Style='{style['name']}' (engine={style.get('engine', 'canvas2d')})"
    )

    # 3. Generate 60-second 25 rapid visual beat storyboard
    if is_sunday_trend and sunday_idea is not None:
        storyboard = generate_trend_storyboard(sunday_idea, style, day_number=day_number, dry_run=dry_run)
    else:
        storyboard = generate_storyboard(concept, style, day_number=day_number, dry_run=dry_run)

    # 4. Render 1080x1920 video
    out_root = Path(output_dir)
    work_dir = out_root / f"{date_slug}_{style['slug']}"
    mp4_path = out_root / f"probit_{date_slug}_day{day_number:02d}_{style['slug']}.mp4"
    artifact_path = render_video(storyboard, style, output_mp4=mp4_path, work_dir=work_dir, dry_run=dry_run)

    # Save storyboard metadata JSON alongside output
    meta_path = work_dir / "storyboard.json"
    meta_path.write_text(storyboard.model_dump_json(indent=2), encoding="utf-8")

    # 5. Publish to YouTube Shorts, Instagram Reels & LinkedIn
    yt_result: Dict[str, Any] = {"platform": "youtube", "status": "skipped_by_flag"}
    ig_result: Dict[str, Any] = {"platform": "instagram", "status": "skipped_by_flag"}
    make_result: Dict[str, Any] = {"platform": "instagram_and_linkedin", "status": "skipped_by_flag"}
    if not skip_publish:
        full_caption = f"{storyboard.captionDescription}\n\n{' '.join(storyboard.hashtags)}"
        yt_result = publish_to_youtube_shorts(
            video_path=artifact_path,
            title=storyboard.youtubeTitle,
            description=full_caption,
            tags=storyboard.hashtags,
            dry_run=dry_run,
        )

        # Upload MP4 to temporary public HTTPS host if Instagram/Make.com is configured
        public_video_url = None
        if not dry_run and (
            os.environ.get("MAKE_SOCIAL_WEBHOOK_URL") or os.environ.get("INSTAGRAM_ACCESS_TOKEN")
        ):
            public_video_url = upload_video_for_social(artifact_path)

        linkedin_text = (
            f"{storyboard.title}\n\n"
            f"{storyboard.captionDescription}\n\n"
            f"Watch the 60-second animated breakdown: {yt_result.get('url') or public_video_url or ''}\n\n"
            f"#MarketingResearch #ConsumerPsychology #MarketingStrategy #Probit"
        ).strip()

        make_result = publish_to_make_webhook(
            video_url=public_video_url,
            title=storyboard.title,
            caption=full_caption,
            linkedin_text=linkedin_text,
            youtube_url=yt_result.get("url"),
            day_number=day_number,
            style_name=style["name"],
            dry_run=dry_run,
        )

        ig_result = publish_to_instagram_reels(
            public_video_url=public_video_url,
            caption=full_caption,
            dry_run=dry_run,
        )

    # 6. Advance style index for tomorrow (and mark Sunday greenlight published if applicable)
    if not dry_run:
        _advance_video_pipeline_state(
            storage=storage,
            next_index=(style_idx + 1) % len(ANIMATION_STYLES),
            last_concept_id=content_id,
            last_style_name=style["name"],
            run_date=date_slug,
        )
        if is_sunday_trend and greenlight_doc:
            published_url = yt_result.get("url")
            storage.db.collection("app_config").document("sunday_greenlight").set(
                {
                    "published": True,
                    "publishedAt": datetime.now(timezone.utc).isoformat(),
                    "publishedUrl": published_url,
                },
                merge=True,
            )
            if greenlight_doc.get("ideaId"):
                storage.db.collection("trend_ideas").document(str(greenlight_doc["ideaId"])).set(
                    {"status": "published", "publishedUrl": published_url},
                    merge=True,
                )

    return {
        "date": date_slug,
        "mode": "dry_run" if dry_run else "live",
        "contentType": "sunday_trend" if is_sunday_trend else "research",
        "conceptId": content_id,
        "dayNumber": day_number,
        "styleIndex": style_idx,
        "styleName": style["name"],
        "nextStyleName": get_style_by_index(style_idx + 1)["name"],
        "artifactPath": str(artifact_path),
        "storyboardPath": str(meta_path),
        "youtube": yt_result,
        "instagram": ig_result,
        "makeSocialWebhook": make_result,
    }


def main():
    parser = argparse.ArgumentParser(description="Probit Daily 60-Second Story Video Pipeline")
    parser.add_argument("--dry-run", action="store_true", help="Generate storyboard + HTML5 preview without publishing")
    parser.add_argument("--style-index", type=int, default=None, help="Override style index (0..99)")
    parser.add_argument("--output-dir", type=str, default="output/videos", help="Output directory for videos")
    parser.add_argument("--skip-publish", action="store_true", help="Render video without uploading to social platforms")
    parser.add_argument("--force", action="store_true", help="Force render/publish even if already published today")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["auto", "research", "sunday_trend"],
        default="auto",
        help="Content mode: auto (Mon-Sat research, Sunday trend), research, or sunday_trend",
    )
    parser.add_argument("--json", action="store_true", help="Print JSON result")
    args = parser.parse_args()

    result = run_daily_video_pipeline(
        dry_run=args.dry_run,
        style_index_override=args.style_index,
        output_dir=args.output_dir,
        skip_publish=args.skip_publish,
        force=args.force,
        content_mode=args.mode,
    )

    if args.json:
        print(json.dumps(result, indent=2))
    elif result.get("status") in ("skipped_already_published_today", "waiting_for_sunday_greenlight"):
        print(f"Status: {result['status']} ({result['date']})")
    else:
        print(f"Day {result['dayNumber']}/{len(ANIMATION_STYLES)} ({result['styleName']}) -> {result['artifactPath']}")
        print(f"Next Style: {result['nextStyleName']}")
        print(f"YouTube: {result['youtube']['status']} | Instagram: {result['instagram']['status']}")


if __name__ == "__main__":
    main()
