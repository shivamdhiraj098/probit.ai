"""Greenlight CLI: Approves 1 Sunday Wildcard Idea in Firestore & optionally triggers video generation immediately.

Usage:
  python -m tools.trend_scout.greenlight --pick 2
  python -m tools.trend_scout.greenlight --idea-id trend_2026_W49_reddit_abc123 --trigger-now
"""

import argparse
from datetime import datetime, timezone
import json
import logging
import subprocess
import urllib.request
from typing import Any, Dict, Optional

from tools.research_ingestion.config import load_env
from tools.research_ingestion.storage import IngestionStorage
from tools.trend_scout.scout_and_rank import (
    current_ist_now,
    get_upcoming_sunday_date,
    get_week_key,
)

logger = logging.getLogger("probit.trend_scout.greenlight")
load_env()


def _trigger_sunday_video_workflow() -> Dict[str, Any]:
    """Dispatch daily_video_pipeline.yml on GitHub Actions in sunday_trend mode."""
    cred = subprocess.check_output(
        ["git", "credential", "fill"],
        input=b"protocol=https\nhost=github.com\n\n",
    ).decode("utf-8")
    token = [l.split("=", 1)[1] for l in cred.splitlines() if l.startswith("password=")][0]
    req = urllib.request.Request(
        "https://api.github.com/repositories/1375534575/actions/workflows/daily_video_pipeline.yml/dispatches",
        data=json.dumps({
            "ref": "main",
            "inputs": {"mode": "sunday_trend", "force": True},
        }).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    resp = urllib.request.urlopen(req, timeout=15)
    return {"triggered": True, "httpStatus": resp.status}


def greenlight_idea(
    pick_number: Optional[int] = None,
    idea_id: Optional[str] = None,
    sunday_date: Optional[str] = None,
    trigger_now: bool = False,
) -> Dict[str, Any]:
    """Save the user's chosen Sunday Wildcard Idea into Firestore `app_config/sunday_greenlight`."""
    now_ist = current_ist_now()
    week_key = get_week_key(now_ist)
    target_sunday = sunday_date or get_upcoming_sunday_date(now_ist)
    storage = IngestionStorage(dry_run=False)

    chosen: Optional[Dict[str, Any]] = None
    if pick_number is not None:
        cand_doc = storage.db.collection("app_config").document("sunday_candidates").get()
        top_ideas = (cand_doc.to_dict() or {}).get("topIdeas") or [] if cand_doc.exists else []
        if pick_number < 1 or pick_number > len(top_ideas):
            raise ValueError(f"Pick #{pick_number} out of range (1..{len(top_ideas)}).")
        chosen = top_ideas[pick_number - 1]
    elif idea_id:
        doc = storage.db.collection("trend_ideas").document(idea_id).get()
        if not doc.exists:
            raise ValueError(f"Idea ID '{idea_id}' not found in Firestore 'trend_ideas'.")
        chosen = doc.to_dict() or {}
        chosen["id"] = doc.id
    else:
        raise ValueError("Provide either --pick <1..N> or --idea-id <id>.")

    cid = chosen["id"]
    greenlight_doc = {
        "weekKey": week_key,
        "sundayDate": target_sunday,
        "ideaId": cid,
        "idea": chosen,
        "greenlitAt": datetime.now(timezone.utc).isoformat(),
        "published": False,
        "publishedUrl": None,
    }

    storage.db.collection("app_config").document("sunday_greenlight").set(greenlight_doc)
    storage.db.collection("trend_ideas").document(cid).set(
        {"status": "greenlit", "greenlitForSunday": target_sunday}, merge=True
    )
    logger.info(f"GREENLIT Sunday ({target_sunday}) idea '{cid}': {chosen.get('title')}")

    dispatch_info: Dict[str, Any] = {"triggered": False}
    if trigger_now:
        dispatch_info = _trigger_sunday_video_workflow()
        logger.info(f"Triggered GitHub Actions Sunday Trend video generation now: {dispatch_info}")

    return {
        "status": "greenlit",
        "sundayDate": target_sunday,
        "weekKey": week_key,
        "ideaId": cid,
        "title": chosen.get("title"),
        "source": chosen.get("source"),
        "subSource": chosen.get("subSource"),
        "dispatch": dispatch_info,
    }


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Greenlight a Sunday Wildcard Video Idea")
    parser.add_argument("--pick", type=int, default=None, help="Rank number (1..8) from the Day-6 check-in shortlist")
    parser.add_argument("--idea-id", type=str, default=None, help="Exact Firestore trend_ideas document ID")
    parser.add_argument("--sunday-date", type=str, default=None, help="Target Sunday YYYY-MM-DD (defaults to upcoming Sunday)")
    parser.add_argument("--trigger-now", action="store_true", help="Immediately dispatch GitHub Actions to generate & publish the video now")
    parser.add_argument("--json", action="store_true", help="Print JSON output")
    args = parser.parse_args()

    res = greenlight_idea(
        pick_number=args.pick,
        idea_id=args.idea_id,
        sunday_date=args.sunday_date,
        trigger_now=args.trigger_now,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
