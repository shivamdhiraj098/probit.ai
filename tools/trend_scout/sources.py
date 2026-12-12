"""Live Free Multi-Site Trend Fetchers (Substack, Quora, Exploding Topics, AnswerThePublic, Google Trends, Reddit & Comments).

Every fetcher uses official public RSS/JSON feeds or public pages without bypassing
CAPTCHAs or anti-bot walls, and isolates errors so any single source hiccup never
breaks the daily scout run.
"""

from datetime import datetime, timedelta, timezone
import html
import json
import logging
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from typing import Any, Dict, List

logger = logging.getLogger("probit.trend_scout.sources")

USER_AGENT = "ProbitTrendScout/1.0 (+https://github.com/shivamdhiraj098/probit.ai)"
REQUEST_TIMEOUT = 12


def _http_get(url: str, timeout: int = REQUEST_TIMEOUT) -> str:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "application/json, application/xml, text/xml, text/html;q=0.9, */*;q=0.8",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def _strip_html(raw: str, max_len: int = 380) -> str:
    text = html.unescape(raw or "")
    text = re.sub(r"<script[^>]*>.*?</script>", " ", text, flags=re.S | re.I)
    text = re.sub(r"<style[^>]*>.*?</style>", " ", text, flags=re.S | re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:max_len]


def _parse_rss_items(xml_text: str, limit: int = 10) -> List[Dict[str, str]]:
    """Parse RSS 2.0 or Atom feed items cleanly."""
    items: List[Dict[str, str]] = []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return items

    # Standard RSS 2.0 <item>
    for el in root.findall(".//item")[:limit]:
        title = (el.findtext("title") or "").strip()
        link = (el.findtext("link") or "").strip()
        desc = _strip_html(el.findtext("description") or "")
        pub_date = (el.findtext("pubDate") or "").strip()
        traffic = ""
        for child in el:
            if child.tag.endswith("approx_traffic") and child.text:
                traffic = child.text.strip()
        if title:
            items.append({
                "title": html.unescape(title),
                "url": link,
                "snippet": desc,
                "publishedAt": pub_date,
                "traffic": traffic,
            })

    if items:
        return items

    # Atom fallback <entry>
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    for el in root.findall(".//atom:entry", ns)[:limit]:
        title = (el.findtext("atom:title", default="", namespaces=ns) or "").strip()
        link_el = el.find("atom:link", ns)
        link = link_el.attrib.get("href", "") if link_el is not None else ""
        desc = _strip_html(
            el.findtext("atom:summary", default="", namespaces=ns)
            or el.findtext("atom:content", default="", namespaces=ns)
            or ""
        )
        if title:
            items.append({
                "title": html.unescape(title),
                "url": link,
                "snippet": desc,
                "publishedAt": "",
                "traffic": "",
            })
    return items


# ---------------------------------------------------------------------------
# 1. Reddit (Popular Posts + Viral Top Comments via ArcticShift & RSS)
# ---------------------------------------------------------------------------

REDDIT_SUBREDDITS = [
    "videography",
    "Filmmakers",
    "VideoEditing",
    "NewTubers",
    "storytelling",
    "advertising",
    "copywriting",
    "socialmedia",
    "marketing",
]


def fetch_reddit_signals(limit_per_sub: int = 6) -> List[Dict[str, Any]]:
    """Fetch top recent posts + high-signal viral comments from marketing/business subreddits."""
    results: List[Dict[str, Any]] = []
    since_epoch = int((datetime.now(timezone.utc) - timedelta(days=7)).timestamp())

    for sub in REDDIT_SUBREDDITS:
        try:
            url = (
                f"https://arctic-shift.photon-reddit.com/api/posts/search"
                f"?subreddit={sub}&after={since_epoch}&limit=25&sort=desc"
            )
            data = json.loads(_http_get(url))
            posts = data.get("data") or []
            # Rank by engagement (score + 2 * num_comments)
            posts.sort(
                key=lambda p: int(p.get("score") or 0) + 2 * int(p.get("num_comments") or 0),
                reverse=True,
            )
            for p in posts[:limit_per_sub]:
                title = (p.get("title") or "").strip()
                if not title or len(title) < 12:
                    continue
                score = int(p.get("score") or 0)
                comments = int(p.get("num_comments") or 0)
                permalink = p.get("permalink") or ""
                full_url = f"https://www.reddit.com{permalink}" if permalink.startswith("/") else (p.get("url") or "")
                snippet = _strip_html(p.get("selftext") or "", 320)
                results.append({
                    "source": "reddit",
                    "subSource": f"r/{sub}",
                    "title": title,
                    "url": full_url,
                    "snippet": snippet,
                    "engagement": f"{score} upvotes, {comments} comments on r/{sub}",
                    "engagementNumeric": score + comments * 2,
                })
        except Exception as exc:
            logger.warning(f"Reddit ArcticShift fetch failed for r/{sub}: {exc}")

    # Also grab high-engagement viral Reddit comments on video direction, filmmaking, editing & ads
    for sub in ("Filmmakers", "VideoEditing", "videography", "advertising", "socialmedia"):
        try:
            c_url = (
                f"https://arctic-shift.photon-reddit.com/api/comments/search"
                f"?subreddit={sub}&after={since_epoch}&limit=20&sort=desc"
            )
            cdata = json.loads(_http_get(c_url))
            c_items = cdata.get("data") or []
            c_items.sort(key=lambda c: int(c.get("score") or 0), reverse=True)
            for c in c_items[:3]:
                body = _strip_html(c.get("body") or "", 340)
                score = int(c.get("score") or 0)
                if len(body) < 60 or "[removed]" in body or "[deleted]" in body:
                    continue
                permalink = c.get("permalink") or ""
                results.append({
                    "source": "comments",
                    "subSource": f"Reddit comment (r/{sub})",
                    "title": f"Top r/{sub} Comment: {body[:95]}...",
                    "url": f"https://www.reddit.com{permalink}" if permalink.startswith("/") else "",
                    "snippet": body,
                    "engagement": f"{score} upvotes on viral r/{sub} comment",
                    "engagementNumeric": max(score * 3, 15),
                })
        except Exception as exc:
            logger.warning(f"Reddit comments fetch failed for r/{sub}: {exc}")

    # Supplement with Google News Reddit discovery if ArcticShift returned few items
    if len(results) < 5:
        try:
            q = urllib.parse.quote(
                "site:reddit.com/r/marketing OR site:reddit.com/r/entrepreneur OR site:reddit.com/r/advertising when:7d"
            )
            xml_text = _http_get(f"https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en")
            for item in _parse_rss_items(xml_text, limit=8):
                results.append({
                    "source": "reddit",
                    "subSource": "Reddit Discovery",
                    "title": item["title"],
                    "url": item["url"],
                    "snippet": item["snippet"],
                    "engagement": "Trending Reddit thread (Google News index)",
                    "engagementNumeric": 40,
                })
        except Exception as exc:
            logger.warning(f"Reddit Google News fallback failed: {exc}")

    return results


# ---------------------------------------------------------------------------
# 2. Substack (Popular Marketing, Consumer & Business Newsletters)
# ---------------------------------------------------------------------------

SUBSTACK_FEEDS = [
    ("Growth Unhinged", "https://www.growthunhinged.com/feed"),
    ("Lenny's Newsletter", "https://www.lennysnewsletter.com/feed"),
    ("Digital Native", "https://www.digitalnative.tech/feed"),
    ("Not Boring", "https://www.notboring.co/feed"),
    ("The Generalist", "https://www.generalist.com/feed"),
    ("MKT1 Newsletter", "https://newsletter.mkt1.co/feed"),
]


def fetch_substack_signals(limit_per_feed: int = 3) -> List[Dict[str, Any]]:
    """Fetch recent essays from top marketing/business Substacks + trending Substack discovery."""
    results: List[Dict[str, Any]] = []
    for pub_name, feed_url in SUBSTACK_FEEDS:
        try:
            xml_text = _http_get(feed_url)
            for item in _parse_rss_items(xml_text, limit=limit_per_feed):
                results.append({
                    "source": "substack",
                    "subSource": pub_name,
                    "title": item["title"],
                    "url": item["url"],
                    "snippet": item["snippet"],
                    "engagement": f"Featured essay on top Substack ({pub_name})",
                    "engagementNumeric": 85,
                })
        except Exception as exc:
            logger.warning(f"Substack RSS fetch failed for {pub_name}: {exc}")

    # Broad trending Substack essays on video direction, reelography, ad campaigns, storytelling & content strategy
    try:
        q = urllib.parse.quote(
            'site:substack.com ("video storytelling" OR "content strategy" OR "short form video" OR "advertising campaign" OR "filmmaking" OR "creative direction" OR "viral reels" OR "storytelling") when:14d'
        )
        xml_text = _http_get(f"https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en")
        for item in _parse_rss_items(xml_text, limit=10):
            results.append({
                "source": "substack",
                "subSource": "Substack Creative & Video Strategy",
                "title": item["title"],
                "url": item["url"],
                "snippet": item["snippet"],
                "engagement": "Trending Substack creative/video essay",
                "engagementNumeric": 75,
            })
    except Exception as exc:
        logger.warning(f"Substack Google News discovery failed: {exc}")

    return results


# ---------------------------------------------------------------------------
# 3. Quora (Video Direction, Reelography, Storytelling, Cuts, Angles & Ad Campaigns)
# ---------------------------------------------------------------------------

def fetch_quora_signals(limit: int = 12) -> List[Dict[str, Any]]:
    """Fetch popular Quora questions & discussions around video direction, filmography, storytelling & ads."""
    results: List[Dict[str, Any]] = []
    queries = [
        'site:quora.com ("video editing" OR "cinematography" OR "viral reels" OR "camera angles" OR "video hooks" OR "storytelling")',
        'site:quora.com ("advertising campaign" OR "content strategy" OR "creative direction" OR "scriptwriting" OR "short form video")',
    ]
    seen_titles: set[str] = set()
    for raw_q in queries:
        try:
            q = urllib.parse.quote(raw_q)
            xml_text = _http_get(f"https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en")
            for item in _parse_rss_items(xml_text, limit=limit // 2 + 2):
                norm = item["title"].lower().strip()
                if norm in seen_titles:
                    continue
                seen_titles.add(norm)
                results.append({
                    "source": "quora",
                    "subSource": "Quora Popular Q&A",
                    "title": item["title"],
                    "url": item["url"],
                    "snippet": item["snippet"],
                    "engagement": "High-visibility Quora discussion",
                    "engagementNumeric": 55,
                })
        except Exception as exc:
            logger.warning(f"Quora fetch failed for query '{raw_q[:40]}': {exc}")
    return results[:limit]


# ---------------------------------------------------------------------------
# 4. Exploding Topics (Breakout Marketing, Consumer & Business Trends)
# ---------------------------------------------------------------------------

EXPLODING_PAGES = [
    ("Exploding Topics: Social Media & Video", "https://explodingtopics.com/blog/social-media-trends"),
    ("Exploding Topics: Marketing & Campaigns", "https://explodingtopics.com/blog/marketing-trends"),
    ("Exploding Topics: Consumer & Creator", "https://explodingtopics.com/blog/consumer-trends"),
]


def fetch_exploding_topics_signals(limit: int = 12) -> List[Dict[str, Any]]:
    """Extract trending breakout topics & growth signals from Exploding Topics public articles."""
    results: List[Dict[str, Any]] = []
    seen: set[str] = set()

    for label, url in EXPLODING_PAGES:
        try:
            page_html = _http_get(url)
            # Extract h2/h3 trend headings + nearby paragraph snippet
            blocks = re.findall(
                r"<h[23][^>]*>(.*?)</h[23]>\s*(?:<[^>]+>\s*)*<p[^>]*>(.*?)</p>",
                page_html,
                flags=re.S | re.I,
            )
            for raw_h, raw_p in blocks[:8]:
                heading = _strip_html(raw_h, 140)
                snippet = _strip_html(raw_p, 300)
                if len(heading) < 8 or any(skip in heading.lower() for skip in ("conclusion", "table of contents", "subscribe", "faq", "related")):
                    continue
                key = heading.lower()
                if key in seen:
                    continue
                seen.add(key)
                growth_match = re.search(r"(\d[\d,\.]*%\s*(?:growth|increase|rise|jump|in searches)?)", snippet, flags=re.I)
                eng = f"Exploding Topics breakout ({growth_match.group(1)})" if growth_match else f"Featured on {label}"
                results.append({
                    "source": "exploding_topics",
                    "subSource": label,
                    "title": heading,
                    "url": url,
                    "snippet": snippet,
                    "engagement": eng,
                    "engagementNumeric": 90 if growth_match else 65,
                })
                if len(results) >= limit:
                    return results
        except Exception as exc:
            logger.warning(f"Exploding Topics fetch failed for {url}: {exc}")

    return results[:limit]


# ---------------------------------------------------------------------------
# 5. AnswerThePublic-Style Live Search Questions (Google Suggest Engine)
# ---------------------------------------------------------------------------

ATP_SEED_STEMS = [
    "how to structure a viral reel",
    "best camera angles for",
    "video editing cuts that make",
    "how to write a funny reel script",
    "video hooks that get more comments",
    "cinematography techniques for storytelling",
    "how to make a motivational video",
    "short form video script formula",
    "unconventional advertising campaigns",
    "how to shoot ads that sell",
]


def fetch_answerthepublic_signals(limit: int = 10) -> List[Dict[str, Any]]:
    """Query Google Suggest (the live autocomplete graph powering AnswerThePublic) for trending consumer/brand questions."""
    results: List[Dict[str, Any]] = []
    # Rotate 4 stems per day so across Mon-Sat we cover all question angles freshly
    day_offset = datetime.now(timezone.utc).timetuple().tm_yday % len(ATP_SEED_STEMS)
    stems = [ATP_SEED_STEMS[(day_offset + i) % len(ATP_SEED_STEMS)] for i in range(4)]

    for stem in stems:
        try:
            q = urllib.parse.quote(stem)
            url = f"https://suggestqueries.google.com/complete/search?client=firefox&q={q}"
            data = json.loads(_http_get(url))
            suggestions = data[1] if isinstance(data, list) and len(data) > 1 else []
            for idx, suggestion in enumerate(suggestions[:4]):
                s_clean = str(suggestion).strip()
                if len(s_clean) < len(stem) + 3:
                    continue
                results.append({
                    "source": "answerthepublic",
                    "subSource": f"Search Question Graph ('{stem}')",
                    "title": s_clean.capitalize() + ("?" if s_clean.lower().startswith(("why", "how", "what", "when", "who")) and not s_clean.endswith("?") else ""),
                    "url": f"https://www.google.com/search?q={urllib.parse.quote(s_clean)}",
                    "snippet": f"Top high-volume autocomplete search question (rank #{idx + 1}) people are actively asking around '{stem}'.",
                    "engagement": f"Top #{idx + 1} live search autocomplete query",
                    "engagementNumeric": 70 - idx * 8,
                })
        except Exception as exc:
            logger.warning(f"AnswerThePublic/Suggest fetch failed for '{stem}': {exc}")

    return results[:limit]


# ---------------------------------------------------------------------------
# 6. Google Trends (US & India Live Trending RSS)
# ---------------------------------------------------------------------------

def fetch_google_trends_signals(limit: int = 12) -> List[Dict[str, Any]]:
    """Fetch live trending search surges from Google Trends official RSS (US + IN)."""
    results: List[Dict[str, Any]] = []
    for geo in ("US", "IN"):
        try:
            xml_text = _http_get(f"https://trends.google.com/trending/rss?geo={geo}")
            for item in _parse_rss_items(xml_text, limit=limit // 2):
                traffic = item.get("traffic") or "Trending"
                num = 50
                m = re.search(r"(\d+)", traffic.replace(",", ""))
                if m:
                    val = int(m.group(1))
                    if "M" in traffic.upper():
                        num = min(500, val * 100)
                    elif "K" in traffic.upper():
                        num = min(300, val)
                    else:
                        num = min(300, max(30, val // 1000))
                results.append({
                    "source": "google_trends",
                    "subSource": f"Google Trends ({geo})",
                    "title": item["title"],
                    "url": item["url"] or f"https://trends.google.com/trends/explore?q={urllib.parse.quote(item['title'])}",
                    "snippet": item["snippet"] or f"Breakout search spike in {geo} ({traffic} searches).",
                    "engagement": f"{traffic} searches on Google Trends ({geo})",
                    "engagementNumeric": num,
                })
        except Exception as exc:
            logger.warning(f"Google Trends RSS fetch failed for geo={geo}: {exc}")
    return results[:limit]


# ---------------------------------------------------------------------------
# 7. High-Signal Business / Marketing Comments & Discussions (HN Algolia)
# ---------------------------------------------------------------------------

def fetch_hn_marketing_signals(limit: int = 8) -> List[Dict[str, Any]]:
    """Fetch high-score filmmaking, storytelling, video editing, creative & advertising discussions from HN."""
    results: List[Dict[str, Any]] = []
    seen_ids: set[str] = set()
    for term in ("storytelling", "filmmaking", "advertising", "cinematography"):
        try:
            url = (
                "https://hn.algolia.com/api/v1/search"
                f"?query={urllib.parse.quote(term)}&tags=story&numericFilters=points>25&hitsPerPage=3"
            )
            data = json.loads(_http_get(url))
            for hit in data.get("hits") or []:
                oid = str(hit.get("objectID") or "")
                title = (hit.get("title") or "").strip()
                if not title or oid in seen_ids:
                    continue
                seen_ids.add(oid)
                pts = int(hit.get("points") or 0)
                nc = int(hit.get("num_comments") or 0)
                results.append({
                    "source": "comments",
                    "subSource": f"HN Discussion ({term})",
                    "title": title,
                    "url": hit.get("url") or f"https://news.ycombinator.com/item?id={oid}",
                    "snippet": _strip_html(hit.get("story_text") or f"High-engagement discussion ({pts} points, {nc} comments) on {term}.", 300),
                    "engagement": f"{pts} points, {nc} comments on HN",
                    "engagementNumeric": pts + nc,
                })
                if len(results) >= limit:
                    return results
        except Exception as exc:
            logger.warning(f"HN Algolia fetch failed for '{term}': {exc}")
    return results


def fetch_all_daily_signals() -> List[Dict[str, Any]]:
    """Collect fresh live signals across ALL requested sites (Substack, Quora, Exploding Topics, AnswerThePublic, Google Trends, Reddit & Comments)."""
    all_signals: List[Dict[str, Any]] = []
    fetchers = [
        ("reddit", fetch_reddit_signals),
        ("substack", fetch_substack_signals),
        ("quora", fetch_quora_signals),
        ("exploding_topics", fetch_exploding_topics_signals),
        ("answerthepublic", fetch_answerthepublic_signals),
        ("google_trends", fetch_google_trends_signals),
        ("comments", fetch_hn_marketing_signals),
    ]
    for name, fn in fetchers:
        try:
            batch = fn()
            logger.info(f"  [Scout:{name}] fetched {len(batch)} live signal(s).")
            all_signals.extend(batch)
        except Exception as exc:
            logger.warning(f"  [Scout:{name}] failed cleanly: {exc}")
    logger.info(f"Total live signals collected across all sites: {len(all_signals)}")
    return all_signals
