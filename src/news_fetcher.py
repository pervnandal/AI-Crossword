import json
import re
import time
from datetime import date
from pathlib import Path
from typing import List

import requests
from tenacity import retry, stop_after_attempt, wait_exponential

from config import GUARDIAN_API_KEY, NEWS_CACHE_DIR
from src.models import DailyNewsBundle, NewsArticle, TopicType

GUARDIAN_SEARCH_URL = "https://content.guardianapis.com/search"

# Maps assignment topics to Guardian API sections
TOPIC_SECTION_QUERIES: dict[TopicType, str] = {
    "sports": "sport|football",
    "entertainment": "film|music|culture|tv-and-radio|stage",
    "current_affairs": "politics|business|technology|world",
    "other": "science|environment|lifeandstyle",
}

# Number of articles to fetch per topic per day
ARTICLES_PER_TOPIC: dict[TopicType, int] = {
    "sports": 10,
    "entertainment": 10,
    "current_affairs": 10,
    "other": 4,
}

MAX_BODY_CHARS = 2500  # Keeps LLM prompts focused and affordable


def _clean_text(text: str) -> str:
    """Removes HTML tags and collapses excessive whitespace."""
    if not text:
        return ""
    no_html = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", no_html).strip()


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
def _query_guardian(news_date: str, section_query: str, page_size: int) -> list[dict]:
    params = {
        "api-key": GUARDIAN_API_KEY,
        "section": section_query,
        "type": "article",  # Excludes liveblogs, videos, and photo galleries
        "from-date": news_date,
        "to-date": news_date,
        "use-date": "published",
        "page-size": page_size,
        "order-by": "newest",
        "show-fields": "headline,trailText,bodyText",
    }
    resp = requests.get(GUARDIAN_SEARCH_URL, params=params, timeout=20)
    resp.raise_for_status()
    payload = resp.json()
    return payload.get("response", {}).get("results", [])


def fetch_daily_news(news_date: str, force_refresh: bool = False) -> DailyNewsBundle:
    """
    Fetches and caches a balanced bundle of news articles published strictly on `news_date`.
    `news_date` must be an ISO string: YYYY-MM-DD.
    """
    # Validate ISO date format
    date.fromisoformat(news_date)

    cache_path: Path = NEWS_CACHE_DIR / f"{news_date}.json"
    if cache_path.exists() and not force_refresh:
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        return DailyNewsBundle.model_validate(raw)

    articles: List[NewsArticle] = []
    seen_urls: set[str] = set()

    for topic, section_query in TOPIC_SECTION_QUERIES.items():
        target_count = ARTICLES_PER_TOPIC[topic]
        # Fetch a small buffer in case some items lack body text or have mismatched dates
        results = _query_guardian(news_date, section_query, page_size=target_count + 5)

        added_for_topic = 0
        for item in results:
            if added_for_topic >= target_count:
                break

            url = item.get("webUrl", "").strip()
            pub_date = item.get("webPublicationDate", "")[:10]
            fields = item.get("fields", {})
            title = _clean_text(fields.get("headline") or item.get("webTitle", ""))
            body = _clean_text(fields.get("bodyText", ""))
            trail = _clean_text(fields.get("trailText", ""))

            # Strict checks matching check_puzzle.py requirements
            if not url.startswith("http") or url in seen_urls:
                continue
            if pub_date != news_date:
                continue
            if not title or len(body) < 300:
                # Skip stub articles or thin summaries
                continue

            seen_urls.add(url)
            articles.append(
                NewsArticle(
                    title=title,
                    url=url,
                    published_date=pub_date,
                    topic=topic,
                    section=item.get("sectionId", "unknown"),
                    headline_summary=trail,
                    body_text=body[:MAX_BODY_CHARS],
                )
            )
            added_for_topic += 1

        # Polite pause between API calls (especially helpful with the "test" key)
        time.sleep(0.5)

    bundle = DailyNewsBundle(news_date=news_date, articles=articles)
    cache_path.write_text(
        json.dumps(bundle.model_dump(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return bundle


if __name__ == "__main__":
    import sys

    test_date = sys.argv[1] if len(sys.argv) > 1 else "2026-12-30"
    print(f"Fetching news for {test_date}...")
    news = fetch_daily_news(test_date)

    print(f"\nCached {len(news.articles)} articles for {news.news_date}:")
    for t in ("sports", "entertainment", "current_affairs", "other"):
        count = len(news.by_topic(t))
        print(f"  - {t:16s}: {count} articles")

    if news.articles:
        sample = news.articles[0]
        print(f"\nSample article:")
        print(f"  Topic : {sample.topic}")
        print(f"  Date  : {sample.published_date}")
        print(f"  Title : {sample.title}")
        print(f"  URL   : {sample.url}")
        print(f"  Body  : {sample.body_text[:180]}...")
