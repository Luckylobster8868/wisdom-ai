"""
WISDOM — Image Search Utility
Uses Serper API for reliable image search results.
"""
import os
import httpx
from monitoring.logger import get_logger
 
logger = get_logger("wisdom.image_search")

from __future__ import annotations
import re


def needs_images(message: str) -> bool:
    """Detect if the message is asking to explain a topic that benefits from images."""
    triggers = [
        "explain", "what is", "how does", "how do", "what are",
        "teach me", "walk me through", "show me", "diagram",
        "visualize", "chart", "graph", "architecture", "structure",
        "how it works", "understand", "breakdown", "deep dive",
    ]
    msg = message.lower()
    return any(t in msg for t in triggers)


def search_images(query: str, max_results: int = 4) -> list[dict]:
    """
    Search DuckDuckGo for relevant images.
    Returns list of {url, title, source, thumbnail}.
    """
    try:
        from duckduckgo_search import DDGS

        # Add "diagram OR chart OR visualization" to get educational content
        enhanced_query = f"{query} diagram OR chart OR visualization OR infographic"

        results = []
        with DDGS() as ddgs:
            for r in ddgs.images(
                enhanced_query,
                max_results=max_results * 3,  # fetch more, filter bad ones
                type_image=None,
                layout=None,
                color=None,
                size=None,
                license_image=None,
            ):
                url       = r.get("image", "")
                thumbnail = r.get("thumbnail", "")
                title     = r.get("title", "")
                source    = r.get("source", "")

                # Filter out low quality / irrelevant
                if not url or not thumbnail:
                    continue
                if any(bad in url.lower() for bad in [
                    "pinterest", "instagram", "facebook",
                    "tiktok", "avatar", "profile", "logo"
                ]):
                    continue
                # Only include images that look educational
                lower_title = title.lower()
                educational = any(w in lower_title for w in [
                    "diagram", "chart", "graph", "visualization",
                    "architecture", "flowchart", "tutorial", "explained",
                    "how", "what", "example", "overview", "structure",
                    query.split()[0].lower(),  # first word of query
                ])

                results.append({
                    "url":       url,
                    "thumbnail": thumbnail,
                    "title":     title[:80],
                    "source":    source,
                })

                if len(results) >= max_results:
                    break

        return results[:max_results]

    except ImportError:
        return _fallback_images(query)
    except Exception as e:
        print(f"Image search error: {e}")
        return []


def _fallback_images(query: str) -> list[dict]:
    """Fallback: generate Wikipedia/educational image URLs."""
    # Use Wikipedia's API as fallback for common topics
    try:
        import urllib.request
        import json

        search_term = query.replace(" ", "+")
        url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{query.replace(' ','_')}"
        req = urllib.request.Request(url, headers={"User-Agent": "WISDOM-AI/2.0"})
        with urllib.request.urlopen(req, timeout=3) as resp:
            data = json.loads(resp.read())
            if "thumbnail" in data:
                return [{
                    "url":       data["thumbnail"]["source"],
                    "thumbnail": data["thumbnail"]["source"],
                    "title":     data.get("title", query),
                    "source":    "Wikipedia",
                }]
    except Exception:
        pass
    return []


def get_topic_images(query: str, response_text: str, max_images: int = 3) -> list[dict]:
    """
    Search for relevant images using Serper API.
    Returns list of image dicts with url, title, source.
    Only returns images for educational/informational topics.
    """
    # Only search images for explanations and educational content
    trigger_words = [
        "explain", "what is", "how does", "how do", "teach",
        "show me", "visualize", "diagram", "concept", "theory",
        "algorithm", "machine learning", "neural", "structure",
        "history of", "types of", "examples of", "overview",
    ]
    query_lower = query.lower()
    should_search = any(t in query_lower for t in trigger_words)
 
    if not should_search:
        return []
 
    serper_key = os.getenv("SERPER_API_KEY", "")
    if not serper_key:
        logger.warning("SERPER_API_KEY not set — skipping image search")
        return []
 
    try:
        # Clean query for image search
        search_query = query.strip()
        # Remove common question words for better image results
        for word in ["explain", "what is", "how does", "teach me", "tell me about"]:
            search_query = search_query.lower().replace(word, "").strip()
        if not search_query:
            search_query = query
 
        resp = httpx.post(
            "https://google.serper.dev/images",
            json={"q": search_query, "num": max_images + 2},
            headers={
                "X-API-KEY": serper_key,
                "Content-Type": "application/json",
            },
            timeout=8,
        )
        resp.raise_for_status()
        data = resp.json()
 
        images = []
        for item in data.get("images", [])[:max_images]:
            img_url   = item.get("imageUrl", "")
            title     = item.get("title", "")
            source    = item.get("source", "")
            thumb_url = item.get("thumbnailUrl", img_url)
 
            if img_url and title:
                images.append({
                    "url":       img_url,
                    "thumbnail": thumb_url,
                    "title":     title,
                    "source":    source,
                })
 
        logger.info(f"Image search: {len(images)} results for '{search_query}'")
        return images
 
    except Exception as e:
        logger.warning(f"Image search failed: {e}")
        return []

def extract_topic(message: str) -> str:
    """Extract the main topic from a user message."""
    # Remove question words and common phrases
    clean = re.sub(
        r"^(explain|what is|what are|how does|how do|teach me|tell me about|"
        r"walk me through|show me|help me understand|can you explain|"
        r"i want to understand|i don't understand|i keep hearing about)\s+",
        "", message.strip(), flags=re.IGNORECASE
    )
    # Take first ~5 words
    words = clean.split()[:6]
    topic = " ".join(words).rstrip("?.,!")
    return topic.strip()
