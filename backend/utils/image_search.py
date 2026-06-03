"""
WISDOM — Image Search Utility
Uses Serper API for reliable image search results.
"""
import os
import httpx
from monitoring.logger import get_logger

logger = get_logger("wisdom.image_search")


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
            json={"q": search_query, "num": max_images + 2, "gl": "us", "hl": "en"},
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
