"""
WISDOM — Image Search Utility
Knows WHEN to show images and fetches them via Serper API.

SHOW images for:   explain, what is, how does, diagram, history of, types of,
                   algorithm, architecture, biology, chemistry, geography, art,
                   physics, math concepts, animal, plant, food, place, person

DON'T show for:    code-only questions, simple facts, math calculations,
                   opinions, casual chat, personal questions
"""
import os
import re
import httpx
from typing import Optional
from monitoring.logger import get_logger

logger = get_logger("wisdom.image_search")

# Topics that strongly benefit from visuals
_VISUAL_TRIGGERS = [
    # Explanation requests
    "explain", "what is", "what are", "how does", "how do", "teach me",
    "show me", "tell me about", "describe", "overview of",
    # Visual concept words
    "diagram", "visualize", "illustration", "chart", "graph",
    "architecture", "structure", "anatomy", "layout", "design",
    # Scientific/educational topics
    "algorithm", "machine learning", "neural network", "deep learning",
    "history of", "types of", "examples of", "how it works",
    "evolution", "biology", "chemistry", "physics", "astronomy",
    "circuit", "cell", "molecule", "atom", "dna", "brain",
    "geography", "map", "country", "city", "landmark",
    "animal", "plant", "species", "ecosystem",
    "art", "painting", "monument", "museum",
    "recipe", "food", "dish", "cuisine",
    "sport", "exercise", "technique", "pose",
    "theory", "concept", "model", "framework",
    "black hole", "solar system", "planet", "galaxy",
    "mountain", "ocean", "river", "forest",
    "invention", "technology", "device", "mechanism",
    "in detail", "in depth", "detail",
]

# Topics where images add zero value — never show
_NO_IMAGE_TRIGGERS = [
    "write code", "fix this", "debug", "what's wrong",
    "calculate", "solve", "compute", "proof",
    "opinion", "do you think", "what do you think",
    "hi", "hello", "hey", "thanks", "bye",
    "my name", "how are you", "what time",
    "password", "token", "api key", "secret",
    "translate", "grammar", "spelling",
]


def should_search_images(query: str, response_text: str = "") -> bool:
    """
    Decide whether this query deserves image results.
    Checks both the query and the response content.
    """
    q = query.lower().strip()
    r = (response_text or "").lower()

    # Hard no — never show images for these (word-boundary safe check)
    import re as _re2
    for _t in _NO_IMAGE_TRIGGERS:
        # Short tokens (<=3 chars) need word boundary to avoid false matches like "hi" in "machine"
        if len(_t) <= 3:
            if _re2.search(r'\b' + _re2.escape(_t) + r'\b', q):
                return False
        elif _t in q:
            return False

    # Code-only request (no explanation)
    if q.startswith(("write ", "create ", "build ", "make ")) and \
       not any(t in q for t in ["explain", "what is", "show me"]):
        code_words = ["function", "class", "script", "program", "app", "api", "bot"]
        if any(w in q for w in code_words):
            return False

    # Positive triggers in query — check FULL query before any stripping
    if any(t in q for t in _VISUAL_TRIGGERS):
        return True

    # Also check common question patterns that imply explanation
    question_patterns = [
        "can you explain", "could you explain", "please explain",
        "what is ", "what are ", "how does ", "how do ", "how is ",
        "tell me about", "teach me", "describe ", "overview of",
        "give me an explanation", "give me an overview",
    ]
    if any(p in q for p in question_patterns):
        return True

    # Response contains section headers → educational content → show images
    if response_text and re.search(r'^#{1,3}\s', response_text, re.MULTILINE):
        return True

    # Response is long and structured → likely educational
    if response_text and len(response_text.split()) > 150:
        return True

    return False


def _clean_query(query: str) -> Optional[str]:
    """
    Strip question words to get a concrete image search query.
    Returns None if the remaining query is too vague to search meaningfully.
    """
    q = query.lower().strip()
    for phrase in [
        "can you explain", "explain", "what is", "what are", "how does", "how do",
        "teach me about", "tell me about", "describe", "show me",
        "give me an overview of", "overview of", "can you",
        "please explain", "help me understand", "in detail", "in depth",
        "i said", "i mean", "by that", "more about",
    ]:
        q = q.replace(phrase, "").strip()
    q = re.sub(r'[?.!,;:]+$', '', q).strip()

    meaningful_words = [
        w for w in q.split()
        if len(w) > 2 and w not in {
            "the","a","an","is","are","was","were","be","to","of","and","or",
            "it","its","i","me","my","we","you","he","she","they","this","that",
        }
    ]
    if len(meaningful_words) < 1:
        return None

    return q or None


def _search_wikimedia(query: str, max_images: int = 3) -> list[dict]:
    """
    Free Wikimedia/Wikipedia image search — no API key required, no rate limits.
    Great for educational topics.
    """
    try:
        resp = httpx.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "generator": "search",
                "gsrsearch": query,
                "gsrlimit": 5,
                "prop": "pageimages|info",
                "piprop": "thumbnail|original",
                "pithumbsize": 400,
                "inprop": "url",
                "format": "json",
                "origin": "*",
            },
            timeout=6,
            headers={"User-Agent": "WisdomAI/1.0 (educational assistant)"},
        )
        resp.raise_for_status()
        data = resp.json()
        pages = data.get("query", {}).get("pages", {})
        images = []
        for page in pages.values():
            thumb = page.get("thumbnail", {})
            original = page.get("original", {})
            url = original.get("source") or thumb.get("source", "")
            if not url:
                continue
            images.append({
                "url":       url,
                "thumbnail": thumb.get("source", url),
                "title":     page.get("title", query),
                "source":    page.get("fullurl", "https://en.wikipedia.org"),
            })
            if len(images) >= max_images:
                break
        if images:
            logger.info(f"Image search (Wikimedia): {len(images)} results for '{query}'")
        return images
    except Exception as e:
        logger.debug(f"Wikimedia image search failed: {e}")
        return []


def _search_ddg_images(query: str, max_images: int = 3) -> list[dict]:
    """
    DuckDuckGo image search fallback — may be rate-limited.
    Falls back to Wikimedia if unavailable.
    """
    try:
        try:
            from ddgs import DDGS  # new package name
        except ImportError:
            from duckduckgo_search import DDGS  # old package name fallback
        images: list[dict] = []
        with DDGS() as ddgs:
            results = list(ddgs.images(
                query,
                max_results  = max_images + 3,
                safesearch   = "moderate",
            ))
        for r in results:
            url = r.get("image", "")
            if url and url.startswith("http"):
                images.append({
                    "url":       url,
                    "thumbnail": r.get("thumbnail", url),
                    "title":     r.get("title", query),
                    "source":    r.get("source", ""),
                })
            if len(images) >= max_images:
                break
        return images
    except Exception as e:
        logger.debug(f"DDG image search failed: {e} — trying Wikimedia fallback")
        return _search_wikimedia(query, max_images)


def get_topic_images(query: str, response_text: str = "", max_images: int = 3) -> list[dict]:
    """
    Search for relevant images. Returns [] if topic doesn't need visuals.
    Priority: Serper (paid, best) → DuckDuckGo (free) → Wikimedia (free, educational).
    Never crashes the response pipeline.
    """
    if not should_search_images(query, response_text):
        return []

    search_query = _clean_query(query)
    if not search_query or len(search_query.strip()) < 3:
        return []

    serper_key = os.getenv("SERPER_API_KEY", "")
    if serper_key:
        try:
            resp = httpx.post(
                "https://google.serper.dev/images",
                json={"q": search_query, "num": max_images + 2, "gl": "us", "hl": "en"},
                headers={
                    "X-API-KEY": serper_key,
                    "Content-Type": "application/json",
                },
                timeout=6,
            )
            resp.raise_for_status()
            data = resp.json()

            images = []
            for item in data.get("images", []):
                img_url   = item.get("imageUrl", "")
                title     = item.get("title", "")
                source    = item.get("source", "")
                thumb_url = item.get("thumbnailUrl", img_url)
                if not img_url or not title:
                    continue
                if any(bad in img_url for bad in ["placeholder", "blank", "noimage"]):
                    continue
                images.append({
                    "url":       img_url,
                    "thumbnail": thumb_url,
                    "title":     title,
                    "source":    source,
                })
                if len(images) >= max_images:
                    break

            if images:
                logger.info(f"Image search (Serper): {len(images)} results for '{search_query}'")
                return images
        except Exception as e:
            logger.debug(f"Serper image search failed: {e}")

    # Free fallback chain: DDG → Wikimedia
    images = _search_ddg_images(search_query, max_images)
    if not images:
        images = _search_wikimedia(search_query, max_images)
    return images
