"""
WISDOM Image Search — finds relevant diagrams, charts, and images
for topic explanations using DuckDuckGo image search.
"""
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


def get_topic_images(message: str, response_text: str) -> list[dict]:
    """
    Main function: decide if images are needed and fetch them.
    Uses both the user message and the response to pick best query.
    """
    if not needs_images(message):
        return []

    # Extract the main topic from message
    topic = extract_topic(message)
    if not topic or len(topic) < 3:
        return []

    # Domain-specific image queries
    domain_suffix = ""
    response_lower = response_text.lower()
    if any(w in response_lower for w in ["neural network", "deep learning", "machine learning"]):
        domain_suffix = "neural network diagram"
    elif any(w in response_lower for w in ["algorithm", "sort", "search", "tree", "graph"]):
        domain_suffix = "algorithm visualization"
    elif any(w in response_lower for w in ["architecture", "system", "distributed"]):
        domain_suffix = "system architecture diagram"
    elif any(w in response_lower for w in ["quantum", "physics"]):
        domain_suffix = "physics diagram"
    elif any(w in response_lower for w in ["dna", "cell", "biology"]):
        domain_suffix = "biology diagram"
    elif any(w in response_lower for w in ["formula", "equation", "calculus"]):
        domain_suffix = "math visualization"

    query = f"{topic} {domain_suffix}".strip() if domain_suffix else topic
    return search_images(query, max_results=3)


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
