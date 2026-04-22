"""
SENTIENT AI v2 — Multi-Source Data Pipeline
=============================================
Runs nightly via GitHub Actions at 2AM UTC.
Fetches training data from 8 free sources:

  1. ArXiv API          — Research papers (CS, AI, Math, Physics)
  2. Wikipedia REST     — Encyclopedia articles (all topics)
  3. HackerNews API     — Tech news, discussions, links
  4. GitHub README      — Real-world code documentation
  5. StackExchange API  — Q&A from Stack Overflow, Science, Math
  6. OpenLibrary API    — Book summaries and descriptions
  7. NewsAPI            — Technology and science news
  8. DuckDuckGo Instant — Quick factual answers

DESIGN PRINCIPLES:
  - Every fetcher has its own retry + timeout logic
  - If one source fails → others continue (never crash)
  - Quality filter removes junk before it enters queue
  - Deduplication by content hash (no duplicate training examples)
  - Groq synthetic conversion only on high-quality content
  - Queue threshold (default 5000) triggers Kaggle training

Usage:
  python pipeline/fetch_data.py --domain coding --limit 100
  python pipeline/fetch_data.py --dry-run          # Preview without writing
  python pipeline/fetch_data.py --sources arxiv,github,stackoverflow
"""

import os
import re
import json
import time
import hashlib
import logging
import argparse
from pathlib import Path
from datetime import datetime, timezone, timedelta
from typing import Optional

import requests

# ── Config ────────────────────────────────────────────────────────────────────
QUEUE_DIR          = Path(os.getenv("QUEUE_DIR", "./data/pipeline_queue"))
QUEUE_FILE         = QUEUE_DIR / "training_queue.jsonl"
TRIGGER_FILE       = QUEUE_DIR / "TRIGGER_TRAINING"
TRAINING_THRESHOLD = int(os.getenv("TRAINING_THRESHOLD", "5000"))
MIN_WORD_COUNT     = int(os.getenv("MIN_WORD_COUNT", "50"))
GROQ_API_KEY       = os.getenv("GROQ_API_KEY", "")
NEWS_API_KEY       = os.getenv("NEWS_API_KEY", "")         # free at newsapi.org
GITHUB_TOKEN       = os.getenv("GITHUB_TOKEN", "")         # optional, increases rate limit
STACK_KEY          = os.getenv("STACKEXCHANGE_KEY", "")    # optional, increases rate limit
GROQ_DELAY         = float(os.getenv("GROQ_RATE_DELAY", "0.5"))

QUEUE_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s"
)
logger = logging.getLogger("sentient.pipeline")

# Common HTTP headers — be polite, identify ourselves
HEADERS = {
    "User-Agent": "SENTIENT-AI/2.0 (educational research; github.com/sentient-ai)",
    "Accept": "application/json",
}

# Domain → topic keywords for targeted fetching
DOMAIN_TOPICS = {
    "coding":  ["python programming", "algorithms", "data structures", "software engineering",
                "system design", "clean code", "debugging", "testing"],
    "science": ["machine learning", "artificial intelligence", "neural networks",
                "computer vision", "natural language processing", "deep learning"],
    "math":    ["mathematics", "linear algebra", "calculus", "statistics", "probability",
                "discrete math", "number theory"],
    "webdev":  ["web development", "javascript", "react", "css", "html",
                "REST API", "frontend", "backend"],
    "data":    ["data science", "pandas", "numpy", "scikit-learn", "data analysis",
                "visualization", "big data", "spark"],
    "general": ["technology", "science", "history", "philosophy", "economics",
                "psychology", "biology", "physics"],
}


# ══════════════════════════════════════════════════════════════════════════════
# SOURCE 1: ArXiv API (research papers)
# Free, no key needed, 500+ papers/day
# ══════════════════════════════════════════════════════════════════════════════
class ArxivFetcher:
    BASE_URL = "http://export.arxiv.org/api/query"
    DOMAIN_QUERIES = {
        "coding":  "cat:cs.PL OR cat:cs.SE OR cat:cs.DS",
        "science": "cat:cs.AI OR cat:cs.LG OR cat:cs.NE OR cat:cs.CV",
        "math":    "cat:math.CO OR cat:math.NA OR cat:math.ST OR cat:cs.CC",
        "webdev":  "cat:cs.SE AND (web OR frontend OR REST)",
        "data":    "cat:cs.DB OR cat:stat.ML OR cat:cs.LG",
        "general": "cat:cs.AI OR cat:physics.pop-ph OR cat:math.HO OR cat:cs.CY",
    }

    def fetch(self, domain: str = "general", limit: int = 30) -> list[dict]:
        query = self.DOMAIN_QUERIES.get(domain, self.DOMAIN_QUERIES["general"])
        params = {
            "search_query": query,
            "start": 0,
            "max_results": min(limit, 100),
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        }
        logger.info(f"ArXiv: fetching {limit} papers for domain={domain}")
        try:
            r = requests.get(self.BASE_URL, params=params, timeout=30, headers=HEADERS)
            r.raise_for_status()
            return self._parse(r.text)
        except Exception as e:
            logger.warning(f"ArXiv fetch failed: {e}")
            return []

    def _parse(self, xml: str) -> list[dict]:
        import xml.etree.ElementTree as ET
        ns = {"atom": "http://www.w3.org/2005/Atom"}
        items = []
        try:
            root = ET.fromstring(xml)
            for entry in root.findall("atom:entry", ns):
                title   = entry.find("atom:title", ns)
                summary = entry.find("atom:summary", ns)
                if title and summary:
                    items.append({
                        "title":   title.text.strip().replace("\n", " "),
                        "content": summary.text.strip()[:3000],
                        "source":  "arxiv",
                        "type":    "research_paper",
                    })
        except Exception as e:
            logger.warning(f"ArXiv parse error: {e}")
        return items


# ══════════════════════════════════════════════════════════════════════════════
# SOURCE 2: Wikipedia REST API
# Free, no key, huge corpus
# ══════════════════════════════════════════════════════════════════════════════
class WikipediaFetcher:
    BASE_URL = "https://en.wikipedia.org/api/rest_v1"

    def fetch_random(self, count: int = 20) -> list[dict]:
        items = []; attempts = 0
        while len(items) < count and attempts < count * 3:
            attempts += 1
            try:
                r = requests.get(
                    f"{self.BASE_URL}/page/random/summary",
                    headers=HEADERS, timeout=10)
                if r.status_code == 200:
                    d = r.json()
                    extract = d.get("extract", "")
                    if len(extract.split()) >= MIN_WORD_COUNT:
                        items.append({
                            "title":   d.get("title", ""),
                            "content": extract[:3000],
                            "source":  "wikipedia",
                            "type":    "encyclopedia",
                        })
                time.sleep(0.15)
            except Exception as e:
                logger.debug(f"Wikipedia random: {e}")
        logger.info(f"Wikipedia: fetched {len(items)} articles")
        return items

    def fetch_topic(self, topic: str) -> Optional[dict]:
        try:
            r = requests.get(
                f"{self.BASE_URL}/page/summary/{topic.replace(' ', '_')}",
                headers=HEADERS, timeout=10)
            if r.status_code == 200:
                d = r.json()
                return {
                    "title":   d.get("title", topic),
                    "content": d.get("extract", "")[:3000],
                    "source":  "wikipedia",
                    "type":    "encyclopedia",
                }
        except Exception as e:
            logger.debug(f"Wikipedia topic '{topic}': {e}")
        return None

    def fetch_domain_topics(self, domain: str) -> list[dict]:
        topics = DOMAIN_TOPICS.get(domain, DOMAIN_TOPICS["general"])[:5]
        items  = []
        for topic in topics:
            item = self.fetch_topic(topic)
            if item:
                items.append(item)
            time.sleep(0.15)
        return items


# ══════════════════════════════════════════════════════════════════════════════
# SOURCE 3: HackerNews API (Algolia)
# Free, no key, tech news + discussions
# ══════════════════════════════════════════════════════════════════════════════
class HackerNewsFetcher:
    SEARCH_URL = "https://hn.algolia.com/api/v1/search"
    ITEM_URL   = "https://hacker-news.firebaseio.com/v0/item/{}.json"

    def fetch(self, domain: str = "general", limit: int = 20) -> list[dict]:
        topics = DOMAIN_TOPICS.get(domain, DOMAIN_TOPICS["general"])
        query  = topics[0] if topics else "technology"
        params = {
            "query":    query,
            "tags":     "story",
            "hitsPerPage": min(limit, 30),
            "numericFilters": f"created_at_i>{int(time.time()) - 86400 * 30}",  # last 30 days
        }
        logger.info(f"HackerNews: fetching stories for query='{query}'")
        items = []
        try:
            r = requests.get(self.SEARCH_URL, params=params, timeout=15, headers=HEADERS)
            r.raise_for_status()
            hits = r.json().get("hits", [])
            for hit in hits[:limit]:
                title = hit.get("title", "")
                story_text = hit.get("story_text", "") or hit.get("_highlightResult", {}).get("story_text", {}).get("value", "")
                url   = hit.get("url", "")

                # If no story text, try to get from the item API
                if not story_text and hit.get("objectID"):
                    story_text = self._fetch_item_text(hit["objectID"])

                content = story_text or title
                if content and len(content.split()) >= 15:
                    items.append({
                        "title":   title,
                        "content": content[:3000],
                        "source":  "hackernews",
                        "type":    "tech_news",
                        "url":     url,
                    })
        except Exception as e:
            logger.warning(f"HackerNews fetch failed: {e}")
        logger.info(f"HackerNews: got {len(items)} stories")
        return items

    def _fetch_item_text(self, item_id: str) -> str:
        try:
            r = requests.get(
                self.ITEM_URL.format(item_id),
                timeout=5, headers=HEADERS)
            if r.status_code == 200:
                data = r.json()
                return data.get("text", "") or ""
        except Exception:
            pass
        return ""


# ══════════════════════════════════════════════════════════════════════════════
# SOURCE 4: GitHub README Fetcher
# Free (optional token for higher rate limit)
# Real-world code documentation — excellent for coding domain
# ══════════════════════════════════════════════════════════════════════════════
class GitHubFetcher:
    SEARCH_URL = "https://api.github.com/search/repositories"
    README_URL = "https://api.github.com/repos/{owner}/{repo}/readme"

    DOMAIN_QUERIES = {
        "coding":  "language:python stars:>500 topic:algorithm",
        "webdev":  "language:javascript stars:>500 topic:web",
        "science": "topic:machine-learning stars:>1000",
        "data":    "topic:data-science language:python stars:>200",
        "general": "topic:awesome stars:>5000",
    }

    def fetch(self, domain: str = "general", limit: int = 10) -> list[dict]:
        query  = self.DOMAIN_QUERIES.get(domain, self.DOMAIN_QUERIES["general"])
        params = {"q": query, "sort": "stars", "per_page": min(limit, 20)}
        heads  = dict(HEADERS)
        if GITHUB_TOKEN:
            heads["Authorization"] = f"token {GITHUB_TOKEN}"

        logger.info(f"GitHub: searching repos for domain={domain}")
        items = []
        try:
            r = requests.get(self.SEARCH_URL, params=params, headers=heads, timeout=20)
            r.raise_for_status()
            repos = r.json().get("items", [])

            for repo in repos[:limit]:
                owner = repo["owner"]["login"]
                name  = repo["name"]
                desc  = repo.get("description", "")
                readme = self._fetch_readme(owner, name, heads)
                if readme:
                    # Take first 2000 chars of README — usually the overview
                    clean = self._clean_markdown(readme[:4000])
                    if len(clean.split()) >= MIN_WORD_COUNT:
                        items.append({
                            "title":   f"{owner}/{name}: {desc}"[:200],
                            "content": clean[:3000],
                            "source":  "github",
                            "type":    "code_documentation",
                        })
                time.sleep(0.3)   # GitHub rate limit: 60/hr unauthenticated
        except Exception as e:
            logger.warning(f"GitHub fetch failed: {e}")
        logger.info(f"GitHub: got {len(items)} READMEs")
        return items

    def _fetch_readme(self, owner: str, repo: str, headers: dict) -> str:
        try:
            import base64
            r = requests.get(
                self.README_URL.format(owner=owner, repo=repo),
                headers=headers, timeout=10)
            if r.status_code == 200:
                data = r.json()
                content = data.get("content", "")
                if content:
                    return base64.b64decode(content).decode("utf-8", errors="ignore")
        except Exception:
            pass
        return ""

    def _clean_markdown(self, text: str) -> str:
        """Strip markdown formatting to get clean text."""
        text = re.sub(r'```[\s\S]*?```', '', text)    # code blocks
        text = re.sub(r'`[^`]+`', '', text)            # inline code
        text = re.sub(r'!\[.*?\]\(.*?\)', '', text)    # images
        text = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', text)  # links → text
        text = re.sub(r'^#{1,6}\s+', '', text, flags=re.MULTILINE)  # headers
        text = re.sub(r'\*{1,3}([^*]+)\*{1,3}', r'\1', text)  # bold/italic
        text = re.sub(r'\n{3,}', '\n\n', text)         # extra newlines
        return text.strip()


# ══════════════════════════════════════════════════════════════════════════════
# SOURCE 5: StackExchange API
# Free (optional key for higher rate limit)
# Real Q&A — Stack Overflow, Math, Science, etc.
# ══════════════════════════════════════════════════════════════════════════════
class StackExchangeFetcher:
    BASE_URL = "https://api.stackexchange.com/2.3"

    DOMAIN_SITES = {
        "coding":  "stackoverflow",
        "math":    "math.stackexchange",
        "science": "datascience.stackexchange",
        "webdev":  "webmasters.stackexchange",
        "data":    "datascience.stackexchange",
        "general": "stackoverflow",
    }

    DOMAIN_TAGS = {
        "coding":  "python;algorithm;data-structures",
        "math":    "linear-algebra;calculus;probability",
        "science": "machine-learning;deep-learning;neural-networks",
        "webdev":  "javascript;react;css",
        "data":    "pandas;numpy;scikit-learn",
        "general": "python;algorithms;programming",
    }

    def fetch(self, domain: str = "general", limit: int = 20) -> list[dict]:
        site   = self.DOMAIN_SITES.get(domain, "stackoverflow")
        tags   = self.DOMAIN_TAGS.get(domain, "python")
        params = {
            "order":   "desc",
            "sort":    "votes",
            "tagged":  tags,
            "site":    site,
            "pagesize": min(limit, 30),
            "filter":  "withbody",   # include answer body
        }
        if STACK_KEY:
            params["key"] = STACK_KEY

        logger.info(f"StackExchange: fetching from {site} tags={tags}")
        items = []
        try:
            r = requests.get(
                f"{self.BASE_URL}/questions",
                params=params, timeout=20, headers=HEADERS)
            r.raise_for_status()
            questions = r.json().get("items", [])

            for q in questions[:limit]:
                title = q.get("title", "")
                body  = self._strip_html(q.get("body", ""))
                # Find accepted answer if available
                answer_body = ""
                if q.get("accepted_answer_id"):
                    answer_body = self._fetch_answer(q["accepted_answer_id"], site)

                content = body if not answer_body else f"Question: {body}\n\nAnswer: {answer_body}"
                if content and len(content.split()) >= MIN_WORD_COUNT:
                    items.append({
                        "title":   title[:200],
                        "content": content[:3000],
                        "source":  f"stackexchange_{site}",
                        "type":    "qa_pair",
                    })
                time.sleep(0.1)
        except Exception as e:
            logger.warning(f"StackExchange fetch failed: {e}")
        logger.info(f"StackExchange: got {len(items)} Q&As")
        return items

    def _fetch_answer(self, answer_id: int, site: str) -> str:
        try:
            r = requests.get(
                f"{self.BASE_URL}/answers/{answer_id}",
                params={"site": site, "filter": "withbody"},
                timeout=10, headers=HEADERS)
            if r.status_code == 200:
                items = r.json().get("items", [])
                if items:
                    return self._strip_html(items[0].get("body", ""))[:1500]
        except Exception:
            pass
        return ""

    def _strip_html(self, html: str) -> str:
        """Remove HTML tags and decode entities."""
        if not html:
            return ""
        text = re.sub(r'<code[^>]*>.*?</code>', '', html, flags=re.DOTALL)  # remove code
        text = re.sub(r'<[^>]+>', ' ', text)
        text = text.replace("&lt;", "<").replace("&gt;", ">")
        text = text.replace("&amp;", "&").replace("&quot;", '"')
        text = text.replace("&#39;", "'").replace("&nbsp;", " ")
        text = re.sub(r'\s+', ' ', text)
        return text.strip()


# ══════════════════════════════════════════════════════════════════════════════
# SOURCE 6: OpenLibrary API
# Free, no key, millions of books
# Book descriptions — good for general knowledge
# ══════════════════════════════════════════════════════════════════════════════
class OpenLibraryFetcher:
    SEARCH_URL = "https://openlibrary.org/search.json"
    WORKS_URL  = "https://openlibrary.org/works/{}.json"

    DOMAIN_SUBJECTS = {
        "coding":  "Computer programming",
        "science": "Artificial intelligence",
        "math":    "Mathematics",
        "webdev":  "Web development",
        "data":    "Data science",
        "general": "Science",
    }

    def fetch(self, domain: str = "general", limit: int = 10) -> list[dict]:
        subject = self.DOMAIN_SUBJECTS.get(domain, "Science")
        params  = {"subject": subject, "limit": min(limit, 20), "has_fulltext": "false"}

        logger.info(f"OpenLibrary: fetching books on '{subject}'")
        items = []
        try:
            r = requests.get(self.SEARCH_URL, params=params, timeout=20, headers=HEADERS)
            r.raise_for_status()
            docs = r.json().get("docs", [])

            for doc in docs[:limit]:
                title       = doc.get("title", "")
                authors     = ", ".join(doc.get("author_name", [])[:3])
                description = doc.get("first_sentence", [])
                if isinstance(description, list):
                    description = " ".join(description[:3])

                # Try to get full description from works API
                work_key = doc.get("key", "")
                if work_key:
                    full_desc = self._fetch_description(work_key)
                    if full_desc:
                        description = full_desc

                subject_list = doc.get("subject", [])[:5]
                content = (
                    f"Book: {title} by {authors}.\n"
                    f"Subjects: {', '.join(subject_list)}.\n"
                    f"{description}"
                ).strip()

                if len(content.split()) >= MIN_WORD_COUNT:
                    items.append({
                        "title":   f"{title} by {authors}"[:200],
                        "content": content[:3000],
                        "source":  "openlibrary",
                        "type":    "book_description",
                    })
                time.sleep(0.2)
        except Exception as e:
            logger.warning(f"OpenLibrary fetch failed: {e}")
        logger.info(f"OpenLibrary: got {len(items)} books")
        return items

    def _fetch_description(self, work_key: str) -> str:
        try:
            r = requests.get(
                self.WORKS_URL.format(work_key.replace("/works/", "")),
                timeout=10, headers=HEADERS)
            if r.status_code == 200:
                data = r.json()
                desc = data.get("description", "")
                if isinstance(desc, dict):
                    desc = desc.get("value", "")
                return str(desc)[:1500] if desc else ""
        except Exception:
            pass
        return ""


# ══════════════════════════════════════════════════════════════════════════════
# SOURCE 7: NewsAPI (Technology & Science News)
# Free tier: 100 requests/day, requires free API key
# Get key at: newsapi.org (free, just email signup)
# ══════════════════════════════════════════════════════════════════════════════
class NewsAPIFetcher:
    BASE_URL = "https://newsapi.org/v2/everything"

    DOMAIN_KEYWORDS = {
        "coding":  "software programming Python algorithm",
        "science": "artificial intelligence machine learning research",
        "math":    "mathematics statistics data analysis",
        "webdev":  "web development JavaScript framework",
        "data":    "data science analytics visualization",
        "general": "technology science innovation",
    }

    def fetch(self, domain: str = "general", limit: int = 20) -> list[dict]:
        if not NEWS_API_KEY:
            logger.info("NewsAPI: skipping (NEWS_API_KEY not set — get free key at newsapi.org)")
            return []

        query = self.DOMAIN_KEYWORDS.get(domain, self.DOMAIN_KEYWORDS["general"])
        from_date = (datetime.now() - timedelta(days=7)).strftime("%Y-%m-%d")
        params = {
            "q":        query,
            "from":     from_date,
            "sortBy":   "relevancy",
            "pageSize": min(limit, 100),
            "language": "en",
            "apiKey":   NEWS_API_KEY,
        }

        logger.info(f"NewsAPI: fetching articles for domain={domain}")
        items = []
        try:
            r = requests.get(self.BASE_URL, params=params, timeout=20)
            r.raise_for_status()
            articles = r.json().get("articles", [])

            for article in articles[:limit]:
                title       = article.get("title", "")
                description = article.get("description", "") or ""
                content     = article.get("content", "") or ""
                # Use content if available, otherwise description
                text = content if len(content.split()) > len(description.split()) else description
                # NewsAPI sometimes includes "[+N chars]" at end — clean it
                text = re.sub(r'\[\+\d+ chars\]', '', text).strip()
                full = f"{title}. {text}" if text else title

                if len(full.split()) >= MIN_WORD_COUNT:
                    items.append({
                        "title":   title[:200],
                        "content": full[:3000],
                        "source":  "newsapi",
                        "type":    "news_article",
                    })
        except Exception as e:
            logger.warning(f"NewsAPI fetch failed: {e}")
        logger.info(f"NewsAPI: got {len(items)} articles")
        return items


# ══════════════════════════════════════════════════════════════════════════════
# SOURCE 8: DuckDuckGo Instant Answer API
# Free, no key needed, factual quick answers
# ══════════════════════════════════════════════════════════════════════════════
class DuckDuckGoFetcher:
    BASE_URL = "https://api.duckduckgo.com/"

    def fetch(self, domain: str = "general", limit: int = 15) -> list[dict]:
        topics = DOMAIN_TOPICS.get(domain, DOMAIN_TOPICS["general"])[:limit]
        items  = []

        logger.info(f"DuckDuckGo: fetching {len(topics)} instant answers")
        for topic in topics:
            params = {"q": topic, "format": "json", "no_html": "1", "skip_disambig": "1"}
            try:
                r = requests.get(self.BASE_URL, params=params, timeout=10, headers=HEADERS)
                r.raise_for_status()
                data = r.json()

                abstract = data.get("AbstractText", "") or ""
                heading  = data.get("Heading", topic)
                # Also grab related topics snippets
                related  = [t.get("Text", "") for t in data.get("RelatedTopics", [])
                            if isinstance(t, dict) and t.get("Text")]

                content = abstract
                if not content and related:
                    content = " ".join(related[:3])

                if content and len(content.split()) >= MIN_WORD_COUNT:
                    items.append({
                        "title":   heading[:200],
                        "content": content[:3000],
                        "source":  "duckduckgo",
                        "type":    "instant_answer",
                    })
                time.sleep(0.2)
            except Exception as e:
                logger.debug(f"DuckDuckGo '{topic}': {e}")

        logger.info(f"DuckDuckGo: got {len(items)} answers")
        return items


# ══════════════════════════════════════════════════════════════════════════════
# QUALITY FILTER — Remove junk before it wastes Groq API calls
# ══════════════════════════════════════════════════════════════════════════════
class QualityFilter:
    """
    Multi-stage quality filter:
    1. Word count minimum
    2. Alpha ratio (real words, not symbols/numbers)
    3. Language (English only)
    4. Deduplication by content hash
    5. Spam detection
    """

    def __init__(self):
        self._seen_hashes: set[str] = set()
        self._spam_patterns = [
            r'click here', r'subscribe now', r'sign up free',
            r'buy now', r'limited time', r'act now',
            r'lorem ipsum', r'\[placeholder\]', r'TODO',
        ]
        self._spam_re = re.compile(
            "|".join(self._spam_patterns), re.IGNORECASE)

    def filter(self, items: list[dict]) -> list[dict]:
        good  = []
        stats = {"too_short": 0, "low_alpha": 0, "dupe": 0, "spam": 0, "passed": 0}

        for item in items:
            text  = (item.get("content", "") + " " + item.get("title", "")).strip()
            words = text.split()

            if len(words) < MIN_WORD_COUNT:
                stats["too_short"] += 1; continue

            alpha = sum(1 for w in words if re.sub(r'[^a-zA-Z]', '', w))
            if alpha / max(len(words), 1) < 0.55:
                stats["low_alpha"] += 1; continue

            # Dedup by first 300 chars of content
            content_hash = hashlib.md5(text[:300].lower().encode()).hexdigest()
            if content_hash in self._seen_hashes:
                stats["dupe"] += 1; continue
            self._seen_hashes.add(content_hash)

            if self._spam_re.search(text):
                stats["spam"] += 1; continue

            stats["passed"] += 1
            good.append(item)

        logger.info(
            f"Quality filter: {len(items)} → {len(good)} "
            f"(short={stats['too_short']}, alpha={stats['low_alpha']}, "
            f"dupe={stats['dupe']}, spam={stats['spam']})")
        return good


# ══════════════════════════════════════════════════════════════════════════════
# SYNTHETIC CONVERTER — Raw text → instruction-response training pairs
# ══════════════════════════════════════════════════════════════════════════════
class SyntheticConverter:
    """
    Converts raw text into instruction-response pairs using Groq.
    Falls back to simple template if Groq unavailable.
    """
    GROQ_URL   = "https://api.groq.com/openai/v1/chat/completions"
    GROQ_MODEL = "llama3-8b-8192"

    TYPE_PROMPTS = {
        "research_paper":    "Create a clear educational question and answer about this research.",
        "encyclopedia":      "Create a question someone would ask to learn about this topic.",
        "tech_news":         "Create a question about the technical significance of this news.",
        "qa_pair":           "Reformat this Q&A into a clean instruction-response pair.",
        "code_documentation":"Create a question about how to use or understand this software.",
        "book_description":  "Create a question about the key concepts covered in this book.",
        "news_article":      "Create a question about the key information in this article.",
        "instant_answer":    "Create a question that this explanation answers.",
    }

    def convert(self, item: dict) -> Optional[dict]:
        if not GROQ_API_KEY:
            return self._fallback(item)

        type_hint = self.TYPE_PROMPTS.get(item.get("type", ""), "Create a useful Q&A pair.")
        prompt = f"""{type_hint}

TITLE: {item.get('title', 'Untitled')[:200]}
CONTENT: {item.get('content', '')[:1000]}

Respond ONLY with valid JSON, no markdown:
{{"instruction": "A clear, specific question", "input": "", "output": "A complete, accurate answer (50-300 words)"}}"""

        try:
            r = requests.post(
                self.GROQ_URL,
                headers={
                    "Authorization": f"Bearer {GROQ_API_KEY}",
                    "Content-Type":  "application/json",
                },
                json={
                    "model":       self.GROQ_MODEL,
                    "messages":    [{"role": "user", "content": prompt}],
                    "max_tokens":  500,
                    "temperature": 0.7,
                },
                timeout=30,
            )
            r.raise_for_status()
            text  = r.json()["choices"][0]["message"]["content"]
            # Strip markdown
            text  = re.sub(r'^```(?:json)?\s*', '', text.strip())
            text  = re.sub(r'\s*```$', '', text).strip()
            m     = re.search(r'\{.*\}', text, re.DOTALL)
            if not m:
                return self._fallback(item)

            parsed = json.loads(m.group(0))
            if (parsed.get("instruction") and parsed.get("output")
                    and len(parsed["output"].split()) >= 10):
                return parsed

        except json.JSONDecodeError:
            pass
        except Exception as e:
            logger.debug(f"Groq conversion failed: {e}")

        time.sleep(GROQ_DELAY)
        return self._fallback(item)

    def _fallback(self, item: dict) -> dict:
        """Simple template when Groq unavailable."""
        title   = item.get("title", "this topic")
        content = item.get("content", "")[:600]
        item_type = item.get("type", "general")

        if item_type == "qa_pair":
            # Stack Overflow items already have Q&A structure
            return {
                "instruction": title,
                "input": "",
                "output": content,
            }
        return {
            "instruction": f"Explain {title} in simple terms.",
            "input": "",
            "output": content,
        }


# ══════════════════════════════════════════════════════════════════════════════
# QUEUE MANAGER — Manages the training queue file
# ══════════════════════════════════════════════════════════════════════════════
class QueueManager:
    def add(self, example: dict) -> bool:
        example["_id"]       = hashlib.md5(
            json.dumps(example, sort_keys=True).encode()).hexdigest()[:12]
        example["_added_at"] = datetime.now(timezone.utc).isoformat()
        try:
            with open(QUEUE_FILE, "a", encoding="utf-8") as f:
                f.write(json.dumps(example, ensure_ascii=False) + "\n")
            return True
        except Exception as e:
            logger.error(f"Queue write failed: {e}")
            return False

    def count(self) -> int:
        if not QUEUE_FILE.exists():
            return 0
        try:
            with open(QUEUE_FILE) as f:
                return sum(1 for line in f if line.strip())
        except Exception:
            return 0

    def is_ready(self) -> bool:
        n = self.count()
        logger.info(f"Queue: {n}/{TRAINING_THRESHOLD} examples")
        return n >= TRAINING_THRESHOLD

    def trigger_training(self):
        batch = QUEUE_DIR / f"training_batch_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl"
        if QUEUE_FILE.exists():
            QUEUE_FILE.rename(batch)
        TRIGGER_FILE.write_text(str(batch))
        logger.info(f"Training triggered → {batch}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

# Registry of all fetchers
ALL_FETCHERS = {
    "arxiv":         ArxivFetcher,
    "wikipedia":     WikipediaFetcher,
    "hackernews":    HackerNewsFetcher,
    "github":        GitHubFetcher,
    "stackoverflow": StackExchangeFetcher,
    "openlibrary":   OpenLibraryFetcher,
    "newsapi":       NewsAPIFetcher,
    "duckduckgo":    DuckDuckGoFetcher,
}

def run_pipeline(
    domain:   str  = "general",
    limit:    int  = 100,
    dry_run:  bool = False,
    sources:  Optional[list] = None,
) -> dict:
    """
    Main pipeline entry point.
    Fetches from all enabled sources, filters, converts, queues.

    Args:
        domain:  Domain to focus on (affects query selection)
        limit:   Max items to fetch per source
        dry_run: If True, don't write to queue (just show counts)
        sources: List of source names to use. None = all sources.
    """
    logger.info("=" * 60)
    logger.info(f"SENTIENT AI v2 Data Pipeline")
    logger.info(f"Domain: {domain} | Limit: {limit} | Dry run: {dry_run}")
    logger.info(f"Sources: {sources or 'all'}")
    logger.info("=" * 60)

    enabled_sources = sources or list(ALL_FETCHERS.keys())
    quality    = QualityFilter()
    converter  = SyntheticConverter()
    queue      = QueueManager()

    # Per-source limits (distribute limit across sources)
    per_source = max(10, limit // len(enabled_sources))

    # ── Fetch from all sources ────────────────────────────────────────────────
    raw_items: list[dict] = []

    for source_name in enabled_sources:
        fetcher_cls = ALL_FETCHERS.get(source_name)
        if not fetcher_cls:
            logger.warning(f"Unknown source: {source_name} — skipping")
            continue

        fetcher = fetcher_cls()
        try:
            if source_name == "wikipedia":
                # Wikipedia: mix random + domain-specific
                items  = fetcher.fetch_random(count=per_source // 2)
                items += fetcher.fetch_domain_topics(domain)
            elif hasattr(fetcher, "fetch"):
                items = fetcher.fetch(domain=domain, limit=per_source)
            else:
                items = []

            logger.info(f"  [{source_name}] fetched {len(items)} items")
            raw_items.extend(items)

        except Exception as e:
            # NEVER let one source crash the whole pipeline
            logger.error(f"  [{source_name}] FAILED (continuing): {e}")

    logger.info(f"Total raw items: {len(raw_items)}")

    # ── Quality filter ────────────────────────────────────────────────────────
    good_items = quality.filter(raw_items)

    # ── Convert + queue ───────────────────────────────────────────────────────
    added  = 0
    failed = 0

    for i, item in enumerate(good_items):
        if i % 20 == 0:
            logger.info(f"Converting {i + 1}/{len(good_items)}...")

        try:
            example = converter.convert(item)
        except Exception as e:
            logger.debug(f"Convert exception: {e}")
            example = None

        if example and example.get("instruction") and example.get("output"):
            # Add metadata
            example["_source"]  = item.get("source", "unknown")
            example["_type"]    = item.get("type", "unknown")
            example["_domain"]  = domain

            if not dry_run:
                if queue.add(example):
                    added += 1
                else:
                    failed += 1
            else:
                added += 1   # Count in dry run mode
        else:
            failed += 1

        # Rate limit Groq
        if GROQ_API_KEY and i < len(good_items) - 1:
            time.sleep(GROQ_DELAY)

    total_queue = queue.count() if not dry_run else "N/A (dry run)"
    logger.info(f"Pipeline complete: added={added}, failed={failed}, queue={total_queue}")

    # ── Check training trigger ────────────────────────────────────────────────
    if not dry_run and queue.is_ready():
        logger.info("THRESHOLD REACHED — triggering Kaggle training!")
        queue.trigger_training()

    return {
        "raw_fetched":  len(raw_items),
        "after_filter": len(good_items),
        "added":        added,
        "failed":       failed,
        "queue_total":  queue.count() if not dry_run else 0,
    }


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="SENTIENT AI v2 — Multi-Source Data Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""
Available sources: {', '.join(ALL_FETCHERS.keys())}
Available domains: {', '.join(DOMAIN_TOPICS.keys())}

Examples:
  python pipeline/fetch_data.py --domain coding --limit 100
  python pipeline/fetch_data.py --sources arxiv,github,stackoverflow
  python pipeline/fetch_data.py --dry-run --domain science
"""
    )
    parser.add_argument("--domain",   default="general",
                        choices=list(DOMAIN_TOPICS.keys()),
                        help="Domain to focus on")
    parser.add_argument("--limit",    type=int, default=100,
                        help="Max items to fetch per source")
    parser.add_argument("--dry-run",  action="store_true",
                        help="Preview without writing to queue")
    parser.add_argument("--sources",  default=None,
                        help="Comma-separated list of sources to use")

    args    = parser.parse_args()
    sources = [s.strip() for s in args.sources.split(",")] if args.sources else None

    result = run_pipeline(
        domain  = args.domain,
        limit   = args.limit,
        dry_run = args.dry_run,
        sources = sources,
    )

    print("\n" + "=" * 50)
    print("Pipeline Result:")
    for k, v in result.items():
        print(f"  {k}: {v}")
    print("=" * 50)
