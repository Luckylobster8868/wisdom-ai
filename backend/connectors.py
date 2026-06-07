"""
WISDOM Connectors
=================
Free connectors — no Google required.

Supported:
  - GitHub       (repos, issues, code search)
  - Notion       (read/write pages and databases)
  - Telegram     (send messages, read updates)
  - Discord      (send messages via webhook)
  - Spotify      (search, playback control)
  - Weather      (OpenWeatherMap)
  - News         (NewsAPI)
  - WolframAlpha (math, science, facts)
  - Wikipedia    (search and summaries)

Add to backend/main.py:
    from backend.connectors import router as connectors_router
    app.include_router(connectors_router, prefix="/connectors")

Set env vars for each connector you want to use.
"""

import os, json
from typing import Optional
import httpx
from fastapi import APIRouter
from pydantic import BaseModel

router = APIRouter()


# ══════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════

def _ok(data): return {"ok": True, "data": data}
def _err(msg): return {"ok": False, "error": msg}


# ══════════════════════════════════════════════════════════════
# GITHUB
# ══════════════════════════════════════════════════════════════
# Env: GITHUB_TOKEN (personal access token, free)

class GithubRequest(BaseModel):
    action: str        # search_repos | get_repo | list_issues | create_issue | search_code | get_file
    query:  str = ""
    owner:  str = ""
    repo:   str = ""
    title:  str = ""
    body:   str = ""
    path:   str = ""
    ref:    str = "main"

@router.post("/github")
async def github_connector(req: GithubRequest):
    token = os.getenv("GITHUB_TOKEN", "")
    if not token:
        return _err("GITHUB_TOKEN not set. Get a free token at github.com/settings/tokens")
    hdrs = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
    base = "https://api.github.com"

    try:
        async with httpx.AsyncClient(timeout=15) as c:
            if req.action == "search_repos":
                r = await c.get(f"{base}/search/repositories", params={"q": req.query, "per_page": 10}, headers=hdrs)
                items = r.json().get("items", [])
                return _ok([{"name":i["full_name"],"desc":i.get("description",""),"stars":i["stargazers_count"],"url":i["html_url"]} for i in items])

            elif req.action == "get_repo":
                r = await c.get(f"{base}/repos/{req.owner}/{req.repo}", headers=hdrs)
                d = r.json()
                return _ok({"name":d["full_name"],"desc":d.get("description"),"stars":d["stargazers_count"],"forks":d["forks_count"],"language":d.get("language"),"url":d["html_url"],"topics":d.get("topics",[])})

            elif req.action == "list_issues":
                r = await c.get(f"{base}/repos/{req.owner}/{req.repo}/issues", params={"per_page":20,"state":"open"}, headers=hdrs)
                items = r.json()
                return _ok([{"number":i["number"],"title":i["title"],"state":i["state"],"url":i["html_url"]} for i in items if "pull_request" not in i])

            elif req.action == "create_issue":
                r = await c.post(f"{base}/repos/{req.owner}/{req.repo}/issues", json={"title":req.title,"body":req.body}, headers=hdrs)
                d = r.json()
                return _ok({"number":d["number"],"url":d["html_url"],"title":d["title"]})

            elif req.action == "search_code":
                r = await c.get(f"{base}/search/code", params={"q":req.query,"per_page":10}, headers=hdrs)
                items = r.json().get("items",[])
                return _ok([{"name":i["name"],"path":i["path"],"repo":i["repository"]["full_name"],"url":i["html_url"]} for i in items])

            elif req.action == "get_file":
                r = await c.get(f"{base}/repos/{req.owner}/{req.repo}/contents/{req.path}", params={"ref":req.ref}, headers=hdrs)
                d = r.json()
                import base64
                content = base64.b64decode(d["content"]).decode("utf-8", errors="replace") if d.get("content") else ""
                return _ok({"name":d["name"],"path":d["path"],"content":content[:8000],"size":d["size"]})

            else:
                return _err(f"Unknown action: {req.action}")
    except Exception as e:
        return _err(str(e))


# ══════════════════════════════════════════════════════════════
# NOTION
# ══════════════════════════════════════════════════════════════
# Env: NOTION_TOKEN (integration token, free)

class NotionRequest(BaseModel):
    action:    str        # search | get_page | create_page | update_page | list_databases | query_db
    query:     str = ""
    page_id:   str = ""
    db_id:     str = ""
    title:     str = ""
    content:   str = ""
    properties: dict = {}
    filter:    dict = {}

@router.post("/notion")
async def notion_connector(req: NotionRequest):
    token = os.getenv("NOTION_TOKEN", "")
    if not token:
        return _err("NOTION_TOKEN not set. Create a free integration at notion.so/my-integrations")
    hdrs = {"Authorization": f"Bearer {token}", "Notion-Version": "2022-06-28", "Content-Type": "application/json"}
    base = "https://api.notion.com/v1"

    try:
        async with httpx.AsyncClient(timeout=15) as c:
            if req.action == "search":
                r = await c.post(f"{base}/search", json={"query": req.query, "page_size": 20}, headers=hdrs)
                results = r.json().get("results", [])
                pages = []
                for p in results:
                    title = ""
                    if p["object"] == "page":
                        props = p.get("properties", {})
                        for k, v in props.items():
                            if v.get("type") == "title":
                                texts = v.get("title", [])
                                title = "".join(t.get("plain_text","") for t in texts)
                                break
                    pages.append({"id":p["id"],"type":p["object"],"title":title,"url":p.get("url","")})
                return _ok(pages)

            elif req.action == "get_page":
                r = await c.get(f"{base}/pages/{req.page_id}", headers=hdrs)
                d = r.json()
                # Get blocks (content)
                rb = await c.get(f"{base}/blocks/{req.page_id}/children", headers=hdrs)
                blocks = rb.json().get("results", [])
                text_parts = []
                for b in blocks[:50]:
                    btype = b.get("type", "")
                    rich = b.get(btype, {}).get("rich_text", [])
                    text = "".join(t.get("plain_text","") for t in rich)
                    if text: text_parts.append(text)
                return _ok({"id":d["id"],"url":d.get("url"),"content": "\n".join(text_parts)})

            elif req.action == "create_page":
                # Create in a database or as standalone
                body = {
                    "parent": {"database_id": req.db_id} if req.db_id else {"type": "workspace", "workspace": True},
                    "properties": req.properties or {"title": {"title": [{"text":{"content": req.title}}]}},
                    "children": [{"object":"block","type":"paragraph","paragraph":{"rich_text":[{"type":"text","text":{"content":req.content[:2000]}}]}}] if req.content else []
                }
                r = await c.post(f"{base}/pages", json=body, headers=hdrs)
                d = r.json()
                return _ok({"id":d.get("id"),"url":d.get("url")})

            elif req.action == "query_db":
                body = {"filter": req.filter} if req.filter else {}
                body["page_size"] = 20
                r = await c.post(f"{base}/databases/{req.db_id}/query", json=body, headers=hdrs)
                results = r.json().get("results", [])
                rows = []
                for p in results:
                    row = {"id": p["id"]}
                    for k, v in p.get("properties", {}).items():
                        vtype = v.get("type","")
                        if vtype == "title": row[k] = "".join(t.get("plain_text","") for t in v.get("title",[]))
                        elif vtype == "rich_text": row[k] = "".join(t.get("plain_text","") for t in v.get("rich_text",[]))
                        elif vtype == "number": row[k] = v.get("number")
                        elif vtype == "select": row[k] = v.get("select",{}).get("name")
                        elif vtype == "checkbox": row[k] = v.get("checkbox")
                        elif vtype == "date": row[k] = v.get("date",{}).get("start") if v.get("date") else None
                    rows.append(row)
                return _ok(rows)

            else:
                return _err(f"Unknown action: {req.action}")
    except Exception as e:
        return _err(str(e))


# ══════════════════════════════════════════════════════════════
# TELEGRAM
# ══════════════════════════════════════════════════════════════
# Env: TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID

class TelegramRequest(BaseModel):
    action:  str        # send_message | get_updates | send_photo
    text:    str = ""
    chat_id: str = ""
    photo_url: str = ""
    parse_mode: str = "Markdown"

@router.post("/telegram")
async def telegram_connector(req: TelegramRequest):
    token = os.getenv("TELEGRAM_BOT_TOKEN", "")
    if not token:
        return _err("TELEGRAM_BOT_TOKEN not set. Create a bot via @BotFather on Telegram (free)")
    chat_id = req.chat_id or os.getenv("TELEGRAM_CHAT_ID", "")
    base = f"https://api.telegram.org/bot{token}"

    try:
        async with httpx.AsyncClient(timeout=15) as c:
            if req.action == "send_message":
                if not chat_id: return _err("chat_id required or set TELEGRAM_CHAT_ID env var")
                r = await c.post(f"{base}/sendMessage", json={"chat_id":chat_id,"text":req.text,"parse_mode":req.parse_mode})
                d = r.json()
                return _ok({"message_id":d.get("result",{}).get("message_id"),"sent":d.get("ok")})

            elif req.action == "get_updates":
                r = await c.get(f"{base}/getUpdates", params={"limit":10,"offset":-10})
                updates = r.json().get("result",[])
                messages = []
                for u in updates:
                    msg = u.get("message",{})
                    if msg:
                        messages.append({
                            "id":msg.get("message_id"),
                            "from":msg.get("from",{}).get("username",""),
                            "text":msg.get("text",""),
                            "date":msg.get("date"),
                        })
                return _ok(messages)

            elif req.action == "send_photo":
                if not chat_id: return _err("chat_id required")
                r = await c.post(f"{base}/sendPhoto", json={"chat_id":chat_id,"photo":req.photo_url,"caption":req.text})
                return _ok({"sent":r.json().get("ok")})

            else:
                return _err(f"Unknown action: {req.action}")
    except Exception as e:
        return _err(str(e))


# ══════════════════════════════════════════════════════════════
# DISCORD
# ══════════════════════════════════════════════════════════════
# Env: DISCORD_WEBHOOK_URL (free, no bot needed)

class DiscordRequest(BaseModel):
    action:  str = "send_message"
    text:    str = ""
    username: str = "Wisdom"
    embed_title: str = ""
    embed_color: int = 0x7c3aed

@router.post("/discord")
async def discord_connector(req: DiscordRequest):
    webhook = os.getenv("DISCORD_WEBHOOK_URL", "")
    if not webhook:
        return _err("DISCORD_WEBHOOK_URL not set. Create a webhook: Server → Edit Channel → Integrations → Webhooks (free)")

    try:
        async with httpx.AsyncClient(timeout=15) as c:
            payload: dict = {"username": req.username}
            if req.embed_title:
                payload["embeds"] = [{"title": req.embed_title, "description": req.text, "color": req.embed_color}]
            else:
                payload["content"] = req.text
            r = await c.post(webhook, json=payload)
            return _ok({"sent": r.status_code in (200, 204)})
    except Exception as e:
        return _err(str(e))


# ══════════════════════════════════════════════════════════════
# WEATHER
# ══════════════════════════════════════════════════════════════
# Env: OPENWEATHER_API_KEY (free tier: 60 calls/min)

class WeatherRequest(BaseModel):
    action: str = "current"   # current | forecast | air_quality
    city:   str = ""
    lat:    float = 0.0
    lon:    float = 0.0
    units:  str = "metric"    # metric | imperial

@router.post("/weather")
async def weather_connector(req: WeatherRequest):
    key = os.getenv("OPENWEATHER_API_KEY", "")
    if not key:
        return _err("OPENWEATHER_API_KEY not set. Get free key at openweathermap.org/api (1000 calls/day free)")

    loc = {"q": req.city} if req.city else {"lat": req.lat, "lon": req.lon}
    try:
        async with httpx.AsyncClient(timeout=15) as c:
            if req.action == "current":
                r = await c.get("https://api.openweathermap.org/data/2.5/weather",
                    params={**loc, "appid": key, "units": req.units})
                d = r.json()
                return _ok({
                    "city":        d.get("name"),
                    "country":     d.get("sys",{}).get("country"),
                    "temp":        d.get("main",{}).get("temp"),
                    "feels_like":  d.get("main",{}).get("feels_like"),
                    "humidity":    d.get("main",{}).get("humidity"),
                    "description": d.get("weather",[{}])[0].get("description",""),
                    "wind_speed":  d.get("wind",{}).get("speed"),
                    "units":       "°C" if req.units=="metric" else "°F",
                })

            elif req.action == "forecast":
                r = await c.get("https://api.openweathermap.org/data/2.5/forecast",
                    params={**loc, "appid": key, "units": req.units, "cnt": 8})
                items = r.json().get("list",[])
                return _ok([{
                    "time":  i.get("dt_txt",""),
                    "temp":  i.get("main",{}).get("temp"),
                    "desc":  i.get("weather",[{}])[0].get("description",""),
                } for i in items])

            else:
                return _err(f"Unknown action: {req.action}")
    except Exception as e:
        return _err(str(e))


# ══════════════════════════════════════════════════════════════
# NEWS
# ══════════════════════════════════════════════════════════════
# Env: NEWS_API_KEY (free at newsapi.org — 100 req/day)

class NewsRequest(BaseModel):
    action:   str = "top"     # top | search | sources
    query:    str = ""
    category: str = ""        # business technology science health sports entertainment
    country:  str = "us"
    language: str = "en"
    page_size: int = 10

@router.post("/news")
async def news_connector(req: NewsRequest):
    key = os.getenv("NEWS_API_KEY", "")
    if not key:
        return _err("NEWS_API_KEY not set. Get free key at newsapi.org (100 req/day free)")

    try:
        async with httpx.AsyncClient(timeout=15) as c:
            if req.action == "top":
                params = {"apiKey":key,"pageSize":req.page_size,"language":req.language}
                if req.category: params["category"] = req.category
                if req.country:  params["country"]  = req.country
                r = await c.get("https://newsapi.org/v2/top-headlines", params=params)
                articles = r.json().get("articles",[])
                return _ok([{"title":a["title"],"source":a["source"]["name"],"url":a["url"],"published":a.get("publishedAt",""),"description":a.get("description","")} for a in articles])

            elif req.action == "search":
                r = await c.get("https://newsapi.org/v2/everything",
                    params={"q":req.query,"apiKey":key,"pageSize":req.page_size,"language":req.language,"sortBy":"publishedAt"})
                articles = r.json().get("articles",[])
                return _ok([{"title":a["title"],"source":a["source"]["name"],"url":a["url"],"published":a.get("publishedAt",""),"description":a.get("description","")} for a in articles])

            else:
                return _err(f"Unknown action: {req.action}")
    except Exception as e:
        return _err(str(e))


# ══════════════════════════════════════════════════════════════
# WOLFRAMALPHA
# ══════════════════════════════════════════════════════════════
# Env: WOLFRAM_APP_ID (free at developer.wolframalpha.com — 2000 req/month)

class WolframRequest(BaseModel):
    query: str

@router.post("/wolfram")
async def wolfram_connector(req: WolframRequest):
    app_id = os.getenv("WOLFRAM_APP_ID", "")
    if not app_id:
        return _err("WOLFRAM_APP_ID not set. Free at developer.wolframalpha.com (2000 req/month)")
    try:
        async with httpx.AsyncClient(timeout=20) as c:
            r = await c.get("http://api.wolframalpha.com/v1/result",
                params={"i": req.query, "appid": app_id, "timeout": 15})
            if r.status_code == 200:
                return _ok({"answer": r.text, "query": req.query})
            # Fallback: short answers API
            r2 = await c.get("http://api.wolframalpha.com/v1/spoken",
                params={"i": req.query, "appid": app_id})
            return _ok({"answer": r2.text if r2.status_code==200 else "Could not compute", "query": req.query})
    except Exception as e:
        return _err(str(e))


# ══════════════════════════════════════════════════════════════
# WIKIPEDIA
# ══════════════════════════════════════════════════════════════
# No API key needed — fully free

class WikiRequest(BaseModel):
    action: str = "search"    # search | summary | random
    query:  str = ""
    sentences: int = 5

@router.post("/wikipedia")
async def wikipedia_connector(req: WikiRequest):
    try:
        async with httpx.AsyncClient(timeout=15) as c:
            if req.action == "search":
                r = await c.get("https://en.wikipedia.org/w/api.php",
                    params={"action":"query","list":"search","srsearch":req.query,"format":"json","srlimit":8})
                results = r.json().get("query",{}).get("search",[])
                return _ok([{"title":s["title"],"snippet":s["snippet"].replace('<span class="searchmatch">','').replace('</span>',''),"pageid":s["pageid"]} for s in results])

            elif req.action == "summary":
                r = await c.get(f"https://en.wikipedia.org/api/rest_v1/page/summary/{req.query.replace(' ','_')}")
                d = r.json()
                return _ok({"title":d.get("title"),"extract":d.get("extract",""),"url":d.get("content_urls",{}).get("desktop",{}).get("page",""),"image":d.get("thumbnail",{}).get("source","")})

            elif req.action == "random":
                r = await c.get("https://en.wikipedia.org/api/rest_v1/page/random/summary")
                d = r.json()
                return _ok({"title":d.get("title"),"extract":d.get("extract",""),"url":d.get("content_urls",{}).get("desktop",{}).get("page","")})

            else:
                return _err(f"Unknown action: {req.action}")
    except Exception as e:
        return _err(str(e))


# ══════════════════════════════════════════════════════════════
# SPOTIFY
# ══════════════════════════════════════════════════════════════
# Env: SPOTIFY_CLIENT_ID, SPOTIFY_CLIENT_SECRET (free at developer.spotify.com)
# Note: playback control requires Spotify Premium

class SpotifyRequest(BaseModel):
    action:       str        # search | get_track | get_artist | recommendations | play | pause | next | volume
    query:        str = ""
    type:         str = "track"   # track | artist | album | playlist
    limit:        int = 10
    access_token: str = ""        # pass from frontend after OAuth
    volume:       int = 50

@router.post("/spotify/token")
async def spotify_token():
    """Get client credentials token for search (no user login needed)."""
    cid = os.getenv("SPOTIFY_CLIENT_ID","")
    sec = os.getenv("SPOTIFY_CLIENT_SECRET","")
    if not cid or not sec:
        return _err("SPOTIFY_CLIENT_ID and SPOTIFY_CLIENT_SECRET not set. Free at developer.spotify.com")
    import base64
    creds = base64.b64encode(f"{cid}:{sec}".encode()).decode()
    try:
        async with httpx.AsyncClient(timeout=10) as c:
            r = await c.post("https://accounts.spotify.com/api/token",
                data={"grant_type":"client_credentials"},
                headers={"Authorization":f"Basic {creds}","Content-Type":"application/x-www-form-urlencoded"})
            d = r.json()
            return _ok({"access_token":d.get("access_token"),"expires_in":d.get("expires_in")})
    except Exception as e:
        return _err(str(e))

@router.post("/spotify")
async def spotify_connector(req: SpotifyRequest):
    token = req.access_token
    if not token:
        return _err("access_token required. Call /connectors/spotify/token first.")
    hdrs = {"Authorization": f"Bearer {token}"}
    base = "https://api.spotify.com/v1"
    try:
        async with httpx.AsyncClient(timeout=15) as c:
            if req.action == "search":
                r = await c.get(f"{base}/search", params={"q":req.query,"type":req.type,"limit":req.limit}, headers=hdrs)
                d = r.json()
                key = req.type + "s"
                items = d.get(key,{}).get("items",[])
                def fmt(i):
                    if req.type == "track":
                        return {"name":i["name"],"artist":", ".join(a["name"] for a in i["artists"]),"album":i["album"]["name"],"uri":i["uri"],"duration_ms":i["duration_ms"]}
                    elif req.type == "artist":
                        return {"name":i["name"],"genres":i.get("genres",[]),"followers":i.get("followers",{}).get("total",0),"uri":i["uri"]}
                    return {"name":i.get("name",""),"uri":i.get("uri","")}
                return _ok([fmt(i) for i in items])

            elif req.action in ("play","pause","next","previous"):
                method = "PUT" if req.action in ("play","pause") else "POST"
                endpoint = {"play":"/me/player/play","pause":"/me/player/pause","next":"/me/player/next","previous":"/me/player/previous"}[req.action]
                r = await c.request(method, f"{base}{endpoint}", headers=hdrs)
                return _ok({"action":req.action,"success":r.status_code in (200,204)})

            elif req.action == "volume":
                r = await c.put(f"{base}/me/player/volume", params={"volume_percent":req.volume}, headers=hdrs)
                return _ok({"volume":req.volume,"success":r.status_code in (200,204)})

            else:
                return _err(f"Unknown action: {req.action}")
    except Exception as e:
        return _err(str(e))


# ══════════════════════════════════════════════════════════════
# CONNECTOR STATUS — list all and their status
# ══════════════════════════════════════════════════════════════

@router.get("/status")
async def connector_status():
    connectors = [
        {"id":"github",    "name":"GitHub",       "env":"GITHUB_TOKEN",           "free":True,  "connected":bool(os.getenv("GITHUB_TOKEN")),   "icon":"🐙"},
        {"id":"notion",    "name":"Notion",        "env":"NOTION_TOKEN",           "free":True,  "connected":bool(os.getenv("NOTION_TOKEN")),    "icon":"📝"},
        {"id":"telegram",  "name":"Telegram",      "env":"TELEGRAM_BOT_TOKEN",     "free":True,  "connected":bool(os.getenv("TELEGRAM_BOT_TOKEN")),"icon":"✈️"},
        {"id":"discord",   "name":"Discord",       "env":"DISCORD_WEBHOOK_URL",    "free":True,  "connected":bool(os.getenv("DISCORD_WEBHOOK_URL")),"icon":"🎮"},
        {"id":"weather",   "name":"Weather",       "env":"OPENWEATHER_API_KEY",    "free":True,  "connected":bool(os.getenv("OPENWEATHER_API_KEY")),"icon":"🌤"},
        {"id":"news",      "name":"News",           "env":"NEWS_API_KEY",           "free":True,  "connected":bool(os.getenv("NEWS_API_KEY")),    "icon":"📰"},
        {"id":"wolfram",   "name":"WolframAlpha",  "env":"WOLFRAM_APP_ID",         "free":True,  "connected":bool(os.getenv("WOLFRAM_APP_ID")),  "icon":"🔢"},
        {"id":"wikipedia", "name":"Wikipedia",     "env":None,                     "free":True,  "connected":True,                              "icon":"📖"},
        {"id":"spotify",   "name":"Spotify",       "env":"SPOTIFY_CLIENT_ID",      "free":True,  "connected":bool(os.getenv("SPOTIFY_CLIENT_ID")),"icon":"🎵"},
        {"id":"google",    "name":"Google",        "env":"GOOGLE_CLIENT_ID",       "free":True,  "connected":bool(os.getenv("GOOGLE_CLIENT_ID")),"icon":"G"},
        {"id":"gmail",     "name":"Gmail",         "env":"GOOGLE_CLIENT_ID",       "free":True,  "connected":bool(os.getenv("GOOGLE_CLIENT_ID")),"icon":"📧"},
        {"id":"gcal",      "name":"Google Calendar","env":"GOOGLE_CLIENT_ID",      "free":True,  "connected":bool(os.getenv("GOOGLE_CLIENT_ID")),"icon":"📅"},
        {"id":"gdrive",    "name":"Google Drive",  "env":"GOOGLE_CLIENT_ID",       "free":True,  "connected":bool(os.getenv("GOOGLE_CLIENT_ID")),"icon":"💾"},
        {"id":"gist",      "name":"GitHub Gist",   "env":"GITHUB_TOKEN",           "free":True,  "connected":bool(os.getenv("GITHUB_TOKEN")),   "icon":"📋"},
    ]
    return {"connectors": connectors, "total": len(connectors), "active": sum(1 for c in connectors if c["connected"])}


# ══════════════════════════════════════════════════════════════
# GOOGLE (OAuth2 — requires user to authenticate)
# ══════════════════════════════════════════════════════════════
# Env: GOOGLE_CLIENT_ID, GOOGLE_CLIENT_SECRET
# User provides access_token after OAuth flow

class GoogleRequest(BaseModel):
    action:       str        # gmail_list | gmail_send | gmail_read | calendar_list | calendar_create | drive_list | drive_read
    access_token: str        # OAuth2 token from frontend
    query:        str = ""
    message_id:   str = ""
    to:           str = ""
    subject:      str = ""
    body:         str = ""
    event_title:  str = ""
    event_start:  str = ""   # ISO 8601
    event_end:    str = ""
    file_id:      str = ""
    max_results:  int = 10

@router.post("/google")
async def google_connector(req: GoogleRequest):
    if not req.access_token:
        return _err("access_token required. Use Google OAuth2 to get one.")
    hdrs = {"Authorization": f"Bearer {req.access_token}"}

    try:
        async with httpx.AsyncClient(timeout=15) as c:

            # ── GMAIL ─────────────────────────────────────────
            if req.action == "gmail_list":
                r = await c.get("https://gmail.googleapis.com/gmail/v1/users/me/messages",
                    params={"maxResults": req.max_results, "q": req.query or "is:inbox"}, headers=hdrs)
                msgs = r.json().get("messages", [])
                # Fetch subject/from for each
                results = []
                for m in msgs[:5]:
                    mr = await c.get(f"https://gmail.googleapis.com/gmail/v1/users/me/messages/{m['id']}",
                        params={"format":"metadata","metadataHeaders":["Subject","From","Date"]}, headers=hdrs)
                    d = mr.json()
                    headers_list = d.get("payload",{}).get("headers",[])
                    hmap = {h["name"]:h["value"] for h in headers_list}
                    results.append({"id":m["id"],"subject":hmap.get("Subject",""),"from":hmap.get("From",""),"date":hmap.get("Date",""),"snippet":d.get("snippet","")})
                return _ok(results)

            elif req.action == "gmail_send":
                import base64
                from email.mime.text import MIMEText
                msg = MIMEText(req.body)
                msg["to"] = req.to; msg["subject"] = req.subject
                raw = base64.urlsafe_b64encode(msg.as_bytes()).decode()
                r = await c.post("https://gmail.googleapis.com/gmail/v1/users/me/messages/send",
                    json={"raw": raw}, headers=hdrs)
                return _ok({"sent": r.status_code == 200, "id": r.json().get("id")})

            elif req.action == "gmail_read":
                r = await c.get(f"https://gmail.googleapis.com/gmail/v1/users/me/messages/{req.message_id}",
                    params={"format":"full"}, headers=hdrs)
                d = r.json()
                # Extract body
                import base64
                body = ""
                payload = d.get("payload",{})
                if payload.get("body",{}).get("data"):
                    body = base64.urlsafe_b64decode(payload["body"]["data"]).decode("utf-8","replace")
                elif payload.get("parts"):
                    for part in payload["parts"]:
                        if part.get("mimeType") == "text/plain" and part.get("body",{}).get("data"):
                            body = base64.urlsafe_b64decode(part["body"]["data"]).decode("utf-8","replace")
                            break
                return _ok({"id":d["id"],"snippet":d.get("snippet",""),"body":body[:3000]})

            # ── GOOGLE CALENDAR ───────────────────────────────
            elif req.action == "calendar_list":
                r = await c.get("https://www.googleapis.com/calendar/v3/calendars/primary/events",
                    params={"maxResults":req.max_results,"orderBy":"startTime","singleEvents":True,
                            "timeMin": req.query or "2024-01-01T00:00:00Z"}, headers=hdrs)
                events = r.json().get("items",[])
                return _ok([{"id":e["id"],"title":e.get("summary",""),"start":e.get("start",{}).get("dateTime",e.get("start",{}).get("date","")),"end":e.get("end",{}).get("dateTime",""),"location":e.get("location","")} for e in events])

            elif req.action == "calendar_create":
                body = {"summary":req.event_title,"start":{"dateTime":req.event_start,"timeZone":"UTC"},"end":{"dateTime":req.event_end,"timeZone":"UTC"}}
                r = await c.post("https://www.googleapis.com/calendar/v3/calendars/primary/events", json=body, headers=hdrs)
                d = r.json()
                return _ok({"id":d.get("id"),"title":d.get("summary"),"url":d.get("htmlLink")})

            # ── GOOGLE DRIVE ──────────────────────────────────
            elif req.action == "drive_list":
                r = await c.get("https://www.googleapis.com/drive/v3/files",
                    params={"pageSize":req.max_results,"q":req.query or "trashed=false","fields":"files(id,name,mimeType,size,modifiedTime)"}, headers=hdrs)
                files = r.json().get("files",[])
                return _ok([{"id":f["id"],"name":f["name"],"type":f.get("mimeType",""),"size":f.get("size",""),"modified":f.get("modifiedTime","")} for f in files])

            elif req.action == "drive_read":
                r = await c.get(f"https://www.googleapis.com/drive/v3/files/{req.file_id}",
                    params={"alt":"media"}, headers=hdrs)
                return _ok({"content": r.text[:5000]})

            else:
                return _err(f"Unknown action: {req.action}")

    except Exception as e:
        return _err(str(e))

@router.get("/google/auth-url")
async def google_auth_url(redirect_uri: str = ""):
    cid = os.getenv("GOOGLE_CLIENT_ID","")
    if not cid:
        return _err("GOOGLE_CLIENT_ID not set. Create at console.cloud.google.com (free)")
    scope = "https://www.googleapis.com/auth/gmail.modify https://www.googleapis.com/auth/calendar https://www.googleapis.com/auth/drive.readonly"
    import urllib.parse
    params = {"client_id":cid,"redirect_uri":redirect_uri or "urn:ietf:wg:oauth:2.0:oob","response_type":"code","scope":scope,"access_type":"offline"}
    url = "https://accounts.google.com/o/oauth2/v2/auth?" + urllib.parse.urlencode(params)
    return _ok({"auth_url": url})


# ══════════════════════════════════════════════════════════════
# GITHUB GIST (free, no extra setup if GITHUB_TOKEN set)
# ══════════════════════════════════════════════════════════════

class GistRequest(BaseModel):
    action:      str = "list"   # list | create | get
    description: str = ""
    content:     str = ""
    filename:    str = "wisdom_note.md"
    gist_id:     str = ""
    public:      bool = False

@router.post("/gist")
async def gist_connector(req: GistRequest):
    token = os.getenv("GITHUB_TOKEN","")
    if not token: return _err("GITHUB_TOKEN not set (same token as GitHub connector)")
    hdrs = {"Authorization":f"Bearer {token}","Accept":"application/vnd.github+json"}
    try:
        async with httpx.AsyncClient(timeout=15) as c:
            if req.action == "list":
                r = await c.get("https://api.github.com/gists", params={"per_page":20}, headers=hdrs)
                return _ok([{"id":g["id"],"desc":g.get("description",""),"url":g["html_url"],"updated":g["updated_at"]} for g in r.json()])
            elif req.action == "create":
                r = await c.post("https://api.github.com/gists",
                    json={"description":req.description,"public":req.public,"files":{req.filename:{"content":req.content}}}, headers=hdrs)
                d = r.json()
                return _ok({"id":d.get("id"),"url":d.get("html_url")})
            elif req.action == "get":
                r = await c.get(f"https://api.github.com/gists/{req.gist_id}", headers=hdrs)
                d = r.json()
                content = ""
                for fname, fdata in d.get("files",{}).items():
                    content += f"### {fname}\n{fdata.get('content','')}\n\n"
                return _ok({"id":d["id"],"desc":d.get("description",""),"content":content[:5000]})
    except Exception as e:
        return _err(str(e))


# ══════════════════════════════════════════════════════════════
# PASTEBIN (free, no auth needed for reading)
# ══════════════════════════════════════════════════════════════

class PastebinRequest(BaseModel):
    action:  str = "get"    # get | create
    paste_key: str = ""
    content:   str = ""
    title:     str = ""
    expiry:    str = "1D"   # N=never, 1D, 1W, 2W, 1M

@router.post("/pastebin")
async def pastebin_connector(req: PastebinRequest):
    try:
        async with httpx.AsyncClient(timeout=15) as c:
            if req.action == "get":
                r = await c.get(f"https://pastebin.com/raw/{req.paste_key}")
                return _ok({"content": r.text[:8000], "url": f"https://pastebin.com/{req.paste_key}"})
            elif req.action == "create":
                api_key = os.getenv("PASTEBIN_API_KEY","")
                if not api_key: return _err("PASTEBIN_API_KEY not set. Free at pastebin.com/api")
                r = await c.post("https://pastebin.com/api/api_post.php", data={
                    "api_dev_key":api_key,"api_option":"paste","api_paste_code":req.content,
                    "api_paste_name":req.title,"api_paste_expire_date":req.expiry,"api_paste_private":1})
                return _ok({"url": r.text if r.text.startswith("https") else None, "error": r.text if not r.text.startswith("https") else None})
    except Exception as e:
        return _err(str(e))
