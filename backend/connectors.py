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
    gc = bool(os.getenv("GOOGLE_CLIENT_ID"))
    gh = bool(os.getenv("GITHUB_TOKEN"))
    connectors = [
        # Productivity
        {"id":"notion",    "name":"Notion",         "env":"NOTION_TOKEN",          "free":True, "connected":bool(os.getenv("NOTION_TOKEN")),    "icon":"📝", "cat":"productivity"},
        {"id":"todoist",   "name":"Todoist",         "env":"TODOIST_TOKEN",         "free":True, "connected":bool(os.getenv("TODOIST_TOKEN")),   "icon":"✅", "cat":"productivity"},
        {"id":"airtable",  "name":"Airtable",        "env":"AIRTABLE_TOKEN",        "free":True, "connected":bool(os.getenv("AIRTABLE_TOKEN")),  "icon":"🗃", "cat":"productivity"},
        {"id":"linear",    "name":"Linear",          "env":"LINEAR_API_KEY",        "free":True, "connected":bool(os.getenv("LINEAR_API_KEY")),  "icon":"📐", "cat":"productivity"},
        {"id":"slack",     "name":"Slack",           "env":"SLACK_BOT_TOKEN",       "free":True, "connected":bool(os.getenv("SLACK_BOT_TOKEN")), "icon":"💬", "cat":"productivity"},
        # Google
        {"id":"gmail",     "name":"Gmail",           "env":"GOOGLE_CLIENT_ID",      "free":True, "connected":gc, "icon":"📧", "cat":"google"},
        {"id":"gcal",      "name":"Google Calendar", "env":"GOOGLE_CLIENT_ID",      "free":True, "connected":gc, "icon":"📅", "cat":"google"},
        {"id":"gdrive",    "name":"Google Drive",    "env":"GOOGLE_CLIENT_ID",      "free":True, "connected":gc, "icon":"💾", "cat":"google"},
        # Microsoft
        {"id":"microsoft", "name":"Microsoft 365",   "env":"MS_CLIENT_ID",          "free":True, "connected":bool(os.getenv("MS_CLIENT_ID")),   "icon":"🪟", "cat":"microsoft"},
        # Communication
        {"id":"telegram",  "name":"Telegram",        "env":"TELEGRAM_BOT_TOKEN",    "free":True, "connected":bool(os.getenv("TELEGRAM_BOT_TOKEN")),"icon":"✈️","cat":"comms"},
        {"id":"discord",   "name":"Discord",         "env":"DISCORD_WEBHOOK_URL",   "free":True, "connected":bool(os.getenv("DISCORD_WEBHOOK_URL")),"icon":"🎮","cat":"comms"},
        # Dev
        {"id":"github",    "name":"GitHub",          "env":"GITHUB_TOKEN",          "free":True, "connected":gh,                                 "icon":"🐙", "cat":"dev"},
        {"id":"gist",      "name":"GitHub Gist",     "env":"GITHUB_TOKEN",          "free":True, "connected":gh,                                 "icon":"📋", "cat":"dev"},
        {"id":"vercel",    "name":"Vercel",          "env":"VERCEL_TOKEN",           "free":True, "connected":bool(os.getenv("VERCEL_TOKEN")),    "icon":"▲",  "cat":"dev"},
        {"id":"huggingface","name":"HuggingFace",    "env":"HUGGINGFACE_TOKEN",      "free":True, "connected":bool(os.getenv("HUGGINGFACE_TOKEN")),"icon":"🤗","cat":"dev"},
        {"id":"stripe",    "name":"Stripe",          "env":"STRIPE_SECRET_KEY",      "free":True, "connected":bool(os.getenv("STRIPE_SECRET_KEY")),"icon":"💳","cat":"dev"},
        # Design
        {"id":"figma",     "name":"Figma",           "env":"FIGMA_TOKEN",            "free":True, "connected":bool(os.getenv("FIGMA_TOKEN")),     "icon":"🎨", "cat":"design"},
        {"id":"canva",     "name":"Canva",           "env":"CANVA_CLIENT_ID",        "free":True, "connected":bool(os.getenv("CANVA_CLIENT_ID")), "icon":"✏️", "cat":"design"},
        # Data & Info
        {"id":"wikipedia", "name":"Wikipedia",       "env":None,                     "free":True, "connected":True,                               "icon":"📖", "cat":"data"},
        {"id":"wolfram",   "name":"WolframAlpha",    "env":"WOLFRAM_APP_ID",         "free":True, "connected":bool(os.getenv("WOLFRAM_APP_ID")),  "icon":"🔢", "cat":"data"},
        {"id":"news",      "name":"News",             "env":"NEWS_API_KEY",           "free":True, "connected":bool(os.getenv("NEWS_API_KEY")),    "icon":"📰", "cat":"data"},
        {"id":"weather",   "name":"Weather",          "env":"OPENWEATHER_API_KEY",   "free":True, "connected":bool(os.getenv("OPENWEATHER_API_KEY")),"icon":"🌤","cat":"data"},
        # Media
        {"id":"spotify",   "name":"Spotify",         "env":"SPOTIFY_CLIENT_ID",      "free":True, "connected":bool(os.getenv("SPOTIFY_CLIENT_ID")),"icon":"🎵","cat":"media"},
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


# ══════════════════════════════════════════════════════════════
# HUGGING FACE
# Env: HUGGINGFACE_TOKEN (free at huggingface.co/settings/tokens)
# ══════════════════════════════════════════════════════════════

class HuggingFaceRequest(BaseModel):
    action: str        # search_models | model_info | run_inference | list_datasets
    query:  str = ""
    model:  str = ""
    inputs: str = ""
    task:   str = "text-generation"

@router.post("/huggingface")
async def huggingface_connector(req: HuggingFaceRequest):
    token = os.getenv("HUGGINGFACE_TOKEN", "")
    hdrs  = {"Authorization": f"Bearer {token}"} if token else {}
    try:
        async with httpx.AsyncClient(timeout=20) as c:
            if req.action == "search_models":
                r = await c.get("https://huggingface.co/api/models",
                    params={"search": req.query, "limit": 10, "sort": "downloads"}, headers=hdrs)
                items = r.json()
                return _ok([{"id":m["modelId"],"task":m.get("pipeline_tag",""),"downloads":m.get("downloads",0),"likes":m.get("likes",0)} for m in items])
            elif req.action == "model_info":
                r = await c.get(f"https://huggingface.co/api/models/{req.model}", headers=hdrs)
                d = r.json()
                return _ok({"id":d.get("modelId"),"task":d.get("pipeline_tag"),"downloads":d.get("downloads"),"likes":d.get("likes"),"tags":d.get("tags",[])[:10]})
            elif req.action == "run_inference":
                if not token: return _err("HUGGINGFACE_TOKEN required for inference")
                r = await c.post(f"https://api-inference.huggingface.co/models/{req.model}",
                    json={"inputs": req.inputs}, headers=hdrs)
                return _ok(r.json())
            elif req.action == "list_datasets":
                r = await c.get("https://huggingface.co/api/datasets",
                    params={"search": req.query, "limit": 10}, headers=hdrs)
                return _ok([{"id":d["id"],"downloads":d.get("downloads",0)} for d in r.json()])
    except Exception as e:
        return _err(str(e))


# ══════════════════════════════════════════════════════════════
# VERCEL
# Env: VERCEL_TOKEN (free at vercel.com/account/tokens)
# ══════════════════════════════════════════════════════════════

class VercelRequest(BaseModel):
    action:     str        # list_projects | list_deployments | get_deployment | create_deployment | get_logs
    project_id: str = ""
    deployment_id: str = ""
    name:       str = ""

@router.post("/vercel")
async def vercel_connector(req: VercelRequest):
    token = os.getenv("VERCEL_TOKEN", "")
    if not token: return _err("VERCEL_TOKEN not set. Get free token at vercel.com/account/tokens")
    hdrs = {"Authorization": f"Bearer {token}"}
    base = "https://api.vercel.com"
    try:
        async with httpx.AsyncClient(timeout=15) as c:
            if req.action == "list_projects":
                r = await c.get(f"{base}/v9/projects", params={"limit":20}, headers=hdrs)
                projects = r.json().get("projects",[])
                return _ok([{"id":p["id"],"name":p["name"],"framework":p.get("framework"),"url":f"https://{p['name']}.vercel.app"} for p in projects])
            elif req.action == "list_deployments":
                params = {"limit":10}
                if req.project_id: params["projectId"] = req.project_id
                r = await c.get(f"{base}/v6/deployments", params=params, headers=hdrs)
                deps = r.json().get("deployments",[])
                return _ok([{"id":d["uid"],"url":d.get("url"),"state":d.get("state"),"created":d.get("createdAt")} for d in deps])
            elif req.action == "get_deployment":
                r = await c.get(f"{base}/v13/deployments/{req.deployment_id}", headers=hdrs)
                d = r.json()
                return _ok({"id":d.get("id"),"url":d.get("url"),"state":d.get("status"),"created":d.get("createdAt")})
            elif req.action == "get_logs":
                r = await c.get(f"{base}/v2/deployments/{req.deployment_id}/events", headers=hdrs)
                events = r.json()
                logs = [e.get("text","") for e in (events if isinstance(events,list) else []) if e.get("text")]
                return _ok({"logs": logs[:50]})
    except Exception as e:
        return _err(str(e))


# ══════════════════════════════════════════════════════════════
# FIGMA
# Env: FIGMA_TOKEN (free at figma.com/developers/api#access-tokens)
# ══════════════════════════════════════════════════════════════

class FigmaRequest(BaseModel):
    action:  str        # list_files | get_file | get_comments | list_projects
    file_key: str = ""
    team_id:  str = ""
    project_id: str = ""

@router.post("/figma")
async def figma_connector(req: FigmaRequest):
    token = os.getenv("FIGMA_TOKEN", "")
    if not token: return _err("FIGMA_TOKEN not set. Get free token at figma.com → Account → Personal access tokens")
    hdrs = {"X-Figma-Token": token}
    base = "https://api.figma.com/v1"
    try:
        async with httpx.AsyncClient(timeout=15) as c:
            if req.action == "list_files":
                if not req.project_id: return _err("project_id required")
                r = await c.get(f"{base}/projects/{req.project_id}/files", headers=hdrs)
                files = r.json().get("files",[])
                return _ok([{"key":f["key"],"name":f["name"],"last_modified":f.get("last_modified")} for f in files])
            elif req.action == "get_file":
                r = await c.get(f"{base}/files/{req.file_key}", headers=hdrs)
                d = r.json()
                return _ok({"name":d.get("name"),"last_modified":d.get("lastModified"),"components":len(d.get("components",{})),"pages":len(d.get("document",{}).get("children",[]))})
            elif req.action == "get_comments":
                r = await c.get(f"{base}/files/{req.file_key}/comments", headers=hdrs)
                comments = r.json().get("comments",[])
                return _ok([{"id":c_["id"],"message":c_.get("message",""),"author":c_.get("user",{}).get("handle","")} for c_ in comments[:20]])
            elif req.action == "list_projects":
                if not req.team_id: return _err("team_id required")
                r = await c.get(f"{base}/teams/{req.team_id}/projects", headers=hdrs)
                return _ok(r.json().get("projects",[]))
    except Exception as e:
        return _err(str(e))


# ══════════════════════════════════════════════════════════════
# MICROSOFT 365 (via Graph API)
# Env: MS_CLIENT_ID, MS_CLIENT_SECRET, MS_TENANT_ID (free Azure app)
# ══════════════════════════════════════════════════════════════

class MicrosoftRequest(BaseModel):
    action:       str        # list_emails | send_email | list_calendar | create_event | list_files | get_file
    access_token: str = ""   # OAuth token from frontend
    query:        str = ""
    to:           str = ""
    subject:      str = ""
    body:         str = ""
    event_title:  str = ""
    event_start:  str = ""
    event_end:    str = ""
    file_id:      str = ""
    top:          int = 10

@router.post("/microsoft")
async def microsoft_connector(req: MicrosoftRequest):
    token = req.access_token
    if not token: return _err("access_token required. Use Microsoft OAuth2 (MSAL) to authenticate.")
    hdrs = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    base = "https://graph.microsoft.com/v1.0"
    try:
        async with httpx.AsyncClient(timeout=15) as c:
            if req.action == "list_emails":
                r = await c.get(f"{base}/me/messages",
                    params={"$top":req.top,"$select":"subject,from,receivedDateTime,bodyPreview","$filter":req.query or ""}, headers=hdrs)
                msgs = r.json().get("value",[])
                return _ok([{"id":m["id"],"subject":m.get("subject",""),"from":m.get("from",{}).get("emailAddress",{}).get("address",""),"received":m.get("receivedDateTime",""),"preview":m.get("bodyPreview","")} for m in msgs])
            elif req.action == "send_email":
                body = {"message":{"subject":req.subject,"body":{"contentType":"HTML","content":req.body},"toRecipients":[{"emailAddress":{"address":req.to}}]}}
                r = await c.post(f"{base}/me/sendMail", json=body, headers=hdrs)
                return _ok({"sent": r.status_code == 202})
            elif req.action == "list_calendar":
                r = await c.get(f"{base}/me/events", params={"$top":req.top,"$select":"subject,start,end,location"}, headers=hdrs)
                events = r.json().get("value",[])
                return _ok([{"id":e["id"],"title":e.get("subject",""),"start":e.get("start",{}).get("dateTime",""),"end":e.get("end",{}).get("dateTime",""),"location":e.get("location",{}).get("displayName","")} for e in events])
            elif req.action == "create_event":
                body = {"subject":req.event_title,"start":{"dateTime":req.event_start,"timeZone":"UTC"},"end":{"dateTime":req.event_end,"timeZone":"UTC"}}
                r = await c.post(f"{base}/me/events", json=body, headers=hdrs)
                d = r.json()
                return _ok({"id":d.get("id"),"title":d.get("subject"),"webLink":d.get("webLink")})
            elif req.action == "list_files":
                r = await c.get(f"{base}/me/drive/root/children", params={"$top":req.top}, headers=hdrs)
                items = r.json().get("value",[])
                return _ok([{"id":i["id"],"name":i["name"],"size":i.get("size",0),"type":"folder" if "folder" in i else "file"} for i in items])
            elif req.action == "get_file":
                r = await c.get(f"{base}/me/drive/items/{req.file_id}/content", headers=hdrs, follow_redirects=True)
                return _ok({"content": r.text[:5000]})
    except Exception as e:
        return _err(str(e))

@router.get("/microsoft/auth-url")
async def microsoft_auth_url(redirect_uri: str = "http://localhost:8000"):
    cid = os.getenv("MS_CLIENT_ID","")
    tid = os.getenv("MS_TENANT_ID","common")
    if not cid: return _err("MS_CLIENT_ID not set. Register free app at portal.azure.com")
    import urllib.parse
    scope = "Mail.ReadWrite Mail.Send Calendars.ReadWrite Files.Read offline_access"
    params = {"client_id":cid,"response_type":"code","redirect_uri":redirect_uri,"scope":scope,"response_mode":"query"}
    url = f"https://login.microsoftonline.com/{tid}/oauth2/v2.0/authorize?" + urllib.parse.urlencode(params)
    return _ok({"auth_url": url})


# ══════════════════════════════════════════════════════════════
# TODOIST
# Env: TODOIST_TOKEN (free at app.todoist.com/app/settings/integrations/developer)
# ══════════════════════════════════════════════════════════════

class TodoistRequest(BaseModel):
    action:   str        # list_tasks | create_task | complete_task | list_projects
    content:  str = ""
    project_id: str = ""
    task_id:  str = ""
    due:      str = ""   # "today", "tomorrow", "2026-06-10"
    priority: int = 1    # 1-4

@router.post("/todoist")
async def todoist_connector(req: TodoistRequest):
    token = os.getenv("TODOIST_TOKEN","")
    if not token: return _err("TODOIST_TOKEN not set. Get free token at app.todoist.com → Settings → Integrations → Developer")
    hdrs = {"Authorization":f"Bearer {token}","Content-Type":"application/json"}
    base = "https://api.todoist.com/rest/v2"
    try:
        async with httpx.AsyncClient(timeout=15) as c:
            if req.action == "list_tasks":
                params = {}
                if req.project_id: params["project_id"] = req.project_id
                if req.due: params["filter"] = req.due
                r = await c.get(f"{base}/tasks", params=params, headers=hdrs)
                tasks = r.json()
                return _ok([{"id":t["id"],"content":t["content"],"due":t.get("due",{}).get("string","") if t.get("due") else "","priority":t.get("priority",1),"project_id":t.get("project_id")} for t in tasks[:20]])
            elif req.action == "create_task":
                body = {"content":req.content,"priority":req.priority}
                if req.project_id: body["project_id"] = req.project_id
                if req.due: body["due_string"] = req.due
                r = await c.post(f"{base}/tasks", json=body, headers=hdrs)
                d = r.json()
                return _ok({"id":d["id"],"content":d["content"],"url":d.get("url")})
            elif req.action == "complete_task":
                r = await c.post(f"{base}/tasks/{req.task_id}/close", headers=hdrs)
                return _ok({"completed": r.status_code == 204})
            elif req.action == "list_projects":
                r = await c.get(f"{base}/projects", headers=hdrs)
                return _ok([{"id":p["id"],"name":p["name"],"color":p.get("color")} for p in r.json()])
    except Exception as e:
        return _err(str(e))


# ══════════════════════════════════════════════════════════════
# LINEAR (Issues & Projects)
# Env: LINEAR_API_KEY (free at linear.app/settings/api)
# ══════════════════════════════════════════════════════════════

class LinearRequest(BaseModel):
    action:  str        # list_issues | create_issue | list_teams | get_issue
    title:   str = ""
    description: str = ""
    team_id: str = ""
    issue_id: str = ""
    state:   str = ""

@router.post("/linear")
async def linear_connector(req: LinearRequest):
    key = os.getenv("LINEAR_API_KEY","")
    if not key: return _err("LINEAR_API_KEY not set. Get free key at linear.app/settings/api")
    hdrs = {"Authorization":key,"Content-Type":"application/json"}
    try:
        async with httpx.AsyncClient(timeout=15) as c:
            if req.action == "list_teams":
                query = '{"query":"{teams{nodes{id name key}}}"}'
                r = await c.post("https://api.linear.app/graphql", content=query, headers=hdrs)
                teams = r.json().get("data",{}).get("teams",{}).get("nodes",[])
                return _ok(teams)
            elif req.action == "list_issues":
                filter_str = f'filter:{{team:{{id:{{eq:"{req.team_id}"}}}}}}' if req.team_id else ""
                query = '{{"query":"{{issues({filter_str}){{nodes{{id title state{{name}} priority assignee{{name}} createdAt}}}}}}"}}'.format(filter_str=filter_str)
                r = await c.post("https://api.linear.app/graphql", content=query, headers=hdrs)
                issues = r.json().get("data",{}).get("issues",{}).get("nodes",[])
                return _ok([{"id":i["id"],"title":i["title"],"state":i.get("state",{}).get("name",""),"priority":i.get("priority")} for i in issues[:20]])
            elif req.action == "create_issue":
                # FIX: use json.dumps instead of broken f-string to avoid brace-escaping SyntaxError
                mutation = json.dumps({
                    "query": f'mutation {{ issueCreate(input: {{title: "{req.title}", description: "{req.description}", teamId: "{req.team_id}"}}) {{ success issue {{ id title url }} }} }}'
                })
                r = await c.post("https://api.linear.app/graphql", content=mutation, headers=hdrs)
                d = r.json().get("data",{}).get("issueCreate",{})
                return _ok({"success":d.get("success"),"issue":d.get("issue")})
    except Exception as e:
        return _err(str(e))


# ══════════════════════════════════════════════════════════════
# CANVA (Public APIs — free)
# Env: CANVA_CLIENT_ID, CANVA_CLIENT_SECRET
# Note: Canva uses OAuth2, user must authenticate
# ══════════════════════════════════════════════════════════════

class CanvaRequest(BaseModel):
    action:       str        # list_designs | get_design | create_design
    access_token: str = ""
    design_id:    str = ""
    title:        str = ""
    design_type:  str = "presentation"

@router.post("/canva")
async def canva_connector(req: CanvaRequest):
    token = req.access_token
    if not token: return _err("access_token required. Use Canva OAuth2 — get CANVA_CLIENT_ID at canva.dev")
    hdrs = {"Authorization": f"Bearer {token}"}
    base = "https://api.canva.com/rest/v1"
    try:
        async with httpx.AsyncClient(timeout=15) as c:
            if req.action == "list_designs":
                r = await c.get(f"{base}/designs", headers=hdrs)
                items = r.json().get("items",[])
                return _ok([{"id":d["id"],"title":d.get("title",""),"type":d.get("design_type",{}).get("name",""),"url":d.get("urls",{}).get("edit_url","")} for d in items[:20]])
            elif req.action == "get_design":
                r = await c.get(f"{base}/designs/{req.design_id}", headers=hdrs)
                d = r.json()
                return _ok({"id":d.get("id"),"title":d.get("title"),"type":d.get("design_type",{}).get("name"),"thumbnail":d.get("thumbnail",{}).get("url"),"edit_url":d.get("urls",{}).get("edit_url")})
    except Exception as e:
        return _err(str(e))

@router.get("/canva/auth-url")
async def canva_auth_url(redirect_uri: str = ""):
    cid = os.getenv("CANVA_CLIENT_ID","")
    if not cid: return _err("CANVA_CLIENT_ID not set. Register free app at canva.dev")
    import urllib.parse
    params = {"client_id":cid,"response_type":"code","redirect_uri":redirect_uri,"scope":"design:content:read design:meta:read"}
    url = "https://www.canva.com/api/oauth/authorize?" + urllib.parse.urlencode(params)
    return _ok({"auth_url": url})


# ══════════════════════════════════════════════════════════════
# AIRTABLE
# Env: AIRTABLE_TOKEN (free personal access token at airtable.com/create/tokens)
# ══════════════════════════════════════════════════════════════

class AirtableRequest(BaseModel):
    action:   str        # list_bases | list_tables | list_records | create_record | update_record
    base_id:  str = ""
    table:    str = ""
    record_id: str = ""
    fields:   dict = {}
    filter:   str = ""
    max_records: int = 20

@router.post("/airtable")
async def airtable_connector(req: AirtableRequest):
    token = os.getenv("AIRTABLE_TOKEN","")
    if not token: return _err("AIRTABLE_TOKEN not set. Get free token at airtable.com/create/tokens")
    hdrs = {"Authorization":f"Bearer {token}","Content-Type":"application/json"}
    try:
        async with httpx.AsyncClient(timeout=15) as c:
            if req.action == "list_bases":
                r = await c.get("https://api.airtable.com/v0/meta/bases", headers=hdrs)
                bases = r.json().get("bases",[])
                return _ok([{"id":b["id"],"name":b["name"],"permissionLevel":b.get("permissionLevel")} for b in bases])
            elif req.action == "list_tables":
                r = await c.get(f"https://api.airtable.com/v0/meta/bases/{req.base_id}/tables", headers=hdrs)
                tables = r.json().get("tables",[])
                return _ok([{"id":t["id"],"name":t["name"],"fields":[f["name"] for f in t.get("fields",[])[:10]]} for t in tables])
            elif req.action == "list_records":
                params = {"maxRecords":req.max_records}
                if req.filter: params["filterByFormula"] = req.filter
                r = await c.get(f"https://api.airtable.com/v0/{req.base_id}/{req.table}", params=params, headers=hdrs)
                records = r.json().get("records",[])
                return _ok([{"id":rec["id"],"fields":rec.get("fields",{})} for rec in records])
            elif req.action == "create_record":
                r = await c.post(f"https://api.airtable.com/v0/{req.base_id}/{req.table}", json={"fields":req.fields}, headers=hdrs)
                d = r.json()
                return _ok({"id":d.get("id"),"fields":d.get("fields")})
            elif req.action == "update_record":
                r = await c.patch(f"https://api.airtable.com/v0/{req.base_id}/{req.table}/{req.record_id}", json={"fields":req.fields}, headers=hdrs)
                d = r.json()
                return _ok({"id":d.get("id"),"fields":d.get("fields")})
    except Exception as e:
        return _err(str(e))


# ══════════════════════════════════════════════════════════════
# SLACK
# Env: SLACK_BOT_TOKEN (free at api.slack.com/apps)
# ══════════════════════════════════════════════════════════════

class SlackRequest(BaseModel):
    action:   str        # list_channels | send_message | get_messages | list_users
    channel:  str = ""   # channel ID or name
    text:     str = ""
    limit:    int = 10

@router.post("/slack")
async def slack_connector(req: SlackRequest):
    token = os.getenv("SLACK_BOT_TOKEN","")
    if not token: return _err("SLACK_BOT_TOKEN not set. Create free app at api.slack.com/apps")
    hdrs = {"Authorization":f"Bearer {token}","Content-Type":"application/json"}
    try:
        async with httpx.AsyncClient(timeout=15) as c:
            if req.action == "list_channels":
                r = await c.get("https://slack.com/api/conversations.list", params={"limit":req.limit}, headers=hdrs)
                channels = r.json().get("channels",[])
                return _ok([{"id":ch["id"],"name":ch["name"],"members":ch.get("num_members",0),"topic":ch.get("topic",{}).get("value","")} for ch in channels])
            elif req.action == "send_message":
                r = await c.post("https://slack.com/api/chat.postMessage", json={"channel":req.channel,"text":req.text}, headers=hdrs)
                d = r.json()
                return _ok({"ok":d.get("ok"),"ts":d.get("ts"),"channel":d.get("channel")})
            elif req.action == "get_messages":
                r = await c.get("https://slack.com/api/conversations.history", params={"channel":req.channel,"limit":req.limit}, headers=hdrs)
                msgs = r.json().get("messages",[])
                return _ok([{"text":m.get("text",""),"user":m.get("user",""),"ts":m.get("ts","")} for m in msgs])
            elif req.action == "list_users":
                r = await c.get("https://slack.com/api/users.list", headers=hdrs)
                members = r.json().get("members",[])
                return _ok([{"id":u["id"],"name":u.get("name"),"real_name":u.get("real_name"),"email":u.get("profile",{}).get("email","")} for u in members if not u.get("is_bot")])
    except Exception as e:
        return _err(str(e))


# ══════════════════════════════════════════════════════════════
# STRIPE (payments data — read only for safety)
# Env: STRIPE_SECRET_KEY (free test key at dashboard.stripe.com)
# ══════════════════════════════════════════════════════════════

class StripeRequest(BaseModel):
    action: str        # list_customers | list_payments | list_products | get_balance
    limit:  int = 10
    customer_id: str = ""

@router.post("/stripe")
async def stripe_connector(req: StripeRequest):
    key = os.getenv("STRIPE_SECRET_KEY","")
    if not key: return _err("STRIPE_SECRET_KEY not set. Get free test key at dashboard.stripe.com")
    hdrs = {"Authorization":f"Bearer {key}"}
    base = "https://api.stripe.com/v1"
    try:
        async with httpx.AsyncClient(timeout=15) as c:
            if req.action == "list_customers":
                r = await c.get(f"{base}/customers", params={"limit":req.limit}, headers=hdrs)
                custs = r.json().get("data",[])
                return _ok([{"id":c_["id"],"email":c_.get("email",""),"name":c_.get("name",""),"created":c_.get("created")} for c_ in custs])
            elif req.action == "list_payments":
                r = await c.get(f"{base}/payment_intents", params={"limit":req.limit}, headers=hdrs)
                pis = r.json().get("data",[])
                return _ok([{"id":p["id"],"amount":p["amount"],"currency":p["currency"],"status":p["status"],"created":p.get("created")} for p in pis])
            elif req.action == "list_products":
                r = await c.get(f"{base}/products", params={"limit":req.limit,"active":True}, headers=hdrs)
                prods = r.json().get("data",[])
                return _ok([{"id":p["id"],"name":p["name"],"description":p.get("description","")} for p in prods])
            elif req.action == "get_balance":
                r = await c.get(f"{base}/balance", headers=hdrs)
                d = r.json()
                avail = d.get("available",[])
                return _ok({"available":[{"amount":a["amount"],"currency":a["currency"]} for a in avail]})
    except Exception as e:
        return _err(str(e))
