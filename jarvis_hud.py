"""
Wisdom AI — JARVIS HUD Dashboard
==================================
Opens a beautiful futuristic dashboard when wisdom_agent.py starts.
Inspired by Iron Man JARVIS / Solo Leveling System.

The HUD is a Chrome app-mode window showing hud.html served from the local agent.
Auto-refreshes every 60 seconds with live data.
Keyboard shortcut Ctrl+Alt+H to toggle show/hide.
"""

from __future__ import annotations

import os
import subprocess
import shutil
import tempfile
import threading
import time
from monitoring.logger import get_logger

logger = get_logger("sentient.hud")

AGENT_PORT  = int(os.getenv("AGENT_PORT", "8765"))
HUD_URL     = f"http://localhost:{AGENT_PORT}/hud"
HUD_W       = 1280
HUD_H       = 800
_hud_open   = [False]
_hud_visible = [True]


def _find_browser() -> str | None:
    candidates = [
        r"C:\Program Files\BraveSoftware\Brave-Browser\Application\brave.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    for name in ("brave", "chrome", "google-chrome", "chromium"):
        found = shutil.which(name)
        if found:
            return found
    return None


def open_hud() -> None:
    """Open the JARVIS HUD in a borderless browser window."""
    if _hud_open[0]:
        return

    browser = _find_browser()
    if not browser:
        logger.warning("No browser found for HUD — install Chrome or Brave")
        return

    profile = tempfile.mkdtemp(prefix="wisdom_hud_")
    try:
        import pyautogui
        sw, sh = pyautogui.size()
        # Position HUD on right side of screen
        hud_x = sw - HUD_W - 10
        hud_y = (sh - HUD_H) // 2
    except Exception:
        hud_x, hud_y = 200, 50

    args = [
        browser,
        f"--app={HUD_URL}",
        f"--window-size={HUD_W},{HUD_H}",
        f"--window-position={hud_x},{hud_y}",
        f"--user-data-dir={profile}",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-session-crashed-bubble",
        "--disable-restore-session-state",
        "--disable-extensions",
    ]

    subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    _hud_open[0] = True
    logger.info(f"JARVIS HUD opened at {HUD_URL}")


def close_hud() -> None:
    """Close the HUD window."""
    try:
        import psutil
        for proc in psutil.process_iter(["pid", "cmdline"]):
            try:
                cmd = " ".join(proc.info["cmdline"] or [])
                if "wisdom_hud_" in cmd:
                    proc.terminate()
            except Exception:
                pass
    except Exception:
        pass
    _hud_open[0] = False


def toggle_hud() -> None:
    if _hud_open[0]:
        close_hud()
    else:
        open_hud()


def register_global_hotkey() -> None:
    """Register Ctrl+Alt+H to toggle HUD."""
    try:
        from pynput import keyboard
        def on_activate():
            toggle_hud()
        h = keyboard.GlobalHotKeys({"<ctrl>+<alt>+h": on_activate})
        h.start()
        logger.info("HUD hotkey Ctrl+Alt+H registered")
    except Exception as e:
        logger.debug(f"HUD hotkey not registered: {e}")


# ── HUD HTML page (served at /hud by wisdom_agent.py) ─────────────────────────

HUD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta http-equiv="refresh" content="60">
<title>WISDOM — JARVIS HUD</title>
<style>
  @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700;900&family=Rajdhani:wght@300;400;600&display=swap');
  :root{
    --blue:#00d4ff;--purple:#a78bfa;--green:#10b981;--red:#ef4444;
    --gold:#f59e0b;--bg:#020408;--card:rgba(0,212,255,0.04);
    --border:rgba(0,212,255,0.15);
  }
  *{margin:0;padding:0;box-sizing:border-box;}
  body{background:var(--bg);color:#e2e8f0;font-family:'Rajdhani',sans-serif;
    height:100vh;overflow:hidden;
    background-image:
      radial-gradient(ellipse at 20% 50%,rgba(0,212,255,0.05) 0%,transparent 60%),
      radial-gradient(ellipse at 80% 20%,rgba(167,139,250,0.05) 0%,transparent 50%),
      linear-gradient(rgba(0,212,255,0.018) 1px,transparent 1px),
      linear-gradient(90deg,rgba(0,212,255,0.018) 1px,transparent 1px);
    background-size:100% 100%,100% 100%,44px 44px,44px 44px;
  }
  /* scanline */
  .scan{position:fixed;top:0;left:0;right:0;height:2px;pointer-events:none;z-index:9999;
    background:linear-gradient(90deg,transparent,rgba(0,212,255,0.2),transparent);
    animation:scan 5s linear infinite;}
  @keyframes scan{from{top:0}to{top:100vh}}
  /* corners */
  .c{position:fixed;width:36px;height:36px;border-color:var(--blue);border-style:solid;opacity:.4;}
  .c.tl{top:6px;left:6px;border-width:2px 0 0 2px;}
  .c.tr{top:6px;right:6px;border-width:2px 2px 0 0;}
  .c.bl{bottom:6px;left:6px;border-width:0 0 2px 2px;}
  .c.br{bottom:6px;right:6px;border-width:0 2px 2px 0;}
  /* layout */
  .hud{display:grid;grid-template-rows:56px 1fr;height:100vh;gap:0;}
  .header{display:grid;grid-template-columns:200px 1fr 200px;
    align-items:center;padding:0 20px;
    border-bottom:1px solid var(--border);background:rgba(0,212,255,0.02);}
  .logo{font-family:'Orbitron',monospace;font-size:18px;font-weight:900;
    letter-spacing:5px;color:var(--blue);text-shadow:0 0 18px rgba(0,212,255,.5);}
  .logo em{color:var(--purple);font-style:normal;}
  .hcenter{text-align:center;}
  #clock{font-family:'Orbitron',monospace;font-size:28px;font-weight:700;
    color:var(--blue);text-shadow:0 0 20px rgba(0,212,255,.4);letter-spacing:3px;}
  #dstr{font-size:11px;letter-spacing:2px;color:rgba(255,255,255,.4);margin-top:1px;}
  .status-row{display:flex;gap:16px;justify-content:flex-end;font-size:10px;
    letter-spacing:2px;color:rgba(255,255,255,.4);}
  .dot{display:inline-block;width:6px;height:6px;border-radius:50%;margin-right:5px;
    animation:blink 2s infinite;}
  .dot.g{background:var(--green);box-shadow:0 0 6px var(--green);}
  .dot.r{background:var(--red);box-shadow:0 0 6px var(--red);}
  .dot.y{background:var(--gold);box-shadow:0 0 6px var(--gold);}
  @keyframes blink{0%,100%{opacity:1}50%{opacity:.3}}
  /* main grid */
  .body{display:grid;grid-template-columns:240px 1fr 240px;gap:8px;
    padding:8px 10px;overflow:hidden;}
  /* cards */
  .card{background:var(--card);border:1px solid var(--border);border-radius:6px;
    padding:10px 12px;position:relative;overflow:hidden;}
  .card::before{content:'';position:absolute;top:0;left:0;right:0;height:1px;
    background:linear-gradient(90deg,transparent,var(--blue),transparent);opacity:.5;}
  .ct{font-family:'Orbitron',monospace;font-size:9px;letter-spacing:2.5px;
    color:var(--blue);margin-bottom:8px;opacity:.7;}
  /* left panel */
  .left{display:flex;flex-direction:column;gap:7px;}
  /* right panel */
  .right{display:flex;flex-direction:column;gap:7px;}
  /* center panel */
  .center{display:flex;flex-direction:column;gap:7px;}
  /* system stats */
  .bar-row{display:flex;align-items:center;gap:8px;margin-bottom:4px;font-size:12px;}
  .bar-lbl{width:42px;color:rgba(255,255,255,.5);font-size:10px;letter-spacing:1px;}
  .bar-track{flex:1;height:5px;background:rgba(255,255,255,.08);border-radius:3px;overflow:hidden;}
  .bar-fill{height:100%;border-radius:3px;transition:width .5s;}
  .bar-fill.cpu{background:var(--blue);}
  .bar-fill.ram{background:var(--purple);}
  .bar-fill.disk{background:var(--gold);}
  .bar-val{font-size:11px;color:rgba(255,255,255,.6);width:36px;text-align:right;}
  /* finance */
  .fin-row{display:flex;justify-content:space-between;align-items:center;
    padding:3px 0;border-bottom:1px solid rgba(255,255,255,.05);}
  .fin-lbl{font-size:11px;color:rgba(255,255,255,.5);}
  .fin-val{font-size:13px;font-weight:600;font-family:'Orbitron',monospace;}
  .fin-chg{font-size:10px;}
  .up{color:var(--green);} .dn{color:var(--red);}
  /* news */
  .news-item{font-size:12px;color:rgba(255,255,255,.7);padding:4px 0 4px 8px;
    border-left:2px solid var(--purple);margin-bottom:3px;
    display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden;
    line-height:1.35;}
  /* tasks */
  .task-stats{display:flex;gap:14px;margin-bottom:7px;}
  .ts-val{font-family:'Orbitron',monospace;font-size:24px;font-weight:700;}
  .ts-val.g{color:var(--green);} .ts-val.r{color:var(--red);}
  .ts-lbl{font-size:9px;letter-spacing:1.5px;color:rgba(255,255,255,.35);}
  .task-item{font-size:11px;padding:3px 0;border-bottom:1px solid rgba(255,255,255,.04);
    color:rgba(255,255,255,.6);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
  .task-item::before{content:'▶ ';color:var(--purple);}
  /* weather */
  .w-big{font-size:38px;font-weight:700;color:var(--gold);line-height:1;}
  .w-desc{font-size:11px;color:rgba(255,255,255,.4);margin-top:3px;letter-spacing:1px;}
  .forecast-row{display:flex;justify-content:space-between;margin-top:8px;}
  .fc-item{text-align:center;flex:1;}
  .fc-day{font-size:9px;color:rgba(255,255,255,.35);letter-spacing:1px;}
  .fc-temp{font-size:13px;font-weight:600;color:var(--gold);}
  /* greeting */
  .greet{font-size:17px;font-weight:600;line-height:1.5;color:#fff;}
  .greet .name{color:var(--blue);}
  /* quote */
  .quote-txt{font-size:12px;font-style:italic;color:rgba(255,255,255,.55);line-height:1.5;}
  .quote-auth{font-size:10px;color:var(--purple);margin-top:4px;letter-spacing:1px;}
  /* space */
  .launch-item{font-size:11px;padding:3px 0;border-bottom:1px solid rgba(255,255,255,.04);}
  .launch-name{color:rgba(255,255,255,.8);}
  .launch-date{color:var(--blue);font-size:10px;}
  /* github */
  .commit{font-size:11px;padding:3px 0;color:rgba(255,255,255,.65);
    border-bottom:1px solid rgba(255,255,255,.04);
    white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
  .commit::before{content:'• ';color:var(--green);}
  /* wisdom stats */
  .ws-grid{display:grid;grid-template-columns:1fr 1fr;gap:5px;}
  .ws-item{text-align:center;padding:5px;background:rgba(255,255,255,.03);border-radius:4px;}
  .ws-val{font-family:'Orbitron',monospace;font-size:16px;color:var(--blue);}
  .ws-lbl{font-size:9px;letter-spacing:1px;color:rgba(255,255,255,.35);}
  /* render status */
  .rend-row{display:flex;align-items:center;gap:8px;font-size:12px;}
  /* iss */
  .iss-coords{font-size:12px;color:var(--green);font-family:'Orbitron',monospace;
    margin-top:4px;}
  /* battery */
  .bat-bar{width:100%;height:6px;background:rgba(255,255,255,.08);
    border-radius:3px;margin-top:6px;overflow:hidden;}
  .bat-fill{height:100%;border-radius:3px;}
  /* scrollable news center */
  .news-scroll{overflow-y:auto;flex:1;scrollbar-width:thin;
    scrollbar-color:var(--purple) transparent;}
</style>
</head>
<body>
<div class="scan"></div>
<div class="c tl"></div><div class="c tr"></div>
<div class="c bl"></div><div class="c br"></div>

<div class="hud">
  <!-- Header -->
  <div class="header">
    <div class="logo">W<em>IS</em>DOM <span style="font-size:10px;opacity:.5;letter-spacing:2px">AI</span></div>
    <div class="hcenter">
      <div id="clock">00:00:00</div>
      <div id="dstr">Loading...</div>
    </div>
    <div class="status-row">
      <span><span class="dot g"></span>AGENT</span>
      <span id="render-dot"><span class="dot y"></span>CLOUD</span>
      <span id="uptime">00:00:00</span>
    </div>
  </div>

  <!-- Body -->
  <div class="body">

    <!-- LEFT PANEL -->
    <div class="left">

      <!-- Greeting -->
      <div class="card">
        <div class="ct">⬡ GREETING</div>
        <div class="greet" id="greet-txt">Loading...</div>
      </div>

      <!-- System -->
      <div class="card">
        <div class="ct">⬡ SYSTEM</div>
        <div class="bar-row"><div class="bar-lbl">CPU</div><div class="bar-track"><div class="bar-fill cpu" id="cpu-bar" style="width:0%"></div></div><div class="bar-val" id="cpu-val">--%</div></div>
        <div class="bar-row"><div class="bar-lbl">RAM</div><div class="bar-track"><div class="bar-fill ram" id="ram-bar" style="width:0%"></div></div><div class="bar-val" id="ram-val">--%</div></div>
        <div class="bar-row"><div class="bar-lbl">DISK</div><div class="bar-track"><div class="bar-fill disk" id="disk-bar" style="width:0%"></div></div><div class="bar-val" id="disk-val">--%</div></div>
        <div id="battery-row" style="margin-top:6px;font-size:11px;color:rgba(255,255,255,.5)"></div>
        <div class="bar-row" style="margin-top:4px"><div class="bar-lbl" style="width:60px">NET ↑</div><div class="bar-val" id="net-up" style="color:var(--green)">--</div></div>
        <div class="bar-row"><div class="bar-lbl" style="width:60px">NET ↓</div><div class="bar-val" id="net-down" style="color:var(--blue)">--</div></div>
      </div>

      <!-- Wisdom AI Stats -->
      <div class="card">
        <div class="ct">⬡ WISDOM STATS</div>
        <div class="ws-grid">
          <div class="ws-item"><div class="ws-val" id="ws-cmds">--</div><div class="ws-lbl">COMMANDS</div></div>
          <div class="ws-item"><div class="ws-val" id="ws-rate">--%</div><div class="ws-lbl">SUCCESS</div></div>
          <div class="ws-item"><div class="ws-val" id="ws-learned">--</div><div class="ws-lbl">LEARNED</div></div>
          <div class="ws-item"><div class="ws-val" id="ws-kb">--</div><div class="ws-lbl">KNOWLEDGE</div></div>
        </div>
      </div>

      <!-- Render / Backend -->
      <div class="card">
        <div class="ct">⬡ SERVICES</div>
        <div class="rend-row" id="render-status">
          <span class="dot y"></span><span>Checking cloud...</span>
        </div>
        <div style="margin-top:6px;font-size:10px;color:rgba(255,255,255,.35);letter-spacing:1px" id="render-latency"></div>
      </div>

      <!-- Quote -->
      <div class="card">
        <div class="ct">⬡ QUOTE OF THE DAY</div>
        <div class="quote-txt" id="quote-txt">...</div>
        <div class="quote-auth" id="quote-auth"></div>
      </div>

    </div>

    <!-- CENTER PANEL -->
    <div class="center">

      <!-- Weather + Forecast -->
      <div class="card">
        <div class="ct">⬡ WEATHER — <span id="city-name">NAGAUR, RAJASTHAN</span></div>
        <div style="display:flex;gap:20px;align-items:flex-end">
          <div>
            <div class="w-big" id="w-temp">--°C</div>
            <div class="w-desc" id="w-desc">Loading...</div>
          </div>
          <div style="font-size:12px;color:rgba(255,255,255,.4)">
            <div>Humidity: <span id="w-humid" style="color:var(--blue)">--%</span></div>
            <div style="margin-top:3px">Feels: <span id="w-feels" style="color:var(--gold)">--°C</span></div>
          </div>
        </div>
        <div class="forecast-row" id="forecast-row"></div>
      </div>

      <!-- Tasks -->
      <div class="card">
        <div class="ct">⬡ TASKS — LAST 24H</div>
        <div class="task-stats">
          <div><div class="ts-val g" id="t-done">--</div><div class="ts-lbl">DONE</div></div>
          <div><div class="ts-val r" id="t-fail">--</div><div class="ts-lbl">FAILED</div></div>
        </div>
        <div id="recent-tasks"></div>
      </div>

      <!-- Finance -->
      <div class="card">
        <div class="ct">⬡ MARKETS & FINANCE</div>
        <div class="fin-row">
          <span class="fin-lbl">SENSEX</span>
          <span><span class="fin-val" id="f-sensex">--</span>
          <span class="fin-chg" id="f-sensex-chg"></span></span>
        </div>
        <div class="fin-row">
          <span class="fin-lbl">NIFTY 50</span>
          <span><span class="fin-val" id="f-nifty">--</span>
          <span class="fin-chg" id="f-nifty-chg"></span></span>
        </div>
        <div class="fin-row">
          <span class="fin-lbl">USD/INR</span>
          <span class="fin-val" id="f-usd">--</span>
        </div>
        <div class="fin-row">
          <span class="fin-lbl">BTC/USD</span>
          <span class="fin-val" id="f-btc">--</span>
        </div>
        <div class="fin-row" style="border:none">
          <span class="fin-lbl">ETH/USD</span>
          <span class="fin-val" id="f-eth">--</span>
        </div>
      </div>

      <!-- India News -->
      <div class="card" style="flex:1">
        <div class="ct">⬡ INDIA</div>
        <div id="news-india"></div>
      </div>

      <!-- World News -->
      <div class="card" style="flex:1">
        <div class="ct">⬡ WORLD</div>
        <div id="news-world"></div>
      </div>

    </div>

    <!-- RIGHT PANEL -->
    <div class="right">

      <!-- Space & Science -->
      <div class="card">
        <div class="ct">⬡ SPACE</div>
        <div style="font-size:10px;color:rgba(255,255,255,.4);margin-bottom:6px;letter-spacing:1px">
          ISS: <span class="iss-coords" id="iss-pos">--</span>
        </div>
        <div style="font-size:10px;color:rgba(255,255,255,.35);margin-bottom:7px">
          People in space: <span style="color:var(--blue)" id="ppl-space">--</span>
        </div>
        <div class="ct" style="margin-top:4px">UPCOMING LAUNCHES</div>
        <div id="launches"></div>
      </div>

      <!-- GitHub -->
      <div class="card">
        <div class="ct">⬡ GITHUB — WISDOM AI</div>
        <div style="font-size:10px;color:rgba(255,255,255,.35);margin-bottom:5px">
          Open issues: <span style="color:var(--red)" id="gh-issues">--</span>
        </div>
        <div class="ct" style="margin-top:4px">RECENT COMMITS</div>
        <div id="gh-commits"></div>
      </div>

      <!-- Technology News -->
      <div class="card">
        <div class="ct">⬡ TECHNOLOGY</div>
        <div id="news-tech"></div>
      </div>

      <!-- Finance News -->
      <div class="card">
        <div class="ct">⬡ FINANCE NEWS</div>
        <div id="news-finance"></div>
      </div>

      <!-- Rajasthan -->
      <div class="card">
        <div class="ct">⬡ RAJASTHAN / LOCAL</div>
        <div id="news-raj"></div>
      </div>

      <!-- Space News -->
      <div class="card">
        <div class="ct">⬡ SCIENCE NEWS</div>
        <div id="news-space"></div>
      </div>

    </div>
  </div>
</div>

<script>
const _start = Date.now();

// Clock
function tick(){
  const n=new Date();
  document.getElementById('clock').textContent=
    pad(n.getHours())+':'+pad(n.getMinutes())+':'+pad(n.getSeconds());
  const days=['Sunday','Monday','Tuesday','Wednesday','Thursday','Friday','Saturday'];
  const months=['January','February','March','April','May','June','July','August','September','October','November','December'];
  document.getElementById('dstr').textContent=
    days[n.getDay()]+', '+n.getDate()+' '+months[n.getMonth()]+' '+n.getFullYear();
  // uptime
  const s=Math.floor((Date.now()-_start)/1000);
  document.getElementById('uptime').textContent=
    pad(Math.floor(s/3600))+':'+pad(Math.floor((s%3600)/60))+':'+pad(s%60);
}
function pad(n){return String(n).padStart(2,'0');}
setInterval(tick,1000); tick();

// Helpers
function chgSpan(pct){
  if(pct==null) return '';
  const cl=pct>=0?'up':'dn';
  return `<span class="fin-chg ${cl}">${pct>=0?'+':''}${pct}%</span>`;
}
function newsBlock(elId,items){
  const el=document.getElementById(elId);
  if(!el||!items?.length) return;
  el.innerHTML='';
  items.slice(0,3).forEach(h=>{
    const d=document.createElement('div');
    d.className='news-item';
    d.textContent=h;
    el.appendChild(d);
  });
}

// Load all data
async function loadData(){
  try{
    const r=await fetch('/hud/data');
    const d=await r.json();

    // Greeting
    if(d.greeting) document.getElementById('greet-txt').innerHTML=
      d.greeting.replace(/,\s*(\w+)$/,', <span class="name">$1</span>');
    if(d.user_city) document.getElementById('city-name').textContent=
      (d.user_city+', '+(d.user_state||'Rajasthan')).toUpperCase();

    // System
    const sys=d.system||{};
    function setBar(id,barId,val){
      const el=document.getElementById(id),bar=document.getElementById(barId);
      if(el) el.textContent=val+'%';
      if(bar) bar.style.width=Math.min(val,100)+'%';
    }
    setBar('cpu-val','cpu-bar',sys.cpu_pct||0);
    setBar('ram-val','ram-bar',sys.ram_pct||0);
    setBar('disk-val','disk-bar',sys.disk_pct||0);
    if(sys.battery_pct!=null){
      document.getElementById('battery-row').innerHTML=
        `<span style="color:${sys.battery_pct<20?'var(--red)':'var(--green)'}">BAT ${sys.battery_pct}%</span>`+
        (sys.battery_charging?` <span style="color:var(--gold)">⚡ CHARGING</span>`:'');
    }
    if(sys.net_sent_mb!=null){
      document.getElementById('net-up').textContent=sys.net_sent_mb+'MB';
      document.getElementById('net-down').textContent=sys.net_recv_mb+'MB';
    }

    // Weather
    const w=d.weather||'';
    if(w){
      const parts=w.split(',');
      document.getElementById('w-temp').textContent=parts[0]?.match(/\d+/)?.[0]+'°C'||w;
      document.getElementById('w-desc').textContent=parts.slice(1).join(',').trim();
    }
    const forecast=d.forecast||[];
    if(forecast.length){
      const fr=document.getElementById('forecast-row');
      fr.innerHTML='';
      forecast.forEach(f=>{
        fr.innerHTML+=`<div class="fc-item"><div class="fc-day">${f.date}</div><div class="fc-temp">${f.temp}°</div><div style="font-size:9px;color:rgba(255,255,255,.35)">${f.humidity}%</div></div>`;
      });
    }

    // Tasks
    const tasks=d.tasks||{};
    document.getElementById('t-done').textContent=tasks.completed??'--';
    document.getElementById('t-fail').textContent=tasks.failed??'--';
    const rt=document.getElementById('recent-tasks');
    (tasks.recent||[]).slice(0,4).forEach(t=>{
      const div=document.createElement('div');
      div.className='task-item';div.textContent=t;rt.appendChild(div);
    });

    // Finance
    const fin=d.finance||{};
    document.getElementById('f-sensex').textContent=fin.sensex?.toLocaleString('en-IN')||'--';
    document.getElementById('f-sensex-chg').innerHTML=chgSpan(fin.sensex_chg_pct);
    document.getElementById('f-nifty').textContent=fin.nifty?.toLocaleString('en-IN')||'--';
    document.getElementById('f-nifty-chg').innerHTML=chgSpan(fin.nifty_chg_pct);
    document.getElementById('f-usd').textContent=fin.usd_inr?'₹'+fin.usd_inr:'--';
    document.getElementById('f-btc').textContent=fin.btc_usd?'$'+fin.btc_usd?.toLocaleString():'--';
    document.getElementById('f-eth').textContent=fin.eth_usd?'$'+fin.eth_usd?.toLocaleString():'--';

    // Space
    const space=d.space||{};
    if(space.iss_lat) document.getElementById('iss-pos').textContent=
      parseFloat(space.iss_lat).toFixed(1)+'°, '+parseFloat(space.iss_lon).toFixed(1)+'°';
    if(space.people_in_space) document.getElementById('ppl-space').textContent=space.people_in_space;
    const lEl=document.getElementById('launches');
    (space.launches||[]).forEach(l=>{
      lEl.innerHTML+=`<div class="launch-item"><div class="launch-name">${l.name}</div><div class="launch-date">${l.date} — ${l.provider}</div></div>`;
    });

    // GitHub
    const gh=d.github||{};
    document.getElementById('gh-issues').textContent=(gh.open_issues||[]).length||'0';
    const commits=document.getElementById('gh-commits');
    (gh.commits||[]).slice(0,4).forEach(c=>{
      const div=document.createElement('div');div.className='commit';
      div.textContent=c.msg;commits.appendChild(div);
    });

    // Render
    const rend=d.render||{};
    const rdot=document.getElementById('render-dot');
    const rst=document.getElementById('render-status');
    if(rend.online){
      rdot.innerHTML='<span class="dot g"></span>CLOUD';
      rst.innerHTML='<span class="dot g"></span><span>Render backend online</span>';
      document.getElementById('render-latency').textContent=`LATENCY: ${rend.latency}ms`;
    } else {
      rdot.innerHTML='<span class="dot r"></span>CLOUD';
      rst.innerHTML='<span class="dot r"></span><span style="color:var(--red)">Backend offline — start wisdom_agent.py</span>';
    }

    // Wisdom stats
    const ws=d.wisdom_stats||{};
    document.getElementById('ws-cmds').textContent=ws.total_commands??'--';
    document.getElementById('ws-rate').textContent=ws.success_rate_pct!=null?ws.success_rate_pct+'%':'--';
    document.getElementById('ws-learned').textContent=ws.learned_mappings??'--';
    document.getElementById('ws-kb').textContent=ws.knowledge_facts??'--';

    // Quote
    const q=d.quote||{};
    document.getElementById('quote-txt').textContent=q.text||'';
    document.getElementById('quote-auth').textContent='— '+(q.author||'');

    // News
    newsBlock('news-india',  d.news?.india);
    newsBlock('news-world',  d.news?.world);
    newsBlock('news-tech',   d.news?.tech);
    newsBlock('news-finance',d.news?.finance);
    newsBlock('news-raj',    d.news?.rajasthan);
    newsBlock('news-space',  d.news?.space);

  }catch(e){console.error('HUD data error:',e);}
}

loadData();
</script>
</body>
</html>"""
