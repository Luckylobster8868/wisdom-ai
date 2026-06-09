<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1.0,interactive-widget=resizes-content"/>
<meta name="theme-color" content="#0a0a0a"/>
<meta name="mobile-web-app-capable" content="yes"/>
<meta name="apple-mobile-web-app-capable" content="yes"/>
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent"/>
<meta name="apple-mobile-web-app-title" content="Wisdom"/>
<link rel="manifest" href="/static/manifest.json"/>
<link rel="apple-touch-icon" href="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 192 192'><rect width='192' height='192' rx='40' fill='%230a0a0a'/><path d='M38 60 L62 132 L96 72 L130 132 L154 60' stroke='%23ececec' stroke-width='12' stroke-linecap='round' stroke-linejoin='round' fill='none'/></svg>"/>
<title>WISDOM</title>
<link rel="preconnect" href="https://fonts.googleapis.com"/>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet"/>
<style>
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
:root{
  --bg:#0a0a0a;--surface:#141414;--surface2:#1c1c1c;--surface3:#242424;
  --border:#2a2a2a;--border2:#333;
  --text:#ececec;--text2:#a0a0a0;--text3:#555;
  --green:#22c55e;--red:#ef4444;--amber:#f59e0b;--blue:#3b82f6;--purple:#a78bfa;
  --r:12px;--font:'Inter',sans-serif;--mono:'JetBrains Mono',monospace;
}
*{scrollbar-width:thin;scrollbar-color:var(--border2) transparent}
::-webkit-scrollbar{width:4px;height:4px}
::-webkit-scrollbar-thumb{background:var(--border2);border-radius:4px}
html,body{height:100%;background:var(--bg);color:var(--text);font-family:var(--font);font-size:15px;-webkit-font-smoothing:antialiased;overflow:hidden}
/* vignette removed — was blocking mobile touches */
.app{height:100vh;height:100dvh;display:flex;flex-direction:column;width:100%;margin:0 auto}

/* HEADER */
header{display:flex;align-items:center;justify-content:space-between;padding:14px 30px;flex-shrink:0;border-bottom:1px solid var(--border)}
.logo{display:flex;align-items:center;gap:12px}
.logo-icon{position:relative;width:38px;height:38px;flex-shrink:0}
.logo-icon svg{width:38px;height:38px}
.logo-name{font-size:19px;font-weight:300;letter-spacing:4px;color:var(--text);text-transform:uppercase;font-family:'Georgia',serif}
.logo-sub{display:none}
.sdot{width:6px;height:6px;border-radius:50%;flex-shrink:0;background:var(--green)}
.sdot.off{background:var(--red)}
.sdot.conn{background:var(--amber);animation:blink 1s infinite}
@keyframes blink{0%,100%{opacity:1}50%{opacity:.25}}
.hdr-right{display:flex;gap:6px}
.hbtn{display:flex;align-items:center;gap:4px;background:transparent;border:1px solid var(--border2);color:var(--text3);padding:7px 11px;border-radius:7px;font-family:var(--mono);font-size:10px;cursor:pointer;transition:all .15s;white-space:nowrap;touch-action:manipulation;-webkit-tap-highlight-color:transparent}
.hbtn:hover{border-color:var(--border2);color:var(--text2)}
.hbtn.wake:hover,.hbtn.wake.on{border-color:var(--purple);color:var(--purple)}
.hbtn.wake.on{animation:wg 2.5s infinite}
@keyframes wg{0%,100%{box-shadow:0 0 0 0 rgba(167,139,250,.25)}50%{box-shadow:0 0 8px 2px rgba(167,139,250,.1)}}
.hbtn.del:hover{border-color:var(--red);color:var(--red)}

/* DOMAIN BAR */
.dbar{display:flex;gap:2px;padding:6px 30px;border-bottom:1px solid var(--border);overflow-x:auto;flex-shrink:0}
.dbar::-webkit-scrollbar{height:0}
.dtab{background:transparent;border:none;color:var(--text3);padding:7px 13px;border-radius:6px;font-size:13px;font-family:var(--font);font-weight:500;cursor:pointer;transition:all .12s;white-space:nowrap;touch-action:manipulation;-webkit-tap-highlight-color:transparent}
.dtab:hover{color:var(--text2);background:var(--surface2)}
.dtab.on{color:var(--text);background:var(--surface2)}

/* MESSAGES */
.msgs{flex:1;overflow-y:auto;padding:20px;display:flex;flex-direction:column;gap:8px}

/* WELCOME */
.welcome{
  flex:1;display:flex;flex-direction:column;align-items:center;justify-content:center;
  text-align:center;gap:20px;padding:40px 20px;position:relative;overflow:hidden;
}
/* Cinematic dark mist background */
.welcome::before{
  content:'';position:absolute;inset:0;
  background:
    radial-gradient(ellipse 80% 50% at 50% 60%, rgba(20,20,35,0.95) 0%, transparent 70%),
    radial-gradient(ellipse 60% 40% at 30% 70%, rgba(15,15,25,0.8) 0%, transparent 60%),
    radial-gradient(ellipse 100% 80% at 50% 100%, rgba(5,5,10,1) 0%, transparent 50%);
  z-index:0;pointer-events:none;
}
/* Atmospheric light beam */
.welcome::after{
  content:'';position:absolute;
  bottom:0;left:50%;transform:translateX(-50%);
  width:2px;height:60%;
  background:linear-gradient(to top, rgba(255,255,255,0.06) 0%, transparent 100%);
  z-index:0;
}
.welcome>*{position:relative;z-index:1}
.wmark{
  width:80px;height:80px;display:flex;align-items:center;justify-content:center;
  position:relative;
}
.wmark::before{
  content:'';position:absolute;inset:-8px;border-radius:50%;
  background:radial-gradient(circle, rgba(255,255,255,0.04) 0%, transparent 70%);
}
.welcome h1{
  font-size:42px;font-weight:200;letter-spacing:12px;
  color:#e8e8e8;text-transform:uppercase;
  font-family:'Georgia',serif;
  text-shadow:0 0 60px rgba(255,255,255,0.1);
  line-height:1;
}
.welcome-sub{
  font-size:11px;letter-spacing:4px;color:rgba(255,255,255,0.25);
  text-transform:uppercase;font-family:'Georgia',serif;
  margin-top:-8px;
}
.welcome p{font-size:13px;color:rgba(255,255,255,0.3);max-width:320px;line-height:1.7;letter-spacing:.3px}
.wchips{display:flex;flex-wrap:wrap;gap:6px;justify-content:center;margin-top:4px}
.wchip{
  padding:10px 16px;border-radius:20px;
  border:1px solid rgba(255,255,255,0.12);
  font-size:13px;color:rgba(255,255,255,0.5);
  cursor:pointer;transition:all .2s;
  background:rgba(255,255,255,0.03);
  letter-spacing:.3px;
  -webkit-tap-highlight-color:rgba(255,255,255,.1);
  user-select:none;
}
.wchip:hover{
  border-color:rgba(255,255,255,0.2);
  color:rgba(255,255,255,0.7);
  background:rgba(255,255,255,0.05);
}

/* MSG ROWS */
.mrow{display:flex;flex-direction:column;gap:3px;animation:min .18s ease}
@keyframes min{from{opacity:0;transform:translateY(5px)}to{opacity:1;transform:translateY(0)}}
.ubub{align-self:flex-end;background:var(--surface2);border:1px solid var(--border2);color:var(--text);padding:10px 14px;border-radius:var(--r);border-bottom-right-radius:3px;font-size:14px;line-height:1.65;max-width:82%;word-break:break-word}
.aiwrap{display:flex;gap:10px;align-items:flex-start}
.aiav{width:28px;height:28px;border-radius:7px;flex-shrink:0;margin-top:1px;background:#111;border:1px solid var(--border2);display:flex;align-items:center;justify-content:center}
.aicont{flex:1;min-width:0}
.aibub{font-size:14px;line-height:1.75;color:var(--text);word-break:break-word}
.aibub p{margin:0 0 10px}.aibub p:last-child{margin:0}
.aibub h2{font-size:17px;font-weight:600;margin:16px 0 6px;letter-spacing:-.2px}
.aibub h3{font-size:15px;font-weight:600;margin:14px 0 5px}
.aibub h4{font-size:13px;font-weight:600;color:var(--text2);margin:12px 0 4px}
.aibub ul,.aibub ol{padding-left:20px;margin:5px 0 10px}.aibub li{margin-bottom:4px}
.aibub strong{color:var(--text);font-weight:600}.aibub em{color:var(--text2)}
.aibub table{width:100%;border-collapse:collapse;margin:10px 0;font-size:13px}
.aibub td,.aibub th{padding:7px 10px;border:1px solid var(--border2);text-align:left}
.aibub th{background:var(--surface2);color:var(--text2);font-weight:500;font-size:12px}
.aibub code{background:var(--surface2);border:1px solid var(--border2);padding:1px 5px;border-radius:4px;font-family:var(--mono);font-size:12px;color:#e0e7ff}
.aibub pre code{background:none;border:none;padding:0;color:inherit}
.aibub blockquote{border-left:2px solid var(--border2);padding-left:12px;color:var(--text3);margin:8px 0}

/* CODE BLOCKS */
.cblock{background:#0d0d0d;border:1px solid var(--border2);border-radius:12px;margin:14px 0;overflow:hidden;box-shadow:0 1px 3px rgba(0,0,0,.4)}
.chdr{display:flex;align-items:center;justify-content:space-between;padding:9px 14px;border-bottom:1px solid #1e1e1e;background:#111}
.cfile{font-family:var(--mono);font-size:12px;color:var(--text2);font-weight:500;display:flex;align-items:center;gap:7px}
.cfile-icon{font-size:13px}
.clang-badge{font-family:var(--mono);font-size:9px;padding:1px 6px;border-radius:3px;font-weight:500;letter-spacing:.4px;text-transform:uppercase}
/* language colors */
.lang-python{background:#1a2a1a;color:#4ade80}
.lang-javascript,.lang-js{background:#2a2200;color:#fbbf24}
.lang-typescript,.lang-ts{background:#1a1a2a;color:#60a5fa}
.lang-html{background:#2a1a10;color:#fb923c}
.lang-css{background:#1a1a2a;color:#a78bfa}
.lang-json{background:#1a2020;color:#34d399}
.lang-bash,.lang-sh{background:#1a1a1a;color:#94a3b8}
.lang-sql{background:#2a1a20;color:#f472b6}
.lang-rust{background:#2a1800;color:#fb923c}
.lang-go{background:#001a2a;color:#38bdf8}
.lang-java{background:#2a1a00;color:#fbbf24}
.lang-cpp,.lang-c{background:#1a001a;color:#e879f9}
.lang-default{background:#1e1e1e;color:var(--text3)}
.cacts{display:flex;gap:5px}
.cbtn{background:transparent;border:1px solid #2a2a2a;color:var(--text3);font-size:10px;font-family:var(--mono);padding:3px 9px;border-radius:5px;cursor:pointer;transition:all .12s}
.cbtn:hover{border-color:#444;color:var(--text2);background:#1a1a1a}
.cblock pre{padding:16px;overflow-x:auto;font-family:var(--mono);font-size:12.5px;line-height:1.65;color:#dde1f0;margin:0;tab-size:2}
/* syntax highlight colors */
.cblock .kw{color:#c792ea}
.cblock .st{color:#c3e88d}
.cblock .cm{color:#546e7a;font-style:italic}
.cblock .nm{color:#82aaff}
.cblock .fn{color:#82aaff}
/* file section header — for ## 📄 filename.py style */
.fcard{margin:16px 0 0;border:1px solid var(--border2);border-radius:12px;overflow:hidden}
.fcard-hdr{display:flex;align-items:center;justify-content:space-between;padding:10px 14px;background:#111;border-bottom:1px solid #1e1e1e;cursor:pointer}
.fcard-title{display:flex;align-items:center;gap:8px;font-family:var(--mono);font-size:12px;color:var(--text2);font-weight:500}
.fcard-acts{display:flex;gap:5px}
.fcard-body{background:#0d0d0d}
.fcard-body pre{padding:16px;overflow-x:auto;font-family:var(--mono);font-size:12.5px;line-height:1.65;color:#dde1f0;margin:0}

/* IMAGES */
.igallery{display:flex;gap:7px;flex-wrap:wrap;margin:10px 0 4px}
.icard{border-radius:8px;overflow:hidden;border:1px solid var(--border);cursor:pointer;transition:border-color .12s;flex:1;min-width:110px;max-width:175px}
.icard:hover{border-color:var(--border2)}
.icard img{width:100%;height:90px;object-fit:cover;display:block;background:var(--surface2)}
.icap{padding:4px 6px;font-size:9px;color:var(--text3);font-family:var(--mono);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;background:var(--surface2)}
.lightbox{position:fixed;inset:0;background:rgba(0,0,0,.9);z-index:9999;display:flex;align-items:center;justify-content:center;flex-direction:column;gap:10px}
.lightbox img{max-width:90vw;max-height:80vh;object-fit:contain;border-radius:8px}
.lbcap{color:var(--text3);font-size:11px;font-family:var(--mono)}
.lbclose{position:absolute;top:16px;right:20px;color:var(--text3);font-size:22px;cursor:pointer;background:none;border:none}

/* SOURCES */
.src-panel{margin-top:12px}
.src-lbl{font-family:var(--mono);font-size:10px;color:var(--text3);letter-spacing:.5px;margin-bottom:7px;display:flex;align-items:center;gap:5px}
.src-chips{display:flex;flex-wrap:wrap;gap:5px}
.src-chip{display:flex;align-items:center;gap:5px;padding:4px 10px;background:var(--surface2);border:1px solid var(--border2);border-radius:20px;text-decoration:none;transition:all .12s;max-width:200px}
.src-chip:hover{border-color:var(--border2);background:var(--surface3)}
.src-chip-favicon{width:12px;height:12px;border-radius:2px;flex-shrink:0}
.src-chip-title{font-size:11px;color:var(--text2);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.src-item{display:flex;gap:7px;align-items:flex-start;margin-bottom:4px;font-size:12px}
.src-num{font-family:var(--mono);font-size:9px;color:var(--text3);min-width:14px;margin-top:1px}
.src-link{color:var(--blue);text-decoration:none;word-break:break-all;line-height:1.4}.src-link:hover{text-decoration:underline}
/* Inline source badge inside text */
.src-badge{display:inline-flex;align-items:center;gap:3px;padding:1px 6px;background:var(--surface2);border:1px solid var(--border2);border-radius:10px;font-size:10px;color:var(--text3);font-family:var(--mono);vertical-align:middle;margin:0 2px;text-decoration:none}
.src-badge:hover{color:var(--text2);border-color:var(--border2)}
/* Thinking steps */
.thinking-row{display:flex;gap:10px;align-items:flex-start;padding:6px 0}
.thinking-steps{display:flex;flex-direction:column;gap:4px;flex:1}
.tstep{display:flex;align-items:center;gap:7px;font-family:var(--mono);font-size:11px;color:var(--text3);padding:2px 0;animation:stepIn .2s ease}
.tstep.done{color:var(--green)}.tstep.active{color:var(--text2)}
.tstep-spin{width:9px;height:9px;border:1.5px solid var(--border2);border-top-color:var(--text2);border-radius:50%;animation:spin .7s linear infinite;flex-shrink:0}
@keyframes stepIn{from{opacity:0;transform:translateX(-4px)}to{opacity:1;transform:translateX(0)}}

/* ZIP BUTTON */
.zipbtn{display:inline-flex;align-items:center;gap:5px;margin-top:10px;padding:7px 12px;background:var(--surface);border:1px solid var(--border2);color:var(--text2);font-family:var(--mono);font-size:11px;border-radius:7px;cursor:pointer;text-decoration:none;transition:all .12s}
.zipbtn:hover{border-color:var(--text2);color:var(--text)}

/* META */
.mmeta{display:flex;align-items:center;gap:5px;margin-top:5px;flex-wrap:wrap}
.mbadge{font-family:var(--mono);font-size:10px;padding:2px 7px;border-radius:4px;border:1px solid var(--border);color:var(--text3)}
.mbadge.ok{border-color:#1a3a25;color:#4ade80}
.mbadge.warn{border-color:#3a2800;color:var(--amber)}
.mbadge.err{border-color:#3a1a1a;color:var(--red)}

/* ACTION BAR */
.macts{display:flex;align-items:center;gap:2px;margin-top:3px;opacity:0;transition:opacity .12s}
.mrow:hover .macts{opacity:1}
.abtn{background:transparent;border:none;color:var(--text3);font-size:11px;font-family:var(--mono);padding:3px 7px;border-radius:5px;cursor:pointer;transition:all .12s}
.abtn:hover{color:var(--text2);background:var(--surface2)}

/* THINKING */
.thwrap{display:flex;gap:10px;align-items:flex-start}
.thcont{flex:1;padding-top:2px}
.thlbl{font-family:var(--mono);font-size:11px;color:var(--text3);display:flex;align-items:center;gap:6px;margin-bottom:6px}
.thspin{width:10px;height:10px;border:1.5px solid var(--border2);border-top-color:var(--text2);border-radius:50%;animation:spin .7s linear infinite;flex-shrink:0}
@keyframes spin{to{transform:rotate(360deg)}}
.thstep{display:flex;align-items:center;gap:7px;font-size:12px;color:var(--text3);padding:2px 0;animation:si .2s ease}
.thstep.done{color:var(--green)}.thstep.active{color:var(--text2)}
@keyframes si{from{opacity:0;transform:translateX(-4px)}to{opacity:1;transform:translateX(0)}}

/* TYPING */
.tydots{display:flex;gap:5px;padding:12px 14px;background:var(--surface);border:1px solid var(--border);border-radius:var(--r);border-bottom-left-radius:3px;width:fit-content}
.tydots span{width:5px;height:5px;background:var(--text3);border-radius:50%;animation:bounce 1.2s ease-in-out infinite}
.tydots span:nth-child(2){animation-delay:.15s}.tydots span:nth-child(3){animation-delay:.3s}
@keyframes bounce{0%,60%,100%{transform:translateY(0)}30%{transform:translateY(-4px)}}
.tylbl{font-family:var(--mono);font-size:10px;color:var(--text3);margin-top:4px}

/* INPUT */
.inpout{padding:10px 20px 14px;flex-shrink:0;position:relative;background:var(--bg);z-index:10;display:flex;flex-direction:column;align-items:center}
.inpout::before{content:'';position:absolute;top:0;left:0;right:0;height:1px;background:linear-gradient(90deg,transparent,var(--border),transparent)}
.aprev{display:flex;flex-wrap:wrap;gap:5px;margin-bottom:7px;max-width:760px;width:100%}
.achip{display:flex;align-items:center;gap:5px;padding:3px 10px 3px 8px;background:var(--surface2);border:1px solid var(--border2);border-radius:16px;font-family:var(--mono);font-size:10px;color:var(--text2);max-width:180px}
.achip span{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.achip button{background:none;border:none;color:var(--text3);cursor:pointer;padding:0;font-size:14px;line-height:1;flex-shrink:0}.achip button:hover{color:var(--red)}
.inpbox{display:flex;align-items:flex-end;gap:7px;background:var(--surface);border:1px solid var(--border2);border-radius:var(--r);padding:9px 11px;transition:border-color .18s;max-width:760px;width:100%;margin:0 auto}
.inpbox:focus-within{border-color:#444}
.iatbtn{width:34px;height:34px;border-radius:8px;border:none;background:transparent;color:var(--text3);cursor:pointer;display:flex;align-items:center;justify-content:center;flex-shrink:0;transition:all .12s;touch-action:manipulation;-webkit-tap-highlight-color:transparent}
.iatbtn:hover{color:var(--text2);background:var(--surface2)}
textarea{flex:1;background:transparent;border:none;color:var(--text);font-family:var(--font);font-size:14px;line-height:1.6;padding:0;resize:none;outline:none;min-height:22px;max-height:150px}
textarea::placeholder{color:var(--text3)}
.inpbtns{display:flex;align-items:flex-end;gap:5px;flex-shrink:0}
.vbtn{width:34px;height:34px;border-radius:8px;border:none;background:transparent;color:var(--text3);cursor:pointer;display:flex;align-items:center;justify-content:center;transition:all .12s;touch-action:manipulation;-webkit-tap-highlight-color:transparent}
.vbtn:hover{color:var(--text2);background:var(--surface2)}.vbtn.rec{color:var(--red);background:rgba(239,68,68,.08)}
.vbtn svg{width:14px;height:14px}
.sbtn{width:30px;height:30px;border-radius:7px;border:none;background:var(--text);color:#000;cursor:pointer;display:flex;align-items:center;justify-content:center;transition:all .12s;flex-shrink:0}
.sbtn:hover{background:#ddd}.sbtn:disabled{opacity:.3;cursor:not-allowed}.sbtn svg{width:14px;height:14px}
.inprow2{display:flex;align-items:center;gap:5px;margin-top:6px}
.opill{display:flex;align-items:center;gap:4px;background:transparent;border:1px solid var(--border);color:var(--text3);padding:3px 9px;border-radius:5px;font-family:var(--mono);font-size:10px;cursor:pointer;transition:all .12s;white-space:nowrap}
.opill:hover{border-color:var(--border2);color:var(--text2)}.opill.on{border-color:var(--border2);color:var(--text)}
.odot{width:5px;height:5px;border-radius:50%;background:currentColor;flex-shrink:0}

/* TOAST */
.toast{position:fixed;bottom:80px;left:50%;transform:translateX(-50%) translateY(10px);background:var(--surface2);border:1px solid var(--border2);padding:8px 14px;border-radius:7px;font-family:var(--mono);font-size:11px;color:var(--text);opacity:0;transition:all .2s;pointer-events:none;z-index:200;white-space:nowrap}
.toast.show{opacity:1;transform:translateX(-50%) translateY(0)}

@media(min-width:900px){
  .msgs{padding-left:min(80px, 8vw);padding-right:min(80px, 8vw)}
  .inpout{padding-left:min(80px, 8vw);padding-right:min(80px, 8vw)}
  header{padding-left:min(80px, 8vw);padding-right:min(80px, 8vw)}
  .dbar{padding-left:min(80px, 8vw);padding-right:min(80px, 8vw)}
}
@media(max-width:600px){
  header,.dbar{padding-left:14px;padding-right:14px}
  .msgs{padding-left:14px;padding-right:14px}
  .inpout{padding-left:14px;padding-right:14px}
  .logo-sub{display:none}
  .ubub{max-width:88%}
}

/* ══════════════════════════════════════════════
   JARVIS FLOATING OVERLAY
══════════════════════════════════════════════ */

/* ORB — the always-visible collapsed state */
.jarvis-orb{
  position:fixed;
  bottom:100px;right:16px;
  width:52px;height:52px;
  border-radius:50%;
  background:linear-gradient(145deg,#1a1a2e,#16213e);
  border:1px solid rgba(167,139,250,.4);
  box-shadow:0 0 20px rgba(167,139,250,.2),0 4px 20px rgba(0,0,0,.5);
  cursor:pointer;
  display:flex;align-items:center;justify-content:center;
  z-index:9000;
  transition:all .25s cubic-bezier(.34,1.56,.64,1);
  user-select:none;
}
.jarvis-orb:hover{
  transform:scale(1.1);
  box-shadow:0 0 30px rgba(167,139,250,.35),0 6px 24px rgba(0,0,0,.5);
  border-color:rgba(167,139,250,.7);
}
.jarvis-orb.listening{
  animation:orbPulse 1.2s ease-in-out infinite;
  border-color:var(--purple);
}
.jarvis-orb.thinking{
  animation:orbThink 1.5s linear infinite;
}
@keyframes orbPulse{
  0%,100%{box-shadow:0 0 20px rgba(167,139,250,.3),0 4px 20px rgba(0,0,0,.5)}
  50%{box-shadow:0 0 40px rgba(167,139,250,.6),0 4px 30px rgba(0,0,0,.5)}
}
@keyframes orbThink{
  0%{box-shadow:0 0 15px rgba(99,102,241,.2)}
  33%{box-shadow:0 0 30px rgba(167,139,250,.5)}
  66%{box-shadow:0 0 20px rgba(59,130,246,.4)}
  100%{box-shadow:0 0 15px rgba(99,102,241,.2)}
}
.jarvis-orb svg{width:22px;height:22px;transition:all .2s}
.jarvis-orb.open{transform:scale(0);opacity:0;pointer-events:none}

/* PANEL — the expanded state */
.jarvis-panel{
  position:fixed;
  bottom:24px;right:24px;
  width:340px;
  max-height:520px;
  background:#0e0e14;
  border:1px solid rgba(167,139,250,.25);
  border-radius:20px;
  box-shadow:0 20px 60px rgba(0,0,0,.7),0 0 40px rgba(167,139,250,.08);
  z-index:9001;
  display:flex;flex-direction:column;
  transform:scale(0.85) translateY(20px);
  transform-origin:bottom right;
  opacity:0;pointer-events:none;
  transition:all .3s cubic-bezier(.34,1.2,.64,1);
  overflow:hidden;
}
.jarvis-panel.open{
  transform:scale(1) translateY(0);
  opacity:1;pointer-events:all;
}

/* Panel header */
.jp-hdr{
  display:flex;align-items:center;justify-content:space-between;
  padding:14px 16px 10px;
  border-bottom:1px solid rgba(255,255,255,.05);
  flex-shrink:0;
}
.jp-logo{display:flex;align-items:center;gap:8px}
.jp-logo-mark{
  width:26px;height:26px;border-radius:7px;
  background:linear-gradient(145deg,#1e1e2e,#2a1a4e);
  border:1px solid rgba(167,139,250,.3);
  display:flex;align-items:center;justify-content:center;
}
.jp-logo-mark svg{width:14px;height:14px}
.jp-title{font-size:13px;font-weight:600;color:var(--text);letter-spacing:-.2px}
.jp-status{font-family:var(--mono);font-size:9px;color:var(--text3)}
.jp-controls{display:flex;gap:4px}
.jp-btn{
  width:26px;height:26px;border-radius:6px;
  border:none;background:transparent;
  color:var(--text3);cursor:pointer;
  display:flex;align-items:center;justify-content:center;
  transition:all .12s;font-size:13px;
}
.jp-btn:hover{color:var(--text2);background:rgba(255,255,255,.06)}
.jp-btn.close:hover{color:var(--red)}

/* Panel messages */
.jp-msgs{
  flex:1;overflow-y:auto;
  padding:12px 14px;
  display:flex;flex-direction:column;gap:8px;
  min-height:80px;max-height:320px;
}
.jp-msg-u{
  align-self:flex-end;
  background:rgba(167,139,250,.12);
  border:1px solid rgba(167,139,250,.2);
  color:var(--text);padding:8px 12px;
  border-radius:12px;border-bottom-right-radius:3px;
  font-size:13px;line-height:1.5;max-width:88%;word-break:break-word;
}
.jp-msg-a{
  align-self:flex-start;
  color:var(--text);font-size:13px;line-height:1.6;
  max-width:95%;word-break:break-word;
}
.jp-msg-a strong{color:var(--text);font-weight:600}
.jp-msg-a code{
  background:rgba(255,255,255,.07);border:1px solid rgba(255,255,255,.1);
  padding:1px 5px;border-radius:3px;font-family:var(--mono);font-size:11px;
}
.jp-typing{display:flex;gap:4px;padding:8px 0}
.jp-typing span{
  width:5px;height:5px;background:var(--purple);border-radius:50%;
  animation:jbounce 1.2s ease-in-out infinite;
}
.jp-typing span:nth-child(2){animation-delay:.15s}
.jp-typing span:nth-child(3){animation-delay:.3s}
@keyframes jbounce{0%,60%,100%{transform:translateY(0);opacity:.4}30%{transform:translateY(-5px);opacity:1}}

/* Wake word status bar */
.jp-wake-bar{
  padding:6px 14px;
  font-family:var(--mono);font-size:9px;
  color:var(--purple);
  display:none;align-items:center;gap:5px;
  background:rgba(167,139,250,.05);
  border-bottom:1px solid rgba(167,139,250,.1);
}
.jp-wake-bar.show{display:flex}
.jp-wake-dot{
  width:6px;height:6px;border-radius:50%;background:var(--purple);
  animation:wdot 1s ease-in-out infinite;
}
@keyframes wdot{0%,100%{opacity:.3}50%{opacity:1}}

/* Panel input */
.jp-inp-row{
  display:flex;align-items:flex-end;gap:6px;
  padding:10px 12px 12px;
  border-top:1px solid rgba(255,255,255,.05);
  flex-shrink:0;
}
.jp-inp{
  flex:1;background:rgba(255,255,255,.04);
  border:1px solid rgba(255,255,255,.08);
  border-radius:10px;color:var(--text);
  font-family:var(--font);font-size:13px;
  padding:8px 10px;resize:none;outline:none;
  min-height:36px;max-height:90px;line-height:1.5;
}
.jp-inp::placeholder{color:var(--text3)}
.jp-inp:focus{border-color:rgba(167,139,250,.3)}
.jp-voice{
  width:32px;height:32px;border-radius:8px;
  border:none;background:rgba(255,255,255,.05);
  color:var(--text3);cursor:pointer;
  display:flex;align-items:center;justify-content:center;
  transition:all .12s;flex-shrink:0;
}
.jp-voice:hover{color:var(--purple);background:rgba(167,139,250,.1)}
.jp-voice.rec{color:var(--red);background:rgba(239,68,68,.1);animation:recPulse .8s ease-in-out infinite}
@keyframes recPulse{0%,100%{opacity:1}50%{opacity:.5}}
.jp-voice svg{width:13px;height:13px}
.jp-send{
  width:32px;height:32px;border-radius:8px;
  border:none;background:rgba(167,139,250,.2);
  color:var(--purple);cursor:pointer;
  display:flex;align-items:center;justify-content:center;
  transition:all .12s;flex-shrink:0;
}
.jp-send:hover{background:rgba(167,139,250,.3)}
.jp-send:disabled{opacity:.3;cursor:not-allowed}
.jp-send svg{width:13px;height:13px}

/* Drag handle */
.jp-drag{
  position:absolute;top:0;left:50%;transform:translateX(-50%);
  width:32px;height:3px;background:rgba(255,255,255,.1);
  border-radius:2px;margin-top:8px;cursor:grab;
}

/* Mode button in header */
.jp-mode-btn{
  padding:2px 8px;border-radius:4px;
  background:rgba(167,139,250,.1);border:1px solid rgba(167,139,250,.2);
  color:var(--purple);font-family:var(--mono);font-size:9px;cursor:pointer;
  transition:all .12s;
}
.jp-mode-btn:hover{background:rgba(167,139,250,.2)}

/* Open main app button */
.jp-open-main{
  display:flex;align-items:center;gap:5px;justify-content:center;
  padding:7px;margin:0 12px 10px;
  background:transparent;border:1px solid rgba(255,255,255,.06);
  border-radius:8px;color:var(--text3);font-family:var(--mono);font-size:10px;
  cursor:pointer;transition:all .12s;text-decoration:none;
}
.jp-open-main:hover{border-color:rgba(255,255,255,.12);color:var(--text2)}

@media(max-width:420px){
  .jarvis-panel{width:calc(100vw - 16px);right:8px;bottom:140px}
  .jarvis-orb{right:12px;bottom:140px;width:44px;height:44px}
}


/* ══════════════════════════════════════════════
   SIDEBAR — chat history + new chat
══════════════════════════════════════════════ */
.sidebar-overlay{position:fixed;inset:0;background:rgba(0,0,0,.6);z-index:8000;opacity:0;pointer-events:none;transition:opacity .2s}
.sidebar-overlay.open{opacity:1;pointer-events:all}
.sidebar{
  position:fixed;left:0;top:0;bottom:0;
  width:260px;background:#0e0e14;
  border-right:1px solid var(--border2);
  z-index:8001;display:flex;flex-direction:column;
  transform:translateX(-100%);transition:transform .25s cubic-bezier(.4,0,.2,1);
}
.sidebar.open{transform:translateX(0)}
.sb-hdr{
  display:flex;align-items:center;justify-content:space-between;
  padding:16px 14px 12px;border-bottom:1px solid var(--border);flex-shrink:0;
}
.sb-title{font-size:14px;font-weight:600;color:var(--text)}
.sb-close{background:none;border:none;color:var(--text3);cursor:pointer;font-size:18px;padding:2px 6px;border-radius:5px}
.sb-close:hover{color:var(--text2);background:var(--surface2)}
.sb-new{
  display:flex;align-items:center;gap:8px;
  margin:10px 12px;padding:12px 14px;touch-action:manipulation;
  background:transparent;border:1px solid var(--border2);
  border-radius:9px;color:var(--text2);cursor:pointer;
  font-family:var(--font);font-size:13px;font-weight:500;
  transition:all .12s;
}
.sb-new:hover{background:var(--surface2);border-color:var(--border2);color:var(--text)}
.sb-new svg{width:14px;height:14px;flex-shrink:0}
.sb-chats{flex:1;overflow-y:auto;padding:4px 8px 12px}
.sb-section-lbl{font-family:var(--mono);font-size:10px;color:var(--text3);padding:8px 6px 4px;letter-spacing:.4px}
.sb-chat-item{
  display:flex;align-items:center;gap:8px;
  padding:8px 8px;border-radius:8px;cursor:pointer;
  transition:all .12s;position:relative;
}
.sb-chat-item:hover{background:var(--surface2)}
.sb-chat-item.active{background:var(--surface2)}
.sb-chat-icon{font-size:13px;flex-shrink:0}
.sb-chat-title{font-size:12px;color:var(--text2);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;flex:1}
.sb-chat-del{
  opacity:0;background:none;border:none;color:var(--text3);cursor:pointer;
  font-size:14px;padding:2px 4px;border-radius:4px;flex-shrink:0;
}
.sb-chat-item:hover .sb-chat-del{opacity:1}
.sb-chat-del:hover{color:var(--red)}
/* Hamburger button in header */
.hbtn.menu{padding:5px 8px}


/* PWA Install Banner */
.pwa-banner{
  position:fixed;bottom:80px;left:12px;right:12px;
  background:#111;border:1px solid var(--border2);border-radius:14px;
  padding:12px 16px;display:flex;align-items:center;gap:12px;
  z-index:500;transform:translateY(20px);opacity:0;pointer-events:none;
  transition:all .3s ease;box-shadow:0 8px 30px rgba(0,0,0,.6);
}
.pwa-banner.show{transform:translateY(0);opacity:1;pointer-events:all}
.pwa-banner.show{transform:translateY(0)}
.pwa-banner-icon{
  width:40px;height:40px;border-radius:10px;background:#1a1a2e;
  border:1px solid rgba(167,139,250,.3);display:flex;align-items:center;justify-content:center;flex-shrink:0;
}
.pwa-banner-text{flex:1}
.pwa-banner-title{font-size:13px;font-weight:600;color:var(--text)}
.pwa-banner-sub{font-size:11px;color:var(--text3);margin-top:1px}
.pwa-install-btn{
  background:var(--text);color:#000;border:none;
  padding:7px 14px;border-radius:7px;font-size:12px;font-weight:600;
  cursor:pointer;white-space:nowrap;flex-shrink:0;
}
.pwa-install-btn:hover{background:#ddd}
.pwa-dismiss{background:none;border:none;color:var(--text3);cursor:pointer;font-size:18px;padding:4px;flex-shrink:0}
.pwa-dismiss:hover{color:var(--text2)}
/* Notification permission prompt */
.notif-bar{
  display:none;align-items:center;gap:8px;
  padding:8px 16px;background:rgba(167,139,250,.08);
  border-bottom:1px solid rgba(167,139,250,.15);
  font-size:12px;color:var(--text2);
}
.notif-bar.show{display:flex}
.notif-allow{background:rgba(167,139,250,.2);border:1px solid rgba(167,139,250,.3);color:var(--purple);padding:3px 10px;border-radius:5px;font-size:11px;font-family:var(--mono);cursor:pointer}
.notif-allow:hover{background:rgba(167,139,250,.3)}
.notif-dismiss{background:none;border:none;color:var(--text3);cursor:pointer;font-size:16px;margin-left:auto}


/* Connectors Panel */
.conn-panel{
  position:fixed;top:0;right:0;bottom:0;width:280px;
  background:#0e0e14;border-left:1px solid var(--border2);
  z-index:8001;display:flex;flex-direction:column;
  transform:translateX(100%);transition:transform .25s cubic-bezier(.4,0,.2,1);
}
.conn-panel.open{transform:translateX(0)}
.conn-hdr{display:flex;align-items:center;justify-content:space-between;padding:16px 14px 12px;border-bottom:1px solid var(--border);flex-shrink:0}
.conn-title{font-size:14px;font-weight:600;color:var(--text)}
.conn-body{flex:1;overflow-y:auto;padding:10px 12px}
.conn-item{
  display:flex;align-items:center;justify-content:space-between;
  padding:10px 10px;border-radius:8px;margin-bottom:4px;
  border:1px solid var(--border);transition:all .12s;
}
.conn-item:hover{background:var(--surface2);border-color:var(--border2)}
.conn-item-left{display:flex;align-items:center;gap:10px}
.conn-icon{font-size:18px;width:32px;height:32px;display:flex;align-items:center;justify-content:center;background:var(--surface2);border-radius:7px;flex-shrink:0}
.conn-name{font-size:13px;font-weight:500;color:var(--text)}
.conn-env{font-family:var(--mono);font-size:9px;color:var(--text3);margin-top:1px}
.conn-toggle{
  width:36px;height:20px;border-radius:10px;position:relative;
  border:none;cursor:pointer;transition:background .15s;flex-shrink:0;
  background:var(--border2);
}
.conn-toggle.on{background:var(--green)}
.conn-toggle::after{
  content:'';position:absolute;top:2px;left:2px;
  width:16px;height:16px;border-radius:50%;background:#fff;
  transition:transform .15s;
}
.conn-toggle.on::after{transform:translateX(16px)}
.conn-info-btn{
  background:none;border:1px solid var(--border);color:var(--text3);
  font-family:var(--mono);font-size:9px;padding:2px 7px;border-radius:4px;
  cursor:pointer;transition:all .12s;
}
.conn-info-btn:hover{border-color:var(--blue);color:var(--blue)}


/* Settings Panel */
.settings-panel{
  position:fixed;top:0;right:0;bottom:0;width:300px;
  background:#0e0e14;border-left:1px solid var(--border2);
  z-index:8002;display:flex;flex-direction:column;
  transform:translateX(100%);transition:transform .25s cubic-bezier(.4,0,.2,1);
  overflow-y:auto;
}
.settings-panel.open{transform:translateX(0)}
.sett-hdr{
  display:flex;align-items:center;justify-content:space-between;
  padding:16px 16px 12px;border-bottom:1px solid var(--border);
  flex-shrink:0;position:sticky;top:0;background:#0e0e14;z-index:1;
}
.sett-title{font-size:14px;font-weight:600;color:var(--text)}
.sett-section{padding:12px 16px 6px}
.sett-section-lbl{
  font-family:var(--mono);font-size:10px;color:var(--text3);
  letter-spacing:.5px;text-transform:uppercase;margin-bottom:8px;
}
.sett-row{
  display:flex;align-items:center;justify-content:space-between;
  padding:9px 0;border-bottom:1px solid rgba(255,255,255,.04);
}
.sett-row:last-child{border-bottom:none}
.sett-row-left{flex:1}
.sett-row-name{font-size:13px;color:var(--text2);font-weight:500}
.sett-row-desc{font-size:11px;color:var(--text3);margin-top:1px}
.sett-toggle{
  width:40px;height:22px;border-radius:11px;position:relative;
  border:none;cursor:pointer;transition:background .15s;flex-shrink:0;
  background:var(--border2);
}
.sett-toggle.on{background:rgba(167,139,250,.6)}
.sett-toggle::after{
  content:'';position:absolute;top:3px;left:3px;
  width:16px;height:16px;border-radius:50%;background:#fff;
  transition:transform .15s;box-shadow:0 1px 3px rgba(0,0,0,.3);
}
.sett-toggle.on::after{transform:translateX(18px)}
.sett-select{
  background:var(--surface2);border:1px solid var(--border2);
  color:var(--text2);padding:4px 8px;border-radius:6px;
  font-size:12px;font-family:var(--font);outline:none;cursor:pointer;
}
.sett-select:focus{border-color:var(--purple)}
.sett-badge{
  font-family:var(--mono);font-size:9px;padding:2px 7px;
  border-radius:4px;background:rgba(167,139,250,.1);
  color:var(--purple);border:1px solid rgba(167,139,250,.2);
}
.sett-link{
  color:var(--blue);font-size:12px;text-decoration:none;
  font-family:var(--mono);
}
.sett-link:hover{text-decoration:underline}
.sett-danger{
  margin:12px 16px;padding:10px 14px;
  background:rgba(239,68,68,.06);border:1px solid rgba(239,68,68,.15);
  border-radius:8px;
}
.sett-danger-btn{
  width:100%;background:transparent;border:none;
  color:var(--red);font-size:13px;cursor:pointer;
  padding:4px 0;text-align:left;transition:opacity .12s;
}
.sett-danger-btn:hover{opacity:.7}

</style>
</head>
<body>
<div class="app">

  <header>
    <div class="logo">
      <div class="logo-icon">
        <svg viewBox="0 0 38 38" fill="none" xmlns="http://www.w3.org/2000/svg">
          <rect width="38" height="38" rx="10" fill="#0a0a0a"/>
          <!-- Elegant W with feather stroke -->
          <path d="M6 10 L11 26 L19 14 L27 26 L32 10" stroke="#e8e8e8" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" fill="none"/>
          <!-- Feather detail on center peak -->
          <path d="M19 14 C20 11 22 9 24 8" stroke="rgba(255,255,255,0.35)" stroke-width="1" stroke-linecap="round"/>
          <path d="M19 14 C18 11 20 8 22 7" stroke="rgba(255,255,255,0.25)" stroke-width="0.8" stroke-linecap="round"/>
          <path d="M19 14 C19.5 12 21 10 22.5 9.5" stroke="rgba(255,255,255,0.2)" stroke-width="0.7" stroke-linecap="round"/>
        </svg>
      </div>
      <div>
        <div class="logo-name">Wisdom</div>

      </div>
    </div>
    <div class="hdr-right">
      <div style="display:flex;align-items:center;gap:5px;padding:0 6px">
        <div class="sdot" id="statusDot"></div>
        <span id="statusText" style="font-family:var(--mono);font-size:10px;color:var(--text3)">online</span>
      </div>
      <button class="hbtn menu" onclick="sbOpen()" title="Chat history">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
          <line x1="3" y1="6" x2="21" y2="6"/><line x1="3" y1="12" x2="21" y2="12"/><line x1="3" y1="18" x2="21" y2="18"/>
        </svg>
      </button>

      <button class="hbtn wake" id="wakeBtn" onclick="toggleWakeWord()">
        <svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5">
          <circle cx="12" cy="12" r="3"/><path d="M12 1v4M12 19v4M4.22 4.22l2.83 2.83M16.95 16.95l2.83 2.83M1 12h4M19 12h4M4.22 19.78l2.83-2.83M16.95 7.05l2.83-2.83"/>
        </svg>
        Hey Wisdom
      </button>
      <button class="hbtn" onclick="settOpen()" title="Settings">
        <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
          <circle cx="12" cy="12" r="3"/>
          <path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 0 1-2.83-2.83l.06-.06A1.65 1.65 0 0 0 4.68 15a1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 0 1 2.83-2.83l.06.06A1.65 1.65 0 0 0 9 4.68a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 0 1 2.83 2.83l-.06.06A1.65 1.65 0 0 0 19.4 9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z"/>
        </svg>
      </button>
      <button class="hbtn del" onclick="clearHistory()">Clear</button>
    </div>
  </header>

  <div class="dbar" id="dbar">
    <button class="dtab on" onclick="setDomain('general',this)">General</button>
    <button class="dtab" onclick="setDomain('coding',this)">Code</button>
    <button class="dtab" onclick="setDomain('webdev',this)">Web</button>
    <button class="dtab" onclick="setDomain('science',this)">Science</button>
    <button class="dtab" onclick="setDomain('math',this)">Math</button>
    <button class="dtab" onclick="setDomain('data',this)">Data</button>
    <button class="dtab" onclick="setDomain('writing',this)">Writing</button>
  </div>

  <div class="msgs" id="msgs">
    <div class="welcome" id="welcome">
      <div class="wmark">
        <svg viewBox="0 0 52 52" fill="none" xmlns="http://www.w3.org/2000/svg">
          <rect width="52" height="52" rx="14" fill="#161616"/>
          <path d="M11 15 L17 37 L26 21 L35 37 L41 15" stroke="#ececec" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round" fill="none"/>
          <circle cx="26" cy="21" r="2" fill="#ececec"/>
        </svg>
      </div>
      <h1>Wisdom</h1>
      <p>Ask anything. Build anything. Learn anything.</p>
      <div class="wchips">
        <span class="wchip" onclick="quickSend(this)">Explain machine learning</span>
        <span class="wchip" onclick="quickSend(this)">Build a REST API in Python</span>
        <span class="wchip" onclick="quickSend(this)">What is quantum computing?</span>
        <span class="wchip" onclick="quickSend(this)">Write a web scraper</span>
      </div>
    </div>
  </div>

  <div class="inpout">
    <div class="aprev" id="aprev"></div>
    <!-- Image pill shown when a photo is attached -->
    <div id="imgPill" class="opill" style="display:none;margin-bottom:6px">
      <span class="odot" style="background:var(--blue)"></span>
      <span id="imgLbl"></span>
      <button onclick="imgClear()" style="background:none;border:none;color:var(--text3);cursor:pointer;font-size:14px;line-height:1;margin-left:2px">×</button>
    </div>
    <!-- Plus menu (like Claude) -->
    <div id="plusMenu" style="display:none;position:fixed;background:#111;border:1px solid var(--border2);border-radius:14px;padding:8px;z-index:50;min-width:200px;box-shadow:0 8px 30px rgba(0,0,0,.7)">
      <div onclick="plusMenuCamera()" style="display:flex;align-items:center;gap:10px;padding:10px 12px;cursor:pointer;border-radius:8px;color:var(--text2);font-size:13px;transition:background .1s" onmouseover="this.style.background='var(--surface2)'" onmouseout="this.style.background=''">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"/><circle cx="12" cy="13" r="4"/></svg>
        Camera
      </div>
      <div onclick="plusMenuPhotos()" style="display:flex;align-items:center;gap:10px;padding:10px 12px;cursor:pointer;border-radius:8px;color:var(--text2);font-size:13px;transition:background .1s" onmouseover="this.style.background='var(--surface2)'" onmouseout="this.style.background=''">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="8.5" cy="8.5" r="1.5"/><polyline points="21 15 16 10 5 21"/></svg>
        Photos
      </div>
      <div onclick="plusMenuFiles()" style="display:flex;align-items:center;gap:10px;padding:10px 12px;cursor:pointer;border-radius:8px;color:var(--text2);font-size:13px;transition:background .1s" onmouseover="this.style.background='var(--surface2)'" onmouseout="this.style.background=''">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/></svg>
        Files
      </div>
      <div style="border-top:1px solid var(--border);margin:4px 0"></div>
      <div onclick="plusMenuConnectors()" style="display:flex;align-items:center;gap:10px;padding:10px 12px;cursor:pointer;border-radius:8px;color:var(--text2);font-size:13px;transition:background .1s" onmouseover="this.style.background='var(--surface2)'" onmouseout="this.style.background=''">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M10 13a5 5 0 0 0 7.54.54l3-3a5 5 0 0 0-7.07-7.07l-1.72 1.71"/><path d="M14 11a5 5 0 0 0-7.54-.54l-3 3a5 5 0 0 0 7.07 7.07l1.71-1.71"/></svg>
        Connectors
      </div>
    </div>

    <div class="inpbox" style="position:relative">
      <button class="iatbtn" id="plusBtn" onclick="togglePlusMenu()" style="width:32px;height:32px;border-radius:50%;border:1px solid var(--border2)">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><path d="M12 5v14M5 12h14"/></svg>
      </button>
      <input type="file" id="fileInput" style="display:none" multiple
        accept="image/*,.pdf,.doc,.docx,.xls,.xlsx,.ppt,.pptx,.csv,.txt,.md,.py,.js,.ts,.html,.css,.json,.yaml,.yml,.sh,.sql,.go,.rs,.java,.cpp,.c,.rb,.php,.zip,.tar,.gz"/>
      <input type="file" id="imgInput" accept="image/*" style="display:none" onchange="handleImg(this)"/>
      <input type="file" id="cameraInput" accept="image/*" capture="environment" style="display:none" onchange="handleImg(this)"/>
      <textarea id="inp" placeholder="Ask anything or give a task..." rows="1"
        onkeydown="handleKey(event)" oninput="autoResize(this)"></textarea>
      <div class="inpbtns">
        <button class="vbtn" id="voiceBtn" onclick="toggleVoice()">
          <svg viewBox="0 0 24 24" stroke-width="2" stroke="currentColor" fill="none">
            <path d="M12 1a3 3 0 0 0-3 3v8a3 3 0 0 0 6 0V4a3 3 0 0 0-3-3z"/>
            <path d="M19 10v2a7 7 0 0 1-14 0v-2M12 19v4M8 23h8"/>
          </svg>
        </button>
        <button class="sbtn" id="sendBtn" onclick="sendMessage()">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5">
            <path d="M12 19V5M5 12l7-7 7 7"/>
          </svg>
        </button>
      </div>
    </div>

  </div>

</div>
<div class="toast" id="toast"></div>

<script>
const API = window.location.hostname==="localhost" ? "http://localhost:8000" : (window.location.origin.includes("onrender.com") ? window.location.origin : "https://wisdom-ai-99q1.onrender.com");
let domain="general", loading=false, agentMode=false, imgB64=null;
let sessionId = localStorage.getItem("w_sid") || "s-"+Math.random().toString(36).slice(2,10);
localStorage.setItem("w_sid", sessionId);
let history = [];

// ── HEALTH ────────────────────────────────────────────────
async function checkHealth(){
  const dot=document.getElementById("statusDot"), txt=document.getElementById("statusText");
  try{
    const r=await fetch(`${API}/health`,{signal:AbortSignal.timeout(6000)});
    const d=await r.json();
    if(d.status==="online"){dot.className="sdot";dot.style.background="var(--green)";txt.textContent="online";}
    else{dot.className="sdot";dot.style.background="var(--amber)";txt.textContent="maintenance";}
  }catch{dot.className="sdot off";dot.style.background="var(--red)";txt.textContent="offline";}
}
checkHealth(); setInterval(checkHealth,30000);

// ── DOMAIN ────────────────────────────────────────────────
function setDomain(d,btn){
  domain=d;
  document.querySelectorAll(".dtab").forEach(b=>b.classList.remove("on"));
  btn.classList.add("on");
}
function quickSend(el){document.getElementById("inp").value=el.textContent;sendMessage();}
// Agent mode is always on — written input always processed as agent command if needed
function triggerImg(){document.getElementById("imgInput").click();}
function handleImg(inp){
  const f=inp.files[0];if(!f)return;
  if(f.size>5*1024*1024){showToast("Max 5MB");return;}
  const r=new FileReader();
  r.onload=e=>{imgB64=e.target.result;const l=document.getElementById("imgLbl");l.textContent="📷 "+f.name.slice(0,18);const pill=document.getElementById("imgPill");pill.style.display="flex";showToast("Image attached");};
  r.readAsDataURL(f);
}
function imgClear(){imgB64=null;document.getElementById("imgPill").style.display="none";document.getElementById("imgLbl").textContent="";document.getElementById("imgInput").value="";document.getElementById("cameraInput").value="";}
function autoResize(el){el.style.height="auto";el.style.height=Math.min(el.scrollHeight,150)+"px";}
function handleKey(e){if(e.key==="Enter"&&!e.shiftKey){e.preventDefault();sendMessage();}}

// ── HELPERS ───────────────────────────────────────────────
const _EXT={python:"py",javascript:"js",typescript:"ts",bash:"sh",shell:"sh",html:"html",css:"css",json:"json",sql:"sql",rust:"rs",go:"go",java:"java",cpp:"cpp",c:"c",ruby:"rb",php:"php",yaml:"yaml",markdown:"md",text:"txt"};
const _ICONS={py:"🐍",js:"⚡",ts:"🔷",html:"🌐",css:"🎨",json:"{}",sh:"⚡",sql:"🗄",rs:"🦀",go:"🐹",java:"☕",cpp:"⚙",c:"⚙",rb:"💎",php:"🐘",md:"📝",yaml:"⚙",txt:"📄"};
const _LANGCLS={python:"lang-python",javascript:"lang-javascript",js:"lang-js",typescript:"lang-typescript",ts:"lang-ts",html:"lang-html",css:"lang-css",json:"lang-json",bash:"lang-bash",sh:"lang-sh",sql:"lang-sql",rust:"lang-rust",go:"lang-go",java:"lang-java",cpp:"lang-cpp",c:"lang-c"};

function _fileIcon(name){
  const ext=name.split(".").pop().toLowerCase();
  return _ICONS[ext]||"📄";
}
function _langClass(lang){
  return _LANGCLS[lang?.toLowerCase()]||"lang-default";
}
function _ext(lang){return _EXT[lang?.toLowerCase()]||"txt";}

// ── MARKDOWN ──────────────────────────────────────────────
function md(text){
  const esc=t=>String(t).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
  const uid=()=>Math.random().toString(36).slice(2,8);
  window._cb=window._cb||{};

  // ── STEP 1: Extract ALL code blocks first, replace with placeholders ──
  // This prevents # comments inside code from becoming <h1> headings
  const codeMap={};
  
  // File cards: ## 📄 filename.ext\n```lang\ncode```
  text=text.replace(/^##\s*(?:📄\s*)?`?([^\n`]+\.[a-zA-Z0-9]+)`?\s*\n```(\w*)\n([\s\S]*?)```/gm,
    (_,fname,lang,code)=>{
      fname=fname.trim();
      const id="__CD"+uid()+"__";
      const lbl=lang||_ext2lang(fname)||"code";
      const ext=_ext(lbl), icon=_fileIcon(fname), lc=_langClass(lbl);
      window._cb[id.replace(/__/g,"")]={code:code.trim(),lang:lbl,ext,name:fname};
      const cbid=id.replace(/__/g,"");
      codeMap[id]=`<div class="fcard"><div class="fcard-hdr" onclick="toggleFcard(this)"><div class="fcard-title"><span>${icon}</span><span>${fname}</span><span class="clang-badge ${lc}">${lbl}</span></div><div class="fcard-acts"><button class="cbtn" onclick="event.stopPropagation();cc('${cbid}')">copy</button><button class="cbtn" onclick="event.stopPropagation();dc('${cbid}')">↓</button></div></div><div class="fcard-body"><pre><code>${esc(code.trim())}</code></pre></div></div>`;
      return id;
    });

  // Regular code blocks
  text=text.replace(/```(\w*)\n?([\s\S]*?)```/g,(_,lang,code)=>{
    const id="__CD"+uid()+"__";
    const lbl=lang||"code";
    const ext=_ext(lbl), lc=_langClass(lbl);
    const cbid=id.replace(/__/g,"");
    window._cb[cbid]={code:code.trim(),lang:lbl,ext};
    codeMap[id]=`<div class="cblock"><div class="chdr"><div class="cfile"><span class="clang-badge ${lc}">${lbl}</span></div><div class="cacts"><button class="cbtn" onclick="cc('${cbid}')">copy</button><button class="cbtn" onclick="dc('${cbid}')">↓</button></div></div><pre><code>${esc(code.trim())}</code></pre></div>`;
    return id;
  });

  // ── STEP 2: Now safe to do inline formatting ──
  text=text.replace(/`([^`\n]+)`/g,(_,c)=>`<code>${esc(c)}</code>`);
  text=text.replace(/\*\*(.+?)\*\*/g,"<strong>$1</strong>");
  text=text.replace(/\*(.+?)\*/g,"<em>$1</em>");
  text=text.replace(/^#### (.+)$/gm,"<h4>$1</h4>");
  text=text.replace(/^### (.+)$/gm,"<h3>$1</h3>");
  text=text.replace(/^## (.+)$/gm,"<h2>$1</h2>");
  text=text.replace(/^# (.+)$/gm,"<h2>$1</h2>");
  // tables
  text=text.replace(/^\|(.+)\|$/gm,(_,row)=>{
    if(row.includes("---"))return"";
    return"<tr>"+row.split("|").map(c=>`<td>${c.trim()}</td>`).join("")+"</tr>";
  });
  text=text.replace(/(<tr>[\s\S]*?<\/tr>\n?)+/g,m=>`<table>${m}</table>`);
  // lists
  text=text.replace(/^[•\-\*] (.+)$/gm,"<li>$1</li>");
  text=text.replace(/^\d+\. (.+)$/gm,"<li>$1</li>");
  text=text.replace(/(<li>[\s\S]*?<\/li>\n?)+/g,m=>`<ul>${m}</ul>`);
  // paragraphs
  text=text.replace(/\n\n/g,"</p><p>").replace(/\n/g,"<br>");
  if(!text.startsWith("<"))text="<p>"+text+"</p>";

  // ── STEP 3: Restore code blocks ──
  Object.keys(codeMap).forEach(k=>{text=text.replace(new RegExp(k.replace(/[.*+?^${}()|[\]\\]/g,"\\$&"),"g"),codeMap[k]);});
  return text;
}

function _ext2lang(fname){
  const ext=fname.split(".").pop().toLowerCase();
  const m={py:"python",js:"javascript",ts:"typescript",html:"html",css:"css",json:"json",sh:"bash",sql:"sql",rs:"rust",go:"go",java:"java",cpp:"cpp",c:"c",rb:"ruby",php:"php",yaml:"yaml",md:"markdown"};
  return m[ext]||"code";
}

function toggleFcard(hdr){
  const body=hdr.nextElementSibling;
  body.style.display=body.style.display==="none"?"block":"none";
}

function cc(id){const b=window._cb&&window._cb[id];if(!b)return;navigator.clipboard.writeText(b.code).then(()=>showToast("Copied"));}
function dc(id){
  const b=window._cb&&window._cb[id];if(!b)return;
  const fname=b.name||("code."+b.ext);
  const a=document.createElement("a");
  a.href=URL.createObjectURL(new Blob([b.code],{type:"text/plain"}));
  a.download=fname;a.click();
  showToast("Downloaded "+fname);
}

// ── MESSAGES ──────────────────────────────────────────────
function rmWelcome(){document.getElementById("welcome")?.remove();}

function addUser(text){
  rmWelcome();
  const msgs=document.getElementById("msgs");
  const row=document.createElement("div");row.className="mrow";
  const bub=document.createElement("div");bub.className="ubub";bub.textContent=text;
  row.appendChild(bub);msgs.appendChild(row);scrollBot();
}

// ── WHO IS / WHAT IS — Image Lookup ────────────────────────────────────
// Detects identity/subject queries and fetches a portrait/image card
// Uses Wikimedia API (free, no key) with DuckDuckGo instant answer fallback

const _WHO_PATTERNS = [
  /^who\s+is\s+(.+?)\??$/i,
  /^what\s+is\s+(.+?)\??$/i,
  /^tell\s+me\s+about\s+(.+?)\??$/i,
  /^who\s+was\s+(.+?)\??$/i,
  /^who\s+are\s+(.+?)\??$/i,
  /^(.+?)\s+kaun\s+hai\??$/i,
  /^(.+?)\s+kya\s+hai\??$/i,
  // "do you know about X" / "do you know X" / "know about X"
  /^do\s+you\s+know\s+about\s+(.+?)\??$/i,
  /^do\s+you\s+know\s+(?:about\s+)?(.+?)\??$/i,
  /^know\s+about\s+(.+?)\??$/i,
  /^(?:have\s+you\s+heard\s+(?:of|about)|heard\s+(?:of|about))\s+(.+?)\??$/i,
  /^(?:tell\s+me\s+(?:something\s+)?about|what\s+do\s+you\s+know\s+about)\s+(.+?)\??$/i,
  /^(?:info|information)\s+(?:on|about)\s+(.+?)\??$/i,
];

function _detectSubject(msg) {
  const m = msg.trim();
  for (const pat of _WHO_PATTERNS) {
    const match = m.match(pat);
    if (match) {
      let subject = match[1].trim().replace(/[?!.]+$/, "");
      // Strip leading filler: "the", "a", "an"
      subject = subject.replace(/^(the|a|an)\s+/i, "");
      // If too long (>5 words), likely not a name — skip
      if (subject.split(" ").length > 5) return null;
      return subject;
    }
  }
  return null;
}

async function _fetchSubjectImage(subject) {
  // 1. Try Wikimedia — best for real people, places, historical figures
  try {
    const wikiUrl = `https://en.wikipedia.org/api/rest_v1/page/summary/${encodeURIComponent(subject)}`;
    const r = await fetch(wikiUrl, { signal: AbortSignal.timeout(4000) });
    if (r.ok) {
      const d = await r.json();
      const img = d.thumbnail?.source || d.originalimage?.source;
      if (img) return {
        url: img,
        title: d.title || subject,
        desc: (d.extract || "").slice(0, 120),
        source: "Wikipedia",
        wiki_url: d.content_urls?.desktop?.page || "",
      };
    }
  } catch(_) {}

  // 2. Try DuckDuckGo instant answer — good for anime, fictional, pop culture
  try {
    const ddgUrl = `https://api.duckduckgo.com/?q=${encodeURIComponent(subject)}&format=json&no_redirect=1&no_html=1&skip_disambig=1`;
    const r = await fetch(ddgUrl, { signal: AbortSignal.timeout(4000) });
    if (r.ok) {
      const d = await r.json();
      const img = d.Image || d.RelatedTopics?.[0]?.Icon?.URL;
      if (img && img.length > 5) return {
        url: img.startsWith("http") ? img : "https://duckduckgo.com" + img,
        title: d.Heading || subject,
        desc: (d.AbstractText || d.RelatedTopics?.[0]?.Text || "").slice(0, 120),
        source: "DuckDuckGo",
        wiki_url: d.AbstractURL || "",
      };
    }
  } catch(_) {}

  return null;
}

function _injectIdentityCard(container, imgData, subject) {
  const card = document.createElement("div");
  card.style.cssText = `
    display:flex; gap:12px; align-items:flex-start;
    background:var(--surface2); border:1px solid var(--border2);
    border-radius:12px; padding:12px; margin-bottom:12px;
    max-width:420px;
  `;

  const imgWrap = document.createElement("div");
  imgWrap.style.cssText = "flex-shrink:0;";
  const img = document.createElement("img");
  img.src = imgData.url;
  img.alt = imgData.title;
  img.style.cssText = "width:72px;height:72px;border-radius:10px;object-fit:cover;background:var(--surface3);display:block;";
  img.onerror = () => card.remove();
  imgWrap.appendChild(img);

  const info = document.createElement("div");
  info.style.cssText = "flex:1;min-width:0;";

  const name = document.createElement("div");
  name.style.cssText = "font-weight:600;font-size:13px;color:var(--text);margin-bottom:3px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;";
  name.textContent = imgData.title;

  const desc = document.createElement("div");
  desc.style.cssText = "font-size:11px;color:var(--text3);line-height:1.5;margin-bottom:5px;";
  desc.textContent = imgData.desc || "";

  const src = document.createElement("div");
  src.style.cssText = "font-family:var(--mono);font-size:10px;color:var(--text3);display:flex;align-items:center;gap:4px;";
  if (imgData.wiki_url) {
    const lnk = document.createElement("a");
    lnk.href = imgData.wiki_url; lnk.target = "_blank"; lnk.rel = "noopener";
    lnk.style.cssText = "color:var(--purple);text-decoration:none;font-size:10px;";
    lnk.textContent = "→ " + imgData.source;
    src.appendChild(lnk);
  } else {
    src.textContent = imgData.source;
  }

  info.appendChild(name);
  if (imgData.desc) info.appendChild(desc);
  info.appendChild(src);

  card.appendChild(imgWrap);
  card.appendChild(info);

  container.insertBefore(card, container.firstChild);
}

function addAI(data){
  const msgs=document.getElementById("msgs");
  const row=document.createElement("div");row.className="mrow";
  const wrap=document.createElement("div");wrap.className="aiwrap";
  const av=document.createElement("div");av.className="aiav";av.innerHTML='<svg viewBox="0 0 20 20" fill="none" width="16" height="16"><path d="M3 6L6 16L10 9L14 16L17 6" stroke="#e0e0e0" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" fill="none"/><path d="M10 9 C10.8 7 12 5.5 13.5 5" stroke="rgba(255,255,255,0.3)" stroke-width="0.7" stroke-linecap="round"/></svg>';
  const cont=document.createElement("div");cont.className="aicont";
  const bub=document.createElement("div");bub.className="aibub";

  // Clean leaked internal phrases from response
  if(data.response) {
    data.response = data.response
      .replace(/it is not possible to provide a more detailed response based on the tool results[.,]?/gi, "")
      .replace(/this serves as a basic structure for a complete answer[.,]?/gi, "")
      .replace(/based on the tool results[.,]?/gi, "")
      .replace(/\[tool_result\].*?\[\/tool_result\]/gs, "")
      .trim();
  }

  if(data.blocked){
    bub.innerHTML=`<span style="color:var(--text3)">${data.response||"Blocked."}</span>`;
    const meta=document.createElement("div");meta.className="mmeta";
    meta.innerHTML=`<span class="mbadge err">blocked · ${data.block_reason||""}</span>`;
    cont.appendChild(bub);cont.appendChild(meta);wrap.appendChild(av);wrap.appendChild(cont);row.appendChild(wrap);msgs.appendChild(row);scrollBot();return;
  }

  if(data.searched&&data.sources?.length>0){
    const wb=document.createElement("div");
    wb.style.cssText="font-family:var(--mono);font-size:10px;color:var(--blue);margin-bottom:8px;display:flex;align-items:center;gap:5px";
    wb.innerHTML=`<svg width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"/><path d="M2 12h20M12 2a15 15 0 0 1 0 20M12 2a15 15 0 0 0 0 20"/></svg>Web · ${data.sources.length} sources`;
    bub.appendChild(wb);
  }

  const txt=document.createElement("div");txt.innerHTML=md(data.response||"");bub.appendChild(txt);

  if(data.searched&&data.sources?.length>0){
    const p=document.createElement("div");p.className="src-panel";
    const lbl=document.createElement("div");lbl.className="src-lbl";
    lbl.innerHTML=`<svg width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"/><path d="M2 12h20M12 2a15 15 0 0 1 0 20"/></svg>Sources`;
    p.appendChild(lbl);
    const chips=document.createElement("div");chips.className="src-chips";
    data.sources.forEach((s)=>{
      const chip=document.createElement("a");chip.className="src-chip";
      chip.href=s.url||"#";chip.target="_blank";chip.rel="noopener";
      const domain=s.url?new URL(s.url).hostname.replace("www.",""):"";
      const favicon=s.url?`https://www.google.com/s2/favicons?sz=16&domain=${domain}`:"";
      chip.innerHTML=`${favicon?`<img class="src-chip-favicon" src="${favicon}" onerror="this.style.display='none'">`:""}
        <span class="src-chip-title" title="${s.title||''}">${s.title||domain||"Source"}</span>`;
      chips.appendChild(chip);
    });
    p.appendChild(chips);
    bub.appendChild(p);
  }

  if(data.images?.length>0){
    const g=document.createElement("div");g.className="igallery";
    data.images.forEach(img=>{
      const card=document.createElement("div");card.className="icard";
      card.onclick=()=>showLightbox(img.url,img.title,img.source);
      const i=document.createElement("img");i.src=img.thumbnail||img.url;i.alt=img.title||"";i.onerror=()=>card.style.display="none";
      const cap=document.createElement("div");cap.className="icap";cap.textContent=img.title||img.source||"";
      card.appendChild(i);card.appendChild(cap);g.appendChild(card);
    });
    bub.appendChild(g);
  }

  // ZIP button if code in response
  if(bub.querySelector(".cblock")){
    const zb=document.createElement("a");zb.className="zipbtn";zb.href="#";
    zb.innerHTML=`<svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>Download as ZIP`;
    zb.onclick=e=>{e.preventDefault();genZip(data._userMsg||"");};
    bub.appendChild(zb);
  }

  cont.appendChild(bub);

  // Meta
  const meta=document.createElement("div");meta.className="mmeta";
  const sc=data.verification_score||0;
  const vc=data.verified?"ok":"warn", vt=data.verified?`✓ ${sc}/10`:`◇ ${sc}/10`;
  let mh = sc > 0 ? `<span class="mbadge ${vc}">${vt}</span>` : "";
  if(data.provider_used)mh+=`<span class="mbadge">${data.provider_used}</span>`;
  if(data.latency_ms && data.latency_ms > 0)mh+=`<span class="mbadge">${data.latency_ms}ms</span>`;
  meta.innerHTML=mh;
  const fr=document.createElement("div");fr.style.cssText="display:flex;gap:3px;margin-left:2px";
  const rid=data.response_id||"";
  const up=document.createElement("button");up.className="abtn";up.textContent="↑";up.title="Good";
  const dn=document.createElement("button");dn.className="abtn";dn.textContent="↓";dn.title="Bad";
  up.onclick=()=>sendFeedback(rid,5,up,dn);dn.onclick=()=>sendFeedback(rid,1,up,dn);
  fr.appendChild(up);fr.appendChild(dn);meta.appendChild(fr);
  cont.appendChild(meta);

  // Actions
  const acts=document.createElement("div");acts.className="macts";
  const raw=data.response||"";
  function ab(l,fn){const b=document.createElement("button");b.className="abtn";b.textContent=l;b.onclick=fn;return b;}
  const cpb=ab("Copy",()=>{navigator.clipboard.writeText(raw).then(()=>{cpb.textContent="Copied!";setTimeout(()=>cpb.textContent="Copy",1800);});});
  let speaking=false;
  const spb=ab("Read",()=>{
    if(speaking){speechSynthesis.cancel();speaking=false;spb.textContent="Read";return;}
    const clean=raw.replace(/```[\s\S]*?```/g,"[code]").replace(/[#*`]/g,"").trim();
    const u=new SpeechSynthesisUtterance(clean);u.rate=0.92;
    const vs=speechSynthesis.getVoices();const pv=vs.find(v=>v.name.includes("Google")&&v.lang==="en-US")||vs.find(v=>v.lang==="en-US")||vs[0];
    if(pv)u.voice=pv;u.onend=()=>{speaking=false;spb.textContent="Read";};speechSynthesis.speak(u);speaking=true;spb.textContent="Stop";
  });
  const shb=ab("Share",()=>{if(navigator.share)navigator.share({title:"Wisdom",text:raw.substring(0,400)}).catch(()=>{});else{navigator.clipboard.writeText(raw);showToast("Copied");}});
  acts.appendChild(cpb);acts.appendChild(spb);acts.appendChild(shb);
  if(!data._fromHistory) cont.appendChild(acts);
  wrap.appendChild(av);wrap.appendChild(cont);row.appendChild(wrap);msgs.appendChild(row);scrollBot();
}

function showLightbox(url,title,source){
  const lb=document.createElement("div");lb.className="lightbox";lb.onclick=e=>{if(e.target===lb)lb.remove();};
  const c=document.createElement("button");c.className="lbclose";c.textContent="✕";c.onclick=()=>lb.remove();
  const i=document.createElement("img");i.src=url;i.alt=title||"";
  const cap=document.createElement("div");cap.className="lbcap";cap.textContent=[title,source].filter(Boolean).join(" · ");
  lb.appendChild(c);lb.appendChild(i);lb.appendChild(cap);document.body.appendChild(lb);
}

// ── TYPING ────────────────────────────────────────────────
// Streaming thinking steps — shows real steps progressively
const _THINKING_STEPS = [
  ["Reading your message...", 300],
  ["Checking memory for context...", 600],
  ["Searching knowledge base...", 500],
  ["Reasoning through this...", 800],
  ["Composing response...", 400],
];
const _SEARCH_STEPS = [
  ["Understanding query...", 300],
  ["Searching the web...", 800],
  ["Reading results...", 600],
  ["Synthesising information...", 500],
  ["Composing answer...", 400],
];

function showTyping(isSearch){
  rmTyping();
  const msgs=document.getElementById("msgs");
  const row=document.createElement("div");row.id="tyRow";row.className="mrow";
  const wrap=document.createElement("div");wrap.className="aiwrap";
  const av=document.createElement("div");av.className="aiav";
  av.innerHTML='<svg viewBox="0 0 20 20" fill="none" width="16" height="16"><path d="M3 6L6 16L10 9L14 16L17 6" stroke="#e0e0e0" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" fill="none"/><path d="M10 9 C10.8 7 12 5.5 13.5 5" stroke="rgba(255,255,255,0.3)" stroke-width="0.7" stroke-linecap="round"/></svg>';
  const cont=document.createElement("div");cont.className="aicont";
  const steps_el=document.createElement("div");steps_el.className="thinking-steps";steps_el.id="tySteps";
  cont.appendChild(steps_el);wrap.appendChild(av);wrap.appendChild(cont);row.appendChild(wrap);msgs.appendChild(row);scrollBot();

  const steps = isSearch ? _SEARCH_STEPS : _THINKING_STEPS;
  let i=0, elapsed=0;
  function nextStep(){
    if(i>0){
      const prev=steps_el.children[i-1];
      if(prev){prev.className="tstep done";prev.querySelector(".tstep-spin")?.remove();const ck=document.createElement("span");ck.textContent="✓";ck.style.cssText="color:var(--green);font-size:10px;width:9px;flex-shrink:0";prev.prepend(ck);}
    }
    if(i>=steps.length)return;
    const [label,delay]=steps[i];
    const el=document.createElement("div");el.className="tstep active";
    el.innerHTML=`<div class="tstep-spin"></div><span>${label}</span>`;
    steps_el.appendChild(el);scrollBot();
    i++;elapsed+=delay;
    row._ti=setTimeout(nextStep, delay);
  }
  nextStep();
}
function rmTyping(){const e=document.getElementById("tyRow");if(e){clearTimeout(e._ti);e.remove();}}

// ── ZIP GENERATION ────────────────────────────────────────
async function genZip(description){
  showToast("Generating ZIP...");
  try{
    const name=description.replace(/[^a-z0-9\s]/gi,"").trim().split(" ").slice(0,4).join("_").toLowerCase()||"project";
    const lang=description.toLowerCase().includes("react")||description.toLowerCase().includes("javascript")?"javascript":"python";
    const res=await fetch(`${API}/generate/project`,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({description,project_name:name,language:lang})});
    if(!res.ok)throw new Error(res.status);
    const blob=await res.blob();
    const pn=res.headers.get("X-Project-Name")||name, fc=res.headers.get("X-Project-Files")||"?";
    const a=document.createElement("a");a.href=URL.createObjectURL(blob);a.download=pn+".zip";a.click();
    showToast(`Downloaded ${pn}.zip · ${fc} files`);
  }catch{showToast("ZIP failed — try again");}
}

// ── ATTACHMENTS ───────────────────────────────────────────
let afiles=[];
const FICONS={pdf:"📄",doc:"📝",docx:"📝",xls:"📊",xlsx:"📊",ppt:"📋",pptx:"📋",csv:"📊",txt:"📄",md:"📝",py:"🐍",js:"⚡",ts:"⚡",html:"🌐",css:"🎨",json:"{}",yaml:"⚙️",sh:"⚡",zip:"🗜️",tar:"🗜️",gz:"🗜️"};
function fi(n){return FICONS[n.split(".").pop().toLowerCase()]||"📎";}
function fs(b){return b<1024?b+"B":b<1024*1024?(b/1024).toFixed(1)+"KB":(b/1024/1024).toFixed(1)+"MB";}

// attachBtn was renamed to plusBtn — file input is now opened via plusMenuFiles()
document.getElementById("fileInput").addEventListener("change",async e=>{
  for(const f of Array.from(e.target.files)){
    if(f.size>20*1024*1024){showToast(`${f.name} too large`);continue;}
    try{
      const content=await readFile(f);
      const idx=afiles.length;
      afiles.push({name:f.name,content,type:f.type,size:f.size});
      const p=document.getElementById("aprev");
      const chip=document.createElement("div");chip.className="achip";chip.id=`ac-${idx}`;
      chip.innerHTML=`<span>${fi(f.name)}</span><span title="${f.name}">${f.name.length>22?f.name.slice(0,20)+"…":f.name}</span><span style="color:var(--text3);font-size:9px">${fs(f.size)}</span><button onclick="rmAttach(${idx})">×</button>`;
      p.appendChild(chip);
    }catch{showToast("Could not read "+f.name);}
  }
  e.target.value="";
});
async function readFile(f){
  return new Promise((res,rej)=>{
    const r=new FileReader(),ext=f.name.split(".").pop().toLowerCase();
    const imgs=["jpg","jpeg","png","gif","webp","bmp","svg"];
    const bins=["zip","tar","gz","rar","7z","pdf","doc","docx","xls","xlsx","ppt","pptx"];
    if(imgs.includes(ext)||f.type.startsWith("image/")){r.onload=e=>res(e.target.result);r.onerror=rej;r.readAsDataURL(f);}
    else if(bins.includes(ext)){r.onload=e=>res({dataUrl:e.target.result,isBinary:true,ext});r.onerror=rej;r.readAsDataURL(f);}
    else{r.onload=e=>res(e.target.result);r.onerror=rej;r.readAsText(f);}
  });
}
function rmAttach(idx){afiles[idx]=null;document.getElementById(`ac-${idx}`)?.remove();}

function buildBody(txt){
  const body={message:txt,domain,user_id:"web-user",session_id:sessionId,agent_mode:agentMode,history:history.slice(-16)};
  if(imgB64)body.image_b64=imgB64;
  const active=afiles.filter(f=>f!==null);
  if(active.length>0){
    const imgF=active.find(f=>f.type?.startsWith("image/")||f.content?.startsWith?.("data:image"));
    if(imgF&&!body.image_b64)body.image_b64=(imgF.content||"").includes(",")?imgF.content.split(",")[1]:imgF.content;
    const txts=active.filter(f=>f&&!f.type?.startsWith("image/")&&!f.content?.startsWith?.("data:image"));
    if(txts.length>0){
      const bins=["zip","tar","gz","rar","7z","pdf","doc","docx","xls","xlsx","ppt","pptx"];
      const ctx=txts.map(f=>{
        const ext=f.name.split(".").pop().toLowerCase();
        if(bins.includes(ext))return`\n\n[Attached: ${f.name} (${fs(f.size)}) — archive/binary]`;
        const preview=(f.content&&typeof f.content==="object")?"[binary]":(typeof f.content==="string"?f.content.slice(0,4000):"[unreadable]");
        return`\n\n[Attached: ${f.name}]\n\`\`\`${ext}\n${preview}\n\`\`\``;
      }).join("");
      body.message=txt+ctx;
    }
    afiles=[];document.getElementById("aprev").innerHTML="";
  }
  return body;
}

// ── SEND ──────────────────────────────────────────────────
async function sendMessage(){
  const box=document.getElementById("inp"),btn=document.getElementById("sendBtn");
  const txt=box.value.trim();if(!txt||loading)return;
  loading=true;btn.disabled=true;box.value="";box.style.height="auto";
  const _needsSearch = /latest|news|today|current|trending|weather|price|stock|who is|what happened|recent/i.test(txt);
  addUser(txt);showTyping(_needsSearch);
  history.push({role:"user",content:txt});
  const _last=txt, body=buildBody(txt);
  try{
    const res=await fetch(`${API}/chat`,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body),signal:AbortSignal.timeout(60000)});
    rmTyping();
    if(res.status===429){
      addAI({response:"Too many requests — please wait.",blocked:true,block_reason:"Rate limit",verified:false,verification_score:0,revision_count:0,latency_ms:0,memory_hits:0,layer_timings:{}});
    }else{
      const data=await res.json();data._userMsg=_last;addAI(data);
      // Who is / What is — inject identity image card if applicable
      (async () => {
        const subject = _detectSubject(_last);
        if (subject) {
          const imgData = await _fetchSubjectImage(subject);
          if (imgData) {
            // Find the last AI bubble and prepend the card
            const bubbles = document.querySelectorAll(".aibub");
            const lastBub = bubbles[bubbles.length - 1];
            if (lastBub) _injectIdentityCard(lastBub, imgData, subject);
          }
        }
      })();
      if(data.response&&!data.blocked){
        history.push({role:"assistant",content:data.response});
        if(history.length>40)history=history.slice(-40);
        saveHist();
      }
    }
  }catch(e){rmTyping();const errMsg=e.name==="TimeoutError"?"Request timed out — the AI is taking too long. Please try again.":`Connection error — ${e.message}`;addAI({response:errMsg,blocked:true,block_reason:"Network",verified:false,verification_score:0,revision_count:0,latency_ms:0,memory_hits:0,layer_timings:{}});}
  if(imgB64){imgClear();}
  loading=false;btn.disabled=false;box.focus();
}

async function sendFeedback(rid,rating,up,dn){
  if(!rid)return;
  up.style.color=rating>=4?"var(--green)":"";dn.style.color=rating<4?"var(--red)":"";
  up.disabled=dn.disabled=true;
  try{await fetch(`${API}/feedback`,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({response_id:rid,rating,user_id:"web-user"})});showToast(rating>=4?"Thanks ↑":"Noted ↓");}
  catch{showToast("Feedback not saved");}
}

function scrollBot(){const m=document.getElementById("msgs");m.scrollTop=m.scrollHeight;}
function showToast(msg){const t=document.getElementById("toast");t.textContent=msg;t.classList.add("show");setTimeout(()=>t.classList.remove("show"),3000);}

// ── VOICE ─────────────────────────────────────────────────
let rec=null,isRec=false;
function toggleVoice(){
  const btn=document.getElementById("voiceBtn"),box=document.getElementById("inp");
  if(!("webkitSpeechRecognition"in window)&&!("SpeechRecognition"in window)){showToast("Use Chrome for voice");return;}
  if(isRec){rec&&rec.stop();isRec=false;btn.classList.remove("rec");return;}
  const SR=window.SpeechRecognition||window.webkitSpeechRecognition;
  rec=new SR();rec.continuous=false;rec.interimResults=true;rec.lang="en-US";
  rec.onstart=()=>{isRec=true;btn.classList.add("rec");};
  rec.onresult=e=>{box.value=Array.from(e.results).map(r=>r[0].transcript).join("");autoResize(box);};
  rec.onend=()=>{isRec=false;btn.classList.remove("rec");if(box.value.trim())setTimeout(()=>sendMessage(),300);};
  rec.onerror=()=>{isRec=false;btn.classList.remove("rec");};
  rec.start();
}
if("speechSynthesis"in window)speechSynthesis.onvoiceschanged=()=>speechSynthesis.getVoices();

// ── WAKE WORD ─────────────────────────────────────────────
let _wr=null,_wa=false,_we=false;
function startWake(){
  if(!("webkitSpeechRecognition"in window)&&!("SpeechRecognition"in window))return;
  if(_wa)return;
  const SR=window.SpeechRecognition||window.webkitSpeechRecognition;
  _wr=new SR();_wr.continuous=true;_wr.interimResults=true;_wr.lang="en-US";
  _wr.onresult=e=>{
    const t=Array.from(e.results).map(r=>r[0].transcript).join("").toLowerCase();
    if(["hey wisdom","hi wisdom","okay wisdom","ok wisdom"].some(w=>t.includes(w))){
      _wr.stop();_wa=false;_we=false;document.getElementById("wakeBtn").classList.remove("on");
      showToast("Listening...");setTimeout(()=>toggleVoice(),400);
    }
  };
  _wr.onend=()=>{_wa=false;if(_we)setTimeout(startWake,500);};
  try{_wr.start();_wa=true;}catch{}
}
function toggleWakeWord(){
  const btn=document.getElementById("wakeBtn");_we=!_we;btn.classList.toggle("on",_we);
  if(_we){startWake();showToast("Say \"Hey Wisdom\" to start");}
  else{_wr&&_wr.stop();_wa=false;showToast("Wake word off");}
  // Also activate Jarvis panel wake word in sync
  if(typeof jWakeEnabled !== "undefined" && typeof jStartWake === "function"){
    if(_we && !jWakeEnabled){ jWakeEnabled=true; jStartWake(); }
    else if(!_we && jWakeEnabled){ jWakeEnabled=false; jWakeRec&&jWakeRec.stop(); }
  }
}

// ── HISTORY ───────────────────────────────────────────────
const HK="wisdom_h3";
function saveHist(){
  try{localStorage.setItem(HK,JSON.stringify(history.slice(-40)));}catch{}
  // Also auto-save to named chat store (sidebar)
  if(typeof currentChatId !== "undefined" && currentChatId && history.length > 0){
    const firstMsg = history.find(m=>m.role==="user");
    saveChat(currentChatId, firstMsg ? firstMsg.content.slice(0,40) : "New chat", history);
  }
}
function loadHist(){
  try{
    const s=localStorage.getItem(HK);if(!s)return;
    const h=JSON.parse(s);if(!h||h.length===0)return;
    history=h;
    h.slice(-20).forEach(m=>{
      if(m.role==="user")addUser(m.content);
      else if(m.role==="assistant")addAI({response:m.content,verified:true,verification_score:0,revision_count:1,latency_ms:0,memory_hits:0,layer_timings:{},_fromHistory:true});
    });
    showToast("History restored");
  }catch{}
}
function clearHistory(){
  localStorage.removeItem(HK);history=[];
  document.getElementById("msgs").innerHTML=`<div class="welcome" id="welcome"><div class="wmark"><svg viewBox="0 0 80 80" fill="none" width="80" height="80"><circle cx="40" cy="40" r="36" stroke="rgba(255,255,255,0.04)" stroke-width="1"/><path d="M14 22 L22 54 L40 28 L58 54 L66 22" stroke="#e8e8e8" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" fill="none"/><path d="M40 28 C42 22 46 18 50 16" stroke="rgba(255,255,255,0.3)" stroke-width="1" stroke-linecap="round"/><path d="M40 28 C39 23 41 18 44 15" stroke="rgba(255,255,255,0.2)" stroke-width="0.8" stroke-linecap="round"/><ellipse cx="40" cy="56" rx="20" ry="3" fill="rgba(255,255,255,0.04)"/></svg></div><h1>Wisdom</h1><p class="welcome-sub">Intelligence · Creation · Knowledge</p><p>Ask anything. Build anything. Learn anything.</p><div class="wchips"><span class="wchip" onclick="quickSend(this)">Explain machine learning</span><span class="wchip" onclick="quickSend(this)">Build a REST API in Python</span><span class="wchip" onclick="quickSend(this)">What is quantum computing?</span><span class="wchip" onclick="quickSend(this)">Write a web scraper</span></div></div>`;
  showToast("Chat cleared");
}

// ── INIT ──────────────────────────────────────────────────
loadHist();
document.getElementById("inp").focus();


// ══════════════════════════════════════════════
// JARVIS FLOATING OVERLAY
// ══════════════════════════════════════════════
let jOpen = false;
let jLoading = false;
let jRecording = false;
let jRec = null;
let jWakeEnabled = false;
let jWakeRec = null;
let jWakeActive = false;
let jHistory = [];

// ── Orb drag ─────────────────────────────────────────────────
(function(){
  const orb=document.getElementById("jOrb");
  const panel=document.getElementById("jPanel");
  if(!orb)return;
  let dragging=false,ox=0,oy=0,moved=false,holdTimer=null;

  function start(cx,cy){
    holdTimer=setTimeout(()=>{
      dragging=true;moved=false;
      const r=orb.getBoundingClientRect();
      ox=cx-r.left;oy=cy-r.top;
      orb.style.cursor="grabbing";
    },180);
  }
  function move(cx,cy){
    if(!dragging)return;
    moved=true;
    const x=Math.max(0,Math.min(window.innerWidth-orb.offsetWidth,cx-ox));
    const y=Math.max(0,Math.min(window.innerHeight-orb.offsetHeight,cy-oy));
    orb.style.right="auto";orb.style.bottom="auto";
    orb.style.left=x+"px";orb.style.top=y+"px";
    if(jOpen){
      const pw=Math.min(340,window.innerWidth-24);
      panel.style.right="auto";panel.style.bottom="auto";
      panel.style.left=Math.max(0,Math.min(window.innerWidth-pw,x-(pw-52)/2))+"px";
      panel.style.top=Math.max(0,y-panel.offsetHeight-10)+"px";
    }
  }
  function end(){
    clearTimeout(holdTimer);
    dragging=false;orb.style.cursor="";
  }
  orb.addEventListener("mousedown",e=>start(e.clientX,e.clientY));
  document.addEventListener("mousemove",e=>{if(dragging)move(e.clientX,e.clientY);});
  document.addEventListener("mouseup",end);
  orb.addEventListener("touchstart",e=>start(e.touches[0].clientX,e.touches[0].clientY),{passive:true});
  document.addEventListener("touchmove",e=>{if(dragging)move(e.touches[0].clientX,e.touches[0].clientY);},{passive:true});
  document.addEventListener("touchend",end);
  // Override jToggle click to ignore if was drag
  orb.addEventListener("click",e=>{if(moved){moved=false;return;}jToggle();},true);
})();

// ── Toggle open/close ──────────────────────────
function jToggle(){
  jOpen = !jOpen;
  document.getElementById("jPanel").classList.toggle("open", jOpen);
  document.getElementById("jOrb").classList.toggle("open", jOpen);
  if(jOpen){
    setTimeout(()=>document.getElementById("jInp").focus(), 350);
    jSetStatus("ready");
  }
}

// ── Open full app (scroll to top, focus main input) ──
function jGoFull(){
  document.getElementById("msgs").scrollTop = 0;
  document.getElementById("inp").focus();
  jToggle();
}

// ── Add messages to Jarvis panel ──────────────────
function jAddUser(txt){
  const msgs = document.getElementById("jMsgs");
  // Remove welcome message on first use
  const welcome = msgs.querySelector(".jp-msg-a");
  if(welcome && welcome.style.color === "var(--text3)") welcome.remove();
  const d = document.createElement("div"); d.className = "jp-msg-u"; d.textContent = txt;
  msgs.appendChild(d); jScrollBot();
}

function jAddAI(text){
  const msgs = document.getElementById("jMsgs");
  const rmTyping = msgs.querySelector(".jp-typing");
  if(rmTyping) rmTyping.remove();
  const d = document.createElement("div"); d.className = "jp-msg-a";
  // Simple inline rendering — strip heavy markdown for compact view
  const clean = text
    .replace(/```[\s\S]*?```/g, "[code — open full app to view]")
    .replace(/^#{1,4} (.+)$/gm, "<strong>$1</strong>")
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\n\n/g, "<br><br>")
    .replace(/\n/g, "<br>");
  d.innerHTML = clean;
  msgs.appendChild(d);
  // If response has code, add "open full app" nudge
  if(text.includes("```")){
    const nudge = document.createElement("div");
    nudge.style.cssText = "font-family:var(--mono);font-size:10px;color:var(--purple);margin-top:5px;cursor:pointer";
    nudge.textContent = "↗ Open full app to see code files";
    nudge.onclick = jGoFull;
    msgs.appendChild(nudge);
  }
  jScrollBot();
}

function jShowTyping(){
  const msgs = document.getElementById("jMsgs");
  const d = document.createElement("div"); d.className = "jp-typing";
  d.innerHTML = "<span></span><span></span><span></span>";
  msgs.appendChild(d); jScrollBot();
}

function jScrollBot(){
  const m = document.getElementById("jMsgs"); m.scrollTop = m.scrollHeight;
}

function jSetStatus(s){
  const el = document.getElementById("jStatus");
  if(el) el.textContent = s;
}

// ── Send from Jarvis panel ────────────────────────
async function jSend(){
  const box = document.getElementById("jInp");
  const btn = document.getElementById("jSendBtn");
  const txt = box.value.trim();
  if(!txt || jLoading) return;
  jLoading = true; btn.disabled = true;
  box.value = ""; box.style.height = "auto";
  jAddUser(txt); jShowTyping();
  jSetStatus("thinking...");
  document.getElementById("jOrb").classList.add("thinking");
  jHistory.push({role:"user", content:txt});

  // Auto-detect device/Jarvis commands in widget
  const deviceKeywords = ["open ","launch ","run ","play ","type ","click ","search ","screenshot","youtube","spotify","chrome","firefox","notepad","terminal","cmd","browser","tab","window"];
  const isDeviceCmd = deviceKeywords.some(k => txt.toLowerCase().includes(k));
  const body = {
    message: txt, domain, user_id: "web-user",
    session_id: sessionId, agent_mode: isDeviceCmd,
    history: jHistory.slice(-12)
  };

  try{
    const res = await fetch(`${API}/chat`, {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(body)});
    const data = await res.json();
    const resp = data.response || "No response";
    jAddAI(resp);
    jHistory.push({role:"assistant", content:resp});
    if(jHistory.length > 30) jHistory = jHistory.slice(-30);
    jSetStatus("ready");
  }catch(e){
    jAddAI("Connection error — " + e.message);
    jSetStatus("error");
  }
  document.getElementById("jOrb").classList.remove("thinking");
  jLoading = false; btn.disabled = false;
}

function jKey(e){ if(e.key==="Enter"&&!e.shiftKey){e.preventDefault();jSend();} }
function jResize(el){ el.style.height="auto"; el.style.height=Math.min(el.scrollHeight,90)+"px"; }

// ── Voice in Jarvis panel ─────────────────────────
function jToggleVoice(){
  const btn = document.getElementById("jVoiceBtn");
  const box = document.getElementById("jInp");
  if(!("webkitSpeechRecognition"in window)&&!("SpeechRecognition"in window)){
    showToast("Use Chrome for voice"); return;
  }
  if(jRecording){
    jRec && jRec.stop(); jRecording=false;
    btn.classList.remove("rec");
    document.getElementById("jOrb").classList.remove("listening");
    return;
  }
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  jRec = new SR(); jRec.continuous=false; jRec.interimResults=true; jRec.lang="en-US";
  jRec.onstart=()=>{ jRecording=true; btn.classList.add("rec"); document.getElementById("jOrb").classList.add("listening"); jSetStatus("listening..."); };
  jRec.onresult=e=>{ box.value=Array.from(e.results).map(r=>r[0].transcript).join(""); jResize(box); };
  jRec.onend=()=>{
    jRecording=false; btn.classList.remove("rec");
    document.getElementById("jOrb").classList.remove("listening");
    if(box.value.trim()) setTimeout(()=>jSend(), 300);
    else jSetStatus("ready");
  };
  jRec.onerror=()=>{ jRecording=false; btn.classList.remove("rec"); jSetStatus("ready"); };
  jRec.start();
}

// ── Wake word for Jarvis panel ────────────────────
function jWakeToggle(){
  jWakeEnabled = !jWakeEnabled;
  const btn = document.getElementById("jWakeBtn");
  const bar = document.getElementById("jWakeBar");
  btn.style.background = jWakeEnabled ? "rgba(167,139,250,.25)" : "";
  btn.style.borderColor = jWakeEnabled ? "var(--purple)" : "";
  bar.classList.toggle("show", jWakeEnabled);
  if(jWakeEnabled){ jStartWake(); showToast("Say \"Hey Wisdom\" anytime"); }
  else{ jWakeRec && jWakeRec.stop(); jWakeActive=false; }
}

function jStartWake(){
  if(!("webkitSpeechRecognition"in window)) return;
  if(jWakeActive) return;
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  jWakeRec = new SR(); jWakeRec.continuous=true; jWakeRec.interimResults=true; jWakeRec.lang="en-US";
  jWakeRec.onresult=e=>{
    const t = Array.from(e.results).map(r=>r[0].transcript).join("").toLowerCase();
    if(["hey wisdom","hi wisdom","okay wisdom","wisdom"].some(w=>t.includes(w))){
      jWakeRec.stop(); jWakeActive=false;
      // Open panel if closed
      if(!jOpen) jToggle();
      setTimeout(()=>jToggleVoice(), 400);
    }
  };
  jWakeRec.onend=()=>{ jWakeActive=false; if(jWakeEnabled) setTimeout(jStartWake, 600); };
  try{ jWakeRec.start(); jWakeActive=true; }catch{}
}

// ── Drag to reposition ────────────────────────────
(function(){
  let dragging=false, ox=0, oy=0;
  const drag = document.getElementById("jDrag");
  const panel = document.getElementById("jPanel");
  if(!drag) return;
  drag.addEventListener("mousedown", e=>{
    dragging=true; ox=e.clientX-panel.getBoundingClientRect().left;
    oy=e.clientY-panel.getBoundingClientRect().top;
    e.preventDefault();
  });
  document.addEventListener("mousemove", e=>{
    if(!dragging) return;
    const x = Math.max(0, Math.min(window.innerWidth-340, e.clientX-ox));
    const y = Math.max(0, Math.min(window.innerHeight-100, e.clientY-oy));
    panel.style.right="auto"; panel.style.bottom="auto";
    panel.style.left=x+"px"; panel.style.top=y+"px";
  });
  document.addEventListener("mouseup",()=>dragging=false);
  // Touch drag
  drag.addEventListener("touchstart",e=>{
    dragging=true;
    ox=e.touches[0].clientX-panel.getBoundingClientRect().left;
    oy=e.touches[0].clientY-panel.getBoundingClientRect().top;
  },{passive:true});
  document.addEventListener("touchmove",e=>{
    if(!dragging)return;
    const x=Math.max(0,Math.min(window.innerWidth-340,e.touches[0].clientX-ox));
    const y=Math.max(0,Math.min(window.innerHeight-100,e.touches[0].clientY-oy));
    panel.style.right="auto";panel.style.bottom="auto";
    panel.style.left=x+"px";panel.style.top=y+"px";
  },{passive:true});
  document.addEventListener("touchend",()=>dragging=false);
})();

// Wake word Jarvis sync — merged into toggleWakeWord() above


// ══════════════════════════════════════════════
// SIDEBAR — new chat + history
// ══════════════════════════════════════════════
const CHATS_KEY = "wisdom_chats_v1";
let currentChatId = null;

function sbOpen(){ document.getElementById("sidebar").classList.add("open"); document.getElementById("sbOverlay").classList.add("open"); sbRenderList(); }
function sbClose(){ document.getElementById("sidebar").classList.remove("open"); document.getElementById("sbOverlay").classList.remove("open"); }

function getChatId(){ return "c_" + Date.now() + "_" + Math.random().toString(36).slice(2,6); }

function getAllChats(){
  try{ return JSON.parse(localStorage.getItem(CHATS_KEY)||"{}"); }catch{ return {}; }
}
function saveChat(id, title, messages){
  const all = getAllChats();
  all[id] = { id, title, messages, updated: Date.now() };
  try{ localStorage.setItem(CHATS_KEY, JSON.stringify(all)); }catch{}
}
function deleteChat(id){
  const all = getAllChats();
  delete all[id];
  try{ localStorage.setItem(CHATS_KEY, JSON.stringify(all)); }catch{}
}

function newChat(){
  sbClose();
  // Save current chat first
  if(currentChatId && history.length > 0){
    const firstMsg = history.find(m=>m.role==="user");
    const title = firstMsg ? firstMsg.content.slice(0,40) : "New chat";
    saveChat(currentChatId, title, history);
  }
  // Start fresh
  currentChatId = getChatId();
  history = [];
  localStorage.removeItem(HK);
  document.getElementById("msgs").innerHTML = `<div class="welcome" id="welcome">
    <div class="wmark"><svg viewBox="0 0 80 80" fill="none" width="80" height="80"><circle cx="40" cy="40" r="36" stroke="rgba(255,255,255,0.04)" stroke-width="1"/><path d="M14 22 L22 54 L40 28 L58 54 L66 22" stroke="#e8e8e8" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" fill="none"/><path d="M40 28 C42 22 46 18 50 16" stroke="rgba(255,255,255,0.3)" stroke-width="1" stroke-linecap="round"/><path d="M40 28 C39 23 41 18 44 15" stroke="rgba(255,255,255,0.2)" stroke-width="0.8" stroke-linecap="round"/><ellipse cx="40" cy="56" rx="20" ry="3" fill="rgba(255,255,255,0.04)"/></svg></div>
    <h1>Wisdom</h1>
    <p class="welcome-sub">Intelligence · Creation · Knowledge</p>
    <p>Ask anything. Build anything. Learn anything.</p>
    <div class="wchips">
      <span class="wchip" onclick="quickSend(this)">Explain machine learning</span>
      <span class="wchip" onclick="quickSend(this)">Build a REST API in Python</span>
      <span class="wchip" onclick="quickSend(this)">What is quantum computing?</span>
      <span class="wchip" onclick="quickSend(this)">Write a web scraper</span>
    </div>
  </div>`;
  document.getElementById("inp").focus();
  showToast("New chat started");
}

function loadChat(id){
  sbClose();
  const all = getAllChats();
  const chat = all[id];
  if(!chat) return;
  // Save current first
  if(currentChatId && history.length > 0){
    const firstMsg = history.find(m=>m.role==="user");
    saveChat(currentChatId, firstMsg ? firstMsg.content.slice(0,40) : "Chat", history);
  }
  currentChatId = id;
  history = chat.messages || [];
  // Render messages
  document.getElementById("msgs").innerHTML = "";
  history.forEach(m=>{
    if(m.role==="user") addUser(m.content);
    else if(m.role==="assistant") addAI({response:m.content,verified:true,verification_score:0,latency_ms:0,provider_used:"",images:[],_fromHistory:true});
  });
  showToast("Chat loaded");
}

function sbRenderList(){
  const list = document.getElementById("sbList");
  const all = getAllChats();
  const sorted = Object.values(all).sort((a,b)=>b.updated-a.updated);
  if(sorted.length === 0){
    list.innerHTML = '<div style="font-size:12px;color:var(--text3);padding:8px 6px">No saved chats yet.</div>';
    return;
  }
  list.innerHTML = "";
  sorted.forEach(chat=>{
    const item = document.createElement("div");
    item.className = "sb-chat-item" + (chat.id===currentChatId?" active":"");
    const icon = chat.title.toLowerCase().includes("code")||chat.title.toLowerCase().includes("build")?"💻":
                 chat.title.toLowerCase().includes("explain")||chat.title.toLowerCase().includes("what")?"📖":"💬";
    item.innerHTML = `
      <span class="sb-chat-icon">${icon}</span>
      <span class="sb-chat-title" title="${chat.title}">${chat.title||"New chat"}</span>
      <button class="sb-chat-del" onclick="event.stopPropagation();sbDelChat('${chat.id}')" title="Delete">✕</button>`;
    item.onclick = ()=>loadChat(chat.id);
    list.appendChild(item);
  });
}

function sbDelChat(id){
  deleteChat(id);
  sbRenderList();
  if(id===currentChatId) newChat();
}

// Auto-save current chat on every new message — merged into saveHist() above

// Init
currentChatId = getChatId();


// ══════════════════════════════════════════════
// PWA — Service Worker + Install + Notifications
// ══════════════════════════════════════════════

// Register service worker
if ("serviceWorker" in navigator) {
  window.addEventListener("load", () => {
    navigator.serviceWorker.register("/static/sw.js").then((reg) => {
      console.log("SW registered:", reg.scope);
      // Check for updates
      reg.addEventListener("updatefound", () => {
        const nw = reg.installing;
        nw.addEventListener("statechange", () => {
          if (nw.state === "installed" && navigator.serviceWorker.controller) {
            showToast("Update available — refresh to get latest");
          }
        });
      });
    }).catch((e) => console.log("SW failed:", e));
  });
}

// Install prompt
let _pwaPrompt = null;
window.addEventListener("beforeinstallprompt", (e) => {
  e.preventDefault();
  _pwaPrompt = e;
  // Show banner after 3 seconds if not dismissed before
  if (!localStorage.getItem("pwa_dismissed")) {
    setTimeout(() => document.getElementById("pwaBanner").classList.add("show"), 3000);
  }
});

window.addEventListener("load", () => {
  document.getElementById("pwaInstallBtn")?.addEventListener("click", async () => {
    if (!_pwaPrompt) {
      showToast("Open in Chrome/Edge and use browser menu → 'Add to Home Screen'");
      return;
    }
    _pwaPrompt.prompt();
    const result = await _pwaPrompt.userChoice;
    if (result.outcome === "accepted") {
      showToast("Wisdom installed! Find it on your home screen.");
      document.getElementById("pwaBanner").classList.remove("show");
    }
    _pwaPrompt = null;
  });
});

function pwaDismiss() {
  document.getElementById("pwaBanner").classList.remove("show");
  localStorage.setItem("pwa_dismissed", "1");
}

window.addEventListener("appinstalled", () => {
  showToast("Wisdom installed successfully!");
  document.getElementById("pwaBanner").classList.remove("show");
});

// Request notification permission
async function requestNotifications() {
  if (!("Notification" in window)) return;
  const perm = await Notification.requestPermission();
  if (perm === "granted") {
    showToast("Notifications enabled — Wisdom can alert you");
    // Show test notification
    new Notification("Wisdom is ready", {
      body: "You'll get alerts when tasks complete.",
      icon: "/static/manifest.json",
    });
  }
}

// Handle share target URL param
const _shareText = new URLSearchParams(window.location.search).get("message") ||
                   new URLSearchParams(window.location.search).get("text");
if (_shareText) {
  window.addEventListener("load", () => {
    document.getElementById("inp").value = _shareText;
    document.getElementById("inp").focus();
  });
}

// Handle ?new=1 shortcut
if (new URLSearchParams(window.location.search).get("new") === "1") {
  window.addEventListener("load", () => setTimeout(newChat, 500));
}


// ══════════════════════════════════════════════
// CONNECTORS
// ══════════════════════════════════════════════
const CONN_ICONS = {
  github:"🐙", notion:"📝", telegram:"✈️", discord:"🎮",
  weather:"🌤", news:"📰", wolfram:"🔢", wikipedia:"📖", spotify:"🎵",
  google:"G", gmail:"📧", gcal:"📅", gdrive:"💾", gist:"📋",
  huggingface:"🤗", vercel:"▲", figma:"🎨", canva:"✏️",
  microsoft:"🪟", todoist:"✅", linear:"📐", slack:"💬",
  airtable:"🗃", stripe:"💳"
};
const CONN_SETUP = {
  github:      "1. github.com/settings/tokens\n2. New token → check 'repo' + 'gist'\n3. Add GITHUB_TOKEN to Render env",
  gist:        "Same as GitHub — uses GITHUB_TOKEN",
  notion:      "1. notion.so/my-integrations\n2. Create integration → copy token\n3. Add NOTION_TOKEN to Render env",
  todoist:     "1. app.todoist.com → Settings → Integrations → Developer\n2. Copy API token\n3. Add TODOIST_TOKEN to Render env",
  airtable:    "1. airtable.com/create/tokens\n2. Create personal access token\n3. Add AIRTABLE_TOKEN to Render env",
  linear:      "1. linear.app/settings/api\n2. Create personal API key\n3. Add LINEAR_API_KEY to Render env",
  slack:       "1. api.slack.com/apps → Create app\n2. Bot Token Scopes: channels:read, chat:write, users:read\n3. Install to workspace → copy Bot User OAuth Token\n4. Add SLACK_BOT_TOKEN to Render env",
  telegram:    "1. Message @BotFather on Telegram → /newbot\n2. Copy token\n3. Add TELEGRAM_BOT_TOKEN to Render env\n4. Also add TELEGRAM_CHAT_ID",
  discord:     "1. Discord → Server Settings → Integrations → Webhooks\n2. Create webhook → copy URL\n3. Add DISCORD_WEBHOOK_URL to Render env",
  gmail:       "1. console.cloud.google.com\n2. Create project → Enable Gmail API\n3. OAuth 2.0 → Client ID + Secret\n4. Add GOOGLE_CLIENT_ID + GOOGLE_CLIENT_SECRET to Render env",
  gcal:        "Same as Gmail — uses GOOGLE_CLIENT_ID",
  gdrive:      "Same as Gmail — uses GOOGLE_CLIENT_ID",
  google:      "Same as Gmail — uses GOOGLE_CLIENT_ID",
  microsoft:   "1. portal.azure.com → App registrations → New\n2. Add redirect URI, enable Mail + Calendar + Files scopes\n3. Add MS_CLIENT_ID + MS_CLIENT_SECRET + MS_TENANT_ID to Render env",
  vercel:      "1. vercel.com/account/tokens\n2. Create token → copy\n3. Add VERCEL_TOKEN to Render env",
  huggingface: "1. huggingface.co/settings/tokens\n2. New token → Read access\n3. Add HUGGINGFACE_TOKEN to Render env",
  figma:       "1. figma.com → Account → Personal access tokens\n2. Generate token → copy\n3. Add FIGMA_TOKEN to Render env",
  canva:       "1. canva.dev → Create integration\n2. Get Client ID\n3. Add CANVA_CLIENT_ID to Render env (OAuth flow needed)",
  stripe:      "1. dashboard.stripe.com → Developers → API keys\n2. Copy Secret key (use test key first!)\n3. Add STRIPE_SECRET_KEY to Render env",
  weather:     "1. openweathermap.org → Sign up free\n2. API Keys → copy\n3. Add OPENWEATHER_API_KEY to Render env",
  news:        "1. newsapi.org → Register free (100 req/day)\n2. Copy API key\n3. Add NEWS_API_KEY to Render env",
  wolfram:     "1. developer.wolframalpha.com → Create app\n2. Copy App ID\n3. Add WOLFRAM_APP_ID to Render env",
  wikipedia:   "✓ Always available — no setup needed",
  spotify:     "1. developer.spotify.com → Create app\n2. Get Client ID + Secret\n3. Add SPOTIFY_CLIENT_ID + SPOTIFY_CLIENT_SECRET to Render env",
};

async function connOpen(){
  document.getElementById("connPanel").classList.add("open");
  document.getElementById("connOverlay").classList.add("open");
  await connLoadStatus();
}
function connClose(){
  document.getElementById("connPanel").classList.remove("open");
  document.getElementById("connOverlay").classList.remove("open");
}

async function connLoadStatus(){
  const list = document.getElementById("connList");
  try{
    const r = await fetch(`${API}/connectors/status`);
    const d = await r.json();
    list.innerHTML = "";

    // Search box
    const srch = document.createElement("div");
    srch.style.cssText = "margin-bottom:10px";
    srch.innerHTML = `<input id="connSearch" placeholder="Search connectors..." style="width:100%;background:var(--surface2);border:1px solid var(--border2);color:var(--text2);padding:7px 10px;border-radius:8px;font-size:12px;outline:none;font-family:var(--font)" oninput="connFilter(this.value)"/>`;
    list.appendChild(srch);

    // Group by category
    const cats = {
      productivity: "Productivity",
      google:       "Google",
      microsoft:    "Microsoft",
      comms:        "Communication",
      dev:          "Developer",
      design:       "Design",
      data:         "Data & Info",
      media:        "Media",
    };
    const grouped = {};
    d.connectors.forEach(c=>{
      const cat = c.cat || "other";
      if(!grouped[cat]) grouped[cat] = [];
      grouped[cat].push(c);
    });

    Object.keys(cats).forEach(catKey=>{
      const items = grouped[catKey];
      if(!items || items.length === 0) return;
      const section = document.createElement("div");
      section.className = "conn-section";
      section.setAttribute("data-cat", catKey);
      const lbl = document.createElement("div");
      lbl.style.cssText = "font-family:var(--mono);font-size:10px;color:var(--text3);letter-spacing:.5px;padding:8px 0 4px;text-transform:uppercase";
      lbl.textContent = cats[catKey];
      section.appendChild(lbl);
      items.forEach(c=>{
        const el = document.createElement("div");
        el.className = "conn-item";
        el.setAttribute("data-name", c.name.toLowerCase());
        el.innerHTML = `
          <div class="conn-item-left">
            <div class="conn-icon" style="font-size:${c.icon==='▲'||c.icon==='G'||c.icon==='🪟'?'13px':'18px'}">${CONN_ICONS[c.id]||"🔌"}</div>
            <div>
              <div class="conn-name">${c.name}</div>
              <div class="conn-env">${c.connected?"✓ connected":(c.env||"always on")}</div>
            </div>
          </div>
          <div style="display:flex;gap:5px;align-items:center">
            <button class="conn-info-btn" onclick="connSetup('${c.id}')">setup</button>
            <button class="conn-toggle${c.connected?" on":""}" onclick="connSetup('${c.id}')" title="${c.connected?"Connected":"Click to setup"}"></button>
          </div>`;
        section.appendChild(el);
      });
      list.appendChild(section);
    });

    const active = d.connectors.filter(c=>c.connected).length;
    const summary = document.createElement("div");
    summary.style.cssText = "font-family:var(--mono);font-size:10px;color:var(--text3);margin-top:12px;text-align:center;padding-bottom:8px";
    summary.textContent = `${active} of ${d.total} connected`;
    list.appendChild(summary);
  }catch(e){
    list.innerHTML = `<div style="font-size:12px;color:var(--red);padding:8px">Could not load — ${e.message}</div>`;
  }
}

function connFilter(val){
  const v = val.toLowerCase();
  document.querySelectorAll(".conn-item").forEach(el=>{
    const name = el.getAttribute("data-name")||"";
    el.style.display = name.includes(v) ? "" : "none";
  });
  document.querySelectorAll(".conn-section").forEach(sec=>{
    const visible = [...sec.querySelectorAll(".conn-item")].some(el=>el.style.display!=="none");
    sec.style.display = visible ? "" : "none";
  });
}

function connSetup(id){
  const instructions = CONN_SETUP[id] || "Check the documentation for setup instructions.";
  // Show setup instructions in a toast-style popup
  const existing = document.getElementById("connSetupBox");
  if(existing) existing.remove();
  const box = document.createElement("div");
  box.id = "connSetupBox";
  box.style.cssText = `
    position:fixed;bottom:80px;right:296px;width:260px;
    background:#111;border:1px solid var(--border2);border-radius:10px;
    padding:12px 14px;z-index:9000;font-size:12px;line-height:1.6;
    box-shadow:0 8px 30px rgba(0,0,0,.5);
  `;
  box.innerHTML = `
    <div style="font-weight:600;color:var(--text);margin-bottom:6px;display:flex;justify-content:space-between">
      ${CONN_ICONS[id]} Setup
      <button onclick="document.getElementById('connSetupBox').remove()" style="background:none;border:none;color:var(--text3);cursor:pointer;font-size:14px">✕</button>
    </div>
    <div style="color:var(--text2);white-space:pre-wrap">${instructions}</div>`;
  document.body.appendChild(box);
  setTimeout(()=>box.remove(), 15000);
}


// ══════════════════════════════════════════════
// SETTINGS
// ══════════════════════════════════════════════
const SETT_KEY = "wisdom_settings_v1";

function getSettings(){
  try{ return JSON.parse(localStorage.getItem(SETT_KEY)||"{}"); }catch{ return {}; }
}
function saveSetting(key, val){
  const s = getSettings(); s[key] = val;
  try{ localStorage.setItem(SETT_KEY, JSON.stringify(s)); }catch{}
}

function settOpen(){
  document.getElementById("settPanel").classList.add("open");
  document.getElementById("settOverlay").classList.add("open");
  settRefresh();
}
function settClose(){
  document.getElementById("settPanel").classList.remove("open");
  document.getElementById("settOverlay").classList.remove("open");
}

function settRefresh(){
  // Chat count
  const all = getAllChats();
  const count = Object.keys(all).length;
  const el = document.getElementById("chatCountText");
  if(el) el.textContent = count + " chat" + (count!==1?"s":"") + " saved locally";

  // Backend URL
  const bu = document.getElementById("backendUrl");
  if(bu) bu.textContent = API.replace("https://","").replace("http://","");

  // Agent status
  checkAgentStatus();

  // Load saved settings
  const s = getSettings();
  const applyToggle = (id, key, def=true) => {
    const el = document.getElementById(id);
    const val = s[key] !== undefined ? s[key] : def;
    if(el){ el.classList.toggle("on", val); }
  };
  applyToggle("toggleCinematic","cinematic",true);
  applyToggle("toggleCompact","compact",false);
  applyToggle("toggleThinking","thinking",true);
  applyToggle("toggleWebSearch","websearch",true);

  // Font size
  const fs = document.getElementById("selectFontSize");
  if(fs && s.fontSize) fs.value = s.fontSize;
}

function settToggle(btn, key){
  const isOn = btn.classList.toggle("on");
  saveSetting(key, isOn);
  applySettingLive(key, isOn);
}

function applySettingLive(key, val){
  if(key === "compact"){
    document.body.style.fontSize = val ? "13px" : "15px";
    document.querySelectorAll(".aibub").forEach(el=>el.style.fontSize=val?"12px":"14px");
  }
  if(key === "cinematic"){
    const welcome = document.querySelector(".welcome");
    if(welcome) welcome.style.display = val ? "" : "none";
  }
}

function settFontSize(val){
  document.documentElement.style.fontSize = val + "px";
  saveSetting("fontSize", val);
}

function setDomainFromSettings(val){
  domain = val;
  document.querySelectorAll(".dtab").forEach(b=>{
    b.classList.toggle("on", b.textContent.toLowerCase().startsWith(val));
  });
  saveSetting("defaultDomain", val);
}

function settToggleWake(btn){
  const isOn = btn.classList.toggle("on");
  saveSetting("wakeWord", isOn);
  if(isOn){ startWake(); showToast('Say "Hey Wisdom" to activate'); }
  else{ _wr&&_wr.stop(); _wa=false; _we=false; }
  // Sync main header wake button
  const wb = document.getElementById("wakeBtn");
  if(wb) wb.classList.toggle("on", isOn);
}

async function checkAgentStatus(){
  const badge = document.getElementById("agentStatusBadge");
  const text  = document.getElementById("agentStatusText");
  if(!badge||!text) return;
  try{
    const r = await fetch(`${API}/health`, {signal:AbortSignal.timeout(4000)});
    const d = await r.json();
    const agentConnected = d.agent_connected || false;
    badge.textContent = agentConnected ? "online" : "offline";
    badge.style.background = agentConnected ? "rgba(34,197,94,.1)" : "rgba(239,68,68,.1)";
    badge.style.color = agentConnected ? "var(--green)" : "var(--red)";
    badge.style.borderColor = agentConnected ? "rgba(34,197,94,.2)" : "rgba(239,68,68,.2)";
    text.textContent = agentConnected ? "Connected and ready" : "Not running — see setup guide";
  }catch{
    badge.textContent = "offline";
    text.textContent  = "Could not reach backend";
  }
}

function settShowAgentGuide(){
  settClose();
  // Show guide in a toast-like overlay
  const box = document.createElement("div");
  box.style.cssText = "position:fixed;inset:0;background:rgba(0,0,0,.8);z-index:9999;display:flex;align-items:center;justify-content:center;padding:20px";
  box.innerHTML = `
    <div style="background:#111;border:1px solid var(--border2);border-radius:14px;padding:24px;max-width:400px;width:100%;max-height:80vh;overflow-y:auto">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:16px">
        <div style="font-size:15px;font-weight:600;color:var(--text)">Jarvis Agent Setup</div>
        <button onclick="this.closest('div[style*=fixed]').remove()" style="background:none;border:none;color:var(--text3);font-size:20px;cursor:pointer">✕</button>
      </div>
      <div style="font-size:13px;color:var(--text2);line-height:1.8">
        <b style="color:var(--text)">Step 1</b> — Install on your laptop:<br>
        <code style="background:var(--surface2);padding:2px 6px;border-radius:4px;font-size:11px">pip install fastapi uvicorn pyautogui pillow pyngrok psutil pyperclip</code><br><br>
        <b style="color:var(--text)">Step 2</b> — Create <code>.env</code> next to wisdom_agent.py:<br>
        <code style="background:var(--surface2);padding:2px 6px;border-radius:4px;font-size:11px">WISDOM_AGENT_SECRET=mysecret123<br>NGROK_TOKEN=your_ngrok_token<br>RENDER_API_KEY=your_render_key<br>RENDER_SERVICE_ID=srv-xxxxxxx</code><br><br>
        <b style="color:var(--text)">Step 3</b> — Run:<br>
        <code style="background:var(--surface2);padding:2px 6px;border-radius:4px;font-size:11px">python wisdom_agent.py</code><br><br>
        It auto-updates Render — no manual URL copying needed.
      </div>
    </div>`;
  document.body.appendChild(box);
  box.addEventListener("click", e=>{ if(e.target===box) box.remove(); });
}

function pwaInstallFromSettings(){
  if(_pwaPrompt){
    _pwaPrompt.prompt();
  } else {
    showToast("Open in Chrome → menu → Add to Home Screen");
  }
}

function settClearAllData(){
  if(!confirm("This will delete all chats, settings, and history. Are you sure?")) return;
  localStorage.clear();
  location.reload();
}

// Apply saved settings on load
(function(){
  const s = getSettings();
  if(s.fontSize) document.documentElement.style.fontSize = s.fontSize + "px";
  if(s.compact)  document.body.style.fontSize = "13px";
  if(s.defaultDomain && s.defaultDomain !== "general"){
    domain = s.defaultDomain;
  }
})();


// ── Plus Menu (like Claude) ──────────────────────────────────
let _plusOpen = false;
function togglePlusMenu(){
  _plusOpen = !_plusOpen;
  const menu = document.getElementById("plusMenu");
  const btn  = document.getElementById("plusBtn");
  if(menu) menu.style.display = _plusOpen ? "block" : "none";
  if(_plusOpen && btn && menu){
    const r = btn.getBoundingClientRect();
    const menuW = 210;
    let left = r.left;
    // Keep menu on screen
    if(left + menuW > window.innerWidth - 8) left = window.innerWidth - menuW - 8;
    if(left < 8) left = 8;
    menu.style.left   = left + "px";
    menu.style.bottom = (window.innerHeight - r.top + 8) + "px";
    menu.style.top    = "auto";
    setTimeout(()=>document.addEventListener("click", closePlusOnOutside, {once:true}), 10);
  }
}
function closePlusOnOutside(e){
  const menu = document.getElementById("plusMenu");
  const btn  = document.getElementById("plusBtn");
  if(menu && !menu.contains(e.target) && e.target !== btn){
    menu.style.display = "none"; _plusOpen = false;
  }
}
function plusMenuCamera(){ document.getElementById("cameraInput").click(); closePlus(); }
function plusMenuPhotos(){ document.getElementById("imgInput").click(); closePlus(); }
function plusMenuFiles() { document.getElementById("fileInput").click(); closePlus(); }
function plusMenuConnectors(){ closePlus(); connOpen(); }
function closePlus(){ const m=document.getElementById("plusMenu"); if(m)m.style.display="none"; _plusOpen=false; }

</script>

<!-- ══════════════════════════════════════════
     JARVIS FLOATING OVERLAY
══════════════════════════════════════════ -->

<!-- Orb (collapsed) -->
<div class="jarvis-orb" id="jOrb" onclick="jToggle()" title="Wisdom — click or say Hey Wisdom">
  <svg viewBox="0 0 24 24" fill="none" stroke="rgba(167,139,250,.9)" stroke-width="1.8">
    <path d="M3 6L6 18L12 9L18 18L21 6" stroke-linecap="round" stroke-linejoin="round"/>
    <circle cx="12" cy="9" r="1.5" fill="rgba(167,139,250,.9)" stroke="none"/>
  </svg>
</div>

<!-- Panel (expanded) -->
<div class="jarvis-panel" id="jPanel">
  <div class="jp-drag" id="jDrag"></div>

  <div class="jp-hdr">
    <div class="jp-logo">
      <div class="jp-logo-mark">
        <svg viewBox="0 0 20 20" fill="none" stroke="rgba(167,139,250,.8)" stroke-width="1.8">
          <path d="M3 5L6 15L10 8L14 15L17 5" stroke-linecap="round" stroke-linejoin="round"/>
        </svg>
      </div>
      <div>
        <div class="jp-title">Wisdom</div>
        <div class="jp-status" id="jStatus">ready</div>
      </div>
    </div>
    <div class="jp-controls">
      <button class="jp-mode-btn" onclick="jWakeToggle()" id="jWakeBtn">🎙 wake</button>
      <button class="jp-btn" onclick="window.open(window.location.href,'_blank')" title="Open full app">⤢</button>
      <button class="jp-btn close" onclick="jToggle()" title="Minimise">✕</button>
    </div>
  </div>

  <div class="jp-wake-bar" id="jWakeBar">
    <div class="jp-wake-dot"></div>
    Listening for "Hey Wisdom"...
  </div>

  <div class="jp-msgs" id="jMsgs">
    <div class="jp-msg-a" style="color:var(--text3);font-size:12px;font-family:var(--mono)">
      Ask anything or give a task.<br/>
      <span style="opacity:.5">Voice · text · files all work here.</span>
    </div>
  </div>

  <div class="jp-inp-row">
    <textarea class="jp-inp" id="jInp" placeholder="Ask or command..." rows="1"
      onkeydown="jKey(event)" oninput="jResize(this)"></textarea>
    <button class="jp-voice" id="jVoiceBtn" onclick="jToggleVoice()" title="Voice">
      <svg viewBox="0 0 24 24" stroke="currentColor" fill="none" stroke-width="2">
        <path d="M12 1a3 3 0 0 0-3 3v8a3 3 0 0 0 6 0V4a3 3 0 0 0-3-3z"/>
        <path d="M19 10v2a7 7 0 0 1-14 0v-2M12 19v4M8 23h8"/>
      </svg>
    </button>
    <button class="jp-send" id="jSendBtn" onclick="jSend()">
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5">
        <path d="M12 19V5M5 12l7-7 7 7"/>
      </svg>
    </button>
  </div>

  <a class="jp-open-main" href="javascript:void(0)" onclick="jGoFull()">
    Open full Wisdom ↗
  </a>
</div>


<!-- SIDEBAR -->
<div class="sidebar-overlay" id="sbOverlay" onclick="sbClose()"></div>
<div class="sidebar" id="sidebar">
  <div class="sb-hdr">
    <span class="sb-title">Wisdom</span>
    <button class="sb-close" onclick="sbClose()">✕</button>
  </div>
  <button class="sb-new" onclick="newChat()">
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
      <path d="M12 5v14M5 12h14"/>
    </svg>
    New chat
  </button>
  <div class="sb-chats" id="sbChats">
    <div class="sb-section-lbl">RECENT</div>
    <div id="sbList"></div>
  </div>
</div>


<!-- PWA Install Banner -->
<div class="pwa-banner" id="pwaBanner">
  <div class="pwa-banner-icon">
    <svg viewBox="0 0 24 24" fill="none" stroke="rgba(167,139,250,.9)" stroke-width="1.8" width="20" height="20">
      <path d="M3 6L6 18L12 9L18 18L21 6" stroke-linecap="round" stroke-linejoin="round"/>
    </svg>
  </div>
  <div class="pwa-banner-text">
    <div class="pwa-banner-title">Install Wisdom</div>
    <div class="pwa-banner-sub">Add to home screen — works offline & stays in background</div>
  </div>
  <button class="pwa-install-btn" id="pwaInstallBtn">Install</button>
  <button class="pwa-dismiss" onclick="pwaDismiss()">✕</button>
</div>


<!-- Connectors Panel -->
<div class="sidebar-overlay" id="connOverlay" onclick="connClose()" style="z-index:8000"></div>
<div class="conn-panel" id="connPanel">
  <div class="conn-hdr">
    <span class="conn-title">Connectors</span>
    <button class="sb-close" onclick="connClose()">✕</button>
  </div>
  <div class="conn-body" id="connBody">
    <div style="font-size:12px;color:var(--text3);margin-bottom:12px;line-height:1.5">
      Connect services to let Wisdom access them. All free, no Google required.
    </div>
    <div id="connList">Loading...</div>
  </div>
</div>


<!-- Settings Panel -->
<div class="sidebar-overlay" id="settOverlay" onclick="settClose()" style="z-index:8001"></div>
<div class="settings-panel" id="settPanel">
  <div class="sett-hdr">
    <span class="sett-title">Settings</span>
    <button class="sb-close" onclick="settClose()">✕</button>
  </div>

  <!-- APPEARANCE -->
  <div class="sett-section">
    <div class="sett-section-lbl">Appearance</div>
    <div class="sett-row">
      <div class="sett-row-left">
        <div class="sett-row-name">Cinematic welcome</div>
        <div class="sett-row-desc">Dark atmospheric home screen</div>
      </div>
      <button class="sett-toggle on" id="toggleCinematic" onclick="settToggle(this,'cinematic')"></button>
    </div>
    <div class="sett-row">
      <div class="sett-row-left">
        <div class="sett-row-name">Compact mode</div>
        <div class="sett-row-desc">Smaller messages, more content</div>
      </div>
      <button class="sett-toggle" id="toggleCompact" onclick="settToggle(this,'compact')"></button>
    </div>
    <div class="sett-row">
      <div class="sett-row-left">
        <div class="sett-row-name">Font size</div>
      </div>
      <select class="sett-select" id="selectFontSize" onchange="settFontSize(this.value)">
        <option value="13">Small</option>
        <option value="15" selected>Default</option>
        <option value="17">Large</option>
      </select>
    </div>
  </div>

  <!-- AI BEHAVIOUR -->
  <div class="sett-section">
    <div class="sett-section-lbl">AI Behaviour</div>
    <div class="sett-row">
      <div class="sett-row-left">
        <div class="sett-row-name">Response domain</div>
        <div class="sett-row-desc">Default domain for responses</div>
      </div>
      <select class="sett-select" id="selectDomain" onchange="setDomainFromSettings(this.value)">
        <option value="general">General</option>
        <option value="coding">Code</option>
        <option value="science">Science</option>
        <option value="math">Math</option>
        <option value="writing">Writing</option>
      </select>
    </div>
    <div class="sett-row">
      <div class="sett-row-left">
        <div class="sett-row-name">Streaming thinking</div>
        <div class="sett-row-desc">Show step-by-step processing</div>
      </div>
      <button class="sett-toggle on" id="toggleThinking" onclick="settToggle(this,'thinking')"></button>
    </div>
    <div class="sett-row">
      <div class="sett-row-left">
        <div class="sett-row-name">Web search</div>
        <div class="sett-row-desc">Auto-search for current info</div>
      </div>
      <button class="sett-toggle on" id="toggleWebSearch" onclick="settToggle(this,'websearch')"></button>
    </div>
  </div>

  <!-- VOICE -->
  <div class="sett-section">
    <div class="sett-section-lbl">Voice</div>
    <div class="sett-row">
      <div class="sett-row-left">
        <div class="sett-row-name">Wake word</div>
        <div class="sett-row-desc">"Hey Wisdom" activation</div>
      </div>
      <button class="sett-toggle" id="toggleWakeSettings" onclick="settToggleWake(this)"></button>
    </div>
    <div class="sett-row">
      <div class="sett-row-left">
        <div class="sett-row-name">Voice language</div>
      </div>
      <select class="sett-select" id="selectVoiceLang">
        <option value="en-US">English</option>
        <option value="hi-IN">Hindi</option>
        <option value="en-IN">English (IN)</option>
      </select>
    </div>
  </div>

  <!-- JARVIS AGENT -->
  <div class="sett-section">
    <div class="sett-section-lbl">Jarvis Agent</div>
    <div class="sett-row">
      <div class="sett-row-left">
        <div class="sett-row-name">Agent status</div>
        <div class="sett-row-desc" id="agentStatusText">Checking...</div>
      </div>
      <span class="sett-badge" id="agentStatusBadge">—</span>
    </div>
    <div class="sett-row">
      <div class="sett-row-left">
        <div class="sett-row-name">Setup guide</div>
      </div>
      <a class="sett-link" href="javascript:void(0)" onclick="settShowAgentGuide()">View →</a>
    </div>
  </div>

  <!-- MEMORY -->
  <div class="sett-section">
    <div class="sett-section-lbl">Memory & Data</div>
    <div class="sett-row">
      <div class="sett-row-left">
        <div class="sett-row-name">Saved chats</div>
        <div class="sett-row-desc" id="chatCountText">Counting...</div>
      </div>
    </div>
    <div class="sett-row">
      <div class="sett-row-left">
        <div class="sett-row-name">Install as app</div>
        <div class="sett-row-desc">Add to home screen (PWA)</div>
      </div>
      <button class="sett-toggle" id="togglePWA" onclick="pwaInstallFromSettings()"></button>
    </div>
  </div>

  <!-- ABOUT -->
  <div class="sett-section">
    <div class="sett-section-lbl">About</div>
    <div class="sett-row">
      <div class="sett-row-left"><div class="sett-row-name">Version</div></div>
      <span style="font-family:var(--mono);font-size:11px;color:var(--text3)">2.0.0</span>
    </div>
    <div class="sett-row">
      <div class="sett-row-left"><div class="sett-row-name">Backend</div></div>
      <span style="font-family:var(--mono);font-size:11px;color:var(--text3)" id="backendUrl">Render</span>
    </div>
    <div class="sett-row">
      <div class="sett-row-left"><div class="sett-row-name">Connectors</div></div>
      <a class="sett-link" href="javascript:void(0)" onclick="settClose();connOpen()">Manage →</a>
    </div>
  </div>

  <!-- DANGER ZONE -->
  <div class="sett-danger">
    <div style="font-family:var(--mono);font-size:10px;color:var(--red);margin-bottom:8px;letter-spacing:.3px">DANGER ZONE</div>
    <button class="sett-danger-btn" onclick="clearHistory();settClose()">🗑 Clear all chat history</button>
    <button class="sett-danger-btn" onclick="settClearAllData()">⚠ Reset all settings & data</button>
  </div>

</div>

</body>
</html>
