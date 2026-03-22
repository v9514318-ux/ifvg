"""
SMC IFVG Signal Bot — Cloud Edition
Bot runs in background thread, Flask serves the mobile app.
Deploy to Railway: no config needed, just push to GitHub.
"""

import os
import json
import time
import logging
import threading
import requests
import pandas as pd
from datetime import datetime, timezone
from pathlib import Path
from flask import Flask, jsonify, render_template_string

# ─── CONFIG ──────────────────────────────────────────────────────────────────
SYMBOLS        = os.getenv("SYMBOLS", "BTCUSDT,ETHUSDT,SOLUSDT").split(",")
TIMEFRAME      = os.getenv("TIMEFRAME", "15m")
ENTRY_TF       = os.getenv("ENTRY_TF", "5m")
CANDLE_LIMIT   = 200
SCAN_INTERVAL  = int(os.getenv("SCAN_INTERVAL", "60"))
MAX_SIGNALS    = 100
PORT           = int(os.getenv("PORT", "5000"))
BINANCE_URL    = "https://api.binance.com/api/v3/klines"

MIN_FVG_SIZE_PCT  = 0.0015
VOLUME_MULTIPLIER = 1.3
ATR_MULTIPLIER    = 0.5
RSI_FILTER_BULL   = 45
RSI_FILTER_BEAR   = 55
EMA_TREND_PERIOD  = 50

logging.basicConfig(level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

# ─── IN-MEMORY SIGNAL STORE ──────────────────────────────────────────────────
# Railway has an ephemeral filesystem so we keep signals in memory
_signals = []
_signals_lock = threading.Lock()
_bot_status = {"last_scan": None, "scanning": False, "error": None}

def add_signal(signal):
    with _signals_lock:
        _signals.insert(0, signal)
        if len(_signals) > MAX_SIGNALS:
            _signals.pop()
    log.info(f"Signal: {signal['symbol']} {signal['direction'].upper()} score={signal['score']}/5")

def get_signals():
    with _signals_lock:
        return list(_signals)

# ─── BINANCE ─────────────────────────────────────────────────────────────────
def fetch_candles(symbol, interval, limit=200):
    resp = requests.get(BINANCE_URL,
        params={"symbol": symbol, "interval": interval, "limit": limit}, timeout=10)
    resp.raise_for_status()
    df = pd.DataFrame(resp.json(), columns=[
        "open_time","open","high","low","close","volume",
        "close_time","quote_vol","trades","taker_buy_base","taker_buy_quote","ignore"])
    for c in ["open","high","low","close","volume"]:
        df[c] = df[c].astype(float)
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df.set_index("open_time", inplace=True)
    return df

# ─── INDICATORS ──────────────────────────────────────────────────────────────
def calc_rsi(s, p=14):
    d = s.diff()
    return 100 - (100 / (1 + d.clip(lower=0).rolling(p).mean() / (-d.clip(upper=0)).rolling(p).mean()))

def calc_atr(df, p=14):
    h,l,pc = df["high"],df["low"],df["close"].shift(1)
    return pd.concat([h-l,(h-pc).abs(),(l-pc).abs()],axis=1).max(axis=1).rolling(p).mean()

def calc_ema(s, p=50):
    return s.ewm(span=p, adjust=False).mean()

# ─── SMC LOGIC ───────────────────────────────────────────────────────────────
def detect_swing_points(df, lb=5):
    highs, lows = [], []
    for i in range(lb, len(df)-lb):
        if df["high"].iloc[i] == df["high"].iloc[i-lb:i+lb+1].max(): highs.append(i)
        if df["low"].iloc[i]  == df["low"].iloc[i-lb:i+lb+1].min():  lows.append(i)
    return highs, lows

def detect_bos(df, sh, sl):
    if len(sh)<2 or len(sl)<2: return None
    lc = df["close"].iloc[-1]
    vol_ok = df["volume"].iloc[-1] >= df["volume"].iloc[-20:].mean() * VOLUME_MULTIPLIER
    if lc > df["high"].iloc[sh[-1]] and vol_ok: return "bullish"
    if lc < df["low"].iloc[sl[-1]]  and vol_ok: return "bearish"
    return None

def detect_fvgs(df, atr):
    fvgs = []
    for i in range(2, len(df)):
        c1,c2,c3 = df.iloc[i-2],df.iloc[i-1],df.iloc[i]
        av = atr.iloc[i]
        if c1["high"] < c3["low"]:
            t,b = c3["low"],c1["high"]; sp=(t-b)/c2["close"]
            if sp>=MIN_FVG_SIZE_PCT and (t-b)>=ATR_MULTIPLIER*av:
                fvgs.append({"type":"bullish","top":t,"bottom":b,"index":i,"size_pct":sp,"timestamp":df.index[i]})
        elif c1["low"] > c3["high"]:
            t,b = c1["low"],c3["high"]; sp=(t-b)/c2["close"]
            if sp>=MIN_FVG_SIZE_PCT and (t-b)>=ATR_MULTIPLIER*av:
                fvgs.append({"type":"bearish","top":t,"bottom":b,"index":i,"size_pct":sp,"timestamp":df.index[i]})
    return fvgs

def detect_ifvgs(df, fvgs):
    ifvgs=[]; lc=df["close"].iloc[-1]
    for f in fvgs:
        sub=df.iloc[f["index"]+1:]
        if not len(sub): continue
        if f["type"]=="bullish" and sub["close"].min()<f["bottom"]:
            ifvgs.append({**f,"type":"bearish_ifvg","price_nearby":f["bottom"]<=lc<=f["top"]*1.002})
        elif f["type"]=="bearish" and sub["close"].max()>f["top"]:
            ifvgs.append({**f,"type":"bullish_ifvg","price_nearby":f["bottom"]*0.998<=lc<=f["top"]})
    return ifvgs

def check_confirm(df, direction):
    last,prev=df.iloc[-1],df.iloc[-2]; tr=last["high"]-last["low"]
    if tr==0: return {"confirmed":False,"pattern":"None"}
    if direction=="bullish":
        eng=last["close"]>prev["open"] and last["open"]<prev["close"] and last["close"]>last["open"]
        lw=(last["open"]-last["low"]) if last["close"]>=last["open"] else (last["close"]-last["low"])
        rej=(lw/tr)>0.6 and last["close"]>last["open"]
        return {"confirmed":eng or rej,"pattern":"Bullish Engulfing" if eng else ("Hammer" if rej else "None")}
    eng=last["close"]<prev["open"] and last["open"]>prev["close"] and last["close"]<last["open"]
    uw=(last["high"]-last["open"]) if last["close"]<=last["open"] else (last["high"]-last["close"])
    rej=(uw/tr)>0.6 and last["close"]<last["open"]
    return {"confirmed":eng or rej,"pattern":"Bearish Engulfing" if eng else ("Shooting Star" if rej else "None")}

def calc_levels(ifvg, direction, atr_val):
    if direction=="bullish":
        e=ifvg["bottom"]+(ifvg["top"]-ifvg["bottom"])*0.3; s=ifvg["bottom"]-atr_val*0.5
        t1=e+(e-s)*1.5; t2=e+(e-s)*3.0
    else:
        e=ifvg["top"]-(ifvg["top"]-ifvg["bottom"])*0.3; s=ifvg["top"]+atr_val*0.5
        t1=e-(s-e)*1.5; t2=e-(s-e)*3.0
    rr=round(abs(t1-e)/abs(e-s),2) if abs(e-s)>0 else 0
    return {"entry":round(e,4),"stop_loss":round(s,4),"tp1":round(t1,4),"tp2":round(t2,4),"rr":rr}

def score_setup(bos,ifvg,rsi,ema_trend,confirm,direction):
    s=0
    if bos and direction[:7] in bos:                    s+=1
    if confirm["confirmed"]:                             s+=1
    if direction=="bullish" and rsi>RSI_FILTER_BULL:    s+=1
    if direction=="bearish" and rsi<RSI_FILTER_BEAR:    s+=1
    if ema_trend==direction:                             s+=1
    if ifvg["size_pct"]>MIN_FVG_SIZE_PCT*2:             s+=1
    return min(s,5)

# ─── BOT LOOP ────────────────────────────────────────────────────────────────
already_signaled = {}

def scan_symbol(symbol):
    try:
        df=fetch_candles(symbol,TIMEFRAME,CANDLE_LIMIT)
        atr=calc_atr(df); rsi=calc_rsi(df["close"]).iloc[-1]
        ema=calc_ema(df["close"],EMA_TREND_PERIOD)
        ema_trend="bullish" if df["close"].iloc[-1]>ema.iloc[-1] else "bearish"
        price=round(df["close"].iloc[-1],4)
        sh,sl=detect_swing_points(df)
        bos=detect_bos(df,sh,sl)
        fvgs=detect_fvgs(df,atr)
        ifvgs=detect_ifvgs(df,fvgs)
        for ifvg in ifvgs:
            if not ifvg["price_nearby"]: continue
            direction="bullish" if ifvg["type"]=="bullish_ifvg" else "bearish"
            if direction=="bullish" and rsi<RSI_FILTER_BULL: continue
            if direction=="bearish" and rsi>RSI_FILTER_BEAR: continue
            if ema_trend!=direction: continue
            edf=fetch_candles(symbol,ENTRY_TF,50)
            confirm=check_confirm(edf,direction)
            if not confirm["confirmed"]: continue
            levels=calc_levels(ifvg,direction,atr.iloc[-1])
            score=score_setup(bos,ifvg,rsi,ema_trend,confirm,direction)
            if score<3: continue
            key=f"{symbol}_{direction}"
            if time.time()-already_signaled.get(key,0)<4*3600: continue
            add_signal({
                "id":int(time.time()*1000),
                "timestamp":datetime.now(timezone.utc).isoformat(),
                "symbol":symbol,"direction":direction,"timeframe":TIMEFRAME,
                "price":price,"entry":levels["entry"],"stop_loss":levels["stop_loss"],
                "tp1":levels["tp1"],"tp2":levels["tp2"],"rr":levels["rr"],
                "ifvg_top":round(ifvg["top"],4),"ifvg_bottom":round(ifvg["bottom"],4),
                "fvg_size":round(ifvg["size_pct"]*100,3),
                "confirmation":confirm["pattern"],"rsi":round(rsi,1),
                "score":score,"status":"active"
            })
            already_signaled[key]=time.time()
    except Exception as e:
        log.error(f"Error scanning {symbol}: {e}")

def bot_loop():
    log.info("Bot started.")
    while True:
        _bot_status["scanning"] = True
        for symbol in SYMBOLS:
            scan_symbol(symbol)
            time.sleep(2)
        _bot_status["scanning"] = False
        _bot_status["last_scan"] = datetime.now(timezone.utc).isoformat()
        log.info(f"Scan done. Sleeping {SCAN_INTERVAL}s...")
        time.sleep(SCAN_INTERVAL)

# ─── FLASK APP ───────────────────────────────────────────────────────────────
app = Flask(__name__)

HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
<meta name="theme-color" content="#0a0a0f">
<title>IFVG Signals</title>
<link href="https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Syne:wght@400;600;700&display=swap" rel="stylesheet">
<style>
:root{--bg:#0a0a0f;--surface:#12121a;--surface2:#1a1a26;--border:rgba(255,255,255,0.07);--text:#f0eff5;--muted:#6b6a80;--long:#00e5a0;--long-dim:rgba(0,229,160,0.1);--short:#ff4d6a;--short-dim:rgba(255,77,106,0.1);--gold:#f5c542;--accent:#7c6af7;}
*{box-sizing:border-box;margin:0;padding:0;-webkit-tap-highlight-color:transparent;}
body{background:var(--bg);color:var(--text);font-family:'Syne',sans-serif;min-height:100dvh;padding-bottom:env(safe-area-inset-bottom);}
header{position:sticky;top:0;z-index:100;background:rgba(10,10,15,0.9);backdrop-filter:blur(20px);padding:16px 20px 14px;border-bottom:1px solid var(--border);display:flex;align-items:center;justify-content:space-between;}
.logo{font-size:17px;font-weight:700;letter-spacing:-0.3px;}
.logo span{color:var(--accent);}
.status-dot{width:8px;height:8px;border-radius:50%;background:var(--long);box-shadow:0 0 8px var(--long);animation:pulse 2s infinite;}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:.4}}
.header-right{display:flex;align-items:center;gap:10px;}
.scan-time{font-family:'DM Mono',monospace;font-size:11px;color:var(--muted);}
.stats{display:grid;grid-template-columns:repeat(3,1fr);gap:1px;background:var(--border);border-bottom:1px solid var(--border);}
.stat{background:var(--surface);padding:12px 16px;}
.stat-label{font-size:10px;color:var(--muted);letter-spacing:.05em;text-transform:uppercase;margin-bottom:3px;}
.stat-val{font-size:20px;font-weight:700;}
.green{color:var(--long);}.red{color:var(--short);}.gold{color:var(--gold);}
.filters{display:flex;gap:8px;padding:14px 16px 10px;overflow-x:auto;scrollbar-width:none;}
.filters::-webkit-scrollbar{display:none;}
.filter-btn{flex-shrink:0;padding:6px 14px;border-radius:20px;font-size:13px;font-weight:600;border:1px solid var(--border);background:transparent;color:var(--muted);cursor:pointer;font-family:'Syne',sans-serif;}
.filter-btn.active{background:var(--accent);border-color:var(--accent);color:#fff;}
.feed{padding:0 12px 24px;display:flex;flex-direction:column;gap:10px;}
.card{background:var(--surface);border:1px solid var(--border);border-radius:16px;overflow:hidden;animation:slideIn .25s ease;}
@keyframes slideIn{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:none}}
.card-top{display:flex;align-items:center;padding:14px 16px 10px;gap:10px;}
.dir-pill{font-size:11px;font-weight:700;padding:4px 10px;border-radius:8px;letter-spacing:.04em;}
.dir-pill.long{background:var(--long-dim);color:var(--long);}
.dir-pill.short{background:var(--short-dim);color:var(--short);}
.card-pair{font-size:17px;font-weight:700;letter-spacing:-.3px;}
.card-time{font-family:'DM Mono',monospace;font-size:11px;color:var(--muted);margin-left:auto;}
.card-levels{display:grid;grid-template-columns:1fr 1fr;gap:1px;background:var(--border);margin:0 0 1px;}
.level{background:var(--surface2);padding:10px 16px;}
.level-label{font-size:10px;color:var(--muted);text-transform:uppercase;letter-spacing:.05em;margin-bottom:3px;}
.level-val{font-family:'DM Mono',monospace;font-size:14px;font-weight:500;}
.level-val.entry{color:var(--text);}.level-val.sl{color:var(--short);}.level-val.tp{color:var(--long);}
.card-footer{padding:10px 16px;display:flex;align-items:center;gap:8px;flex-wrap:wrap;}
.chip{font-size:11px;color:var(--muted);background:var(--surface2);border-radius:6px;padding:3px 8px;font-family:'DM Mono',monospace;}
.score-row{display:flex;gap:2px;margin-left:auto;}
.star{font-size:13px;}.star.on{color:var(--gold);}.star.off{color:var(--border);}
.status-bar{height:3px;}
.status-bar.active{background:var(--accent);}
.status-bar.tp1_hit{background:var(--long);}
.status-bar.tp2_hit{background:#00b4d8;}
.status-bar.sl_hit{background:var(--short);}
.new-badge{font-size:10px;font-weight:700;background:var(--short);color:#fff;padding:2px 7px;border-radius:6px;animation:blink 1s ease 3;}
@keyframes blink{0%,100%{opacity:1}50%{opacity:.3}}
.empty{text-align:center;padding:60px 32px;color:var(--muted);font-size:15px;line-height:1.6;}
.empty-icon{font-size:40px;margin-bottom:14px;}
.spin{width:18px;height:18px;border-radius:50%;border:2px solid var(--border);border-top-color:var(--accent);animation:spin 1s linear infinite;display:none;}
@keyframes spin{to{transform:rotate(360deg)}}
.loading .spin{display:block;}.loading .status-dot{display:none;}
</style>
</head>
<body>
<header>
  <div class="logo">IFVG <span>SMC</span></div>
  <div class="header-right">
    <span class="scan-time" id="scan-time">scanning...</span>
    <div class="spin" id="spin"></div>
    <div class="status-dot" id="dot"></div>
  </div>
</header>

<div class="stats">
  <div class="stat"><div class="stat-label">Signals</div><div class="stat-val" id="s-total">—</div></div>
  <div class="stat"><div class="stat-label">Long</div><div class="stat-val green" id="s-long">—</div></div>
  <div class="stat"><div class="stat-label">Short</div><div class="stat-val red" id="s-short">—</div></div>
</div>

<div class="filters">
  <button class="filter-btn active" data-f="all">All</button>
  <button class="filter-btn" data-f="bullish">Long</button>
  <button class="filter-btn" data-f="bearish">Short</button>
  <button class="filter-btn" data-f="BTCUSDT">BTC</button>
  <button class="filter-btn" data-f="ETHUSDT">ETH</button>
  <button class="filter-btn" data-f="SOLUSDT">SOL</button>
</div>

<div class="feed" id="feed"></div>

<script>
let all=[], activeF='all', lastCount=0, isNew=false;

const ping=()=>{try{const c=new(window.AudioContext||window.webkitAudioContext)(),o=c.createOscillator(),g=c.createGain();o.connect(g);g.connect(c.destination);o.frequency.setValueAtTime(880,c.currentTime);o.frequency.exponentialRampToValueAtTime(660,c.currentTime+.15);g.gain.setValueAtTime(.25,c.currentTime);g.gain.exponentialRampToValueAtTime(.001,c.currentTime+.3);o.start();o.stop(c.currentTime+.3);}catch(e){}};

const fmtTime=iso=>{const d=new Date(iso);return d.toLocaleTimeString([],{hour:'2-digit',minute:'2-digit'});};
const fmtP=n=>n>=1000?n.toLocaleString('en',{minimumFractionDigits:1,maximumFractionDigits:1}):n.toFixed(4);
const stars=n=>Array.from({length:5},(_,i)=>`<span class="star ${i<n?'on':'off'}">★</span>`).join('');

function card(s,isNew){
  const l=s.direction==='bullish';
  return `<div class="card">
    <div class="status-bar ${s.status}"></div>
    <div class="card-top">
      <span class="dir-pill ${l?'long':'short'}">${l?'LONG':'SHORT'}</span>
      <span class="card-pair">${s.symbol.replace('USDT','')}<span style="font-size:12px;color:var(--muted);font-weight:400">/USDT</span></span>
      ${isNew?'<span class="new-badge">NEW</span>':''}
      <span class="card-time">${fmtTime(s.timestamp)}</span>
    </div>
    <div class="card-levels">
      <div class="level"><div class="level-label">Entry</div><div class="level-val entry">$${fmtP(s.entry)}</div></div>
      <div class="level"><div class="level-label">Stop Loss</div><div class="level-val sl">$${fmtP(s.stop_loss)}</div></div>
      <div class="level"><div class="level-label">TP1 · 1.5R</div><div class="level-val tp">$${fmtP(s.tp1)}</div></div>
      <div class="level"><div class="level-label">TP2 · 3R</div><div class="level-val tp" style="opacity:.7">$${fmtP(s.tp2)}</div></div>
    </div>
    <div class="card-footer">
      <span class="chip">RSI ${s.rsi}</span>
      <span class="chip">${s.confirmation}</span>
      <span class="chip">FVG ${s.fvg_size}%</span>
      <div class="score-row">${stars(s.score)}</div>
    </div>
  </div>`;
}

function render(){
  const feed=document.getElementById('feed');
  const list=activeF==='all'?all:all.filter(s=>s.direction===activeF||s.symbol===activeF);
  if(!list.length){feed.innerHTML='<div class="empty"><div class="empty-icon">◎</div>No signals yet.<br>Bot scans every 60s.</div>';return;}
  feed.innerHTML=list.map((s,i)=>card(s,i===0&&isNew)).join('');
}

async function poll(){
  document.querySelector('header').classList.add('loading');
  try{
    const r=await fetch('/api/signals');
    const data=await r.json();
    isNew=data.length>lastCount&&lastCount>0;
    if(isNew) ping();
    lastCount=data.length; all=data;
    render();
    document.getElementById('s-total').textContent=all.length;
    document.getElementById('s-long').textContent=all.filter(s=>s.direction==='bullish').length;
    document.getElementById('s-short').textContent=all.filter(s=>s.direction==='bearish').length;
    document.getElementById('scan-time').textContent=new Date().toLocaleTimeString([],{hour:'2-digit',minute:'2-digit'});
  }catch(e){document.getElementById('scan-time').textContent='error';}
  finally{document.querySelector('header').classList.remove('loading');}
}

document.querySelectorAll('.filter-btn').forEach(b=>{
  b.addEventListener('click',()=>{
    document.querySelectorAll('.filter-btn').forEach(x=>x.classList.remove('active'));
    b.classList.add('active'); activeF=b.dataset.f; render();
  });
});

poll(); setInterval(poll,30000);
</script>
</body>
</html>"""

@app.route("/")
def index():
    return render_template_string(HTML)

@app.route("/api/signals")
def api_signals():
    return jsonify(get_signals())

@app.route("/api/status")
def api_status():
    return jsonify({**_bot_status, "symbols": SYMBOLS,
                    "timeframe": TIMEFRAME, "signal_count": len(get_signals())})

# ─── STARTUP ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    t = threading.Thread(target=bot_loop, daemon=True)
    t.start()
    log.info(f"App running on port {PORT}")
    app.run(host="0.0.0.0", port=PORT)
