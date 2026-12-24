"""Provider-level health checks shared by the browser UI and Termux."""
from __future__ import annotations
import threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any
from app import config
from app.mcp.universal_source import UniversalSource

_LOCK = threading.RLock()
_SOURCE_SPECS = [
    ("stock","pexels","Pexels","curl_cffi HTML","forest"),
    ("stock","pixabay","Pixabay","curl_cffi HTML","forest"),
    ("stock","mixkit","Mixkit","licensed HTML catalogue","elevator"),
    ("stock","coverr","Coverr","HTML + embedded JSON","elevator"),
    ("stock","vidsplay","Vidsplay","WordPress + Vimeo","forest"),
    ("stock","nasa","NASA Images","NASA REST API","Earth from space"),
    ("stock","wikimedia","Wikimedia Commons","MediaWiki API","forest video"),
    ("stock","archive","Internet Archive","Advanced Search + metadata","nature documentary"),
    ("sfx","freesound","Freesound","licensed HTML catalogue","whoosh"),
    ("sfx","mixkit","Mixkit","SFX HTML + download modal","whoosh"),
    ("sfx","youtube","YouTube","yt-dlp ytsearch","door creak sound effect"),
    ("sfx","soundcloud","SoundCloud","yt-dlp scsearch","door creak sound effect"),
    ("sfx","zapsplat","ZapSplat","WordPress media index","whoosh"),
    ("sfx","archive","Internet Archive","CC audio metadata","title:(whoosh)"),
    ("music","mixkit","Mixkit","licensed MusicRecording catalogue","dark ambient"),
    ("music","youtube","YouTube","yt-dlp ytsearch","dark ambient instrumental no vocals"),
    ("music","soundcloud","SoundCloud","yt-dlp scsearch","dark ambient instrumental"),
    ("music","archive","Internet Archive","CC audio metadata","title:(ambient)"),
]

# Extra yt-dlp search extractors present in this installed build but removed
# from production fallback after direct live tests. Keep them visible so the
# source panel documents the entire tested provider surface.
_DISABLED_SOURCE_SPECS = [
    ("sfx","bilibili","Bilibili Search","yt-dlp bilisearch",
     "sound effect footsteps","only titleless rows for Chinese query; no usable English SFX results"),
    ("sfx","yahoo_video","Yahoo Video Search","yt-dlp yvsearch",
     "sound effects","zero candidates across sound effects and footsteps queries"),
    ("sfx","niconico","Niconico Search","yt-dlp nicosearch",
     "効果音","zero candidates for native-language SFX query"),
    ("sfx","niconico_date","Niconico Date Search","yt-dlp nicosearchdate",
     "効果音","zero candidates for native-language SFX query"),
    ("sfx","prx_series","PRX Series Search","yt-dlp prxseries",
     "sound effects","zero candidates; podcast-series catalogue, not a short-effects provider"),
    ("sfx","prx_stories","PRX Stories Search","yt-dlp prxstories",
     "sound effects","zero candidates; podcast-story catalogue, not a short-effects provider"),
    ("sfx","google_video","Google Video Search","yt-dlp gvsearch",
     "sound effect footsteps","disabled after repeated provider timeouts"),
    ("sfx","rokfin","Rokfin Search","yt-dlp rkfnsearch",
     "sound effect footsteps","disabled after repeated six-second provider timeouts"),
]

def _source_map(engine):
    return {
        ("stock","pexels"): lambda q: engine._pexels(q,5),
        ("stock","pixabay"): lambda q: engine._pixabay(q,5),
        ("stock","mixkit"): lambda q: engine._mixkit_video_html(q,5),
        ("stock","coverr"): lambda q: engine._coverr_video_html(q,5),
        ("stock","vidsplay"): lambda q: engine._vidsplay_video_html(q,2),
        ("stock","nasa"): lambda q: engine._nasa(q,5),
        ("stock","wikimedia"): lambda q: engine._wikimedia(q,5),
        ("stock","archive"): lambda q: engine._archive(q,3),
        ("sfx","freesound"): lambda q: engine._freesound_html(q,5),
        ("sfx","mixkit"): lambda q: engine._mixkit_sfx_html(q,5),
        ("sfx","youtube"): lambda q: engine._ytdlp_search("ytsearch",q,"sfx",5),
        ("sfx","soundcloud"): lambda q: engine._ytdlp_search("scsearch",q,"sfx",5),
        ("sfx","zapsplat"): lambda q: engine._zapsplat_sfx(q,5),
        ("sfx","archive"): lambda q: engine._archive_sfx(q,2),
        ("music","mixkit"): lambda q: engine._mixkit_music_html(q,5),
        ("music","youtube"): lambda q: engine._ytdlp_search("ytsearch",q,"music",5),
        ("music","soundcloud"): lambda q: engine._ytdlp_search("scsearch",q,"music",5),
        ("music","archive"): lambda q: engine._archive_music_html(q,3),
    }

def _failure_status(message):
    raw=str(message or "").casefold()
    if any(x in raw for x in ("429","403","401","captcha","cloudflare","challenge","provider cooldown","rate limit")):
        return "blocked"
    if any(x in raw for x in ("timed out","timeout","network","fetch failed","connection","dns","parser drift","http error")):
        return "broken"
    return "degraded"

def _probe(engine, fn, spec):
    category,sid,name,transport,query=spec
    started=time.monotonic(); tested_at=time.time()
    try:
        hits=fn(query) or []
        valid=[h for h in hits if getattr(h,"url",None) and getattr(h,"title",None) and getattr(h,"source",None)]
        elapsed=round((time.monotonic()-started)*1000)
        status="working" if valid else "degraded"
        if valid:
            message=f"{len(valid)} real candidates returned"
        elif sid == "archive":
            message="no reusable Creative Commons files for this query; licence filter correctly rejected unverified items"
        else:
            message="route ran, but the standard test query returned no eligible candidates"
        return {"id":sid,"name":name,"category":category,"transport":transport,
                "status":status,"message":message,"tested_at":tested_at,
                "elapsed_ms":elapsed,"candidates":len(valid),"query":query,"enabled":True}
    except Exception as exc:
        elapsed=round((time.monotonic()-started)*1000)
        message=f"{type(exc).__name__}: {str(exc)[:180]}"
        return {"id":sid,"name":name,"category":category,"transport":transport,
                "status":_failure_status(message),"message":message,
                "tested_at":tested_at,"elapsed_ms":elapsed,"candidates":0,
                "query":query,"enabled":True}

def _save(rows):
    with _LOCK:
        cfg=config.load()
        saved=cfg.setdefault("source_health",{})
        for row in rows:
            saved.setdefault(row["category"],{})[row["id"]]={
                k:row[k] for k in ("status","message","tested_at","elapsed_ms","candidates","query","transport")}
        config.save(cfg)

def run_checks(category=None, workers=3):
    if category and category not in ("stock","sfx","music"):
        raise ValueError("category must be stock, sfx, or music")
    engine=UniversalSource(timeout=8,workers=4,min_height=720)
    routes=_source_map(engine)
    specs=[s for s in _SOURCE_SPECS if category is None or s[0]==category]
    # Vidsplay has nested detail-page downloads; testing it alongside several
    # other sites can starve its signed Vimeo links on low-memory phones.
    # Run it after the other providers and retry the exact same known query
    # once before reporting no hits.
    deferred=[spec for spec in specs if spec[1]=="vidsplay" or
              (spec[0]=="sfx" and spec[1]=="soundcloud")]
    normal=[spec for spec in specs if spec not in deferred]
    rows=[]
    with ThreadPoolExecutor(max_workers=max(1,min(int(workers),3))) as pool:
        futures={pool.submit(_probe,engine,routes[(spec[0],spec[1])],spec):spec
                 for spec in normal}
        for future in as_completed(futures):
            spec=futures[future]
            try:
                rows.append(future.result())
            except Exception as exc:
                rows.append({"id":spec[1],"name":spec[2],"category":spec[0],
                    "transport":spec[3],"status":"broken",
                    "message":f"{type(exc).__name__}: {str(exc)[:180]}",
                    "tested_at":time.time(),"elapsed_ms":0,"candidates":0,
                    "query":spec[4],"enabled":True})
    for spec in deferred:
        row=_probe(engine,routes[(spec[0],spec[1])],spec)
        if row["status"]!="working":
            retry=_probe(engine,routes[(spec[0],spec[1])],spec)
            if retry["status"]=="working":
                retry["message"]="working on isolated retry: "+retry["message"]
                row=retry
            else:
                row["elapsed_ms"]+=retry["elapsed_ms"]
                row["tested_at"]=retry["tested_at"]
                row["message"]="two isolated attempts returned no downloadable candidates"
        rows.append(row)
    order={(c,sid):i for i,(c,sid,*_) in enumerate(_SOURCE_SPECS)}
    rows.sort(key=lambda r:order[(r["category"],r["id"])])
    _save(rows)
    return snapshot()

def snapshot() -> dict[str,Any]:
    saved=config.load().get("source_health") or {}
    categories={"stock":[],"sfx":[],"music":[]}
    for cat,sid,name,transport,query in _SOURCE_SPECS:
        d=(saved.get(cat) or {}).get(sid) or {}
        categories[cat].append({
            "id":sid,"name":name,"category":cat,"transport":d.get("transport",transport),
            "status":d.get("status","untested"),"message":d.get("message","not tested on this device yet"),
            "tested_at":d.get("tested_at",0),"elapsed_ms":d.get("elapsed_ms",0),
            "candidates":d.get("candidates",0),"query":d.get("query",query),"enabled":True})
    for cat,sid,name,transport,query,reason in _DISABLED_SOURCE_SPECS:
        categories[cat].append({
            "id":sid,"name":name,"category":cat,"transport":transport,
            "status":"disabled","message":reason,"tested_at":0,"elapsed_ms":0,
            "candidates":0,"query":query,"enabled":False})
    summary={}
    for cat,rows in categories.items():
        summary[cat]={"total":len(rows),
            "enabled":sum(bool(r.get("enabled",True)) for r in rows),
            "working":sum(r["status"]=="working" for r in rows),
            "degraded":sum(r["status"]=="degraded" for r in rows),
            "broken":sum(r["status"]=="broken" for r in rows),
            "blocked":sum(r["status"]=="blocked" for r in rows),
            "untested":sum(r["status"]=="untested" for r in rows),
            "disabled":sum(r["status"]=="disabled" for r in rows)}
    checked=max((r["tested_at"] for rows in categories.values() for r in rows),default=0)
    return {"sources":categories,"summary":summary,"checked_at":checked}
