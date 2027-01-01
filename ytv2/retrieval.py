from __future__ import annotations
import hashlib
import json
import logging
import re
import subprocess
import threading
import time
from difflib import SequenceMatcher
from concurrent.futures import ThreadPoolExecutor, as_completed

from app.mcp import healer
from app.mcp import rank as rankmod

from . import config, god_healer, media_apis

CACHE_TTL_S = 6 * 3600
CACHE_MAX = 2500
SEARCH_LIMIT = 18
PER_SOURCE = 8
VARIANT_LIMIT = 3
SFX_SEARCH_VERSION = "api-v1-sfx-provider-parallel"
MUSIC_SEARCH_VERSION = "api-v1-music-provider-parallel"
VIDEO_SEARCH_VERSION = "api-v2-visible-shot-core-provider-parallel"
SFX_QUERY_LIMIT = 32
SFX_INITIAL_WAVE = 2
SFX_WAVE_SIZES = (4, 4, 4, 4, 4, 4, 4, 4)
TOP_RANK = 16
RECOVERY_LIMIT = 1
logger = logging.getLogger("ytv2.retrieval")

_STOP = {
    "the","and","with","from","into","that","this","very","show","showing",
    "close","up","shot","scene","style","cinematic","slowly","person","people",
    "visual","sound","audio","footage","effect","music","dimly","lit","lighting",
    "interior","vintage","antique","slightly","delayed","locked","long","looking",
    "revealing","reveal","moment","moving","across","faint","subtle","previous",
    "owner","atmosphere","tense","stock","background","horror",
}

_KIND_SUFFIX = {
    "video": "stock footage",
    "sfx": "sound effect foley",
    "music": "instrumental background music",
    "ambience": "ambient room tone background sound",
}

_GENERIC_FALLBACK = {
    "video": "environment stock footage",
    "sfx": "isolated foley sound effect",
    "music": "dark ambient instrumental background",
    "ambience": "natural room ambience background sound",
}

_memory_cache: dict[str, tuple[float, list[dict]]] = {}
_query_health: dict[str, dict[str, float]] = {}
_query_health_loaded = False
_query_health_home: str | None = None
_cache_lock = threading.Lock()
_health_lock = threading.Lock()
_cache_loaded = False
_cache_home: str | None = None
def _cache_path():
    return config.HOME / "cache" / "retrieval_cache.json"


def _health_path():
    return config.HOME / "cache" / "retrieval_health.json"


def _load_query_health() -> None:
    global _query_health_loaded, _query_health_home
    path = str(_health_path())
    with _health_lock:
        if _query_health_loaded and _query_health_home == path:
            return
        _query_health.clear()
        _query_health_loaded, _query_health_home = True, path
        try:
            raw = json.loads(_health_path().read_text(encoding="utf-8"))
        except Exception:
            raw = {}
        for key, value in (raw or {}).items():
            if isinstance(value, dict):
                try:
                    _query_health[key] = {
                        "ok": float(value.get("ok", 0)),
                        "empty": float(value.get("empty", 0)),
                        "latency": float(value.get("latency", 0)),
                    }
                except (TypeError, ValueError):
                    continue


def _save_query_health() -> None:
    try:
        p = _health_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        rows = sorted(_query_health.items(), key=lambda x: x[1].get("ok", 0) + x[1].get("empty", 0), reverse=True)
        p.write_text(json.dumps(dict(rows[:1500]), ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass


def _load_cache() -> None:
    global _cache_loaded, _cache_home
    path = str(_cache_path())
    with _cache_lock:
        if _cache_loaded and _cache_home == path:
            return
        _memory_cache.clear()
        _cache_loaded, _cache_home = True, path
        try:
            raw = json.loads(_cache_path().read_text(encoding="utf-8"))
        except Exception:
            raw = {}
        now = time.time()
        for key, value in (raw or {}).items():
            try:
                ts, rows = value
                # Older builds persisted empty query misses for six hours. Those
                # negatives could suppress a fresh search after connectivity or
                # provider health recovered; only positive candidate pools are
                # safe to reuse across generations.
                if now - float(ts) < CACHE_TTL_S and isinstance(rows, list) and rows:
                    _memory_cache[key] = (float(ts), rows)
            except (TypeError, ValueError, json.JSONDecodeError) as exc:
                logger.debug("invalid retrieval cache entry ignored: %s", exc)
                continue


def _save_cache_locked() -> None:
    path = _cache_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = sorted(_memory_cache.items(), key=lambda x: x[1][0], reverse=True)
        rows = rows[:CACHE_MAX]
        path.write_text(json.dumps(dict(rows), ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass


def flush_cache() -> None:
    _load_cache()
    _load_query_health()
    with _cache_lock:
        _save_cache_locked()
    with _health_lock:
        _save_query_health()


def _cache_key(query: str, kind: str) -> str:
    normalized = " ".join(str(query or "").split()).lower()
    version = (MUSIC_SEARCH_VERSION if kind == "music" else
               SFX_SEARCH_VERSION if kind == "sfx" else
               VIDEO_SEARCH_VERSION if kind == "video" else "stable-v1")
    raw = f"{kind}|{version}|{normalized}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _health_key(query: str, kind: str) -> str:
    return _cache_key(query, kind)


def _note_query(query: str, kind: str, count: int, elapsed: float) -> None:
    _load_query_health()
    key = _health_key(query, kind)
    with _health_lock:
        rec = _query_health.setdefault(key, {"ok": 0.0, "empty": 0.0, "latency": 0.0})
        if count:
            rec["ok"] += 1.0
        else:
            rec["empty"] += 1.0
        rec["latency"] = (rec["latency"] * 0.8) + min(60.0, float(elapsed)) * 0.2


def _query_penalty(query: str, kind: str) -> float:
    _load_query_health()
    with _health_lock:
        rec = _query_health.get(_health_key(query, kind))
        if not rec:
            return 0.0
        empty = rec["empty"]
        ok = rec["ok"]
        penalty = min(5.0, empty * 1.2) if empty > ok else 0.0
        penalty += min(2.0, rec["latency"] / 10.0)
        return penalty


def _get_cached(query: str, kind: str) -> list[dict] | None:
    _load_cache()
    key = _cache_key(query, kind)
    with _cache_lock:
        hit = _memory_cache.get(key)
        if not hit:
            return None
        ts, rows = hit
        if time.time() - ts >= CACHE_TTL_S or not rows:
            _memory_cache.pop(key, None)
            return None
        repaired = []
        for row in rows:
            item = dict(row)
            if not item.get("url"):
                # A page URL is HTML, never a direct media download. Keep it
                # in page_url only so the downloader can resolve it properly.
                if item.get("direct_url"):
                    item["url"] = item["direct_url"]
                elif item.get("page_url"):
                    item["url"] = item["page_url"]
                    item["direct_url"] = ""
            if not item.get("direct_url") and item.get("url") and not item.get("page_url"):
                item["direct_url"] = item["url"]
            if not item.get("page_url") and item.get("url") and item.get("direct_url") == item.get("url"):
                item["page_url"] = item["url"]
            repaired.append(item)
        return repaired


def _put_cached(query: str, kind: str, rows: list[dict]) -> None:
    # Never persist a temporary network miss for the full 6h retrieval TTL.
    # Empty/time-out results must be retried on the next run when connectivity recovers.
    if not rows:
        return
    _load_cache()
    with _cache_lock:
        _memory_cache[_cache_key(query, kind)] = (time.time(), [dict(x) for x in rows])
        if len(_memory_cache) % 20 == 0:
            _save_cache_locked()


def _tokens(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", str(text or "").lower())
            if len(w) > 2 and w not in _STOP]


def _norm_title(text: str) -> str:
    return " ".join(_tokens(text))


_SFX_SYNONYMS = {
    "door": ("door", "doorway", "entrance", "hinge", "gate", "hatch"),
    "creak": ("creak", "creaks", "creaked", "creaking", "squeak", "squeaky", "groan", "straining", "strain", "bending", "flexing"),
    "knock": ("knock", "knocks", "knocked", "knocking", "rap", "rapping", "tap", "taps", "tapping"),
    "footsteps": ("footstep", "footsteps", "step", "steps", "walking", "walk", "shoe"),
    "phone": ("phone", "telephone", "mobile", "cellphone", "landline", "handset", "receiver",
              "rotary", "pickup", "pick up", "pick-up", "cradle", "telephone handset",
              "phone receiver", "telephone receiver", "rotary phone", "landline phone",
              "phone cradle", "telephone cradle"),
    "breath": ("breath", "breathing", "exhale", "inhale", "gasp", "panting", "heavy breathing",
               "rapid breathing", "strained breathing", "shallow breathing", "labored breathing"),
    "wind": ("wind", "gust", "whoosh", "air", "breeze", "window"),
    "stairs": ("stair", "stairs", "staircase", "step", "footstep"),
    "glass": ("glass", "window", "mirror", "shatter", "chime", "clink"),
    "heartbeat": ("heartbeat", "heart", "pulse", "thump", "pounding"),
    "clock": ("clock", "tick", "ticking", "watch", "time"),
    "light": ("light", "switch", "electric", "electrical", "flicker"),
    "static": ("static", "radio", "tv", "television", "interference", "noise", "hiss"),
    "rain": ("rain", "rainfall", "drizzle", "downpour", "storm"),
    "thunder": ("thunder", "rumble", "storm", "lightning"),
    "metal": ("metal", "clang", "clank", "steel", "iron"),
    "chain": ("chain", "chains", "rattle", "metal rattle"),
    "key": ("key", "lock", "unlock", "latch", "turning"),
    "water": ("water", "drip", "dripping", "drop", "leak", "splash"),
    "floor": ("floor", "floorboard", "floorboards", "creak"),
    "tree": ("tree", "trees", "trunk", "bark", "branch", "branches", "limb", "tree trunk", "tree bark", "tree branch", "tree limb", "oak tree"),
    "camera": ("camera", "shutter", "photo", "photograph", "camera shutter", "shutter click", "camera shutter click"),
    "pen": ("pen", "pencil", "ballpoint", "writing", "scribble", "scratch", "ink"),
    "paper": ("paper", "sheet", "page", "pages", "book", "notebook", "rustle", "flip", "crinkle", "turning"),
    "car": ("car", "vehicle", "automobile", "driving", "engine", "cabin", "interior", "road", "seatbelt", "motor",
            "car engine", "engine start", "engine starting", "engine idling",
            "gravel road", "driving on gravel", "car on gravel", "vehicle on gravel"),
    "interior": ("interior", "cabin", "inside", "vehicle cabin", "car cabin"),
    "chair": ("chair", "furniture", "seat", "scrape", "drag", "sliding", "shuffle", "wood", "leg"),
    "fabric": ("fabric", "cloth", "rustle", "clothing", "crinkle", "movement"),
    "scream": ("scream", "screaming", "shriek", "shrieked", "yell", "yelling", "shout", "shouting"),
    # Specific vehicle categories precede generic road/car terms for compaction.
    "spray": ("spray", "spraying", "spritz", "squirt", "aerosol", "spray bottle",
              "cleaner", "cleaning spray", "disinfectant", "mist", "trigger sprayer",
              "pump spray", "sprayer trigger"),
    "traffic": ("traffic", "highway traffic", "motorway traffic", "roadway traffic",
                "passing vehicles", "cars passing", "road noise", "vehicle flow", "distant vehicles"),
    "highway": ("highway", "motorway", "freeway", "expressway", "road traffic"),
    "passby": ("pass", "passing", "pass by", "pass-by", "passby", "driving past", "vehicle pass"),
    "truck": ("truck", "trucks", "lorry", "lorries", "semi truck", "semi-truck", "semi",
              "tractor trailer", "heavy vehicle", "18 wheeler", "eighteen wheeler", "big rig",
              "freight truck", "delivery truck"),
    "impact": ("impact", "hit", "thud", "slam", "bang", "boom", "collision"),
    "ring": ("ring", "ringing", "ringtone", "ring tones", "bell ring", "telephone ring",
             "phone ring", "phone ringing", "telephone ringing", "ringing phone",
             "ringing telephone", "rotary phone ringing", "landline ringing", "telephone bell"),
    "click": ("click", "clicking", "clicks", "clicked", "snap", "snapping",
              "button click", "plastic click", "receiver click", "pickup click",
              "cradle click", "telephone click", "phone click"),
    "hum": ("hum", "humming", "low hum", "electrical hum", "electric hum",
            "machine hum", "humming noise", "low frequency hum", "electronic hum"),
    "drone": ("drone", "droning", "low drone", "ominous drone", "dark drone",
              "deep drone", "drone hum", "droning hum", "drone fade out"),
    "buzz": ("buzz", "buzzing", "buzzes", "electronic buzz", "electrical buzz",
             "static buzz", "electric buzzing", "rising buzz", "rising electronic buzz"),
    "electronic": ("electronic", "electronics", "electrical device", "electronic device",
                   "digital", "synthesizer", "synth tone", "power on"),
    "beep": ("beep", "beeping", "beep tone", "alert tone", "system beep",
             "startup beep", "electronic beep", "error beep", "confirmation beep",
             "device startup beep", "power on beep"),
    "whisper": ("whisper", "whispering", "whispered", "murmur", "murmuring",
                "female whisper", "female whispering", "woman whispering",
                "whispering woman", "whisper voice", "close microphone whisper"),
    "child": ("child", "children", "kid", "little girl", "little boy", "young child",
              "child voice", "child crying", "crying child"),
    "cry": ("cry", "crying", "sob", "sobbing", "whimper", "whimpering", "wail",
            "weeping", "child crying", "muffled crying", "crying behind wall"),
    "tinnitus": ("tinnitus", "ringing ears", "ringing in ears", "ear ringing",
                 "ears ringing", "high pitched ringing", "ringing tone in ears"),
    "cord": ("cord", "cable", "phone cord", "telephone cord", "unplug", "unplugging",
             "unplugged", "plug", "socket", "jack", "disconnect", "disconnecting",
             "cord disconnect", "cable unplug"),
    "monitor": ("monitor", "cctv", "security monitor", "surveillance monitor",
                "screen monitor", "monitor static", "monitor hum", "computer display"),
    "touchscreen": ("touchscreen", "screen swipe", "screen tap", "finger swipe",
                    "scrolling", "swiping", "screen tap"),
}

_SFX_DESCRIPTORS = (
    "sound effect", "sfx", "foley", "isolated sound effect", "one shot sound effect",
    "realistic sound effect", "raw sound effect", "field recording sound", "clean sound effect",
    "studio foley recording", "dry sound effect", "close microphone sound", "practical sound effect",
    "production sound effect", "sound design effect", "real sound recording", "unprocessed sound",
    "single sound effect", "short sound effect", "high quality sound effect", "cinematic foley",
    "environmental recording", "field recording", "foley recording",
)

def _sfx_query_variants(query: str) -> list[str]:
    """Build up to 25 deterministic SFX search forms without an LLM call."""
    base = " ".join(str(query or "").split())
    if not base:
        return [_GENERIC_FALLBACK["sfx"]]
    terms = _tokens(base)
    out: list[str] = [base]
    seen = {base.lower()}

    def add(q: str) -> None:
        q = re.sub(r"\s+", " ", str(q).strip())[:180]
        if q and q.lower() not in seen and len(out) < SFX_QUERY_LIMIT:
            seen.add(q.lower())
            out.append(q)

    # Build catalog-native phrase alternatives before generic descriptors so
    # useful acoustic searches are not crowded out by boilerplate variants.
    phrase_alternates = []
    termset = set(terms)
    # Cue-specific catalog language comes first. LLM prompts are narrative-rich;
    # YouTube/Freesound/SoundCloud indexes are usually short physical labels.
    if (termset.intersection({"electronic", "electronics"})
            and termset.intersection({"buzz", "buzzing"})
            and not termset.intersection({"static", "monitor", "cctv", "surveillance", "screen", "display", "interference"})):
        phrase_alternates += [
            "rising electronic buzz sound effect",
            "electrical buzzing rising sound effect",
            "electronic buzz crescendo isolated recording",
            "rising electrical hum and buzz sound effect",
            "electronic tension buzz short sound effect",
        ]
    if (termset.intersection({"hum", "humming", "drone", "rumble", "ominous", "ambient", "buzz"})
            and not termset.intersection({"fade", "fading", "ending", "tinnitus", "ears", "ear", "static", "monitor", "cctv", "surveillance", "interference", "screen", "display"})):
        phrase_alternates += [
            "low hum sound effect",
            "deep low hum sound effect",
            "low frequency hum sound effect",
            "low electrical hum sound effect",
            "deep low frequency humming noise sound effect",
            "ominous low drone sound effect",
            "dark ambient drone sound effect",
            "industrial machine hum low rumble recording",
            "electronic humming noise isolated sound effect",
            "low rumbling drone foley recording",
            "electric hum buzz sound effect",
        ]
    if (termset.intersection({"ring", "ringing", "ringtone", "bell"})
            and not termset.intersection({"tinnitus", "ears", "ear", "silence"})):
        phrase_alternates += [
            "rotary telephone ringing sound effect",
            "old rotary phone bell ringing",
            "vintage landline telephone ring sound effect",
            "old telephone ringing sound effect",
            "telephone bell ringing isolated foley",
            "classic phone ring sound effect",
            "loud vintage telephone ringing sound",
            "rotary phone ring close recording",
        ]
    if termset.intersection({"receiver", "handset", "pickup", "cradle", "hangup", "hang"}):
        phrase_alternates += [
            "telephone handset pickup click sound effect",
            "rotary phone receiver lifted off cradle",
            "telephone receiver pickup plastic click foley",
            "phone handset lifted and clicked recording",
            "telephone cradle switch click sound effect",
            "phone receiver pickup hangup sound effect",
            "landline telephone handset handling foley",
            "telephone receiver put down click",
        ]
    if termset.intersection({"whisper", "whispering", "woman", "female", "voice"}):
        phrase_alternates += [
            # Search cue-native short isolated recordings before ASMR/storytime.
            "female whisper sound effect no music",
            "female whisper sample 1 30 no fade looping sound effect",
            "scary female whisper vocal sound effect",
            "female ghost whisper sound effect",
            "woman whispering one shot sound effect",
            "woman whispering sound effect isolated",
            "female whispering voice close microphone",
            "female whisper voice no music sound effect",
            "quiet woman whispering close mic recording",
            "muffled female whisper sound effect",
            "creepy whispering voice isolated recording",
            "whispering woman short vocal sound effect",
        ]
    if termset.intersection({"child", "children", "kid", "cry", "crying", "sob", "sobbing", "whimper"}):
        phrase_alternates += [
            "child crying sound effect",
            "muffled child crying behind wall",
            "distant child crying and sobbing recording",
            "kid whimpering crying sound effect",
            "child sobbing isolated sound recording",
            "crying child heard through wall sound effect",
            "muffled child whimper sound effect",
            "distant child wailing recording",
        ]
    if termset.intersection({"static", "cctv", "monitor", "surveillance", "interference", "display"}):
        phrase_alternates += [
            "security monitor static noise sound effect",
            "CCTV monitor static buzz sound effect",
            "surveillance screen electronic hum recording",
            "TV static electronic interference sound effect",
            "monitor electrical buzz sound effect",
            "security camera audio static noise",
            "radio static buzz isolated sound effect",
        ]
    if termset.intersection({"breath", "breathing", "panting", "inhale", "exhale", "gasp"}):
        phrase_alternates += [
            "heavy breathing close microphone sound effect",
            "person breathing heavily isolated recording",
            "rapid anxious breathing sound effect",
            "strained breathing close mic foley",
            "heavy human breathing no music",
            "person panting and gasping sound effect",
            "deep slow breathing isolated sound",
        ]
    if termset.intersection({"beep", "beeping", "activation", "startup", "screen"}):
        phrase_alternates += [
            "electronic device startup beep sound effect",
            "computer screen power on beep",
            "monitor activation beep sound effect",
            "digital device startup confirmation beep",
            "single electronic alert beep isolated recording",
            "computer system boot beep sound effect",
            "screen activation tone sound effect",
        ]
    if termset.intersection({"tinnitus", "silence", "ears", "ear"}):
        phrase_alternates += [
            "tinnitus ringing in ears sound effect",
            "high pitched ear ringing tone isolated",
            "ringing ears tinnitus tone sound effect",
            "high frequency ringing after loud sound recording",
            "muffled silence with tinnitus ringing sound effect",
            "piercing ringing tone in ears sound effect",
        ]
    if termset.intersection({"cord", "unplug", "unplugging", "cable", "socket", "jack", "plug"}):
        phrase_alternates += [
            # These indexable titles are common on SFX pages and return actual
            # cable/cord sounds; keep them before phone-handset alternatives.
            "plugging in unplugging cord sound effect",
            "unplugging telephone cord foley",
            "female phone cord disconnect snap sound effect",
            "telephone cord unplug click sound effect",
            "unplugging phone cable from jack sound",
            "phone cord disconnect snap click foley",
            "pulling plug from socket click recording",
            "telephone wire unplugging sound effect",
            "unplug charger cable click sound effect",
            "cord disconnect plastic snap sound",
        ]
    if (termset.intersection({"door", "doors", "gate", "hinge", "latch"})
            and termset.intersection({"creak", "creaking", "creaked", "squeak", "squeaking", "groan", "hinge"})):
        phrase_alternates += [
            "wooden door hinge creak sound effect",
            "old wooden door slowly opening creak recording",
            "squeaky door hinge close microphone sound effect",
            "creaking door opens slowly isolated foley",
            "door hinge squeal and creak sound effect",
            "old creaky door opening sound recording",
            "wooden door groaning on hinges sound effect",
            "door opening and closing with squeaky hinge foley",
            "creaky front door hinge one shot sound effect",
            "door creak short isolated sound no music",
        ]
    if termset.intersection({"footsteps", "footstep", "footfalls", "walking", "walked", "running", "ran"}):
        phrase_alternates += [
            "footsteps walking isolated sound effect",
            "person walking footsteps close microphone recording",
            "slow footsteps on floor sound effect",
            "footsteps approaching in hallway sound effect",
            "footsteps on stairs isolated recording",
            "boots walking footsteps sound effect",
            "running footsteps indoors foley recording",
            "wooden floor footsteps sound effect",
            "footsteps walking away recording",
            "realistic walking footsteps no music",
        ]

    tree_specific_knock = bool(termset.intersection({"tree", "trees", "trunk", "bark", "branch", "branches", "limb", "oak"}))
    if tree_specific_knock and termset.intersection({"knock", "knocking", "knocks", "tap", "tapping", "tapped", "rap", "rapping"}):
        # A query about knocking on a tree must never broaden into a door/wall
        # knock. Target-scoped recovery provenance is only safe when the
        # recovery query preserves the same physical source.
        phrase_alternates += [
            "knocking on tree trunk sound effect",
            "three knocks on tree trunk recording",
            "hollow tree trunk knock sound effect",
            "hand knocking on tree bark sound recording",
            "knocking on oak tree trunk foley",
            "tree trunk hollow knocking sound effect",
        ]
    elif termset.intersection({"knock", "knocking", "knocks", "knocked", "tap", "tapping", "tapped", "rap", "rapped", "rapping"}):
        if "wall" in termset and not termset.intersection({"door", "gate", "hatch"}):
            phrase_alternates += [
                "three knocks on hollow wooden wall sound effect",
                "knocking from inside wall sound effect",
                "three taps through wall recording",
                "hollow knocking through plaster wall foley",
                "knuckles tapping on wall sound effect",
                "knocking behind drywall isolated recording",
                "three hollow wall knocks sound effect",
                "tapping from inside a wall recording",
                "knock from next room through wall foley",
            ]
        else:
            phrase_alternates += [
                "wooden door knock sound effect",
                "knocking on old wooden door recording",
                "three knocks on wooden door sound effect",
                "heavy wooden door knocking isolated foley",
                "hand knock on door close microphone",
                "hollow door knock sound effect",
                "short wooden door knocking recording",
                "door knocking without music isolated sound",
                "repeated knocks on wood sound effect",
                "knocking on wood foley recording",
                "two slow knocks on door sound effect",
                "hard knuckle knocks on door recording",
            ]
    if termset.intersection({"tree", "trunk", "bark", "branch", "branches", "limb", "strain", "straining"}):
        phrase_alternates += [
            "tree trunk creaking sound effect",
            "large tree branch bending and creaking sound",
            "tree bark straining cracking sound effect",
            "wood creaking under pressure close recording",
            "branch wood groaning and cracking sound effect",
            "thick timber bending creaking foley recording",
            "tree trunk groaning as wood bends sound effect",
            "wood splitting and stretching creak sound effect",
            "creaking branches in wind isolated field recording",
            "tree limb strain and wood crack sound effect",
        ]
    if termset.intersection({"fade", "ending", "drone"}):
        phrase_alternates += [
            "low ominous drone fade out sound effect",
            "dark drone fading to silence sound effect",
            "deep eerie rumble fade out recording",
            "ominous low drone tail sound effect",
            "horror atmosphere drone fading sound effect",
        ]
    if "rain" in termset and termset.intersection({"highway", "road", "traffic", "truck", "sheets", "heavy"}):
        phrase_alternates += [
            "rain on highway traffic road noise sound effect",
            "heavy rain and traffic passing on wet road recording",
            "truck driving past on wet highway sound effect",
            "distant traffic through heavy rain sound effect",
            "rain on asphalt with passing cars ambience recording",
            "rain hitting car window while traffic passes sound effect",
        ]
    if "rain" in termset and termset.intersection({"footsteps", "steps", "gravel", "wet", "tap", "window"}):
        phrase_alternates += [
            "footsteps on wet gravel in rain sound effect",
            "walking on wet pavement during rainfall recording",
            "rain tapping on window sound effect",
            "rain drops hitting window glass close recording",
            "heavy rain footsteps gravel road sound effect",
        ]
    if termset.intersection({"computer", "pc", "desktop", "beep", "notification"}) and termset.intersection({"beep", "computer", "pc", "soft", "error"}):
        phrase_alternates += [
            "computer beep soft electronic sound effect",
            "desktop computer notification beep sound effect",
            "single computer system error beep recording",
            "computer power on beep sound effect",
            "soft electronic device beep close microphone",
            "short digital computer confirmation beep",
        ]
    if termset.intersection({"whisper", "whispering", "voice", "voices", "confession", "argument", "sigh", "exhale", "breath"}):
        phrase_alternates += [
            "quiet whispering voice close microphone recording",
            "muffled whispered voice through telephone line sound effect",
            "quiet breath exhale and sigh close mic foley",
            "person sighing softly during phone call recording",
            "muffled tense conversation voices telephone sound effect",
            "quiet low spoken confession whisper recording",
            "distant argument voices behind closed door recording",
            "telephone line voice whisper and static sound effect",
        ]
    if termset.intersection({"camera", "shutter", "photo", "photograph"}) and termset.intersection({"phone", "mobile", "camera", "shutter", "photo"}):
        phrase_alternates += [
            "smartphone camera shutter click sound effect",
            "phone camera photo capture shutter sound",
            "mobile phone camera shutter button click foley",
            "digital camera shutter close microphone recording",
        ]
    if termset.intersection({"keyboard", "typing", "keys", "keyboarding"}):
        phrase_alternates += [
            "quiet keyboard typing close microphone sound effect",
            "soft computer keyboard typing foley recording",
            "slow typing on laptop keyboard sound effect",
            "gentle keyboard key presses isolated recording",
        ]
    if termset.intersection({"door", "chime", "entrance", "bell", "doorbell"}) and termset.intersection({"chime", "entrance", "bell", "doorbell"}):
        phrase_alternates += [
            "entrance door chime bell sound effect",
            "doorbell ring and chime sound effect",
            "shop entrance bell chime sound recording",
            "small door bell ding sound effect",
        ]
    if termset.intersection({"hallway", "lights", "light", "clicking", "switch", "sequence"}):
        phrase_alternates += [
            "light switch clicking off several times sound effect",
            "fluorescent hallway light switch click sound",
            "electrical switch clicks lights turning off sound effect",
            "series of wall switch clicks in room recording",
        ]
    if termset.intersection({"metal", "tap", "tapping", "door", "knock", "behind"}):
        phrase_alternates += [
            "finger tapping on metal door sound effect",
            "soft knock from other side of wooden door recording",
            "fingertips tapping metal surface close microphone",
            "faint tap on door from hallway sound effect",
        ]
    if termset.intersection({"unplug", "unplugging", "cord", "cable", "plug", "socket", "power"}):
        phrase_alternates += [
            "unplugging power cable from outlet sound effect",
            "pulling electric plug from socket click recording",
            "power cord disconnect plastic plug foley",
            "unplug charger cable from wall socket sound effect",
        ]
    if termset.intersection({"car", "vehicle", "door", "open", "close", "closing"}) and termset.intersection({"car", "vehicle"}):
        phrase_alternates += [
            "car door opening and closing sound effect",
            "vehicle door latch opens closes recording",
            "car door slam and latch mechanism foley",
            "car door opens and shuts exterior sound effect",
        ]
    if termset.intersection({"detergent", "smell", "scent", "cleaner", "laundry"}):
        # Smell itself is silent; these are real audible actions tied to that prop.
        phrase_alternates += [
            "laundry detergent bottle cap opening sound effect",
            "liquid detergent pouring from bottle recording",
            "cleaning spray bottle trigger press sound effect",
            "fabric rustle clean laundry close microphone recording",
            "laundry room ventilation hum ambience recording",
        ]
    if termset.intersection({"truck", "lorry", "semi", "highway", "motorway", "freeway", "pass", "passing", "passby", "traffic"}):
        phrase_alternates += [
            "semi truck passing on highway sound effect",
            "distant truck pass by traffic sound effect",
            "heavy vehicle passing by field recording",
            "truck whoosh road noise sound effect",
            "highway traffic passing truck sound effect",
            "large truck driving past microphone recording",
            "lorry passing on motorway sound effect",
            "truck tire whoosh distant road ambience",
        ]
    if termset.intersection({"spray", "spraying", "cleaner", "cleaning", "disinfectant", "aerosol", "spritz", "squirt", "sprayer"}):
        phrase_alternates += [
            "cleaning spray bottle trigger sound effect",
            "spray bottle spritz foley recording",
            "aerosol spray can hiss sound effect",
            "disinfectant spray pumping sound effect",
            "trigger sprayer press and release sound",
            "liquid spray spritz close microphone recording",
        ]
    if {"mirror", "glass", "chime"} & termset:
        phrase_alternates += [
            "glass ping sound effect", "glass tap sound effect",
            "glass ringing sound effect", "mirror tap sound effect",
            "mirror knock sound effect", "glass clink sound effect",
            "glass resonance sound effect", "window glass ping sound effect",
        ]
    if {"key", "lock", "turning"} & termset:
        phrase_alternates += [
            "key in lock sound effect", "door lock turning sound effect",
            "lock mechanism sound effect", "turning door lock sound effect",
            "deadbolt lock sound effect", "unlocking door lock sound effect",
            "keyhole sound effect", "key turning in lock sound effect",
        ]
    if "floorboard" in termset or ("floor" in termset and "creak" in termset):
        phrase_alternates += [
            "wood floor creak sound effect", "wooden floorboards creaking sound effect",
            "old floorboards squeak sound effect", "floorboard squeak sound effect",
            "wood plank creak sound effect", "creaking wooden floor sound effect",
            "wood floorboard footsteps sound effect",
        ]
    if "chair" in termset or "scrape" in termset:
        phrase_alternates += [
            "chair drag sound effect", "chair scrape floor sound effect",
            "furniture scrape sound effect", "wooden chair movement sound effect",
            "chair leg drag sound effect", "chair sliding floor sound effect",
            "chair shuffle sound effect", "furniture drag sound effect",
        ]
    if termset.intersection({"page", "pages", "paper", "book", "notebook", "journal", "diary"}):
        # Catalogs usually label these as "page flip", "book pages", or "paper
        # rustling", not the narrative-rich phrase (e.g. "page turn wet ink").
        # Prioritize authentic, short foley searches before generic descriptors.
        phrase_alternates += [
            "book page turning sound effect",
            "turning book pages sound effect",
            "notebook pages flipping sound effect",
            "paper rustling isolated sound effect",
            "paper shuffle single sound effect",
            "page flip dry foley recording",
            "hand turning page close microphone foley",
            "wet paper rustle sound effect",
        ]
    if termset.intersection({"pen", "pencil", "writing", "scribble", "handwriting", "ink"}):
        # A physical pen-pressure cue is best indexed as writing/scratching/
        # pencil-on-paper foley. Avoid searching only mood adjectives such as
        # "heavy", which source catalogs do not treat as an acoustic class.
        phrase_alternates += [
            "pen scratching paper sound effect",
            "writing with pen on paper foley",
            "pencil writing close microphone sound effect",
            "heavy handwriting on paper sound effect",
            "ink pen pressure foley recording",
            "marker scratching paper sound effect",
            "pen scribbling notebook isolated sound",
        ]
    if termset.intersection({"phone", "mobile", "cellphone"}) and termset.intersection({"scroll", "swipe", "tap", "touch", "screen"}):
        phrase_alternates += [
            "phone touchscreen swipe sound effect",
            "finger scrolling mobile phone foley",
            "smartphone screen taps isolated sound effect",
            "mobile phone handling swipe and tap sound",
            "touchscreen scroll gesture sound effect",
            "finger swiping glass screen close microphone",
        ]
    if termset.intersection({"monitor", "screen", "display", "split"}) and not termset.intersection({"phone", "mobile", "cellphone"}):
        phrase_alternates += [
            "computer monitor power off click sound effect",
            "security monitor electronic beep sound effect",
            "monitor electrical hum sound effect",
            "screen power down electronic click foley",
            "surveillance monitor beep and hum recording",
        ]
    if termset.intersection({"smile", "uncanny", "grin", "expression"}):
        # A facial expression itself is silent. Preserve the planned cue slot
        # with a real, context-fit micro-foley search rather than a meme/video.
        phrase_alternates += [
            "quiet uneasy breath sound effect",
            "subtle nervous chuckle foley recording",
            "soft clothing movement close microphone sound",
            "soft chair creak isolated sound effect",
        ]
    if termset.intersection({"smell", "scent", "aroma", "fragrance", "perfume", "memory", "remember", "remembering"}):
        # Smell/memory are not audible. Keep the cue count and interval, but
        # search for a real, quiet sound from the established environment
        # rather than selecting scent products, spoken explanations, or silence.
        if termset.intersection({"car", "vehicle", "automobile", "interior", "cabin", "engine"}):
            phrase_alternates += [
                "car cabin ventilation hum sound effect",
                "vehicle interior low engine idle sound effect",
                "car air conditioning vent noise recording",
                "inside car road noise ambience sound effect",
                "car door closes from inside sound effect",
                "car seatbelt click foley recording",
            ]
        else:
            phrase_alternates += [
                "quiet indoor room tone sound effect",
                "soft fabric movement isolated foley",
                "subtle air ventilation hum sound effect",
            ]
    # Distinct, source-native phrases for common field-recording effects.
    # These remain exact-target variants: the candidate still must pass the
    # provider-metadata semantic gate before it can be selected.
    if termset.intersection({"owl", "owls", "hoot", "hooting"}):
        phrase_alternates += [
            "owl hooting at night isolated field recording",
            "single owl call distant nighttime forest sound",
            "great horned owl hoot sound effect",
            "screech owl calling in woods recording",
            "distant owl hoots nature ambience recording",
            "owl vocalization short wildlife sound effect",
        ]
    if termset.intersection({"dog", "dogs", "bark", "barking"}):
        phrase_alternates += [
            "distant dog barking at night field recording",
            "single dog bark from far away sound effect",
            "dog barking several times outdoors distant",
            "neighborhood dog barking night ambience",
            "small dog bark isolated recording",
            "large dog barking distant outdoor sound",
        ]
    if termset.intersection({"gravel", "pebbles", "stones", "stone"}):
        phrase_alternates += [
            "walking footsteps on loose gravel close recording",
            "slow shoes crunching gravel path sound effect",
            "boots footsteps on small stones foley",
            "gravel crunch under footsteps isolated recording",
            "person walking over gravel at night sound effect",
            "footsteps on rocky dirt path close microphone",
        ]
    if termset.intersection({"wall", "drywall", "plaster"}) and termset.intersection({"knock", "knocking", "knocks", "tap", "tapping"}):
        phrase_alternates += [
            "three hollow knocks on interior wall sound effect",
            "knuckles knocking against drywall recording",
            "hollow knocking from inside a wall foley",
            "three taps through plaster wall isolated sound",
            "distant knock behind wall sound recording",
            "knocking on wooden wall panel three times",
        ]

    for q in phrase_alternates:
        add(q)

    concept_words: list[str] = []
    for term in terms:
        for key, vals in _SFX_SYNONYMS.items():
            if term == key or term in vals:
                concept_words.append(key)
                for v in vals[:4]:
                    add(f"{v} {' '.join(t for t in terms if t != term)} sound effect".strip())
                break

    if concept_words:
        compact = " ".join(dict.fromkeys(concept_words))
        add(f"{compact} realistic foley")
        add(f"{compact} isolated recording")
        add(f"{compact} one shot foley")
        add(f"{compact} raw field recording")

    if len(terms) > 2:
        add(f"{' '.join(terms[:3])} foley")
        add(f"{' '.join(terms[:2])} sound effect realistic")
        add(f"{' '.join(terms[:2])} isolated audio")

    for desc in _SFX_DESCRIPTORS:
        add(f"{base} {desc}")

    add(" ".join(terms[-3:]) + " sound effect")
    return out[:SFX_QUERY_LIMIT]


def _query_variants(query: str, kind: str, style: str = "") -> list[str]:
    base = " ".join(str(query or "").split())
    if kind == "sfx":
        return _sfx_query_variants(base)
    terms = _tokens(base)
    if kind == "music":
        # Prefer cue-specific search variants; the variant limit is strict, so
        # don't consume one slot on a generic suffix before the no-percussion rung.
        out = _music_query_variants(base, style)
    else:
        out = [base] if base else []
    if kind != "video" and kind != "music":
        suffix = _KIND_SUFFIX.get(kind, "")
        if suffix:
            out.append(f"{base} {suffix}".strip())
        if kind == "ambience":
            out.append(f"{base} natural room tone")
    else:
        out.append(f"{base} stock footage".strip())
        if style and "horror" not in str(style).lower():
            out.append(f"{base} {str(style).strip()} stock footage".strip())
        if len(terms) > 3:
            out.append(" ".join(terms[:4]) + " stock footage")
    if not out:
        out = [_GENERIC_FALLBACK.get(kind, base)]
    result, seen = [], set()
    for item in out:
        item = re.sub(r"\s+", " ", item).strip()[:180]
        key = item.lower()
        if item and key not in seen:
            seen.add(key)
            result.append(item)
        if len(result) >= VARIANT_LIMIT:
            break
    return result
def _health_factor(source: str, kind: str) -> float:
    """Avoid per-candidate disk reads; provider cooldown is enforced before API calls."""
    return 0.5 if str(source or "").lower() in media_apis.SPECS else 0.0


def _candidate_id(source: str, origin: str, url: str) -> str:
    key = f"{source}|{origin}|{url.split('#', 1)[0]}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:20]


def _from_hit(hit, kind: str, query: str) -> dict:
    source = str(getattr(hit, "source", "") or "unknown")
    url = str(getattr(hit, "url", "") or "")
    origin = str(getattr(hit, "origin", "") or "")
    category = "stock" if kind == "video" else ("sfx" if kind in ("sfx", "ambience") else "music")
    return {
        "id": _candidate_id(source, origin, url),
        "candidate_id": _candidate_id(source, origin, url),
        "source": source,
        "scraper_id": "universal_" + category,
        "category": category,
        "type": "video" if kind == "video" else "audio",
        "title": str(getattr(hit, "title", "") or ""),
        "description": str(getattr(hit, "description", "") or ""),
        "keywords": [query],
        "tags": [str(x) for x in (getattr(hit, "tags", None) or [])],
        "duration": getattr(hit, "duration", None),
        "width": getattr(hit, "width", None),
        "height": getattr(hit, "height", None),
        "fps": None,
        "sample_rate": getattr(hit, "sample_rate", None),
        "channels": getattr(hit, "channels", None),
        "bitrate_kbps": getattr(hit, "bitrate_kbps", None),
        "file_size": None,
        "url": url,
        "page_url": url,
        "direct_url": url,
        "license": getattr(hit, "license", None),
        "license_url": getattr(hit, "license_url", None),
        "license_verified": bool(getattr(hit, "license_verified", False)),
        "vocal_screen_required": bool(getattr(hit, "vocal_screen_required", False)),
        "music_recording_verified": bool(getattr(hit, "music_recording_verified", False)),
        "rank": getattr(hit, "rank", 9),
        "extra": {
            "retrieval_engine": "universal",
            "universal_origin": origin,
            "query": query,
        },
    }


def _merge_unique(rows: list[dict]) -> list[dict]:
    out, seen_urls, seen_ids = [], set(), set()
    for c in rows:
        url = str(c.get("url") or c.get("direct_url") or c.get("page_url") or "")
        cid = str(c.get("candidate_id") or c.get("id") or "")
        key = url.split("#", 1)[0]
        if not key or key in seen_urls or cid in seen_ids:
            continue
        seen_urls.add(key)
        seen_ids.add(cid)
        out.append(c)
    return out


def _drop_near_title_duplicates(rows: list[dict]) -> list[dict]:
    kept = []
    for c in rows:
        title = _norm_title(c.get("title", ""))
        dur = float(c.get("duration") or 0)
        src = str(c.get("source") or "")
        duplicate = False
        for prior in kept:
            ptitle = _norm_title(prior.get("title", ""))
            pdur = float(prior.get("duration") or 0)
            ps = str(prior.get("source") or "")
            if title and ptitle and SequenceMatcher(None, title, ptitle).ratio() >= 0.94:
                # Missing durations (0) must not make two different-source
                # clips look like the same asset.
                same_duration = dur > 0 and pdur > 0 and abs(dur - pdur) <= 1.5
                if src == ps or same_duration:
                    duplicate = True
                    break
        if not duplicate:
            kept.append(c)
    return kept


def _scene_for_rank(query: str, kind: str, style: str, directive: dict | None) -> dict:
    terms = _tokens(query)
    subject = " ".join(terms[:4])
    d = directive or {}
    if kind == "video":
        return {
            "keywords": terms[:8],
            "visual_subject": str(d.get("motif") or subject),
            "intent": str(d.get("shot_intent") or query),
            "style": style,
            "min_duration": 1.0,
            "max_duration": 120.0,
        }
    return {
        "keywords": terms[:8],
        "visual_subject": str(d.get("role") or subject),
        "intent": query,
        "style": style,
        "min_duration": 0.5,
        "max_duration": 900.0 if kind == "music" else 600.0,
        "category": "music" if kind == "music" else "sfx",
        "kind": kind,
    }


def _audio_bonus(c: dict, kind: str, style: str) -> float:
    text = " ".join(str(c.get(k) or "") for k in ("title", "description", "tags", "keywords")).lower()
    pos = {
        "sfx": ("foley", "sound effect", "isolated", "creak", "footsteps", "door", "breath",
                "whisper", "impact", "knock", "wind", "rustle"),
        "music": ("instrumental", "ambient", "drone", "underscore", "suspense", "tension",
                  "ominous", "dread", "dark"),
        "ambience": ("ambience", "ambient", "room tone", "atmosphere", "environment", "wind"),
    }.get(kind, ())
    neg = {
        "sfx": ("song", "music", "lyrics", "vocal", "vocals", "singing", "podcast", "speech"),
        "music": ("vocal", "vocals", "lyrics", "singing", "rap", "karaoke", "podcast", "speech",
                  "happy", "upbeat", "party", "wedding", "christmas"),
        "ambience": ("song", "music video", "lyrics", "vocal", "speech", "podcast"),
    }.get(kind, ())
    score = 2.5 * sum(1 for x in pos if x in text) - 4.0 * sum(1 for x in neg if x in text)
    if style.lower().find("horror") >= 0:
        score += 1.5 * sum(1 for x in ("horror", "eerie", "haunting", "dark", "ominous", "dread") if x in text)
    sr = int(c.get("sample_rate") or 0)
    br = float(c.get("bitrate_kbps") or 0)
    if sr >= 44100:
        score += 2.0
    elif sr >= 32000:
        score += 1.0
    if br >= 192:
        score += 2.0
    elif br >= 128:
        score += 1.0
    return score


def _video_bonus(c: dict, style: str, directive: dict | None) -> float:
    d = directive or {}
    text = " ".join(str(c.get(k) or "") for k in ("title", "description", "tags", "keywords")).lower()
    score = 0.0
    pos = ("eerie", "creepy", "haunted", "shadow", "silhouette", "hallway", "corridor",
           "door", "mirror", "night", "dark", "abandoned", "empty", "fog", "rain",
           "basement", "stairs", "mysterious")
    neg = ("vlog", "tutorial", "review", "travel", "vacation", "wedding", "comedy",
           "kids", "cartoon", "happy", "sunny", "party", "talking head")
    if "horror" in style.lower():
        score += 1.6 * sum(1 for x in pos if x in text)
        score -= 3.0 * sum(1 for x in neg if x in text)
        motif = str(d.get("motif") or "").lower()
        visibility = str(d.get("threat_visibility") or "").lower()
        if motif and motif in text:
            score += 5.0
        if visibility == "hidden" and any(x in text for x in ("empty", "shadow", "silhouette", "doorway")):
            score += 3.0
        if visibility == "partial" and any(x in text for x in ("figure", "shadow", "reflection", "silhouette")):
            score += 3.0
    w, h = int(c.get("width") or 0), int(c.get("height") or 0)
    if h >= 2160:
        score += 3.0
    elif h >= 1080:
        score += 2.0
    elif h >= 720:
        score += 1.0
    if w and h and h > 0:
        score += min(1.5, (w / h) * 0.5)
    return score
def _rank_rows(rows: list[dict], query: str, kind: str, style: str,
               directive: dict | None, used: set[str] | None) -> list[dict]:
    rows = _drop_near_title_duplicates(rows)
    if not rows:
        return []
    scene = _scene_for_rank(query, kind, style, directive)
    ranked = rankmod.rank(
        rows,
        scene,
        used_sources=used or set(),
        top_n=min(TOP_RANK, len(rows)),
        diversity=True,
        lambda_mult=0.78,
    )
    for c in ranked:
        base = float(c.get("rank_score") or 0.0)
        source = str(c.get("source") or "")
        query_penalty = _query_penalty(query, kind)
        extra = _health_factor(source, kind)
        modality = (_audio_bonus(c, kind, style) if kind != "video"
                    else _video_bonus(c, style, directive))
        relevance = min(10.0, 4.0 * float(c.get("relevance", 0) or 0))
        c["retrieval_score"] = round(base + extra + modality + relevance - query_penalty, 2)
        c["retrieval_model"] = "director-v1"
    ranked.sort(key=lambda c: (-float(c.get("retrieval_score", 0)),
                               str(c.get("candidate_id") or "")))
    return ranked


def _kind_source_enabled(kind: str) -> bool:
    """A category is active only when at least one real API credential exists."""
    normalized = "video" if kind == "video" else ("sfx" if kind in ("sfx", "ambience") else "music")
    try:
        return media_apis.has_configured_provider(normalized)
    except (OSError, RuntimeError, ValueError, TypeError):
        return False


def _search_variant(query: str, kind: str, budget_s: float | None = None,
                    force_refresh: bool = False) -> list[dict]:
    """One provider-parallel API search. No scraper/extractor/page-search fallback."""
    started = time.monotonic()
    normalized_kind = "ambience" if kind == "ambience" else str(kind)
    category = "video" if normalized_kind == "video" else (
        "sfx" if normalized_kind in ("sfx", "ambience") else "music"
    )
    if normalized_kind not in ("video", "sfx", "music", "ambience"):
        return []
    if not _kind_source_enabled(normalized_kind):
        _note_query(query, normalized_kind, 0, time.monotonic() - started)
        return []
    cached = None if force_refresh else _get_cached(query, normalized_kind)
    if cached is not None:
        return cached
    try:
        requested = 18 if normalized_kind == "video" else 20
        rows = media_apis.search(
            query,
            "sfx" if normalized_kind == "ambience" else normalized_kind,
            limit=requested,
            timeout_s=max(1.5, min(12.0, float(budget_s or 8.0))),
        )
        rows = _merge_unique(rows or [])
        elapsed = time.monotonic() - started
        _note_query(query, normalized_kind, len(rows), elapsed)
        _put_cached(query, normalized_kind, rows)
        logger.info(
            "media API search kind=%s query=%r candidates=%d providers=%s elapsed=%.2fs",
            normalized_kind, str(query)[:100], len(rows),
            sorted({str(x.get("source") or "") for x in rows}), elapsed,
        )
        return rows
    except Exception as exc:
        _note_query(query, normalized_kind, 0, time.monotonic() - started)
        logger.warning("media API retrieval failed kind=%s error=%s",
                       normalized_kind, type(exc).__name__)
        return []

def _recover_query(query: str, kind: str) -> str | None:
    terms = _tokens(query)
    if kind == "video":
        # Horror directives are intentionally descriptive, but stock indexes
        # often cannot match the full narrative phrase. Recover to the scene's
        # strongest physical motif before falling back to generic footage.
        for motif in ("door", "hallway", "corridor", "mirror", "stairs", "shadow",
                      "window", "phone", "room", "basement", "bedroom", "kitchen", "bathroom"):
            if motif in terms:
                return f"{motif} stock footage"
    if len(terms) <= 2:
        return _GENERIC_FALLBACK.get(kind)
    if kind == "video":
        return " ".join(terms[:3]) + " stock footage"
    if kind == "sfx":
        return " ".join(terms[:3]) + " isolated foley sound effect"
    if kind == "music":
        return " ".join(terms[:3]) + " instrumental background"
    return " ".join(terms[:3]) + " ambience room tone"


def _sfx_match_score(candidate: dict, query: str) -> float:
    """Score provider metadata against a cue without generic-word false positives.

    Generic query words like ``sound``/``effect`` are never evidence of cue
    identity. Multi-concept requirements (e.g. truck + pass-by + highway) must
    match the primary subject and at least two requested concepts; this stops a
    truck air-brake recording or unrelated pneumatic sound satisfying a highway
    pass-by cue merely because both are labelled "sound effect".
    """
    generic = {
        "sound", "sounds", "effect", "effects", "sfx", "audio", "recording",
        "real", "realistic", "isolated", "foley", "field", "one", "shot",
        "short", "high", "quality", "clean", "actual", "clip", "the",
        "front", "single", "twice", "three", "times", "two", "once",
        "double", "triple", "repeat", "repeatedly",
        # Material adjectives are validated by audio_policy's contradiction
        # guard; they are not separate acoustic sound categories.
        "wood", "wooden", "timber", "hardwood",
        # Descriptive modifiers do not identify the requested physical source.
        # They may be present in metadata, but cannot on their own turn a doorbell
        # into a computer beep or a truck air release into an ice-machine hum.
        "soft", "low", "quiet", "distant", "heavy", "light", "small", "large",
        "old", "new", "slow", "fast", "close", "near", "far", "gentle",
        "loud", "subtle", "rhythmic", "rhythm", "repeated", "multiple",
        "sequence", "several", "series",
        # Narrative/mood adjectives describe the scene, not the physical sound.
        # Keep them out of the multi-concept count so "ominous low hum" can
        # match a real low-hum recording without inventing an "ominous" source.
        "ominous", "ambient", "horror", "scary", "creepy", "eerie", "tense",
        "tension", "rising", "fade", "fading", "ending", "dark", "dread",
        "suspense", "atmosphere", "atmospheric", "foreboding", "paranormal",
    }
    q_terms = list(dict.fromkeys(
        x for x in re.findall(r"[a-z0-9]+", str(query or "").lower())
        if len(x) > 2 and x not in generic
    ))
    text = " ".join(str(candidate.get(k) or "") for k in ("title", "description", "tags")).lower()
    if not text or not q_terms:
        return 0.0
    bad = ("song", "music video", "lyrics", "vocal", "vocals", "singing", "rap", "podcast", "speech",
           "microphone for cctv", "mic for cctv", "cctv microphone", "dome shape mic",
           "samsung mobile charging", "issue solved", "problem solved", "warning: unplug charger",
           "telephones ad", "advertisement", "commercial", "product demonstration",
           "stop usb", "usb c cable falling", "charging port", "phone or tablet",
           "cable falling out", "cables falling out")
    if any(re.search(r"\b" + re.escape(x) + r"\b", text) for x in bad):
        return -5.0

    raw_query = str(query or "").lower()
    # "Knocking from inside a wall" is commonly catalogued as "knocking on wall".
    # Treat that exact physical object/action pair as equivalent, while retaining
    # the separate hard gate which rejects door/window/metal-only candidates.
    wall_knock_requested = (
        bool(re.search(r"\bwall(s)?\b", raw_query))
        and bool(re.search(r"\b(knock|knocking|knocks|knocked|tap|tapping|tapped|rap|rapped)\b", raw_query))
    )
    if wall_knock_requested:
        wall_evidence = bool(re.search(r"\b(wall|walls|drywall|plaster wall|interior wall)\b", text))
        knock_evidence = bool(re.search(r"\b(knock|knocking|knocks|knocked|tap|tapping|tapped|rap|rapped)\b", text))
        return 1.0 if wall_evidence and knock_evidence else 0.0
    # If the requested source is specifically a tree/trunk/bark/branch, generic
    # "wooden door" metadata is not sufficient. This source gate also runs when
    # selection uses a target-scoped recovery synonym, preventing the synonym
    # ladder from changing a tree knock into a door knock.
    tree_requested = bool(re.search(r"\b(tree|trees|trunk|bark|branch|branches|limb|oak)\b", raw_query))
    if tree_requested:
        tree_source = bool(re.search(r"\b(tree|trees|trunk|bark|branch|branches|limb|oak|woodland tree)\b", text))
        if not tree_source:
            return 0.0
        knock_requested = bool(re.search(r"\b(knock|knocking|knocks|knocked|tap|tapping|tapped|rap|rapping)\b", raw_query))
        if knock_requested and not re.search(r"\b(knock|knocking|knocks|knocked|tap|tapping|tapped|rap|rapping)\b", text):
            return 0.0
        crack_requested = bool(re.search(r"\b(crack|cracked|cracking|splinter|splintering|split|splitting|pressing|outward)\b", raw_query))
        if crack_requested and not re.search(r"\b(crack|cracked|cracking|splinter|splintering|split|splitting|creak|creaking|groan|groaning|strain|straining|bending|breaking)\b", text):
            return 0.0
    # A requested impact sequence with a named source must show both the
    # physical source and requested action; "knock" alone is not enough.
    # This check is deliberately separate from broad synonym-family scoring.
    if re.search(r"\b(door|front door|wooden door)\b", raw_query) and re.search(r"\b(knock|knocking|knocks|tap|tapping)\b", raw_query):
        if not re.search(r"\b(door|gate|hatch)\b", text) or not re.search(r"\b(knock|knocking|knocks|tap|tapping|rap)\b", text):
            return 0.0
    # Strong cue-specific matches can outweigh narrative context tokens such
    # as "security monitor" or "phone" without permitting unrelated sounds.
    context_match = False
    # Semantic guardrails for compound narrative cues. A phone ringtone does
    # not satisfy "ringing in the ears", and picking up a phone is not the same
    # sound as unplugging its cable. These context-specific gates prevent a
    # broad synonym ladder from turning into cross-cue substitution.
    if re.search(r"\b(tinnitus|ear|ears)\b", raw_query):
        ear_tone_terms = (
            "tinnitus", "ringing in ears", "ringing in the ears",
            "ears ringing", "ear ringing", "ringing ears",
            "high pitched ringing", "high-pitched ringing",
            "high frequency ringing", "ringing tone in ears",
            "ringing tone in the ears", "high pitched tone",
        )
        if not any(term in text for term in ear_tone_terms):
            return 0.0
        context_match = True
    if re.search(r"\b(cord|cable|unplug|unplugging|disconnect|socket|jack)\b", raw_query):
        cord_terms = ("cord", "cable", "unplug", "unplugging", "unplugged",
                      "disconnect", "disconnecting", "disconnected", "socket", "jack")
        if not any(re.search(r"\b" + re.escape(term) + r"\b", text) for term in cord_terms):
            return 0.0
        cord_evidence = any(re.search(r"\b" + re.escape(term) + r"\b", text)
                            for term in ("cord", "cable", "wire", "jack", "socket"))
        unplug_evidence = any(re.search(r"\b" + re.escape(term) + r"\b", text)
                              for term in ("unplug", "unplugging", "unplugged", "disconnect", "disconnecting", "plugging"))
        if cord_evidence and unplug_evidence:
            context_match = True
    if re.search(r"\b(static|interference)\b", raw_query) and re.search(
            r"\b(monitor|cctv|surveillance|security camera|screen)\b", raw_query):
        static_terms = (
            "static", "interference", "white noise", "radio noise",
            "radio static", "tv static", "television static", "video static",
            "static noise", "static buzz", "signal noise",
        )
        if not any(term in text for term in static_terms):
            return 0.0
        # The cue is the static/interference sound. The recording may be
        # titled "TV Static" rather than repeat "security monitor".
        context_match = True
    if re.search(r"\bbeep\b", raw_query) and re.search(r"\b(startup|activation|screen|device|system)\b", raw_query):
        beep_evidence = any(term in text for term in (
            "beep", "beeping", "startup tone", "boot tone", "boot beep", "system tone", "alert tone"
        ))
        if not beep_evidence:
            return 0.0
        context_match = True

    def phrase_hit(phrase: str) -> bool:
        phrase = str(phrase or "").strip().lower()
        if not phrase:
            return False
        pattern = r"\b" + r"\s+".join(re.escape(part) for part in phrase.split()) + r"\b"
        return re.search(pattern, text) is not None

    query_concepts: list[str] = []
    matched_concepts: set[str] = set()
    exact_matches: set[str] = set()
    matched_phrases: set[str] = set()
    term_to_concept: dict[str, str] = {}
    for term in q_terms:
        mapped = None
        for key, vals in _SFX_SYNONYMS.items():
            if term == key or term in vals:
                mapped = key
                term_to_concept[term] = key
                if key not in query_concepts:
                    query_concepts.append(key)
                matched_surface_phrases = [v for v in vals if phrase_hit(v)]
                if matched_surface_phrases:
                    matched_concepts.add(key)
                    matched_phrases.update(matched_surface_phrases)
                break
        if mapped is None and phrase_hit(term):
            exact_matches.add(term)
            matched_phrases.add(term)

    # The first semantic family in a cue is its primary subject and cannot be
    # traded for a related-but-wrong recording (e.g. traffic instead of truck).
    primary = next((term_to_concept[t] for t in q_terms if t in term_to_concept), None)
    if primary and primary not in matched_concepts and not context_match:
        return 0.0
    distinct_requested = set(query_concepts)
    if (len(distinct_requested) >= 2
            and len(matched_concepts & distinct_requested) < 2
            and not context_match):
        return 0.0
    if not matched_concepts and not exact_matches and not context_match:
        return 0.0
    # If the query has several meaningful words but none maps to a known sound
    # concept, require two independent exact subject-word hits. One generic word
    # such as "machine" or an adjective such as "soft" is not enough evidence.
    if not matched_concepts and len(q_terms) >= 2 and len(exact_matches) < 2 and not context_match:
        return 0.0
    # Long multi-part scene cues must not pass on a single word shared with the
    # wrong recording. Example: a chain-cutting clip description mentions an
    # "engine", but is not the requested "car engine arrive gravel" cue. For a
    # one-family query with 3+ meaningful terms, require a real multiword subject
    # phrase in provider metadata or two independent exact-word hits. Approved
    # synonyms such as "ice maker machine" remain valid phrase-level evidence.
    unmapped_meaningful = [term for term in q_terms if term not in term_to_concept]
    # Repeated synonyms such as "footsteps/walking/running" are one concept,
    # not three mandatory facts. Only apply the multiword fallback gate when
    # the query contains multiple independent, unmapped subject terms.
    if (len(q_terms) >= 3 and len(distinct_requested) <= 1
            and len(unmapped_meaningful) >= 2
            and len(exact_matches) < 2
            and not any(len(str(phrase).split()) >= 2 for phrase in matched_phrases)
            and not context_match):
        return 0.0
    score = len(matched_concepts) * 1.0 + len(exact_matches) * 0.75
    if context_match:
        score += 1.0
    if any(phrase_hit(x) for x in ("sound effect", "foley", "sfx", "field recording", "isolated")):
        score += 0.35
    return score


MUSIC_POSITIVE_TERMS = (
    "music", "track", "instrumental", "soundtrack", "score", "underscore", "background music",
    "horror music", "horror soundtrack", "horror score", "dark ambient music",
    "drone music", "ambient music", "cinematic music", "theme", "composition",
    "original music", "music track",
)
MUSIC_NEGATIVE_TERMS = (
    "sound effect", "sound effects", "sfx", "room tone", "field recording",
    "ambience", "ambiance", "ambient background sound", "nature sounds",
    "white noise", "brown noise", "rain sounds", "wind sounds", "door sound",
    "creak sound", "foley",
)


def _music_content_score(candidate: dict) -> float:
    """Return positive evidence that a real candidate is musical content."""
    text = " ".join(
        str(candidate.get(k) or "")
        for k in ("title", "description", "tags", "keywords")
    ).lower()
    if not text:
        return -100.0

    positive = sum(1 for term in MUSIC_POSITIVE_TERMS if term in text)
    # A Mixkit JSON-LD MusicRecording is already typed by the catalogue as
    # musical content. Some legitimate licensed tracks are also tagged in its
    # site taxonomy with the generic category "Sound Effects"; that category
    # must not cause a verified MusicRecording to be mistaken for an SFX file.
    trusted_music_recording = (
        str(candidate.get("source") or "").casefold() == "mixkit"
        and candidate.get("music_recording_verified") is True
        and candidate.get("license_verified") is True
        and str(candidate.get("license") or "") == "Mixkit Stock Music Free License"
        and str(candidate.get("license_url") or "").startswith("https://mixkit.co/license/")
    )
    negative_terms = MUSIC_NEGATIVE_TERMS
    if trusted_music_recording:
        negative_terms = tuple(
            term for term in MUSIC_NEGATIVE_TERMS
            if term not in {"sound effect", "sound effects", "sfx"}
        )
    negative = sum(1 for term in negative_terms if term in text)
    music_word = bool(re.search(r"\b(music|track|score|soundtrack)\b", text))
    return 3.0 * positive + (1.5 if music_word else 0.0) - 8.0 * negative


_MUSIC_QUIET_CUE_TERMS = re.compile(
    r"\b(ambient|ambience|drone|soundscape|underscore|atmospheric|fade[- ]?out|"
    r"resolution|ominous|dread|eerie|creepy|tension|haunting|minimal|low[- ]tension)\b",
    re.I,
)
_MUSIC_EXPLICIT_RHYTHM_TERMS = re.compile(
    r"\b(drums?|percussion|percussive|beat|rhythmic|rhythm|pulse|pounding|"
    r"trailer|action score|heartbeat|drumline|marching beat)\b", re.I,
)
_MUSIC_EXPLICIT_GENRE_TERMS = re.compile(r"\b(metal|rock|metalcore|djent|punk)\b", re.I)
_MUSIC_BAD_GENRES = (
    ("metal", re.compile(r"\b(melodic metal|heavy metal|death metal|black metal|power metal|thrash metal|metalcore|metal instrumental|metal music|djent)\b", re.I)),
    ("rock", re.compile(r"\b(hard rock|classic rock|alternative rock|alt rock|post[- ]rock|punk rock|rock instrumental|rock music|pop rock)\b", re.I)),
    ("beat-driven genre", re.compile(r"\b(type beat|lo[- ]?fi beat|trap beat|rap beat|hip[- ]hop beat|drum and bass|drum & bass|dubstep|edm|techno|house music)\b", re.I)),
)
_MUSIC_HORROR_POSITIVE = (
    "ambient", "drone", "ominous", "eerie", "creepy", "dread", "horror", "suspense",
    "tension", "dark", "cinematic", "dissonant", "piano", "strings", "industrial",
    "soundscape", "underscore", "foreboding", "haunting", "paranormal", "nightmare",
)
_MUSIC_HORROR_NEGATIVE = ("happy", "upbeat", "party", "wedding", "christmas", "comedy", "kids", "cartoon", "healing", "sleep", "relaxing", "relaxation", "meditation", "meditative", "peaceful", "zen", "wellness", "spa", "yoga", "dreamtime")
_MUSIC_CUE_GROUP_TERMS = {
    # Separate audible dimensions so a single generic word like "cinematic"
    # cannot satisfy a specific planned cue such as "dark ambient horror drone".
    "mood": ("dark", "horror", "horrific", "suspense", "suspenseful", "ominous", "eerie",
             "creepy", "dread", "tension", "haunting", "foreboding", "sinister", "paranormal",
             "nightmare", "spooky", "unsettling", "mysterious", "menacing", "macabre"),
    "texture": ("ambient", "drone", "soundscape", "atmospheric", "atmosphere", "underscore",
                "sustained", "minimal", "minimalist", "sparse", "pad", "pads", "textural",
                "dissonant", "swelling", "swells", "hollow", "wall of sound"),
    "instrument": ("piano", "strings", "violin", "cello", "synth", "synthesizer", "organ",
                   "bells", "guitar", "harp", "flute", "keyboard", "orchestral strings",
                   "bowed strings", "brass", "woodwind", "percussion", "drums", "heartbeat"),
    "production": ("industrial", "orchestral", "cinematic", "electronic", "classical", "synthwave",
                   "film score", "analog", "modular synth", "acoustic", "neoclassical"),
    "energy": ("slow", "low tempo", "subtle", "restrained", "gentle", "quiet", "calm", "low-key",
               "soft", "measured", "pulse", "pulsing", "rhythmic", "rhythm", "beat-driven"),
}


def _music_cue_groups(text: str) -> set[str]:
    """Return musical intent dimensions explicitly named by a query/metadata."""
    low = " " + re.sub(r"\s+", " ", _strip_negated_music_terms(str(text or "").lower())) + " "
    found = set()
    for group, terms in _MUSIC_CUE_GROUP_TERMS.items():
        if any(re.search(r"\b" + re.escape(term) + r"\b", low) for term in terms):
            found.add(group)
    return found


_MUSIC_QUERY_STOP = {
    "the", "and", "with", "from", "into", "that", "this", "music", "track", "sound",
    "horror", "background", "instrumental", "no", "free", "royalty", "copyright", "for",
    "a", "an", "of", "to", "out", "final",
}


def _strip_negated_music_terms(text: str) -> str:
    """Remove explicit exclusions before interpreting a track/query as positive evidence."""
    return re.sub(
        r"\b(?:no|without|not|avoid(?:ing)?|exclude[sd]?|excluding|free of)\s+"
        r"(?:any\s+)?(?:the\s+)?(?:heavy\s+|melodic\s+|hard\s+)?"
        r"(?:drums?|percussion|beats?|metal(?:[- ]free)?|rock|metalcore|edm|techno|dubstep)\b",
        " ", str(text or "").lower(),
    )


def _music_query_needs_ambient(query: str, style: str = "") -> bool:
    """Whether a cue wants a non-beat-led horror bed rather than a musical theme."""
    q = _strip_negated_music_terms(query)
    st = str(style or "").lower()
    if not ("horror" in st or any(x in st for x in ("scary", "creepy", "thriller", "paranormal", "spooky"))):
        return False
    # Explicitly requested musical forms (piano, strings, rhythmic score etc.) are
    # allowed; exclusions such as "no drums" must not turn off the ambient gate.
    if _MUSIC_EXPLICIT_RHYTHM_TERMS.search(q):
        return False
    return True


def _music_metadata_text(candidate: dict) -> str:
    """Use provider metadata, not query-injected retrieval keywords, as evidence."""
    c = candidate if isinstance(candidate, dict) else {}
    nested = c.get("pick") if isinstance(c.get("pick"), dict) else {}
    parts = []
    for source in (c, nested):
        for key in ("title", "description", "tags", "genre", "categories", "artist", "album"):
            value = source.get(key)
            if isinstance(value, (list, tuple, set)):
                parts.extend(str(v) for v in value if v is not None)
            elif value is not None:
                parts.append(str(value))
    return " ".join(parts).lower()


_MUSIC_VOCAL_RISK = re.compile(
    r"\b(singing|singer|singers|vocals?|lyrics|lyricist|choir|choral|karaoke|"
    r"rap|rapping|spoken[- ]word|voiceover|vocalist|acapella|a cappella|"
    r"female vocals|male vocals|with vocals|vocal melody|lead vocals|"
    r"humming|hummed|hummer|vocalizing|vocalising|human voice|female voice|male voice)\b", re.I,
)
_MUSIC_NO_VOCAL_PHRASE = re.compile(
    r"\b(?:(?:no|without)\s+(?:any\s+)?(?:vocals?|singing|lyrics?)"
    r"(?:\s*,?\s*(?:(?:and|or)\s+)?(?:vocals?|singing|lyrics?))*|"
    r"instrumental(?:s)?|vocal[- ]free|instrumental score|background score|"
    r"film score|original score|underscore|underscoring)\b", re.I,
)
# Two music sources used in the recent Woods Knock test were explicitly
# rejected by the user as sounding like a person singing. Do not let new scraper
# metadata or a future model false-negative make either source eligible again.
_USER_REJECTED_VOCAL_MUSIC_IDS = frozenset({
    "8d67696de135c75e1685", "db1a58d7d160b760985c",
    "U8rV_G_3JUM", "z9Qc46JjSCg",
})

def _music_source_was_user_rejected(candidate: dict) -> bool:
    row = candidate if isinstance(candidate, dict) else {}
    nested = row.get("pick") if isinstance(row.get("pick"), dict) else {}
    for obj in (row, nested):
        for field in ("id", "candidate_id", "page_url", "url", "direct_url"):
            value = str(obj.get(field) or "")
            if any(re.search(r"(?<![A-Za-z0-9])" + re.escape(token) + r"(?![A-Za-z0-9])", value)
                   for token in _USER_REJECTED_VOCAL_MUSIC_IDS):
                return True
    return False


_NEGATED_VOCAL_TERMS = re.compile(
    r"\b(?:no|without|free of|absence of|minus)\s+(?:any\s+)?"
    r"(?:(?:lead|female|male|background)\s+)?(?:vocals?|singing|lyrics?)"
    r"(?:\s*,?\s*(?:and|or)?\s*(?:(?:lead|female|male|background)\s+)?(?:vocals?|singing|lyrics?))*\b",
    re.I,
)

def _music_vocal_metadata_guard(candidate: dict) -> tuple[bool, str]:
    """Require positive instrumental evidence and reject vocal/lyric metadata.

    Generic labels such as 'dark ambient music' are not evidence that a source
    is vocal-free; the prior picker accepted such tracks and could place a singer
    under narration. Search queries alone are intentionally not trusted here.
    """
    text = _music_metadata_text(candidate)
    if not text.strip():
        return False, "music metadata missing for vocal screen"
    # First strip explicit negative phrase spans so labels like "vocal-free"
    # or "no singing, vocals, or lyrics" don't trigger their own hard-blocker.
    cleaned = _MUSIC_NO_VOCAL_PHRASE.sub(" ", text)
    cleaned = _NEGATED_VOCAL_TERMS.sub(" ", cleaned)
    risk = _MUSIC_VOCAL_RISK.search(cleaned)
    if risk:
        return False, "vocal/lyrics metadata detected: " + risk.group(1).lower()
    if not _MUSIC_NO_VOCAL_PHRASE.search(text):
        # Narrow exception for Mixkit's own verified free MusicRecording
        # catalogue: a few drone/score records omit the instrumental tag.
        # The downloader must still run the real acoustic and cloud vocal
        # classifier before it can approve or retain this audio file.
        trusted_mixkit = (
            str(candidate.get("source") or "").casefold() == "mixkit"
            and candidate.get("license_verified") is True
            and candidate.get("music_recording_verified") is True
            and str(candidate.get("license") or "") == "Mixkit Stock Music Free License"
            and str(candidate.get("license_url") or "").startswith("https://mixkit.co/license/")
            and candidate.get("vocal_screen_required") is True
        )
        if not trusted_mixkit:
            return False, "instrumental/no-vocal evidence missing"
        return True, "verified Mixkit track deferred to mandatory real-audio vocal classifier"
    return True, "instrumental/no-vocal metadata confirmed"


def _music_candidate_compatibility(
    candidate: dict, query: str = "", style: str = "", acoustic: dict | None = None,
) -> dict:
    """Return deterministic style/query compatibility, separate from retrieval rank."""
    text = _music_metadata_text(candidate)
    q = str(query or "").lower()
    is_horror = "horror" in str(style or "").lower() or any(
        x in str(style or "").lower() for x in ("scary", "creepy", "thriller", "paranormal", "spooky")
    )
    ambient_required = _music_query_needs_ambient(q, style)
    if _music_source_was_user_rejected(candidate):
        return {"eligible": False, "score": -100.0,
                "reasons": ["previously_rejected_vocal_music_source"],
                "ambient_required": ambient_required}
    reasons: list[str] = []
    score = 0.0
    if not text:
        return {"eligible": False, "score": -5.0, "reasons": ["missing_provider_music_metadata"],
                "ambient_required": ambient_required}
    vocal_ok, vocal_reason = _music_vocal_metadata_guard(candidate)
    if not vocal_ok:
        reasons.append(vocal_reason.replace(" ", "_"))

    # Genre contradictions are hard failures for horror unless the prompt asks
    # for that genre explicitly. "metallic" texture is not the same as metal genre.
    explicit_genre = bool(_MUSIC_EXPLICIT_GENRE_TERMS.search(_strip_negated_music_terms(q)))
    genre_text = _strip_negated_music_terms(text)
    if is_horror and not explicit_genre:
        for label, pattern in _MUSIC_BAD_GENRES:
            if pattern.search(genre_text):
                reasons.append("genre_mismatch:" + label)
        # Reject generic metal/rock subgenres too (e.g. "dark drone metal").
        # A loose word-boundary check intentionally excludes "metallic texture".
        if re.search(r"\b(?:metal|rock)\b", genre_text):
            reasons.append("genre_mismatch:metal_or_rock")

    # Do not let an atmospheric query select tracks whose own metadata plainly
    # advertises a beat/percussion arrangement. Negative phrases are preserved.
    text_check = re.sub(
        r"\b(no drums?|without drums?|drumless|no percussion|without percussion|no beats?|without beats?)\b",
        " ", text,
    )
    if ambient_required and re.search(r"\b(drums?|percussion|drumbeat|beat[- ]driven|heavy beat)\b", text_check):
        reasons.append("percussion_metadata_conflicts_with_ambient_cue")

    q_words = {w for w in re.findall(r"[a-z0-9]+", q) if len(w) > 2 and w not in _MUSIC_QUERY_STOP}
    text_words = set(re.findall(r"[a-z0-9]+", text))
    overlap = len(q_words & text_words)
    score += min(4.0, 0.9 * overlap)

    # Hard plan-to-track match: if the planned query specifies multiple audible
    # dimensions, require the candidate's own provider metadata to support at
    # least two of those same dimensions. Generic evidence such as "instrumental",
    # "royalty free" or "cinematic" alone must not admit a completely different
    # song. This deliberately fails closed instead of silently substituting a
    # vaguely atmospheric track when the exact sound is not findable.
    query_cue_groups = _music_cue_groups(q)
    metadata_cue_groups = _music_cue_groups(text)
    matched_cue_groups = query_cue_groups & metadata_cue_groups

    def _terms_present(source: str, terms: tuple[str, ...]) -> list[str]:
        return [term for term in terms if re.search(r"\b" + re.escape(term) + r"\b", source)]

    planned_mood_terms = tuple(term for term in _MUSIC_CUE_GROUP_TERMS["mood"]
                               if re.search(r"\b" + re.escape(term) + r"\b", q))
    planned_texture_terms = tuple(term for term in _MUSIC_CUE_GROUP_TERMS["texture"]
                                  if re.search(r"\b" + re.escape(term) + r"\b", q))
    planned_instrument_terms = tuple(term for term in _MUSIC_CUE_GROUP_TERMS["instrument"]
                                    if re.search(r"\b" + re.escape(term) + r"\b", q))
    matched_mood_terms = _terms_present(genre_text, planned_mood_terms)
    matched_texture_terms = _terms_present(genre_text, planned_texture_terms)
    matched_instrument_terms = _terms_present(genre_text, planned_instrument_terms)

    # When the plan explicitly names both mood and sound texture, require the
    # source metadata to echo at least one planned term from BOTH dimensions.
    # Generic "cinematic"/"atmospheric" wording may support tone, but cannot
    # replace a specific texture such as ambient drone. Where the query instead
    # names an instrument, a matching named texture OR instrument can satisfy it.
    exact_cue_mismatch = bool(
        planned_mood_terms and not matched_mood_terms
        or planned_texture_terms and not matched_texture_terms and not matched_instrument_terms
        or planned_instrument_terms and not matched_instrument_terms and not matched_texture_terms
    )
    if exact_cue_mismatch or (len(query_cue_groups) >= 2 and len(matched_cue_groups) < 2):
        reasons.append("insufficient_planned_music_cue_match")
    score += min(5.0, 1.15 * sum(1 for term in _MUSIC_HORROR_POSITIVE if term in text)) if is_horror else 0.0
    if is_horror:
        # Generic 'ambient' or 'drone' is not enough: source metadata must
        # advertise an actual horror, fear, dread or suspense mood.
        strong_horror_terms = (
            "horror", "scary", "fright", "frightening", "creepy", "eerie",
            "nightmare", "nightmarish", "terror", "sinister", "dread",
            "disturbing", "ominous", "foreboding", "suspense", "suspenseful",
            "chilling", "haunting", "macabre", "unsettling", "paranormal",
        )
        if not any(re.search(r"\b" + re.escape(term) + r"\b", text) for term in strong_horror_terms):
            reasons.append("no_distinct_horror_or_suspense_mood_metadata")
        bad_vibe_hits = [term for term in _MUSIC_HORROR_NEGATIVE if re.search(r"\b" + re.escape(term) + r"\b", text)]
        if bad_vibe_hits:
            score -= 5.0 * len(bad_vibe_hits)
            reasons.append("style_mismatch:" + ",".join(bad_vibe_hits[:4]))
    if ambient_required and isinstance(acoustic, dict) and acoustic.get("rhythmic_pulse"):
        reasons.append("measured_regular_pulse_conflicts_with_ambient_cue")
        score -= 5.0
    # Prevent unrelated generic music from winning solely on popularity when a
    # specific horror cue has no overlap and no horror/atmosphere evidence.
    has_atmosphere = any(term in text for term in _MUSIC_HORROR_POSITIVE)
    if is_horror and q_words and overlap == 0 and not has_atmosphere:
        reasons.append("no_style_or_query_compatibility_evidence")
        score -= 2.0
    unique_reasons = list(dict.fromkeys(reasons))
    return {"eligible": not unique_reasons, "score": round(score, 3),
            "reasons": unique_reasons, "ambient_required": ambient_required,
            "query_overlap_terms": sorted(q_words & text_words),
            "query_cue_groups": sorted(query_cue_groups),
            "matched_cue_groups": sorted(matched_cue_groups),
            "planned_mood_terms": list(planned_mood_terms),
            "matched_mood_terms": matched_mood_terms,
            "planned_texture_terms": list(planned_texture_terms),
            "matched_texture_terms": matched_texture_terms,
            "planned_instrument_terms": list(planned_instrument_terms),
            "matched_instrument_terms": matched_instrument_terms,
            "rhythmic_pulse": bool((acoustic or {}).get("rhythmic_pulse", False))}


def _music_query_variants(query: str, style: str = "") -> list[str]:
    """Build a broader deterministic catalog query ladder around the LLM's exact cue.

    The original cue stays first and is retained for the compatibility gate.
    Search broadens its wording/providers, not the musical intent: horror drone,
    dark ambient, horror underscore, instrumental, and explicit no-vocal terms
    remain in every recovery rung.
    """
    base = " ".join(str(query or "").split())
    if not base:
        base = "dark ambient horror drone"
    out = [
        base,
        f"{base} instrumental no vocals no lyrics",
        f"{base} dark ambient horror underscore no drums no percussion no rock no metal",
        f"{base} horror background score instrumental",
        f"royalty free {base} instrumental horror background music no vocals",
        "cinematic horror score disturbing dissonant strings chilling dread low drones instrumental no vocals",
        "psychological horror suspense soundtrack scary unsettling nightmare tension instrumental no lyrics",
        "creepy eerie dark ambient horror drone soundscape ominous industrial textures instrumental",
        "frightening cinematic horror underscore eerie strings rising dread no singing no lyrics",
        "long form atmospheric horror ambience soundtrack instrumental no vocals",
    ]
    return list(dict.fromkeys(
        re.sub(r"\s+", " ", x).strip()[:180] for x in out if x
    ))[:8]


def _music_ready(rows: list[dict]) -> list[dict]:
    """Reject ambience/SFX mislabeled as music before ranking or download."""
    out = []
    for c in rows:
        score = _music_content_score(c)
        c["music_content_score"] = round(score, 2)
        if score >= 3.0:
            out.append(c)
    out.sort(key=lambda c: (
        -float(c.get("music_content_score", -100.0)),
        -float(c.get("retrieval_score", 0.0) or 0.0),
        str(c.get("candidate_id") or c.get("id") or ""),
    ))
    return out


def _sfx_ready(rows: list[dict], query: str) -> list[dict]:
    """Keep only candidates with evidence of the requested sound and no hard contradiction."""
    from . import media as _media, audio_policy as _audio_policy
    out = []
    for c in rows:
        if not _media.sfx_source_is_eligible(c):
            continue
        mismatch = _audio_policy.sfx_candidate_mismatch(query, c)
        if mismatch:
            c["sfx_semantic_reject"] = mismatch
            continue
        score = _sfx_match_score(c, query)
        c["sfx_match_score"] = round(score, 2)
        if score >= 0.60:
            out.append(c)
    out.sort(key=lambda c: (-float(c.get("sfx_match_score", 0)),
                           -float(c.get("retrieval_score", 0)),
                           str(c.get("candidate_id") or "")))
    return out


class RetrievalDirector:
    """API-only retrieval with provider diversity and the existing quality gates."""

    def search(self, query: str, kind: str, limit: int = 10,
               style: str = "", directive: dict | None = None,
               used: set[str] | None = None) -> list[dict]:
        kind = "ambience" if kind == "ambience" else str(kind)
        if kind not in ("video", "sfx", "music", "ambience"):
            return []
        if kind == "video":
            from .media import video_search_intent
            target = " ".join(str(query or "").split())
            context = str((directive or {}).get("story_title") or "")
            core = video_search_intent(target, story_context=context) or target
            video_queries = list(dict.fromkeys(x for x in (core, target) if x))
            gathered = []
            if len(video_queries) > 1:
                with ThreadPoolExecutor(max_workers=len(video_queries)) as pool:
                    futures = {
                        pool.submit(_search_variant, q, "video"): q
                        for q in video_queries
                    }
                    for future in as_completed(futures):
                        q = futures[future]
                        try:
                            found_rows = future.result() or []
                        except Exception as exc:
                            logger.debug("video API director search failed for %r: %s",
                                         q[:90], type(exc).__name__)
                            continue
                        for row in found_rows:
                            if q.casefold() != target.casefold():
                                row.setdefault("retrieval_recovery_query", q)
                                row.setdefault("retrieval_recovery_target_query", target)
                        gathered.extend(found_rows)
                rows = _merge_unique(gathered)
            else:
                rows = _search_variant(core, "video")
            rank_query = core
        else:
            rows = _search_variant(query, kind)
            rank_query = query
        if kind == "music":
            rows = _music_ready(rows)
        if kind in ("sfx", "ambience"):
            rows = _sfx_ready(rows, query)
        ranked = _rank_rows(_merge_unique(rows), rank_query, kind, style, directive, used)
        wanted = max(1, min(int(limit), 5))
        if len(ranked) < wanted:
            # One distinct-query recovery is allowed across independent APIs.
            # No duplicate-key retry is made for an empty provider response.
            recovery = next((q for q in god_healer.recovery_queries(
                query, kind, style, directive) if q and q.casefold() != query.casefold()), None)
            if recovery:
                more = _search_variant(recovery, kind, budget_s=7.0)
                if kind == "music":
                    more = _music_ready(more)
                if kind in ("sfx", "ambience"):
                    more = _sfx_ready(more, query)
                ranked = _rank_rows(_merge_unique(ranked + more), query,
                                    kind, style, directive, used)
                for candidate in ranked:
                    candidate.setdefault("retrieval_recovery_query", recovery)
        return ranked[:max(1, int(limit))]



_DIRECTOR: RetrievalDirector | None = None
def director() -> RetrievalDirector:
    global _DIRECTOR
    if _DIRECTOR is None:
        _DIRECTOR = RetrievalDirector()
    return _DIRECTOR


def search(query: str, kind: str, limit: int = 10,
           style: str = "", directive: dict | None = None,
           used: set[str] | None = None) -> list[dict]:
    """Public v2 retrieval API; never produces synthetic/offline candidates."""
    return director().search(query, kind, limit, style, directive, used)



def _search_music_bounded(query: str, count: int, style: str,
                          used: set[str] | None, budget: float) -> list[dict]:
    """Search the LLM music cue across a small, parallel, plan-preserving query set."""
    base = " ".join(str(query or "").split()) or "dark ambient horror drone"
    variants = _music_query_variants(base, style)
    distinct: list[str] = []
    seen: set[str] = set()
    for item in variants:
        q = re.sub(r"\s+", " ", str(item or "")).strip()[:180]
        if q and q.lower() not in seen:
            seen.add(q.lower())
            distinct.append(q)
        # Three concurrent catalog queries are enough for the first API wave.
        # Each provider adapter has its own concurrency cap and request budget.
        if len(distinct) >= 3:
            break
    if not distinct:
        return []
    per_query_budget = max(6.0, min(9.5, budget))
    gathered: list[dict] = []
    with ThreadPoolExecutor(max_workers=min(3, len(distinct))) as pool:
        futures = {
            pool.submit(_search_variant, q, "music", budget_s=per_query_budget): q
            for q in distinct
        }
        for future in as_completed(futures):
            try:
                rows = future.result()
            except (OSError, RuntimeError, ValueError, TypeError) as exc:
                logger.debug("bounded horror music search failed for %r: %s",
                             futures[future][:90], type(exc).__name__)
                continue
            for row in rows or []:
                row.setdefault("retrieval_recovery_query", futures[future])
            gathered.extend(rows or [])
    gathered = _merge_unique(gathered)
    musical = _music_ready(gathered)
    eligible = []
    for row in musical:
        fit = _music_candidate_compatibility(row, base, style)
        if not fit.get("eligible"):
            continue
        row["music_compatibility"] = fit
        eligible.append(row)
    ranked = _rank_rows(eligible, base, "music", style, None, used)
    logger.info(
        "bounded music fan-out version=%s query=%r variants=%d raw=%d music=%d plan-compatible=%d sources=%s",
        MUSIC_SEARCH_VERSION, base[:90], len(distinct), len(gathered), len(musical),
        len(ranked), sorted({str(x.get("source") or "unknown") for x in ranked}),
    )
    return ranked[:max(1, min(12, int(count)))]


def search_bounded(query: str, kind: str, limit: int = 8,
                   style: str = "", directive: dict | None = None,
                   used: set[str] | None = None,
                   budget_s: float = 4.5,
                   force_refresh: bool = False) -> list[dict]:
    """Single deadline-bounded API search followed by existing deterministic gates."""
    try:
        budget = max(0.5, min(12.0, float(budget_s)))
        count = max(1, min(30, int(limit)))
    except (TypeError, ValueError):
        budget, count = 4.5, 8
    kind = "ambience" if kind == "ambience" else str(kind)
    if kind not in ("video", "sfx", "music", "ambience"):
        return []
    normalized_query = " ".join(str(query or "").split())
    if kind == "video" and normalized_query:
        # Search the stock-visible core as well as the full narrative prompt.
        # This improves API recall without relaxing the original query's
        # downstream selector or five-frame real-clip verification.
        from .media import video_search_intent
        story_context = str((directive or {}).get("story_title") or "")
        visible_core = video_search_intent(
            normalized_query, story_context=story_context
        ) or normalized_query
        variants = []
        seen_queries = set()
        for candidate_query in (
            visible_core,
            normalized_query,
        ):
            candidate_query = " ".join(str(candidate_query or "").split())[:180]
            key = candidate_query.casefold()
            if candidate_query and key not in seen_queries:
                seen_queries.add(key)
                variants.append(candidate_query)
            if len(variants) >= 2:
                break
        if len(variants) > 1:
            gathered = []
            # The provider-level API adapter already runs independent services
            # concurrently. Fan out a small bounded set of distinct queries
            # concurrently too, rather than serially exhausting the stage budget.
            with ThreadPoolExecutor(max_workers=len(variants)) as pool:
                futures = {
                    pool.submit(
                        _search_variant, variant, "video",
                        budget_s=budget,
                        force_refresh=bool(force_refresh),
                    ): variant
                    for variant in variants
                }
                for future in as_completed(futures):
                    variant = futures[future]
                    try:
                        found_rows = future.result() or []
                    except Exception as exc:
                        logger.debug(
                            "bounded video API query failed for %r: %s",
                            variant[:90], type(exc).__name__,
                        )
                        continue
                    for row in found_rows:
                        if variant.casefold() != normalized_query.casefold():
                            row.setdefault("retrieval_recovery_query", variant)
                            row.setdefault("retrieval_recovery_target_query", normalized_query)
                    gathered.extend(found_rows)
            rows = _merge_unique(gathered)
            # Rank against the concise visible shot so query echo cannot
            # inflate relevance and the full narrative is not treated as tags.
            rank_query = visible_core
        else:
            rows = _search_variant(normalized_query, kind, budget_s=budget,
                                   force_refresh=bool(force_refresh))
            rank_query = visible_core
    else:
        rows = _search_variant(normalized_query, kind, budget_s=budget,
                               force_refresh=bool(force_refresh))
        rank_query = normalized_query
    if kind == "music":
        rows = _music_ready(rows)
    if kind in ("sfx", "ambience"):
        rows = _sfx_ready(rows, normalized_query)
    ranked = _rank_rows(_merge_unique(rows), rank_query, kind,
                        style, directive, used)
    return ranked[:count]


def reset_runtime() -> None:
    """Clear in-process retrieval state; API result cache and quota state persist."""
    global _DIRECTOR
    _DIRECTOR = None
    with _cache_lock:
        _memory_cache.clear()
    with _health_lock:
        _query_health.clear()
