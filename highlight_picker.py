#!/usr/bin/env python3
"""
Rules + Claude pipeline (cost-conscious & precise) — extended with NLP & laughter cues
and robust LLM handling (auto/off/on + old/new Anthropic SDK compatibility).

Usage example:
  python highlight_picker.py --infile batch_features.json --outfile highlights.json --window-sec 5 --csv --llm auto
"""

import os, json, math, time, argparse, logging, re
from typing import Any, Dict, List, Optional
import numpy as np

# Optional deps for LLM path:
try:
    from anthropic import Anthropic, APIStatusError
    HAVE_ANTHROPIC = True
except Exception:
    Anthropic = None
    APIStatusError = Exception
    HAVE_ANTHROPIC = False

try:
    from jsonschema import validate, ValidationError
    HAVE_JSONSCHEMA = True
except Exception:
    def validate(*a, **k): return None
    class ValidationError(Exception): pass
    HAVE_JSONSCHEMA = False

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("rules+claude")

# --------------------- utils ---------------------
def _mad(x: np.ndarray) -> float:
    if x.size == 0: return 1e-6
    m = np.median(x); return float(np.median(np.abs(x - m)) + 1e-6)

def _z(x: np.ndarray) -> np.ndarray:
    if x.size == 0: return x
    m = np.median(x); s = 1.4826 * _mad(x); return (x - m) / (s if s > 0 else 1e-6)

def _movavg(x: np.ndarray, k: int) -> np.ndarray:
    if k <= 1 or x.size == 0: return x
    return np.convolve(x, np.ones(int(k))/int(k), mode='same')

def _pct(x: np.ndarray, q: float) -> float:
    return 0.0 if x.size == 0 else float(np.percentile(x, q))

def _np(arr: Any, start: int, end: int, ndigits: int) -> np.ndarray:
    if arr is None: return np.zeros(0)
    a = np.array(arr, dtype=float)
    a = a[np.isfinite(a)]
    a = a[:end]
    a = a[start:end]
    if a.size == 0: return a
    return np.round(a, ndigits)

def _clean_array(a: Any, ndigits: int) -> List[float]:
    if a is None: return []
    out = []
    for v in list(a):
        try:
            x = float(v)
            if math.isfinite(x): out.append(round(x, ndigits))
        except Exception:
            pass
    return out

# --------------------- core audio rules ---------------------
def frequency_deviation(centroid, band_low, band_mid, band_high, start, end) -> float:
    seg = slice(start, end)
    c = np.array(centroid, dtype=float)[seg] if centroid else np.zeros(0)
    L = lambda a: np.log1p(np.maximum(np.array(a, dtype=float)[seg] if a else np.zeros(0), 0.0))
    bL, bM, bH = L(band_low), L(band_mid), L(band_high)
    n = end - start
    if n < 12: return 0.0
    k = min(5, n//3 if n//3 > 0 else 1)
    def dev_pair(x, floor):
        if x.size < k: return 0.0
        x1, x2 = np.median(x[:k]), np.median(x[-k:])
        return abs(x2 - x1) / max(x1, floor)
    dev_c  = dev_pair(c, 50.0) if c.size else 0.0
    dev_bL = dev_pair(bL, 0.1)
    dev_bM = dev_pair(bM, 0.1)
    dev_bH = dev_pair(bH, 0.1)
    dev = max(dev_c, dev_bL, dev_bM, dev_bH)
    return float(np.clip(dev / 0.5, 0, 1))

def dramatic_pause_score(rms, flux, start, end) -> float:
    r = np.array(rms, dtype=float)[start:end] if rms else np.zeros(0)
    f = np.array(flux, dtype=float)[start:end] if flux else np.zeros(0)
    if r.size < 4 or f.size == 0: return 0.0
    med = np.median(r)
    tau = max(0.03, 0.4 * med)
    silent = r < tau
    q90 = _pct(f, 90)
    score = 0.0
    for i in range(1, silent.size):
        if silent[i-1] and not silent[i]:
            j = min(i+1, f.size-1)
            baseline = np.median(f[max(0, i-3):i]) if i>0 else 0.0
            surge = (f[j] >= q90) or ((f[j] - baseline) >= 2.0 * _mad(f))
            if surge:
                s = (f[j] - np.median(f)) / (q90 - np.median(f) + 1e-6)
                score = max(score, float(np.clip(s, 0, 1)))
    return score

def chaos_steepness_score(rms, flux, wps=None, motion=None, start=0, end=0) -> float:
    r = _z(_np(rms, start, end, 4))
    f = _z(_np(flux, start, end, 4))
    parts = []
    if f.size > 1: parts.append(np.abs(np.diff(f)))
    if r.size > 1: parts.append(np.abs(np.diff(r)))
    if wps is not None:
        w = _z(_np(wps, start, end, 2))
        if w.size > 1: parts.append(np.abs(np.diff(w)))
    if motion is not None:
        m = _z(_np(motion, start, end, 3))
        if m.size > 1: parts.append(np.abs(np.diff(m)))
    if not parts: return 0.0
    L = min(len(p) for p in parts)
    D = np.vstack([p[:L] for p in parts]).mean(axis=0)
    C = _movavg(D, k=2)
    if C.size <= 1: return 0.0
    slope = np.diff(C)
    if slope.size == 0: return 0.0
    peak_idx = int(np.argmax(C))
    late_ok = (peak_idx >= int(0.7 * len(C)))
    steep = float(np.max(slope))
    base = 0.4
    return float(np.clip((steep / base) if late_ok else 0.0, 0, 1))

# --------------------- NEW: NLP & laughter window scores ---------------------
def sentiment_spike_score(sentiment, start, end) -> float:
    s = np.array(sentiment, dtype=float)[start:end] if sentiment else np.zeros(0)
    if s.size == 0: return 0.0
    z = _z(s)
    peak = float(np.max(np.abs(z))) if z.size else 0.0
    return float(np.clip(peak / 3.0, 0, 1))

def keyword_burst_score(keyword, start, end) -> float:
    k = np.array(keyword, dtype=float)[start:end] if keyword else np.zeros(0)
    if k.size == 0: return 0.0
    frac_hi = float(np.mean(k >= 0.6))
    topk = np.sort(k)[-max(1, int(len(k)*0.2)):]
    top_mean = float(np.mean(topk)) if topk.size else 0.0
    score = 0.6*frac_hi + 0.4*top_mean
    return float(np.clip(score, 0, 1))

def laughter_proxy_score(rms, flux, start, end) -> float:
    r = np.array(rms, dtype=float)[start:end] if rms else np.zeros(0)
    f = np.array(flux, dtype=float)[start:end] if flux else np.zeros(0)
    if r.size == 0 or f.size == 0: return 0.0
    med_r, mad_r = np.median(r), _mad(r)
    med_f = np.median(f)
    loud = r >= (med_r + mad_r)
    change = f >= med_f
    hits = (loud & change).astype(int)
    clusters = 0; run = 0
    for h in hits:
        if h: run += 1
        else:
            if run >= 2: clusters += 1
            run = 0
    if run >= 2: clusters += 1
    density = float(np.mean(hits))
    score = 0.5 * density + 0.5 * float(min(clusters, 3)/3.0)
    return float(np.clip(score, 0, 1))

# --------------------- window scan (6 cues) ---------------------
def scan_best_window(feats: Dict[str, Any], duration_sec: float, win_sec=30, stride_sec=8) -> Dict[str, Any]:
    N = int(math.ceil(float(duration_sec)))
    if N <= 1:
        return {"start": 0, "end": N, "score": 0.0, "fd": 0.0, "dp": 0.0, "chaos": 0.0, "sent":0.0,"kw":0.0,"laugh":0.0}

    rms = feats.get("rms", [])
    flux = feats.get("flux", [])
    cent = feats.get("centroid", [])
    band = feats.get("bandE", {}) or {}
    low, mid, high = band.get("low", []), band.get("mid", []), band.get("high", [])
    wps = feats.get("wps")
    motion = feats.get("motion")
    sentiment = feats.get("sentiment")
    keyword = feats.get("keyword")

    has_audio = bool(rms or flux or cent or low or mid or high)

    W = int(win_sec); S = int(stride_sec)
    candidates = []
    for s in range(0, max(1, N-W+1), max(1, S)):
        e = min(s + W, N)
        if has_audio:
            fd = frequency_deviation(cent, low, mid, high, s, e)
            dp = dramatic_pause_score(rms, flux, s, e)
            ch = chaos_steepness_score(rms, flux, wps, motion, s, e)
        else:
            fd = dp = ch = 0.0
        sent = sentiment_spike_score(sentiment, s, e)
        kw   = keyword_burst_score(keyword, s, e)
        laugh = laughter_proxy_score(rms, flux, s, e) if has_audio else 0.0

        score = (0.18*fd + 0.22*dp + 0.25*ch + 0.15*sent + 0.10*kw + 0.10*laugh)
        candidates.append({"start": s, "end": e, "fd": fd, "dp": dp, "chaos": ch, "sent": sent, "kw": kw, "laugh": laugh, "score": score})

    best = max(candidates, key=lambda x: x["score"]) if candidates else None
    if not best or best["score"] <= 0.0:
        return {"start": 0, "end": N, "score": 0.0, "fd": 0.0, "dp": 0.0, "chaos": 0.0, "sent":0.0,"kw":0.0,"laugh":0.0}
    return best

# --------------------- 1s refinement & deterministic pick ---------------------
def refine_window_features(words: List[Dict[str,Any]], win_start: int, win_end: int, bin_sec: int = 1):
    dur = max(0, win_end - win_start)
    n = max(1, int(math.ceil(dur / bin_sec)))
    texts = ["" for _ in range(n)]
    probs = [[] for _ in range(n)]
    for w in words or []:
        st = float(w.get("start",0.0))
        if win_start <= st < win_end:
            b = int(math.floor((st - win_start) / bin_sec))
            if 0 <= b < n:
                texts[b] += (" " + str(w.get("text","")))
                probs[b].append(float(w.get("prob",1.0)))
    mean_prob = [float(np.mean(p)) if p else 1.0 for p in probs]

    POS = {"love","awesome","amazing","great","wow","omg","hype","win","perfect","nice","good"}
    NEG = {"hate","bad","awful","terrible","nope","fail","worst","ugh","cringe","lame","boring"}
    def cheap_sentiment_score(t: str) -> float:
        s = t.lower()
        pos = sum(s.count(w) for w in POS); neg = sum(s.count(w) for w in NEG)
        if pos==0 and neg==0: return 0.0
        return max(-1.0, min(1.0, (pos - neg) / max(1.0, pos + neg)))
    from rapidfuzz import fuzz
    MEME = ["no way","wait","bro","dude","oh my god","plot twist","i can't","i cant","what just happened","bruh","nah","say less","this is wild","hold up"]
    def keyword_signal(texts):
        out = []
        for t in texts:
            m = max((fuzz.partial_ratio(t.lower(), k) * 0.01 for k in MEME), default=0.0)
            out.append(round(float(m),3))
        return out
    def surprise_proxy(texts, mean_prob):
        out = []
        for txt, p in zip(texts, mean_prob):
            t = txt.strip().lower(); hits = 0
            if "!" in t or "?" in t: hits += 1
            if any(x in t for x in ["wait","no way","what","omg","bro","bruh","nah","woah","whoa"]): hits += 1
            conf_penalty = max(0.0, 1.0 - float(p))
            score = min(1.0, 0.4*hits + 0.6*conf_penalty)
            out.append(round(score,3))
        return out

    return {
        "sentiment": [round(cheap_sentiment_score(t),3) for t in texts],
        "keyword":   keyword_signal(texts),
        "wps":       surprise_proxy(texts, mean_prob)
    }

def deterministic_peak_highlight(feats_window: Dict[str, Any], L_sec: float) -> Dict[str, float]:
    parts = []
    def z(v):
        a = np.array(v, dtype=float)
        if a.size == 0: return None
        m = np.median(a); s = 1.4826*np.median(np.abs(a-m))+1e-6
        return (a-m)/s
    for key, w in [("rms",0.30), ("flux",0.20), ("wps",0.15), ("sentiment",0.20), ("keyword",0.10), ("emotion",0.05)]:
        v = feats_window.get(key)
        if v is None or len(v)==0: continue
        zv = z(v)
        if zv is None: continue
        parts.append(w * zv[:len(zv)])
    if not parts:
        return {"startSec": 0.0, "endSec": min(L_sec, 5.0), "peak": 0.0, "confidence": 0.0}
    L = min(len(p) for p in parts)
    H = np.vstack([p[:L] for p in parts]).sum(axis=0)
    Hs = _movavg(H, k=3)
    peak_idx = int(np.argmax(Hs))
    peak = float(Hs[peak_idx])
    med = float(np.median(Hs)); mad = float(np.median(np.abs(Hs-med))+1e-6)
    conf = (peak - med) / (1.4826*mad + 1e-6)
    half = int(max(0, round(L_sec/2)))
    s = max(0, peak_idx - half); e = min(len(Hs), s + int(round(L_sec)))
    return {"startSec": float(s), "endSec": float(e), "peak": peak, "confidence": float(conf)}

# --------------------- LLM prompt & schema ---------------------
PROMPT = """You are a highlight picker for short-form videos.

You receive a single candidate WINDOW (cropped arrays) for each video.
Keys (arrays are per second for the window): rms, flux, centroid, bandE.low/.mid/.high, wps, sentiment, keyword, emotion (optional), motion (optional).

Rules:
1) Normalize available signals per window using robust z (median/MAD).
2) Build H[t] with these target weights (renormalize over available signals):
   RMS 0.30, Flux 0.20, WPS 0.15, Sentiment 0.20, Keyword 0.10, Emotion 0.05
   - If flux missing, use ΔRMS instead. If emotion missing, redistribute weight proportionally.
3) Smooth H[t] with 3s moving average.
4) Pick the peak (argmax H[t]). Return a WINDOW of length L seconds centered at the peak
   (L is provided by the user and must be clamped to [0, window_duration]).
   If multiple peaks tie, choose earliest or the one with higher instantaneous Flux/ΔRMS.
5) Explainability: at peak, list top 2 contributing normalized features by absolute value.

Output JSON ONLY:
{
  "video_id": "string",
  "category": "string",
  "highlight": {"startSec": number, "endSec": number},
  "peakScore": number,
  "topSignals": ["string","string"]
}
"""

SCHEMA = {
    "type": "array",
    "items": {
        "type": "object",
        "required": ["video_id","category","highlight","peakScore","topSignals"],
        "properties": {
            "video_id": {"type":"string"},
            "category": {"type":"string"},
            "peakScore": {"type":"number"},
            "topSignals": {"type":"array","minItems":1,"items":{"type":"string"}},
            "highlight": {
                "type":"object",
                "required":["startSec","endSec"],
                "properties":{
                    "startSec":{"type":"number","minimum":0},
                    "endSec":{"type":"number","minimum":0}
                },
                "additionalProperties": False
            }
        },
        "additionalProperties": False
    }
}

def _extract_json_array(text: str) -> str:
    """Pull the first top-level JSON array from a text blob."""
    i = text.find('[')
    j = text.rfind(']')
    if i != -1 and j != -1 and j > i:
        return text[i:j+1]
    raise json.JSONDecodeError("No JSON array found", text, 0)

def call_claude(anth: Anthropic, model: str, batch_payload: List[Dict[str, Any]],
                window_len_sec: float, temperature: float, max_tokens: int, retries: int = 4) -> List[Dict[str, Any]]:
    """
    Works with both new Anthropic SDKs (response_format) and old ones (no response_format).
    """
    attempt = 0
    while True:
        try:
            # Try new-style with response_format
            try:
                msg = anth.messages.create(
                    model=model,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    system=PROMPT,
                    response_format={"type":"json"},
                    messages=[{
                        "role":"user",
                        "content":[
                            {"type":"text","text": f"Pick a highlight of length L={window_len_sec:.2f}s for each item below. Return JSON array only."},
                            {"type":"input_json","input_json": batch_payload}
                        ]
                    }]
                )
                text = "".join(getattr(part, "text", "") for part in msg.content)
                return json.loads(text)
            except TypeError:
                # Old SDK path: no response_format; ask for JSON and extract
                msg = anth.messages.create(
                    model=model,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    system=PROMPT + "\nReturn JSON array only. No prose.",
                    messages=[{
                        "role":"user",
                        "content":[
                            {"type":"text","text": f"Pick a highlight of length L={window_len_sec:.2f}s for each item below. Return JSON array only."},
                            {"type":"text","text": json.dumps(batch_payload, ensure_ascii=False)}
                        ]
                    }]
                )
                text = "".join(getattr(part, "text", "") for part in msg.content)
                json_str = _extract_json_array(text)
                return json.loads(json_str)
        except (APIStatusError, json.JSONDecodeError) as e:
            attempt += 1
            if attempt > retries: raise
            backoff = min(2 ** attempt, 20)
            log.warning("API/parse error (%s). retrying in %ss (%d/%d)...", type(e).__name__, backoff, attempt, retries)
            time.sleep(backoff)

def validate_results(res: List[Dict[str, Any]]):
    if HAVE_JSONSCHEMA:
        validate(res, SCHEMA)
    for r in res:
        s = float(r["highlight"]["startSec"]); e = float(r["highlight"]["endSec"])
        if e <= s:
            raise ValidationError(f"endSec <= startSec for {r.get('video_id','?')}")

# --------------------- main ---------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--infile", default="batch_features.json")
    ap.add_argument("--outfile", default="highlights.json")
    ap.add_argument("--csv", action="store_true")
    ap.add_argument("--model", default="claude-3-5-sonnet-20240620")
    ap.add_argument("--batch-size", type=int, default=20)
    ap.add_argument("--max-tokens", type=int, default=4000)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--rules-win-sec", type=int, default=30)
    ap.add_argument("--rules-stride-sec", type=int, default=8)
    ap.add_argument("--window-sec", type=float, default=5.0, help="Highlight length L returned or picked")
    ap.add_argument("--conf-threshold", type=float, default=3.0, help="MAD-z confidence to skip LLM")
    ap.add_argument("--llm", choices=["auto","off","on"], default="auto",
                    help="Use Claude fallback: auto (if installed & key), off (never), on (require)")
    args = ap.parse_args()

    rows = json.load(open(args.infile))
    if not isinstance(rows, list):
        raise SystemExit("Input must be a list.")

    want_llm = args.llm
    have_key = bool(os.environ.get("ANTHROPIC_API_KEY"))
    can_llm = HAVE_ANTHROPIC and have_key

    if want_llm == "on" and not can_llm:
        raise SystemExit("LLM is required (--llm on) but anthropic not installed or API key missing.")
    if want_llm == "auto" and not can_llm:
        log.info("LLM auto: anthropic not available or no API key; will use deterministic only.")
    if want_llm == "off":
        log.info("LLM disabled by flag; using deterministic only.")

    anth = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY")) if can_llm else None

    pending_for_llm: List[Dict[str, Any]] = []
    final_out: List[Dict[str, Any]] = []

    # First pass: pick window, refine NLP at 1s, try deterministic cut
    for it in rows:
        vid = str(it.get("video_id","")); cat = str(it.get("category",""))
        dur = float(it.get("duration_sec",0.0))
        feats = it.get("features",{}) or {}
        best = scan_best_window(feats, dur, win_sec=args.rules_win_sec, stride_sec=args.rules_stride_sec)
        win_start, win_end = int(best["start"]), int(best["end"])

        band = feats.get("bandE", {}) or {}
        cropped = {
            "rms":       _clean_array(np.array(feats.get("rms", []), dtype=float)[win_start:win_end], 4),
            "flux":      _clean_array(np.array(feats.get("flux", []), dtype=float)[win_start:win_end], 4),
            "centroid":  _clean_array(np.array(feats.get("centroid", []), dtype=float)[win_start:win_end], 1),
            "bandE": {
                "low":   _clean_array(np.array(band.get("low", []), dtype=float)[win_start:win_end], 2),
                "mid":   _clean_array(np.array(band.get("mid", []), dtype=float)[win_start:win_end], 2),
                "high":  _clean_array(np.array(band.get("high", []), dtype=float)[win_start:win_end], 3),
            },
            "wps":       _clean_array(np.array(feats.get("wps", []), dtype=float)[win_start:win_end], 2) if "wps" in feats else [],
            "sentiment": _clean_array(np.array(feats.get("sentiment", []), dtype=float)[win_start:win_end], 3) if "sentiment" in feats else [],
            "keyword":   _clean_array(np.array(feats.get("keyword", []), dtype=float)[win_start:win_end], 3) if "keyword" in feats else [],
            "emotion":   _clean_array(np.array(feats.get("emotion", []), dtype=float)[win_start:win_end], 3) if "emotion" in feats else [],
            "motion":    _clean_array(np.array(feats.get("motion", []), dtype=float)[win_start:win_end], 3) if "motion" in feats else [],
        }

        words = it.get("asr_words")
        if words:
            refined = refine_window_features(words, win_start, win_end, bin_sec=1)
            for k in ["sentiment","keyword","wps"]:
                cropped[k] = refined[k]

        pick = deterministic_peak_highlight(
            {**{k:v for k,v in cropped.items() if k!="bandE"},
             **{"bandE.low":cropped["bandE"]["low"], "bandE.mid":cropped["bandE"]["mid"], "bandE.high":cropped["bandE"]["high"]}},
            L_sec=float(args.window_sec)
        )

        if pick["confidence"] >= args.conf_threshold or (want_llm in ["off"] or not can_llm):
            # Use deterministic
            top = ["deterministic","no-LLM"] if (want_llm in ["off"] or not can_llm) else ["deterministic","high-confidence"]
            final_out.append({
                "video_id": vid,
                "category": cat,
                "highlight": {
                    "startSec": float(win_start + pick["startSec"]),
                    "endSec":   float(win_start + pick["endSec"])
                },
                "peakScore": float(pick["peak"]),
                "topSignals": top
            })
        else:
            # queue for LLM
            pending_for_llm.append({
                "video_id": vid,
                "category": cat,
                "window": {"start": win_start, "end": win_end, "duration": float(max(0, win_end - win_start))},
                "features": {
                    "rms": cropped["rms"], "flux": cropped["flux"], "centroid": cropped["centroid"],
                    "bandE": {"low": cropped["bandE"]["low"], "mid": cropped["bandE"]["mid"], "high": cropped["bandE"]["high"]},
                    "wps": cropped["wps"], "sentiment": cropped["sentiment"], "keyword": cropped["keyword"],
                    "emotion": cropped.get("emotion", []), "motion": cropped.get("motion", [])
                }
            })

    # Second pass: call Claude only if needed and allowed
    if pending_for_llm:
        if want_llm == "off" or not can_llm:
            # fall back to deterministic low-confidence picks for all pending
            log.info("LLM not available; falling back to deterministic for %d items.", len(pending_for_llm))
            for b in pending_for_llm:
                L = int(round(args.window_sec))
                # simple center cut if we got here (already refined arrays exist)
                H = np.array(b["features"].get("wps", []), dtype=float)
                idx0 = int(max(0, (len(H)//2) - L//2))
                start_rel = idx0; end_rel = min(len(H), idx0+L)
                final_out.append({
                    "video_id": b["video_id"],
                    "category": b["category"],
                    "highlight": {
                        "startSec": float(b["window"]["start"] + start_rel),
                        "endSec":   float(b["window"]["start"] + end_rel)
                    },
                    "peakScore": 0.0,
                    "topSignals": ["deterministic","low-confidence"]
                })
        else:
            def chunks(lst, n):
                for i in range(0, len(lst), n): yield lst[i:i+n]
            all_llm: List[Dict[str, Any]] = []
            for batch in chunks(pending_for_llm, 20):
                res = call_claude(
                    anth=anth, model=args.model, batch_payload=batch,
                    window_len_sec=float(args.window_sec),
                    temperature=args.temperature, max_tokens=args.max_tokens
                )
                for r in res:
                    match = next((b for b in batch if b["video_id"] == r["video_id"]), None)
                    if match:
                        offset = match["window"]["start"]
                        r["highlight"]["startSec"] = float(offset + r["highlight"]["startSec"])
                        r["highlight"]["endSec"]   = float(offset + r["highlight"]["endSec"])
                validate_results(res)
                all_llm.extend(res)
            final_out.extend(all_llm)

    # Validate & write
    try:
        validate_results(final_out)
    except Exception as e:
        log.warning("Validation warning: %s", e)
    with open(args.outfile, "w") as f:
        json.dump(final_out, f, ensure_ascii=False)
    log.info("Wrote %s (%d items).", args.outfile, len(final_out))

    # Optional CSV
    try:
        if args.csv:
            import csv
            with open("highlights.csv","w",newline="") as f:
                w = csv.writer(f)
                w.writerow(["video_id","category","startSec","endSec","peakScore","topSignals"])
                for r in final_out:
                    w.writerow([
                        r["video_id"], r.get("category",""),
                        r["highlight"]["startSec"], r["highlight"]["endSec"],
                        r.get("peakScore", 0.0), "|".join(r.get("topSignals", []))
                    ])
            log.info("Wrote highlights.csv")
    except Exception as e:
        log.warning("CSV write skipped: %s", e)

if __name__ == "__main__":
    main()
