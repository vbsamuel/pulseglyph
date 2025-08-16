import os, json, math, tempfile, subprocess, re, argparse
from pathlib import Path
from typing import List, Dict, Any, Tuple
import numpy as np
import soundfile as sf
import librosa
from tqdm import tqdm
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# ========== CONFIG ==========
SR = 16000          # audio sample rate
BIN_SEC = 1.0       # per-second binning
LOW_HZ = 20; MID_HZ = 250; HI_HZ = 2000; TOP_HZ = 8000  # band edges for 16k audio
# Keywords you care about (extend freely)
KEYWORDS = [
    r"\bfinally\b", r"\bthe result\b", r"\bwe won\b", r"\bbreaking\b",
    r"\bshocking\b", r"\bno way\b", r"\bOMG\b", r"\bwtf\b",
    r"\b\d+(\.\d+)?%\b", r"\$\d+(\,\d+)*(.\d+)?", r"\b\d{2,}\b"
]
# Lightweight toxicity lexicon (fallback)
TOX_LEXICON = [
    "idiot","stupid","dumb","hate","loser","trash","garbage","kill","die","moron",
    "sucks","bitch","bastard","asshole","racist","sexist"
]

# ========== UTILITIES ==========
def run_ffmpeg_to_wav(video_path: str, wav_path: str, sr: int = SR):
    cmd = [
        "ffmpeg","-y","-i", video_path,
        "-vn","-ac","1","-ar", str(sr), wav_path
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

def sec_bins(duration_sec: float, bin_sec: float = BIN_SEC) -> int:
    return int(math.ceil(duration_sec / bin_sec))

def frame_times(n_frames: int, hop_length: int, sr: int) -> np.ndarray:
    return (np.arange(n_frames) * hop_length) / sr

def to_bins(times: np.ndarray, values: np.ndarray, total_bins: int, bin_sec: float = BIN_SEC) -> np.ndarray:
    """Aggregate frame-level values into 1s bins using mean."""
    out = np.zeros(total_bins, dtype=float)
    counts = np.zeros(total_bins, dtype=int)
    for t, v in zip(times, values):
        b = int(t // bin_sec)
        if 0 <= b < total_bins:
            out[b] += float(v)
            counts[b] += 1
    counts[counts == 0] = 1
    return out / counts

def robust_minmax(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    lo, hi = np.percentile(x, 5), np.percentile(x, 95)
    return (x - lo) / max(hi - lo, eps)

def zscore(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return (x - np.median(x)) / (1.4826 * np.median(np.abs(x - np.median(x))) + eps)

# ========== STT (faster-whisper) ==========
def stt_words_faster_whisper(wav_path: str, device: str = "cpu", model_size: str = "tiny") -> Tuple[List[Dict], float, str]:
    """
    Returns:
      words: [{ 'start': float, 'end': float, 'word': str }]
      duration_sec
      full_text
    """
    from faster_whisper import WhisperModel
    model = WhisperModel(model_size, device=device, compute_type="int8")
    segments, info = model.transcribe(wav_path, word_timestamps=True, vad_filter=True)
    words = []
    text_parts = []
    for seg in segments:
        text_parts.append(seg.text.strip())
        if seg.words:
            for w in seg.words:
                if (w.start is not None) and (w.end is not None) and w.word:
                    words.append({"start": float(w.start), "end": float(w.end), "word": w.word})
    full_text = " ".join(text_parts).strip()
    duration = librosa.get_duration(path=wav_path)
    return words, duration, full_text

def words_per_second(words: List[Dict], total_bins: int) -> np.ndarray:
    wps = np.zeros(total_bins, dtype=float)
    for w in words:
        b = int(w["start"] // BIN_SEC)
        if 0 <= b < total_bins:
            wps[b] += 1.0
    return wps

# ========== AUDIO DSP ==========
def audio_features_per_second(wav_path: str, sr: int = SR) -> Dict[str, np.ndarray]:
    y, _sr = librosa.load(wav_path, sr=sr, mono=True)
    duration_sec = len(y) / sr
    n_bins = sec_bins(duration_sec)

    # short-time params
    n_fft = 1024
    hop = 256
    win = 1024

    # RMS
    rms = librosa.feature.rms(y=y, frame_length=win, hop_length=hop)[0]
    t_frames = frame_times(len(rms), hop, sr)
    rms_bins = to_bins(t_frames, rms, n_bins)

    # Spectral Flux (onset strength)
    flux = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    tf_flux = frame_times(len(flux), hop, sr)
    flux_bins = to_bins(tf_flux, flux, n_bins)

    # Spectral Centroid
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=n_fft, hop_length=hop)[0]
    tf_cent = frame_times(len(centroid), hop, sr)
    centroid_bins = to_bins(tf_cent, centroid, n_bins)

    # Band energies via STFT power
    S = np.abs(librosa.stft(y=y, n_fft=n_fft, hop_length=hop, window="hann"))**2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    # indices
    def band_idx(lo, hi):
        return np.where((freqs >= lo) & (freqs < hi))[0]
    idx_low = band_idx(LOW_HZ, MID_HZ)
    idx_mid = band_idx(MID_HZ, HI_HZ)
    idx_high = band_idx(HI_HZ, TOP_HZ)
    pow_low = S[idx_low, :].mean(axis=0) if idx_low.size else np.zeros(S.shape[1])
    pow_mid = S[idx_mid, :].mean(axis=0) if idx_mid.size else np.zeros(S.shape[1])
    pow_high = S[idx_high, :].mean(axis=0) if idx_high.size else np.zeros(S.shape[1])
    tf_S = frame_times(S.shape[1], hop, sr)
    band_low = to_bins(tf_S, pow_low, n_bins)
    band_mid = to_bins(tf_S, pow_mid, n_bins)
    band_high = to_bins(tf_S, pow_high, n_bins)

    return {
        "duration_sec": float(duration_sec),
        "rms": rms_bins.tolist(),
        "flux": flux_bins.tolist(),
        "centroid": centroid_bins.tolist(),
        "bandE": {
            "low": band_low.tolist(),
            "mid": band_mid.tolist(),
            "high": band_high.tolist()
        }
    }

# ========== SENTENCE SEGMENTATION FROM WORD GAPS ==========
def sentences_from_words(words: List[Dict], gap_ms: float = 300.0) -> List[Dict]:
    """
    Split into sentences by gap >= gap_ms.
    Returns list of {start, end, text}
    """
    if not words:
        return []
    words_sorted = sorted(words, key=lambda w: w["start"])
    s_idx = 0
    sents = []
    buf = [words_sorted[0]["word"]]
    s_start = words_sorted[0]["start"]
    last_end = words_sorted[0]["end"]
    for w in words_sorted[1:]:
        gap = (w["start"] - last_end) * 1000.0
        if gap >= gap_ms:
            sents.append({"start": s_start, "end": last_end, "text": " ".join(buf)})
            buf = [w["word"]]
            s_start = w["start"]
        else:
            buf.append(w["word"])
        last_end = w["end"]
    sents.append({"start": s_start, "end": last_end, "text": " ".join(buf)})
    # clamp 1–6 s per sentence (split or merge lightly if needed)
    out = []
    for s in sents:
        dur = s["end"] - s["start"]
        if dur < 1.0:
            s["end"] = s["start"] + 1.0
        elif dur > 6.0:
            # split long sentences into ~3s chunks
            n = int(math.ceil(dur / 3.0))
            for i in range(n):
                cs = s["start"] + i * 3.0
                ce = min(s["start"] + (i+1)*3.0, s["end"])
                out.append({"start": cs, "end": ce, "text": s["text"]})
            continue
        out.append(s)
    return out

def broadcast_sentence_scores(sents: List[Dict], scores: List[float], n_bins: int) -> np.ndarray:
    out = np.zeros(n_bins, dtype=float)
    for s, score in zip(sents, scores):
        b0 = int(s["start"] // BIN_SEC)
        b1 = int(s["end"]   // BIN_SEC)
        for b in range(b0, min(b1+1, n_bins)):
            out[b] = max(out[b], score)  # max-broadcast to emphasize peaks
    return out

# ========== SENTIMENT & KEYWORDS ==========
def sentiment_scores(sents: List[Dict]) -> List[float]:
    analyzer = SentimentIntensityAnalyzer()
    out = []
    for s in sents:
        comp = analyzer.polarity_scores(s["text"])["compound"]  # [-1,1]
        out.append((comp + 1) / 2.0)  # map to [0,1]
    return out

def keyword_score(text: str) -> float:
    score = 0
    for pat in KEYWORDS:
        if re.search(pat, text, flags=re.IGNORECASE):
            score += 1
    # normalize by possible hits (cap at 1.0)
    return float(min(1.0, score / max(3, len(KEYWORDS)//6)))

def keyword_scores(sents: List[Dict]) -> List[float]:
    return [keyword_score(s["text"]) for s in sents]

# ========== TOXICITY ==========
def toxicity_lexicon_score(text: str) -> float:
    t = text.lower()
    hits = sum(1 for w in TOX_LEXICON if w in t)
    return float(min(1.0, hits / 3.0))  # cap

def toxicity_scores(sents: List[Dict], use_hf: bool = False) -> List[float]:
    if not use_hf:
        return [toxicity_lexicon_score(s["text"]) for s in sents]
    # Optional: HF pipeline (unitary/toxic-bert)
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, TextClassificationPipeline
    tok = AutoTokenizer.from_pretrained("unitary/toxic-bert")
    mdl = AutoModelForSequenceClassification.from_pretrained("unitary/toxic-bert")
    pipe = TextClassificationPipeline(model=mdl, tokenizer=tok, return_all_scores=True, top_k=None)
    out = []
    for s in sents:
        preds = pipe(s["text"][:512])[0]
        # try to find "toxic" label, else fallback to max non-neutral
        score = 0.0
        for p in preds:
            if "toxic" in p["label"].lower():
                score = float(p["score"])
                break
        out.append(score)
    return out

# ========== MAIN PIPE ==========
def process_video(video_path: str, use_hf_toxicity: bool = False) -> Dict[str, Any]:
    video_id = Path(video_path).stem
    with tempfile.TemporaryDirectory() as td:
        wav_path = os.path.join(td, "audio.wav")
        run_ffmpeg_to_wav(video_path, wav_path, SR)

        # STT
        words, duration_sec, full_text = stt_words_faster_whisper(wav_path, device="cpu", model_size="tiny")
        n_bins = sec_bins(duration_sec)

        # WPS
        wps = words_per_second(words, n_bins)

        # Audio DSP
        dsp = audio_features_per_second(wav_path, SR)
        # Ensure bin length alignment
        def fitlen(arr, n=n_bins):
            a = np.array(arr, dtype=float)
            if len(a) < n:
                a = np.pad(a, (0, n-len(a)))
            elif len(a) > n:
                a = a[:n]
            return a
        rms = fitlen(dsp["rms"]); flux = fitlen(dsp["flux"]); centroid = fitlen(dsp["centroid"])
        band_low = fitlen(dsp["bandE"]["low"]); band_mid = fitlen(dsp["bandE"]["mid"]); band_high = fitlen(dsp["bandE"]["high"])

        # Sentences -> sentiment, keywords, toxicity
        sents = sentences_from_words(words, gap_ms=300.0)
        sent_vals = sentiment_scores(sents)
        key_vals  = keyword_scores(sents)
        tox_vals  = toxicity_scores(sents, use_hf=use_hf_toxicity)

        sentiment_bin = broadcast_sentence_scores(sents, sent_vals, n_bins)
        keyword_bin   = broadcast_sentence_scores(sents, key_vals,  n_bins)
        toxicity_bin  = broadcast_sentence_scores(sents, tox_vals,  n_bins)

        # Package
        features = {
            "rms": rms.round(4).tolist(),
            "flux": flux.round(4).tolist(),
            "centroid": centroid.round(2).tolist(),
            "bandE": {
                "low": band_low.round(4).tolist(),
                "mid": band_mid.round(4).tolist(),
                "high": band_high.round(4).tolist()
            },
            "wps": np.array(wps).round(3).tolist(),
            "sentiment": np.array(sentiment_bin).round(3).tolist(),
            "keyword": np.array(keyword_bin).round(3).tolist(),
            "toxicity": np.array(toxicity_bin).round(3).tolist()
            # "emotion": []  # add later if you have it
            # "motion":  []  # add later if you compute it
        }

        return {
            "video_id": video_id,
            "duration_sec": round(float(duration_sec), 2),
            "transcript": full_text,
            "features": features
        }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", help="Path to a single video file (mp4, mov, etc.)")
    ap.add_argument("--indir", help="Directory of videos to batch process")
    ap.add_argument("--out", help="Output file or directory", required=True)
    ap.add_argument("--tox_model", action="store_true", help="Use HF toxic-bert (heavier). Default uses lexicon.")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True) if args.indir else None

    if args.video:
        data = process_video(args.video, use_hf_toxicity=args.tox_model)
        out_path = args.out if args.out.endswith(".json") else f"{args.out}.json"
        with open(out_path, "w") as f:
            json.dump(data, f, ensure_ascii=False)
        print(f"Saved: {out_path}")
    elif args.indir:
        vids = [str(p) for p in Path(args.indir).glob("*.*") if p.suffix.lower() in [".mp4",".mov",".mkv",".m4v",".webm"]]
        for vp in tqdm(vids, desc="Processing"):
            res = process_video(vp, use_hf_toxicity=args.tox_model)
            with open(os.path.join(args.out, f"{Path(vp).stem}.json"), "w") as f:
                json.dump(res, f, ensure_ascii=False)
        print(f"Saved JSONs to: {args.out}")
    else:
        print("Provide --video or --indir")

if __name__ == "__main__":
    main()
