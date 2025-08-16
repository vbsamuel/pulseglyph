# streamlit_video_gold_labeler.py
import os, re, math
from typing import List, Dict, Tuple, Optional

import numpy as np
import pandas as pd
import streamlit as st

# ----------------------- helpers -----------------------
VIDEO_EXTS = (".mp4", ".mov", ".mkv", ".webm")

def scan_categories(base_dir: str) -> Dict[str, List[str]]:
    """
    Scan base_dir for subfolders; each subfolder is a 'category'.
    Return {category: [absolute video paths]}
    """
    cats: Dict[str, List[str]] = {}
    if not os.path.isdir(base_dir):
        return cats
    for root, dirs, files in os.walk(base_dir):
        # category = first-level subdir under base_dir
        rel = os.path.relpath(root, base_dir)
        if rel == ".":
            # skip the base dir files; we want categorized subfolders
            continue
        category = rel.split(os.sep)[0]
        for f in files:
            if f.lower().endswith(VIDEO_EXTS):
                cats.setdefault(category, []).append(os.path.join(root, f))
    # sort for stable order
    for k in list(cats.keys()):
        cats[k] = sorted(cats[k])
    return dict(sorted(cats.items()))

def video_id_from_path(path: str) -> str:
    """Use the filename (without extension) as video_id."""
    base = os.path.basename(path)
    name, _ = os.path.splitext(base)
    # keep as-is (your highlight files already use names like dad_jokes_01_... etc.)
    return name

def ensure_gold_csv(path: str):
    if not os.path.exists(path):
        pd.DataFrame(columns=["video_id","category","startSec","endSec"]).to_csv(path, index=False)

def load_gold(path: str) -> pd.DataFrame:
    ensure_gold_csv(path)
    try:
        df = pd.read_csv(path)
    except Exception:
        df = pd.DataFrame(columns=["video_id","category","startSec","endSec"])
    for col in ["video_id","category"]:
        if col not in df.columns:
            df[col] = ""
    for col in ["startSec","endSec"]:
        if col not in df.columns:
            df[col] = np.nan
    return df[["video_id","category","startSec","endSec"]]

def save_gold(path: str, df: pd.DataFrame):
    df.to_csv(path, index=False)

def iou(a: Tuple[float,float], b: Tuple[float,float]) -> float:
    s1, e1 = a; s2, e2 = b
    inter = max(0.0, min(e1,e2) - max(s1,s2))
    union = max(e1,e2) - min(s1,s2)
    return 0.0 if union <= 0 else inter/union

def load_picker_csv(path: str) -> Optional[pd.DataFrame]:
    if not path or not os.path.exists(path):
        return None
    try:
        df = pd.read_csv(path)
        # normalize columns if needed
        need = {"video_id","startSec","endSec"}
        if not need.issubset(set(df.columns)):
            return None
        return df
    except Exception:
        return None

# ----------------------- UI -----------------------
st.set_page_config(page_title="Video Gold Labeler", layout="wide")
st.title("🎯 Gold Labeler for Video Highlights")

with st.sidebar:
    st.header("Folders & Files")
    base_dir = st.text_input("Base directory (contains category folders)", value=".")
    gold_csv = st.text_input("Gold CSV path", value="gold_labels.csv")
    picker_csv = st.text_input("Picker suggestions CSV (optional)", value="")  # e.g., highlights.csv

    st.header("Labeling")
    snap_len = st.checkbox("Snap to fixed length", value=True)
    fixed_len = st.number_input("Fixed length (sec)", value=5.0, min_value=1.0, max_value=60.0, step=0.5)
    default_len = st.number_input("Default new label length (sec)", value=5.0, min_value=1.0, max_value=60.0, step=0.5)

# scan categories & videos
cat_map = scan_categories(base_dir)
if not cat_map:
    st.warning("No category folders with videos found. Point 'Base directory' to the parent of folders like 'dad_jokes/', 'sports_highlights/', etc.")
    st.stop()

all_rows = []
for cat, vids in cat_map.items():
    for p in vids:
        all_rows.append({"category": cat, "video_path": p, "video_id": video_id_from_path(p)})
df = pd.DataFrame(all_rows).sort_values(["category","video_id"]).reset_index(drop=True)

# load gold + picker
gold_df = load_gold(gold_csv)
picker_df = load_picker_csv(picker_csv)

# filters
st.subheader("Browse")
colf1, colf2, colf3 = st.columns([2,1,1])
with colf1:
    cat_sel = st.multiselect("Filter categories", sorted(cat_map.keys()), default=sorted(cat_map.keys()))
with colf2:
    unlabeled_only = st.checkbox("Unlabeled only", value=False)
with colf3:
    search = st.text_input("Search video_id contains", "")

flt = df.copy()
if cat_sel:
    flt = flt[flt["category"].isin(cat_sel)]
if search.strip():
    flt = flt[flt["video_id"].str.contains(search.strip(), case=False, na=False)]
if unlabeled_only:
    labeled_ids = set(gold_df["video_id"].dropna().astype(str).unique())
    flt = flt[~flt["video_id"].isin(labeled_ids)]
flt = flt.reset_index(drop=True)

st.caption(f"{len(flt)} videos matched")

if "idx" not in st.session_state:
    st.session_state.idx = 0
def set_idx(i: int):
    st.session_state.idx = int(max(0, min(len(flt)-1, i)))

if len(flt) == 0:
    st.info("No videos match the filters.")
    st.stop()

col_nav1, col_nav2, col_nav3, col_nav4 = st.columns([3,1,1,1])
with col_nav1:
    labels = [f'{r["video_id"]}  •  {r["category"]}' for _, r in flt.iterrows()]
    pick = st.selectbox("Select video", options=labels, index=st.session_state.idx)
    set_idx(labels.index(pick))
with col_nav2:
    st.button("◀ Prev", use_container_width=True, on_click=lambda: set_idx(st.session_state.idx-1))
with col_nav3:
    st.button("Next ▶", use_container_width=True, on_click=lambda: set_idx(st.session_state.idx+1))
with col_nav4:
    st.button("🔁 Reload gold", use_container_width=True, on_click=lambda: st.experimental_rerun())

row = flt.iloc[st.session_state.idx]
video_id = row["video_id"]; category = row["category"]; video_path = row["video_path"]

st.subheader(f"{video_id}")
st.caption(f"category: {category}")

# suggestion from picker (optional)
suggestion = None
if picker_df is not None:
    sub = picker_df[picker_df["video_id"] == video_id]
    if not sub.empty:
        try:
            s = float(sub.iloc[0]["startSec"]); e = float(sub.iloc[0]["endSec"])
            if e > s:
                suggestion = (s,e)
        except Exception:
            pass

c1, c2 = st.columns([2,1])
with c1:
    if os.path.exists(video_path):
        st.video(video_path)
    else:
        st.error(f"File not found: {video_path}")

with c2:
    if suggestion:
        st.success(f"Picker suggestion: {suggestion[0]:.2f} → {suggestion[1]:.2f}  (len={suggestion[1]-suggestion[0]:.2f}s)")
    else:
        st.info("No picker suggestion loaded.")

    existing = gold_df[gold_df["video_id"] == video_id]
    if existing.empty:
        st.warning("No gold labels yet for this video.")
    else:
        st.write("Current gold label(s):")
        st.dataframe(existing.reset_index(drop=True))

# -------- label inputs --------
st.markdown("### ✍️ Label this video")
# defaults: suggestion or 0..len
if suggestion:
    default_start = float(suggestion[0])
    default_end = float(suggestion[1])
else:
    default_start = 0.0
    default_end = default_start + default_len

col_l1, col_l2, col_l3 = st.columns([1,1,1])
with col_l1:
    startSec = st.number_input("startSec", min_value=0.0, value=default_start, step=0.1, format="%.3f")
with col_l2:
    if snap_len:
        endSec = startSec + float(fixed_len)
        st.write(f"endSec (snapped): **{endSec:.3f}**")
    else:
        endSec = st.number_input("endSec", min_value=0.0, value=default_end, step=0.1, format="%.3f")
with col_l3:
    st.write("Nudge")
    b1, b2, b3, b4 = st.columns(4)
    if b1.button("◀ -0.2s"): startSec = max(0.0, startSec - 0.2)
    if b2.button("+0.2s ▶"): startSec = max(0.0, startSec + 0.2)
    if not snap_len:
        if b3.button("end -0.2s"): endSec = max(0.0, endSec - 0.2)
        if b4.button("end +0.2s"): endSec = max(0.0, endSec + 0.2)

# IoU vs suggestion
if suggestion:
    inter = max(0.0, min(endSec, suggestion[1]) - max(startSec, suggestion[0]))
    union = max(endSec, suggestion[1]) - min(startSec, suggestion[0])
    st.info(f"IoU vs picker: **{(inter/union) if union>0 else 0.0:.3f}**")

# -------- save/update/delete --------
st.markdown("### 💾 Save")
b_add, b_upd, b_del, _ = st.columns([1,1,1,3])

def save_add():
    df = load_gold(gold_csv)
    rec = {"video_id": video_id, "category": category, "startSec": round(startSec,3), "endSec": round(endSec,3)}
    df = pd.concat([df, pd.DataFrame([rec])], ignore_index=True)
    save_gold(gold_csv, df)
    st.success("Added label.")

def save_update():
    df = load_gold(gold_csv)
    sub = df[df["video_id"] == video_id]
    overlap_idx = None
    for idx, r in sub.iterrows():
        s2 = float(r["startSec"]); e2 = float(r["endSec"])
        if min(endSec, e2) > max(startSec, s2):  # overlap
            overlap_idx = idx; break
    if overlap_idx is not None:
        df.loc[overlap_idx, "startSec"] = round(startSec,3)
        df.loc[overlap_idx, "endSec"]   = round(endSec,3)
        save_gold(gold_csv, df)
        st.success("Updated overlapping label.")
    else:
        save_add()

def save_delete():
    df = load_gold(gold_csv)
    before = len(df)
    mask = (df["video_id"] == video_id) & (
        (df["startSec"] <= endSec) & (df["endSec"] >= startSec)
    )
    df = df[~mask]
    save_gold(gold_csv, df)
    st.success(f"Deleted {before - len(df)} overlapping label(s).")

if b_add.button("Save (add)"):
    if endSec <= startSec:
        st.error("endSec must be greater than startSec.")
    else:
        save_add()
        st.experimental_rerun()

if b_upd.button("Save (update overlapping)"):
    if endSec <= startSec:
        st.error("endSec must be greater than startSec.")
    else:
        save_update()
        st.experimental_rerun()

if b_del.button("Delete overlapping"):
    save_delete()
    st.experimental_rerun()

st.caption("Tip: switch on 'Unlabeled only' and click Next ▶ to churn through fast.")
