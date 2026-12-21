import html
import re
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer

# -----------------------------------------------------------------------------
# Page Config & Theme-Aware Styling
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Multimodal Anime Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
.anime-card {
    border: 1px solid rgba(128, 128, 128, 0.28);
    border-radius: 12px;
    padding: 12px;
    background: rgba(128, 128, 128, 0.04);
    margin-bottom: 6px;
}
.ref-card {
    border: 1px solid rgba(99, 102, 241, 0.45);
    border-radius: 12px;
    padding: 10px 12px;
    background: rgba(99, 102, 241, 0.06);
    display: flex;
    gap: 12px;
    align-items: flex-start;
    margin-bottom: 10px;
}
.ref-poster {
    width: 68px;
    aspect-ratio: 2 / 3;
    object-fit: cover;
    border-radius: 6px;
    flex-shrink: 0;
}
.poster-wrap {
    width: 100%;
    aspect-ratio: 2 / 3;
    overflow: hidden;
    border-radius: 8px;
    background: rgba(128, 128, 128, 0.14);
    margin-bottom: 10px;
}
.poster-wrap img {
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
}
.rank-badge {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 700;
    background: rgba(99, 102, 241, 0.18);
    border: 1px solid rgba(99, 102, 241, 0.45);
    margin-bottom: 6px;
}
.score-badge {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 700;
    background: rgba(16, 185, 129, 0.16);
    border: 1px solid rgba(16, 185, 129, 0.45);
    margin-left: 4px;
    margin-bottom: 6px;
}
.card-title {
    font-size: 0.98rem;
    font-weight: 700;
    line-height: 1.25;
    margin: 2px 0 2px 0;
    min-height: 2.5em;
}
.card-subtitle {
    font-size: 0.76rem;
    opacity: 0.72;
    margin-bottom: 6px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.card-meta {
    font-size: 0.78rem;
    opacity: 0.85;
    margin-bottom: 7px;
}
.pill-row {
    display: flex;
    flex-wrap: wrap;
    gap: 4px;
    margin-bottom: 8px;
    min-height: 24px;
}
.genre-pill {
    font-size: 0.69rem;
    padding: 2px 7px;
    border-radius: 999px;
    border: 1px solid rgba(128, 128, 128, 0.3);
    background: rgba(128, 128, 128, 0.08);
}
.signal-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 4px;
    border-top: 1px solid rgba(128, 128, 128, 0.2);
    padding-top: 8px;
    margin-top: 4px;
    text-align: center;
}
.signal-box {
    font-size: 0.68rem;
    line-height: 1.3;
    opacity: 0.9;
}
.signal-val {
    font-weight: 700;
    font-size: 0.76rem;
    display: block;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
DATA_DIR = Path(__file__).resolve().parent / "data"
REQUIRED_FILES = [
    "anime_metadata_3000.parquet",
    "story_embeddings_3000.npy",
    "char_embeddings_3000.npy",
    "visual_embeddings_3000.npy",
]

PRESETS = {
    "Balanced Hybrid": (0.35, 0.35, 0.20, 0.10, 0.05),
    "Story & Theme Heavy": (0.45, 0.35, 0.15, 0.05, 0.05),
    "Art Style & Visual Heavy": (0.15, 0.20, 0.15, 0.50, 0.05),
    "Character Personality Focus": (0.25, 0.20, 0.45, 0.10, 0.05),
    "100% Pure Poster Visual": (0.00, 0.00, 0.00, 1.00, 0.00),
}


def split_labels(text: str) -> list[str]:
    if not isinstance(text, str):
        return []
    return [part.strip().lower() for part in text.split(",") if part.strip()]


def extract_franchise_key(title: str) -> str:
    if not isinstance(title, str) or not title.strip():
        return ""
    base = re.split(r":\s|\s+[-–]\s+|[(\[]", title)[0].strip().lower().rstrip("?! ")
    base = re.sub(
        r"\s+(zenpen|kouhen|gaiden|movie|ova|the animation|tv|part\s*\d+|season\s*\d+)$",
        "",
        base,
    ).strip()
    return base


def center_and_norm(matrix: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Mean-center valid embeddings and L2-normalize to mitigate anisotropy."""
    out = np.zeros_like(matrix, dtype=np.float32)
    if not valid_mask.any():
        return out
    mean_vec = matrix[valid_mask].mean(axis=0, keepdims=True)
    centered = matrix[valid_mask] - mean_vec
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    norms = np.where(norms > 1e-8, norms, 1.0)
    out[valid_mask] = (centered / norms).astype(np.float32)
    return out


def z_norm_safe(arr: np.ndarray) -> np.ndarray:
    std = float(np.std(arr))
    if std < 1e-8:
        return np.zeros_like(arr, dtype=np.float64)
    return (arr - float(np.mean(arr))) / std


def clean_plain_text(val: object, max_len: int | None = None) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    text = str(val)
    text = re.sub(r"<br\s*/?>", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", "", text)
    text = html.unescape(text)
    text = re.sub(r"\s+", " ", text).strip()
    if max_len and len(text) > max_len:
        text = text[: max_len - 3].rstrip() + "..."
    return text


def format_year(val: object) -> str:
    if val is None or pd.isna(val):
        return "N/A"
    return str(int(float(val)))


def format_episodes(val: object) -> str:
    if val is None or pd.isna(val):
        return "?"
    ep = int(float(val))
    return f"{ep} ep" if ep == 1 else f"{ep} eps"


def format_score(val: object) -> str:
    if val is None or pd.isna(val):
        return "N/A"
    return f"{float(val):.0f}"


def is_same_franchise_prefix(title_lower: str, base_key: str) -> bool:
    if len(base_key) < 5:
        return False
    return title_lower == base_key or bool(
        re.match(rf"^{re.escape(base_key)}[\s:\-–(\[]", title_lower)
    )


# -----------------------------------------------------------------------------
# Cached Artifact Loader (runs once, shared across sessions)
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading precomputed embeddings and metadata...")
def load_artifacts() -> dict:
    missing = [f for f in REQUIRED_FILES if not (DATA_DIR / f).exists()]
    if missing:
        raise FileNotFoundError(
            "Missing required data file(s) inside `data/`: " + ", ".join(missing)
        )

    df = pd.read_parquet(DATA_DIR / "anime_metadata_3000.parquet").reset_index(drop=True)
    story_emb = np.load(DATA_DIR / "story_embeddings_3000.npy").astype(np.float32)
    char_emb = np.load(DATA_DIR / "char_embeddings_3000.npy").astype(np.float32)
    vis_emb = np.load(DATA_DIR / "visual_embeddings_3000.npy").astype(np.float32)

    if not (len(df) == story_emb.shape[0] == char_emb.shape[0] == vis_emb.shape[0]):
        raise ValueError(
            f"Row count mismatch: metadata={len(df)}, story={story_emb.shape[0]}, "
            f"char={char_emb.shape[0]}, visual={vis_emb.shape[0]}."
        )

    df["year_num"] = pd.to_numeric(df["year"], errors="coerce")
    df["score_num"] = pd.to_numeric(df["score"], errors="coerce")
    df["is_sequel_bool"] = df["is_sequel"].fillna(False).astype(bool)

    if "has_char_desc" in df.columns:
        has_char = df["has_char_desc"].fillna(False).astype(bool).values
    else:
        has_char = np.linalg.norm(char_emb, axis=1) > 1e-6

    if "has_visual" in df.columns:
        has_vis = df["has_visual"].fillna(False).astype(bool).values
    else:
        has_vis = np.linalg.norm(vis_emb, axis=1) > 1e-6

    # Mean-centered vectors (break E5/CLIP anisotropy without modifying source .npy files)
    story_c = center_and_norm(story_emb, np.ones(len(df), dtype=bool))
    char_c = center_and_norm(char_emb, has_char)
    vis_c = center_and_norm(vis_emb, has_vis)

    # Separate TF-IDF matrices preserving multi-word genres and tags
    vec_genre = TfidfVectorizer(tokenizer=split_labels, token_pattern=None, lowercase=False)
    vec_tag = TfidfVectorizer(
        tokenizer=split_labels, token_pattern=None, lowercase=False, min_df=2
    )
    mat_genre = vec_genre.fit_transform(df["genres_clean"].fillna(""))
    mat_tag = vec_tag.fit_transform(df["tags_clean"].fillna(""))

    # Precomputed keys and user-friendly searchable labels
    df["title_romaji_str"] = df["title_romaji"].fillna("").astype(str)
    df["title_lower"] = df["title_romaji_str"].str.lower()
    df["franchise_key"] = df["title_romaji_str"].apply(extract_franchise_key)

    labels = []
    for _, row in df.iterrows():
        romaji = row["title_romaji_str"]
        eng = clean_plain_text(row.get("title_english_clean", ""))
        yr = format_year(row["year_num"])
        fmt = str(row.get("format", ""))
        if eng and eng.lower() != romaji.lower():
            labels.append(f"{romaji} ({eng}) — {yr} • {fmt}")
        else:
            labels.append(f"{romaji} — {yr} • {fmt}")
    df["search_label"] = labels

    genre_series = (
        df["genres_clean"]
        .dropna()
        .astype(str)
        .str.split(",")
        .explode()
        .str.strip()
    )
    all_genres = sorted([g for g in genre_series.unique() if g])
    all_formats = sorted([f for f in df["format"].dropna().astype(str).unique() if f])

    total_bytes = sum((DATA_DIR / f).stat().st_size for f in REQUIRED_FILES)

    return {
        "df": df,
        "story_c": story_c,
        "char_c": char_c,
        "vis_c": vis_c,
        "story_dim": story_emb.shape[1],
        "char_dim": char_emb.shape[1],
        "vis_dim": vis_emb.shape[1],
        "mat_genre": mat_genre,
        "mat_tag": mat_tag,
        "has_char": has_char,
        "has_vis": has_vis,
        "all_genres": all_genres,
        "all_formats": all_formats,
        "total_mb": total_bytes / (1024 * 1024),
    }


def compute_recommendations(
    artifacts: dict,
    ref_indices: list[int],
    w_story: float,
    w_label: float,
    w_char: float,
    w_vis: float,
    w_quality: float,
    formats: list[str],
    year_range: tuple[int, int],
    min_score: int,
    include_genres: list[str],
    exclude_genres: list[str],
    hide_sequels: bool,
    dedupe_franchise: bool,
    top_k: int,
) -> tuple[pd.DataFrame, dict, list[str]]:
    df = artifacts["df"]
    story_c = artifacts["story_c"]
    char_c = artifacts["char_c"]
    vis_c = artifacts["vis_c"]
    mat_genre = artifacts["mat_genre"]
    mat_tag = artifacts["mat_tag"]
    has_char = artifacts["has_char"]
    has_vis = artifacts["has_vis"]

    notes: list[str] = []

    def centroid(mat: np.ndarray, idxs: list[int]) -> np.ndarray | None:
        if not idxs:
            return None
        vec = mat[idxs].mean(axis=0)
        norm = float(np.linalg.norm(vec))
        if norm < 1e-8:
            return None
        return (vec / norm).astype(np.float32)

    # Story centroid
    q_story = centroid(story_c, ref_indices)
    # Character centroid (only valid references)
    valid_char_refs = [i for i in ref_indices if has_char[i]]
    q_char = centroid(char_c, valid_char_refs)
    # Visual centroid (only valid references)
    valid_vis_refs = [i for i in ref_indices if has_vis[i]]
    q_vis = centroid(vis_c, valid_vis_refs)

    # Sparse TF-IDF centroid for genres and tags
    q_genre = np.asarray(mat_genre[ref_indices].mean(axis=0)).ravel()
    q_tag = np.asarray(mat_tag[ref_indices].mean(axis=0)).ravel()
    has_label_signal = (np.linalg.norm(q_genre) > 1e-8) or (np.linalg.norm(q_tag) > 1e-8)

    # Auto-zero unavailable pillars
    ws, wl, wc, wv = w_story, w_label, w_char, w_vis
    if q_story is None and ws > 0:
        ws = 0.0
    if not has_label_signal and wl > 0:
        wl = 0.0
        notes.append("Selected title(s) lack genres/tags metadata — Label weight set to 0%.")
    if q_char is None and wc > 0:
        wc = 0.0
        notes.append("Selected title(s) lack character descriptions — Character weight set to 0%.")
    if q_vis is None and wv > 0:
        wv = 0.0
        notes.append("Selected title(s) lack poster vectors — Visual weight set to 0%.")

    w_sum = ws + wl + wc + wv
    if w_sum <= 1e-8:
        raise ValueError("Please set at least one available similarity weight above 0.")
    ws, wl, wc, wv = ws / w_sum, wl / w_sum, wc / w_sum, wv / w_sum

    # Similarity arrays across all 3,000 anime
    sim_story = story_c @ q_story if q_story is not None else np.zeros(len(df), dtype=np.float32)
    sim_char = char_c @ q_char if q_char is not None else np.zeros(len(df), dtype=np.float32)
    sim_vis = vis_c @ q_vis if q_vis is not None else np.zeros(len(df), dtype=np.float32)

    g_norm = float(np.linalg.norm(q_genre))
    t_norm = float(np.linalg.norm(q_tag))
    sim_genre = (
        (mat_genre @ (q_genre / g_norm)) if g_norm > 1e-8 else np.zeros(len(df), dtype=np.float64)
    )
    sim_tag = (
        (mat_tag @ (q_tag / t_norm)) if t_norm > 1e-8 else np.zeros(len(df), dtype=np.float64)
    )
    sim_label = 0.45 * sim_genre + 0.55 * sim_tag

    # Build eligibility mask
    mask = np.ones(len(df), dtype=bool)
    mask[ref_indices] = False

    if hide_sequels:
        mask &= ~df["is_sequel_bool"].values

    if formats:
        mask &= df["format"].astype(str).isin(formats).values

    yr_vals = df["year_num"].values
    yr_ok = np.isnan(yr_vals) | ((yr_vals >= year_range[0]) & (yr_vals <= year_range[1]))
    mask &= yr_ok

    if min_score > 0:
        mask &= df["score_num"].fillna(0).values >= min_score

    if include_genres:
        inc_set = {g.lower() for g in include_genres}
        has_inc = df["genres_clean"].fillna("").apply(
            lambda s: bool(set(split_labels(s)) & inc_set)
        ).values
        mask &= has_inc

    if exclude_genres:
        exc_set = {g.lower() for g in exclude_genres}
        no_exc = ~df["genres_clean"].fillna("").apply(
            lambda s: bool(set(split_labels(s)) & exc_set)
        ).values
        mask &= no_exc

    # Pure visual mode requires valid poster embeddings
    if ws == 0.0 and wl == 0.0 and wc == 0.0 and wv > 0.0:
        mask &= has_vis

    # Exclude reference franchises
    ref_keys = [k for k in df.loc[ref_indices, "franchise_key"].tolist() if len(k) >= 4]
    if dedupe_franchise and ref_keys:
        same_ref = df["title_lower"].apply(
            lambda t: any(is_same_franchise_prefix(t, rk) for rk in ref_keys)
        ).values
        mask &= ~same_ref

    cand_indices = np.where(mask)[0]
    if len(cand_indices) == 0:
        return pd.DataFrame(), {"ws": ws, "wl": wl, "wc": wc, "wv": wv}, notes

    pool_s = sim_story[cand_indices].astype(np.float64)
    pool_l = sim_label[cand_indices].astype(np.float64)

    fb_char = float(np.percentile(sim_char[has_char], 25)) if (q_char is not None and has_char.any()) else 0.0
    pool_c = np.where(has_char[cand_indices], sim_char[cand_indices], fb_char).astype(np.float64)

    fb_vis = float(np.percentile(sim_vis[has_vis], 25)) if (q_vis is not None and has_vis.any()) else 0.0
    pool_v = np.where(has_vis[cand_indices], sim_vis[cand_indices], fb_vis).astype(np.float64)

    scores_raw = df["score_num"].values[cand_indices]
    valid_scores = scores_raw[~np.isnan(scores_raw)]
    fill_score = float(np.median(valid_scores)) if len(valid_scores) > 0 else 70.0
    pool_rating = np.where(np.isnan(scores_raw), fill_score, scores_raw).astype(np.float64)

    z_content = (
        ws * z_norm_safe(pool_s)
        + wl * z_norm_safe(pool_l)
        + wc * z_norm_safe(pool_c)
        + wv * z_norm_safe(pool_v)
    )
    z_rating = np.clip(z_norm_safe(pool_rating), -2.0, 2.0)
    z_total = (1.0 - w_quality) * z_content + w_quality * z_rating

    order = np.argsort(-z_total)
    picked_positions = []
    seen_franchise_keys = set(ref_keys)
    fkeys = df["franchise_key"].values

    for pos in order:
        global_idx = cand_indices[pos]
        fkey = str(fkeys[global_idx])
        if dedupe_franchise and len(fkey) >= 4:
            if fkey in seen_franchise_keys:
                continue
            seen_franchise_keys.add(fkey)
        picked_positions.append(pos)
        if len(picked_positions) >= top_k:
            break

    res_idx = cand_indices[picked_positions]
    result = df.iloc[res_idx].copy().reset_index(drop=True)
    result["rank"] = np.arange(1, len(result) + 1)
    result["story_sim"] = np.round(pool_s[picked_positions], 2)
    result["label_sim_pct"] = np.round(pool_l[picked_positions] * 100.0, 1)
    result["char_sim"] = np.round(pool_c[picked_positions], 2)
    result["visual_sim"] = np.round(pool_v[picked_positions], 2)
    result["hybrid_z"] = np.round(z_total[picked_positions], 2)

    eff_weights = {"ws": ws, "wl": wl, "wc": wc, "wv": wv}
    return result, eff_weights, notes


# -----------------------------------------------------------------------------
# Load Data (with friendly error handling)
# -----------------------------------------------------------------------------
try:
    artifacts = load_artifacts()
except Exception as exc:
    st.error(f"Could not initialize the recommender engine: {exc}")
    st.info(
        "Expected layout: `data/anime_metadata_3000.parquet`, `data/story_embeddings_3000.npy`, "
        "`data/char_embeddings_3000.npy`, and `data/visual_embeddings_3000.npy`."
    )
    st.stop()

df_all = artifacts["df"]

# Pick default reference anime cleanly
higurashi_candidates = df_all[
    (df_all["title_romaji_str"].str.lower() == "higurashi no naku koro ni")
].sort_values("popularity", ascending=False)
if len(higurashi_candidates) > 0:
    default_label = higurashi_candidates.iloc[0]["search_label"]
else:
    default_label = df_all.sort_values("popularity", ascending=False).iloc[0]["search_label"]

# -----------------------------------------------------------------------------
# Session State Sync for Weight Presets
# -----------------------------------------------------------------------------
if "preset_choice" not in st.session_state:
    st.session_state["preset_choice"] = "Balanced Hybrid"
    ws0, wl0, wc0, wv0, wq0 = PRESETS["Balanced Hybrid"]
    st.session_state["w_story"] = ws0
    st.session_state["w_label"] = wl0
    st.session_state["w_char"] = wc0
    st.session_state["w_vis"] = wv0
    st.session_state["w_qual"] = wq0


def on_preset_change() -> None:
    chosen = st.session_state["preset_choice"]
    if chosen in PRESETS:
        ws0, wl0, wc0, wv0, wq0 = PRESETS[chosen]
        st.session_state["w_story"] = ws0
        st.session_state["w_label"] = wl0
        st.session_state["w_char"] = wc0
        st.session_state["w_vis"] = wv0
        st.session_state["w_qual"] = wq0


def on_slider_change() -> None:
    st.session_state["preset_choice"] = "Custom"


# -----------------------------------------------------------------------------
# Sidebar Controls
# -----------------------------------------------------------------------------
with st.sidebar:
    st.header("Recommendation Controls")

    st.selectbox(
        "Weight Preset",
        options=list(PRESETS.keys()) + ["Custom"],
        key="preset_choice",
        on_change=on_preset_change,
    )

    w_story = st.slider(
        "Story Semantics (e5-base)", 0.0, 1.0, step=0.05, key="w_story", on_change=on_slider_change
    )
    w_label = st.slider(
        "Genres & Tags (TF-IDF)", 0.0, 1.0, step=0.05, key="w_label", on_change=on_slider_change
    )
    w_char = st.slider(
        "Character Traits (e5-base)", 0.0, 1.0, step=0.05, key="w_char", on_change=on_slider_change
    )
    w_vis = st.slider(
        "Poster Visual Style (CLIP)", 0.0, 1.0, step=0.05, key="w_vis", on_change=on_slider_change
    )
    w_qual = st.slider(
        "Quality Tie-Breaker (Rating)", 0.0, 0.20, step=0.01, key="w_qual", on_change=on_slider_change
    )

    st.divider()
    st.subheader("Catalog Filters")

    default_fmts = [f for f in ["TV", "MOVIE", "OVA", "ONA"] if f in artifacts["all_formats"]]
    selected_formats = st.multiselect(
        "Formats",
        options=artifacts["all_formats"],
        default=default_fmts if default_fmts else artifacts["all_formats"],
    )

    valid_years = df_all["year_num"].dropna()
    min_yr = int(valid_years.min()) if len(valid_years) > 0 else 1960
    max_yr = int(valid_years.max()) if len(valid_years) > 0 else 2026
    year_range = st.slider("Release Year Range", min_yr, max_yr, (min_yr, max_yr))

    min_score = st.slider("Minimum AniList Score", 0, 90, 65, step=1)
    include_genres = st.multiselect("Include Genres (any match)", options=artifacts["all_genres"])
    exclude_genres = st.multiselect("Exclude Genres", options=artifacts["all_genres"])

    hide_sequels = st.checkbox("Hide sequels", value=True)
    dedupe_franchise = st.checkbox("One title per franchise", value=True)
    top_k = st.slider("Results to show", 3, 21, 9, step=3)

# -----------------------------------------------------------------------------
# Main Header & Tabs
# -----------------------------------------------------------------------------
st.title("Multimodal Anime Recommender")
st.caption(
    "Content-based discovery engine combining Story Semantics (multilingual-e5-base), "
    "Structured Genres & Tags (TF-IDF), Character Personalities (multilingual-e5-base), "
    "and Poster Art Style (CLIP ViT-B/32) across 3,000 AniList titles."
)

tab_find, tab_explore = st.tabs(["Find Similar Anime", "Data Explorer & Methodology"])

# -----------------------------------------------------------------------------
# Tab 1: Recommendation Engine
# -----------------------------------------------------------------------------
with tab_find:
    search_options = df_all["search_label"].tolist()
    selected_labels = st.multiselect(
        "Select 1 to 3 favorite anime (search by Romaji or English title):",
        options=search_options,
        default=[default_label],
        max_selections=3,
    )

    if not selected_labels:
        st.info("Select at least one anime above to generate multimodal recommendations.")
    else:
        label_to_idx = dict(zip(df_all["search_label"], df_all.index))
        ref_indices = [label_to_idx[lbl] for lbl in selected_labels]

        # Compact reference card(s)
        ref_cols = st.columns(len(ref_indices))
        for col, r_idx in zip(ref_cols, ref_indices):
            ref_row = df_all.iloc[r_idx]
            poster = html.escape(str(ref_row.get("cover_url", "")))
            title_r = html.escape(ref_row["title_romaji_str"])
            yr_s = format_year(ref_row["year_num"])
            fmt_s = html.escape(str(ref_row.get("format", "")))
            studio_s = html.escape(clean_plain_text(ref_row.get("studios_clean", ""), 40) or "Unknown")
            score_s = format_score(ref_row["score_num"])
            genres_s = html.escape(clean_plain_text(ref_row.get("genres_clean", ""), 65))
            ref_html = (
                "<div class='ref-card'>"
                f"<img class='ref-poster' src='{poster}' alt='{title_r}' onerror=\"this.style.display='none'\"/>"
                "<div>"
                "<div style='font-size:0.7rem;font-weight:700;opacity:0.7;text-transform:uppercase;'>Reference Seed</div>"
                f"<div style='font-weight:700;font-size:0.95rem;line-height:1.25;'>{title_r}</div>"
                f"<div style='font-size:0.78rem;opacity:0.82;margin-top:2px;'>{yr_s} &bull; {fmt_s} &bull; ★ {score_s} &bull; {studio_s}</div>"
                f"<div style='font-size:0.73rem;opacity:0.72;margin-top:3px;'>{genres_s}</div>"
                "</div></div>"
            )
            col.markdown(ref_html, unsafe_allow_html=True)

        if not selected_formats:
            st.warning("Select at least one format in the sidebar to see results.")
        else:
            try:
                recs, eff_w, notes = compute_recommendations(
                    artifacts=artifacts,
                    ref_indices=ref_indices,
                    w_story=w_story,
                    w_label=w_label,
                    w_char=w_char,
                    w_vis=w_vis,
                    w_quality=w_qual,
                    formats=selected_formats,
                    year_range=year_range,
                    min_score=min_score,
                    include_genres=include_genres,
                    exclude_genres=exclude_genres,
                    hide_sequels=hide_sequels,
                    dedupe_franchise=dedupe_franchise,
                    top_k=top_k,
                )
            except ValueError as err:
                st.warning(str(err))
                st.stop()

            for note in notes:
                st.info(note)

            st.caption(
                f"Normalized weights — Story: **{eff_w['ws']*100:.0f}%** • "
                f"Genres/Tags: **{eff_w['wl']*100:.0f}%** • "
                f"Characters: **{eff_w['wc']*100:.0f}%** • "
                f"Visual Poster: **{eff_w['wv']*100:.0f}%** "
                f"(Quality tie-breaker: **{w_qual*100:.0f}%**)"
            )

            if recs.empty:
                st.warning("No titles match the current filters. Try lowering the minimum score or widening the year range.")
            else:
                # 3-column responsive card grid
                for row_start in range(0, len(recs), 3):
                    cols = st.columns(3)
                    chunk = recs.iloc[row_start : row_start + 3]
                    for col, (_, item) in zip(cols, chunk.iterrows()):
                        with col:
                            poster_url = html.escape(str(item.get("cover_url", "")))
                            romaji = html.escape(item["title_romaji_str"])
                            eng_raw = clean_plain_text(item.get("title_english_clean", ""))
                            sub_html = (
                                f"<div class='card-subtitle'>{html.escape(eng_raw)}</div>"
                                if (eng_raw and eng_raw.lower() != item["title_romaji_str"].lower())
                                else "<div class='card-subtitle'>&nbsp;</div>"
                            )
                            yr_s = format_year(item["year_num"])
                            fmt_s = html.escape(str(item.get("format", "")))
                            ep_s = format_episodes(item.get("episodes"))
                            studio_s = html.escape(clean_plain_text(item.get("studios_clean", ""), 26) or "Unknown")
                            score_s = format_score(item["score_num"])

                            genres_list = [g.strip() for g in str(item.get("genres_clean", "")).split(",") if g.strip()][:4]
                            pills = "".join(
                                f"<span class='genre-pill'>{html.escape(g)}</span>" for g in genres_list
                            )

                            card_html = (
                                "<div class='anime-card'>"
                                f"<div class='poster-wrap'><img src='{poster_url}' alt='{romaji}' onerror=\"this.style.display='none'\"/></div>"
                                f"<span class='rank-badge'>#{int(item['rank'])}</span>"
                                f"<span class='score-badge'>Hybrid Z: {item['hybrid_z']:+.2f}</span>"
                                f"<div class='card-title'>{romaji}</div>"
                                f"{sub_html}"
                                f"<div class='card-meta'>{yr_s} &bull; {fmt_s} &bull; {ep_s} &bull; ★ {score_s}<br/>Studio: {studio_s}</div>"
                                f"<div class='pill-row'>{pills}</div>"
                                "<div class='signal-grid'>"
                                f"<div class='signal-box'>Story<span class='signal-val'>{item['story_sim']:+.2f}</span></div>"
                                f"<div class='signal-box'>Label<span class='signal-val'>{item['label_sim_pct']:.1f}%</span></div>"
                                f"<div class='signal-box'>Char<span class='signal-val'>{item['char_sim']:+.2f}</span></div>"
                                f"<div class='signal-box'>Visual<span class='signal-val'>{item['visual_sim']:+.2f}</span></div>"
                                "</div></div>"
                            )
                            st.markdown(card_html, unsafe_allow_html=True)

                            with st.expander("Synopsis & Characters"):
                                syn = clean_plain_text(item.get("synopsis_clean", ""), 500)
                                chars = clean_plain_text(item.get("characters_clean", ""), 320)
                                tags = clean_plain_text(item.get("tags_clean", ""), 200)
                                st.markdown(f"**Synopsis:** {syn or 'Not available.'}")
                                if tags:
                                    st.markdown(f"**Tags:** {tags}")
                                st.markdown(f"**Main Characters:** {chars or 'No character biography available.'}")

                st.caption(
                    "How to read scores: `Story`, `Char`, and `Visual` are mean-centered cosine similarities "
                    "(centered around 0.00; higher = closer to the reference seed), `Label` is a weighted TF-IDF "
                    "genre/tag overlap (0–100%), and `Hybrid Z` is the weighted z-score blend across signals."
                )

                with st.expander("View Score Breakdown Table & Download CSV"):
                    export_cols = [
                        "rank",
                        "title_romaji",
                        "title_english_clean",
                        "format",
                        "year_num",
                        "episodes",
                        "score_num",
                        "studios_clean",
                        "genres_clean",
                        "story_sim",
                        "label_sim_pct",
                        "char_sim",
                        "visual_sim",
                        "hybrid_z",
                    ]
                    table_df = recs[export_cols].rename(
                        columns={"year_num": "year", "score_num": "anilist_score"}
                    )
                    st.dataframe(table_df, use_container_width=True, hide_index=True)
                    st.download_button(
                        label="Download Recommendations (CSV)",
                        data=table_df.to_csv(index=False).encode("utf-8"),
                        file_name="anime_recommendations.csv",
                        mime="text/csv",
                    )

# -----------------------------------------------------------------------------
# Tab 2: Data Explorer & Methodology
# -----------------------------------------------------------------------------
with tab_explore:
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Anime Catalog", f"{len(df_all):,}")
    k2.metric(
        "Poster Vectors (CLIP)",
        f"{int(artifacts['has_vis'].sum()):,} / {len(df_all):,}",
    )
    k3.metric(
        "Character Bios Covered",
        f"{int(artifacts['has_char'].sum()):,} / {len(df_all):,}",
    )
    k4.metric("Total Index Size", f"{artifacts['total_mb']:.2f} MB")

    st.divider()

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("AniList Score Distribution")
        score_df = df_all[["score_num"]].dropna().rename(columns={"score_num": "Score"})
        score_chart = (
            alt.Chart(score_df)
            .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
            .encode(
                x=alt.X("Score:Q", bin=alt.Bin(maxbins=25), title="AniList Score"),
                y=alt.Y("count():Q", title="Number of Anime"),
                tooltip=[alt.Tooltip("count():Q", title="Count")],
            )
            .properties(height=280)
        )
        st.altair_chart(score_chart, use_container_width=True)

    with c2:
        st.subheader("Top 15 Genres")
        genre_counts = (
            df_all["genres_clean"]
            .dropna()
            .astype(str)
            .str.split(",")
            .explode()
            .str.strip()
        )
        genre_counts = genre_counts[genre_counts != ""].value_counts().head(15).reset_index()
        genre_counts.columns = ["Genre", "Count"]
        genre_chart = (
            alt.Chart(genre_counts)
            .mark_bar(cornerRadiusTopRight=3, cornerRadiusBottomRight=3)
            .encode(
                x=alt.X("Count:Q", title="Titles"),
                y=alt.Y("Genre:N", sort="-x", title=None),
                tooltip=["Genre", "Count"],
            )
            .properties(height=280)
        )
        st.altair_chart(genre_chart, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        st.subheader("Titles by Release Year (1985+)")
        yr_counts = (
            df_all.loc[df_all["year_num"] >= 1985, "year_num"]
            .astype(int)
            .value_counts()
            .sort_index()
            .reset_index()
        )
        yr_counts.columns = ["Year", "Count"]
        yr_chart = (
            alt.Chart(yr_counts)
            .mark_bar()
            .encode(
                x=alt.X("Year:O", title="Release Year", axis=alt.Axis(labelAngle=-45)),
                y=alt.Y("Count:Q", title="Titles"),
                tooltip=["Year", "Count"],
            )
            .properties(height=280)
        )
        st.altair_chart(yr_chart, use_container_width=True)

    with c4:
        st.subheader("Format Breakdown")
        fmt_counts = df_all["format"].fillna("Unknown").value_counts().reset_index()
        fmt_counts.columns = ["Format", "Count"]
        fmt_chart = (
            alt.Chart(fmt_counts)
            .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
            .encode(
                x=alt.X("Format:N", sort="-y", title="Format"),
                y=alt.Y("Count:Q", title="Titles"),
                tooltip=["Format", "Count"],
            )
            .properties(height=280)
        )
        st.altair_chart(fmt_chart, use_container_width=True)

    st.divider()
    st.subheader("System Architecture & Iteration Log")
    st.markdown(
        """
This app runs entirely on **precomputed embeddings** stored in lightweight NumPy and Parquet files,
avoiding heavy PyTorch/Transformer runtime loading on CPU-only web hosting.

- **Offline Pipeline (Google Colab T4 GPU):** AniList GraphQL API extraction → spoiler-free cleaning & sequel lineage patch → multi-vector text encoding (`intfloat/multilingual-e5-base`, 768-dim) → poster art encoding (`openai/clip-vit-base-patch32`, 512-dim).
- **Online Inference (Streamlit Cloud CPU):** Mean-centered cosine similarity across Story, Character, and Visual vectors + separate Genre/Tag TF-IDF similarity + z-score fusion with quality tie-breaker and franchise deduplication.
        """
    )

    evolution_df = pd.DataFrame(
        [
            {
                "Iteration": "v1 (MVP)",
                "Scope & Models": "250 titles, 1 mixed vector, MiniLM-L12-v2 (128 tokens)",
                "Key Finding": "Severe truncation, title leakage, duplicate entries",
                "Action / Result": "Validated cross-lingual (ID–EN) semantic pipeline",
            },
            {
                "Iteration": "v2 (Scale)",
                "Scope & Models": "3,000 titles, separated Story + Character vectors, multilingual-e5-base (512 tokens)",
                "Key Finding": "Compressed score gap; TV_SHORT & irrelevant spinoffs appeared",
                "Action / Result": "Truncation dropped to 0.3% (story) and 0.0% (characters)",
            },
            {
                "Iteration": "v2.1–v2.2 (Two-Stage)",
                "Scope & Models": "Z-score blend + bge-reranker-v2-m3 cross-encoder (Top-120 recall)",
                "Key Finding": "Double-sigmoid bug (50.2%–52.0% cluster) & prequel-year sequel misclassification",
                "Action / Result": "Fixed via Identity() logits, 0.06 quality weight, and release-year prequel check; 4/4 benchmark targets recalled",
            },
            {
                "Iteration": "v3 (Multimodal Final)",
                "Scope & Models": "Added CLIP ViT-B/32 poster vectors (3,000/3,000) + mean-centering + Genre/Tag TF-IDF",
                "Key Finding": "Higurashi 2006 bright key visual fooled CLIP & E5 anisotropy surfaced Slice-of-Life hubs",
                "Action / Result": "Mean-centering + TF-IDF restored 5/5 psychological horror matches & pure visual search dropped same-franchise leaks",
            },
        ]
    )
    st.dataframe(evolution_df, use_container_width=True, hide_index=True)

    st.markdown(
        """
**Known Data Trade-offs & Limitations**
- **Spoiler-Free Descriptions:** AniList spoiler tags and `~!spoiler!~` blocks were intentionally removed, which can slightly soften dark plot-twist cues for mystery series.
- **Key Visual Aesthetics vs. Plot Tone:** CLIP evaluates cover poster art (color palette, lighting, composition), so titles with bright promotional art (such as *Higurashi no Naku Koro ni* 2006) visually resemble mid-2000s *Slice of Life* posters.
- **Precomputed Catalog Scope:** Recommendations cover the top 3,000 anime entries retrieved from AniList rather than live API queries.
        """
    )
