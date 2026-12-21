# Multimodal Anime Recommender

[![Live App](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://multimodal-anime-recommender.streamlit.app)

An interactive, content-based anime discovery web app that matches titles across **four complementary signals**: story semantics, structured genres/tags, character personalities, and poster art style. Built with precomputed **Transformer & CLIP embeddings** served via a lightweight CPU-only **Streamlit** interface.

**Author:** Farhan Ferdiansyah (B.Sc. in Development Economics, Universitas Negeri Semarang)

---

## Project Overview

Standard anime recommenders rely solely on overlapping genre tags or collaborative viewing history (which struggles with cold-start titles and niche tastes). This project explores whether a **multimodal, multi-vector content engine** can capture both *what an anime is about* and *how it looks and feels*—including adjustable user weights across narrative, character archetypes, and visual aesthetics.

All heavy GPU feature extraction runs offline in **Google Colab (T4 GPU)** and produces four compact static files (**26.05 MB total**), enabling fast matrix-based inference on **Streamlit Community Cloud** with zero GPU or PyTorch runtime dependencies.

### Key Features
- **Multi-Seed Centroid Search:** Pick 1–3 favorite anime (searchable by Romaji or English title) to blend preferences into a single query centroid.
- **Four-Signal Adjustable Blending:** Switch between curated presets (*Balanced Hybrid*, *Story & Theme Heavy*, *Art Style & Visual Heavy*, *Character Personality Focus*, *100% Pure Poster Visual*) or fine-tune every weight manually.
- **Catalog Filtering & Franchise Deduplication:** Filter by format (`TV`, `MOVIE`, `OVA`, `ONA`), release year, minimum AniList score, included/excluded genres, sequel status, and one-title-per-franchise deduplication.
- **Zero-Inference Deployment:** Precomputed embeddings run entirely on NumPy/SciPy in memory (~26 MB on disk).
- **Interactive Data Explorer & CSV Export:** Inspect score distributions, release-year trends, top genres, format counts, and download full score breakdowns.

---

## System Architecture

```text
[Offline Pipeline — Google Colab T4 GPU]
AniList GraphQL API (3,000 anime)
   ├── Cleaning & Chronological Prequel Patch (is_sequel)
   ├── Story Text (genres + tags + synopsis)      ──► multilingual-e5-base ──► story_embeddings_3000.npy (3000 × 768)
   ├── Character Bios (top non-spoiler bios)      ──► multilingual-e5-base ──► char_embeddings_3000.npy  (3000 × 768)
   └── Cover Poster URLs (3,000 / 3,000 fetched)  ──► CLIP ViT-B/32        ──► visual_embeddings_3000.npy (3000 × 512)
                                                                           └──► anime_metadata_3000.parquet

[Online Inference — Streamlit Community Cloud CPU]
Mean-Centering & L2 Normalization (Story, Character, Visual)
   + Separate TF-IDF Vectors (Genres 45% + Multi-word Tags 55%)
   + Weighted Z-Score Fusion + Quality Tie-Breaker (AniList Score)
   + Franchise Deduplication & Metadata Filtering
```

### Final Hybrid Scoring Formula

$$Z_{\text{total}} = (1 - w_q)\Big(w_s Z_{\text{story}} + w_l Z_{\text{label}} + w_c Z_{\text{char}} + w_v Z_{\text{visual}}\Big) + w_q \cdot \mathrm{clip}(Z_{\text{score}}, -2, 2)$$

- Mean-centering ($v' = \frac{v - \mu}{\Vert{}v - \mu\Vert{}}$) breaks vector anisotropy observed in dense `multilingual-e5-base` document-to-document comparisons.
- Z-score standardization balances different similarity distributions (dense embeddings vs. sparse TF-IDF vs. CLIP vision vectors) so no single scale dominates.

---

## Dataset & Artifacts (`data/`)

| File | Shape / Contents | Size |
| :--- | :--- | :--- |
| `anime_metadata_3000.parquet` | 3,000 rows × metadata columns (titles, format, year, episodes, score, popularity, `is_sequel`, genres, tags, studios, synopsis, characters, `has_char_desc`, `has_visual`, `cover_url`) | ~2.62 MB |
| `story_embeddings_3000.npy` | `(3000, 768)` float32 — `intfloat/multilingual-e5-base` | ~8.79 MB |
| `char_embeddings_3000.npy` | `(3000, 768)` float32 — `intfloat/multilingual-e5-base` | ~8.79 MB |
| `visual_embeddings_3000.npy` | `(3000, 512)` float32 — `openai/clip-vit-base-patch32` (3,000/3,000 posters extracted in 29s, 0 failures) | 5.86 MB |
| **Total** | **All 4 static index files** | **26.05 MB** |

---

## Iterative Development & Engineering Lessons

| Iteration | Setup & Changes | Issue Diagnosed | Resolution / Measured Outcome |
| :--- | :--- | :--- | :--- |
| **v1 (MVP)** | 250 titles, single mixed vector, `MiniLM-L12-v2` (128 tokens) | Heavy text truncation, title leakage, duplicate entries | Verified end-to-end semantic search pipeline |
| **v2 (Scale)** | 3,000 titles, separate Story & Character vectors, `multilingual-e5-base` (512 tokens) | Narrow similarity spread; `TV_SHORT` & spin-off leaks | Truncation reduced to **0.3% (story)** and **0.0% (characters)** |
| **v2.1–v2.2 (Two-Stage Reranker)** | Z-score blending + `BAAI/bge-reranker-v2-m3` cross-encoder (Top-120 Stage-1 recall) | 1. **Double-sigmoid bug:** `rerank_%` collapsed into `50.2%–52.0%`.<br>2. **Aggressive rating weight (0.12):** boosted less relevant high-rated shows.<br>3. **`is_sequel` bug:** AniList `PREQUEL` includes later-released prequels, mistakenly flagging Season 1 entries (e.g., *Shingeki no Kyojin* 2013 and *Higurashi* 2006) as sequels. | Extracted raw logits via `torch.nn.Identity()`, lowered quality tie-breaker to `0.06`, and patched `is_sequel` using prequel release year & format. All **4/4 targets** recalled in both benchmark queries (*CLAYMORE*, *Kiseijuu*, *Shingeki no Kyojin*, *Kaijuu 8-gou*; *Shiki*, *Higurashi* 2006, *Hikaru ga Shinda Natsu*, *Yakusoku no Neverland*). |
| **v3 (Multimodal Final)** | Added CLIP ViT-B/32 poster embeddings (3,000/3,000) + mean-centering + Genre/Tag TF-IDF + franchise filter | Bright 2006 *Higurashi* key visual pulled CLIP toward *Slice of Life*, and E5 anisotropy caused hub titles (*Hidamari Sketch*) to leak across genres. | Restored **5/5** Mystery/Psychological/Supernatural matches for *Higurashi*, **5/5** Slice of Life matches for *Gochuumon wa Usagi desu ka?*, and removed same-franchise leaks in 100% visual-only search. |

### Selected Benchmark Highlights

**1. Free-Text Two-Stage Reranker (`v2.2`, post-patch, Top-120 candidates):**
- *Query: "dark tragic story where humanity fights giant monsters for survival"* → `#0 CLAYMORE` (12.50%), `#1 Kiseijuu: Sei no Kakuritsu` (10.64%), `#2 Shingeki no Kyojin` (7.98%), `#3 Deca-Dence` (8.07%), `#4 Koukaku no Regios` (7.77%).
- *Query: "dark tragic mystery in a remote rural village..." + resilient innocent female protagonist* → `#0 Shiki` (71.46%), `#1 Higurashi no Naku Koro ni` 2006 (55.23%), `#2 Kamisama no Inai Nichiyoubi` (54.47%), `#3 Shinsekai yori` (38.63%), `#4 Mononoke-hime` (27.78%).

**2. Multimodal Hybrid (`v3`, before vs. after mean-centering + TF-IDF):**
- **Seed: *Higurashi no Naku Koro ni* (2006)**
  - Initial Hybrid: *Kokoro Connect*, *Hidamari Sketch*, *Mayo Chiki!*, *Suzumiya Haruhi no Yuuutsu (2009)*, *Ghost Hunt*
  - Hybrid v3: *Another* (2.84), *Shiki* (2.56), *Ghost Hunt* (2.40), *Another: The Other - Inga* (2.29), *Nekomonogatari (Kuro)* (2.20)
  - *Note:* In the deployed web app, **One title per franchise** deduplication prevents secondary entries like *Another: The Other - Inga* from occupying a second slot.
- **Seed: *Gochuumon wa Usagi desu ka?* (2014)**
  - Initial Hybrid: *Sakurasou*, *Maidragon*, *Hidamari Sketch*, *Watashi ni Tenshi ga Maiorita!*, *Mashiroiro Symphony*
  - Hybrid v3: *Koufuku Graffiti* (2.54), *Nekopara OVA* (2.24), *Kobayashi-san Chi no Maidragon* (2.21), *Hinako Note* (2.19), *Do It Yourself!!* (2.15)
- **Seed: *Shingeki no Kyojin* (2013) — 100% Pure Poster Visual (no text/tags/franchise):**
  - Initial Hybrid leaked *Shingeki* compilation/OVA entries (*Guren no Yumiya*, *Kuinaki Sentaku*).
  - Hybrid v3: *Ushio to Tora (TV)* (2.93), *Shigurui* (2.87), *Date A Bullet: Dead or Bullet* (2.81, label overlap = 0.0%), *Alice to Therese no Maboroshi Koujou* (2.80), *Donten ni Warau* (2.74).

---

## Known Limitations & Trade-Offs

- **Spoiler-Free Constraint:** AniList spoiler tags and `~!spoiler!~` blocks were stripped during preprocessing to protect users from plot twists; this naturally softens dark hidden cues for mystery series.
- **Key Visual Aesthetics vs. Story Tone:** Promotional cover posters reflect art style, palette, and lighting rather than narrative genre (e.g., *Higurashi* 2006 looks bright and moe visually). Balancing CLIP weights with Story and Label weights mitigates this trade-off.
- **Franchise Naming Edge Cases:** Spinoff entries with completely distinct title prefixes (such as *Nekomonogatari (Kuro)* relative to other *Monogatari* entries) may occasionally bypass prefix-based franchise matching.
- **Static Catalog Snapshot:** Built on a curated 3,000-title AniList snapshot rather than live GraphQL queries.

---

## Running Locally

```bash
git clone https://github.com/frezein/multimodal-anime-recommender.git
cd multimodal-anime-recommender
pip install -r requirements.txt
streamlit run app.py
```

Ensure all four files listed under `data/` are present before launching Streamlit.

---

## Tech Stack

- **Data Acquisition & Storage:** AniList GraphQL API, `requests`, `pandas`, `pyarrow` (Parquet), `numpy`
- **NLP & Computer Vision (Offline):** PyTorch, `sentence-transformers` (`intfloat/multilingual-e5-base`, `BAAI/bge-reranker-v2-m3`), `transformers` (`openai/clip-vit-base-patch32`), Pillow
- **Similarity Fusion & Web App:** `scikit-learn` (TF-IDF), `streamlit`, `altair`
