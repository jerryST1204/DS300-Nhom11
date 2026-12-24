# VieMuse — Project Context for Gemini

## Purpose

VieMuse is a DS300 course project by a three-person team at UIT, VNU-HCM. It recommends Vietnamese music through Vietnamese-language conversations. The user wants a clear, professional academic report in Vietnamese, with established method names in English. Use this document as context when helping with the project. Verify details against the repository and the listed result files before making new claims.

## Problem and scope

The user can describe music in Vietnamese, name a seed song, refine constraints, request more results, or search for lyrics. The primary offline task is automatic playlist continuation. A playlist is treated as a query context with three seed tracks and the remaining eligible tracks as targets. Playlist co-occurrence is a proxy for relevance. The dataset does not contain individual listening histories or listener satisfaction scores.

ZingMP3 is the primary source. The full catalog contains 28,665 tracks, 22,267 with Audio Features, and 14,594 with Lyrics Embeddings. The selected catalog contains 12,728 tracks with both modalities, 44.40% of the full catalog. Both modalities have 100% coverage within the selected catalog by construction. This is a deliberate coverage trade-off. The full catalog remains available for research and comparison.

## Data and representations

- Metadata includes track ID, title, artist, genre, release year and ZingMP3 URL when available.
- Song Text Embedding uses BGE-M3, 1,024 dimensions, for title and artist. The legacy storage key is `emotion`. It does not mean the vector has 1,024 explicit emotion labels.
- Metadata Summary Embedding describes available metadata. Lyrics Embedding represents lyrics when available. Both use BGE-M3 text embeddings.
- Audio Features are 28 numerical features including tempo, chroma, MFCC, spectral centroid and zero-crossing rate. They are not raw audio or mood labels.
- Playlist IDs define the original Train, Validation and Test splits. Train retains 2,702 playlists and 42,050 track occurrences in the 12k catalog. The ID overlap between splits is zero. One Train/Test pair has Jaccard 0.905 after filtering, so ID separation does not guarantee content independence.
- Mood is a separate experimental feature with eight labels and a separate human annotation study. It is not a validated universal ground truth. Do not claim it drives the default ranking unless code and an experiment show that.

## Architecture

1. Natural Language Understanding and Dialogue State Tracking
   - Rule-based Vietnamese parsing recognizes seed songs, artist, genre, language, year, negation, requested count and some soft preferences.
   - Session state tracks seeds, constraints, previously shown tracks and feedback. Ambiguous titles can trigger clarification.
2. Retrieval and ranking
   - Item-KNN uses playlist co-occurrence similarity.
   - Implicit ALS learns latent factors from playlist-track interactions.
   - Content Cosine compares available Song Text, Metadata Summary, Lyrics and Audio representations. Current weights are 45%, 45%, 5%, 5%.
   - Two-Tower learns query and item projections from playlist pairs. Current normalized input weights are Song Text 80%, Audio 10%, Lyrics 10%, with a 64-dimensional output.
   - Reciprocal Rank Fusion combines the four source rankings with equal weights and k=10. Maximal Marginal Relevance reranks the top 100 using Song Text similarity and lambda=0.9.
   - Most Popular is an evaluation baseline, not a fifth RRF source.
3. Conversational filtering and response
   - Remove seeds, previously shown or blocked tracks, and enforce hard metadata constraints.
   - Apply soft preferences and limited artist diversification when suitable. If needed, search the catalog for additional eligible tracks or ask for clarification.
   - Return tracks and evidence-based explanations. A separate lyrics search path handles topical or exact-text requests with different limitations.

The default flow uses rules and learned recommenders. It does not use an LLM to generate or rerank recommendations. Experimental LLM and semantic retrieval modules exist separately. Do not present them as the default pipeline. Topical lyric search may require local BGE-M3 via Ollama.

## Evaluation protocol

- The internal split yielded 76 eligible Validation queries and 53 eligible Test queries after requiring all three seeds and at least one target in the 12k catalog.
- Validation was used for selection. The internal Test had been inspected earlier and is exploratory.
- Compare V7 and VieMuse using the same 12k candidate catalog, seeds and eligible targets. V7 retains its old training context, so this comparison measures system changes together.
- Report NDCG@10, Recall@100, Hit@10, Coverage@100 and ILD@10 where available. Bootstrap paired query differences for uncertainty.
- A new frozen sample of 2,500 public ZingMP3 playlist URLs yielded 160 eligible queries after parsing, catalog filtering and near-duplicate checks. This is a new sample from the same platform, with selection bias. It is not an independent platform or human relevance judgment.
- Human relevance ratings are still missing. A blinded top-10 pooled rating sheet is prepared under `reports/final_12k/listening_study/`. Each query-track pair can be graded 0, 1 or 2. Mood annotations cannot substitute for query relevance.

## Results

| Evaluation | Method | NDCG@10 | Recall@100 |
|---|---|---:|---:|
| Internal Test, 53 queries | V7 restricted to 12k | 0.4066 | 67.36% |
| Internal Test, 53 queries | VieMuse 12k | 0.4536 | 63.23% |
| New Zing playlists, 160 queries | V7 restricted to 12k | 0.4011 | 69.03% |
| New Zing playlists, 160 queries | VieMuse 12k | 0.4250 | 67.71% |

On the new sample the paired NDCG difference is +0.0239 with a 95% bootstrap interval of [0.0037, 0.0444]. Recall changes by -1.32 percentage points, interval [-2.47, -0.22] percentage points. This is a trade-off, and the result does not establish personal satisfaction.

Internal Test results by method

| Method | NDCG@10 | Recall@100 |
|---|---:|---:|
| Most Popular | 0.0723 | 14.34% |
| Item-KNN | 0.4016 | 51.68% |
| Implicit ALS | 0.4170 | 55.14% |
| Content Cosine | 0.2020 | 34.19% |
| Two-Tower | 0.2697 | 38.36% |
| RRF | 0.4523 | 63.23% |
| RRF + MMR | 0.4536 | 63.23% |

- Validation Content Cosine ablation, with Two-Tower fixed: neither Audio nor Lyrics 0.3255 NDCG, Lyrics 5% 0.3253, Audio 5% 0.3314, both 0.3329. This isolates the Content Cosine branch only.
- Two-Tower weight search used seven configurations, three seeds (42, 123, 2026), five epochs. Validation mean NDCG 0.2042 for 80/10/10 versus 0.2003 for Song Text only. On the previously inspected Test, the respective means were 0.2453 and 0.2127. The paired NDCG difference interval [-0.0091, 0.0709] includes zero. The serving checkpoint uses seed 42.
- Cold-start Recall@100 by target support in Train: 0 occurrences 32.00% (5 queries), 1–2 35.61% (33), 3–9 54.34% (44), 10+ 66.68% (40). Groups can share queries.
- Six Web scenarios, eight turns, seven recommendation responses and one clarification. Hard constraints checked against metadata. This does not establish semantic relevance for all queries.
- Mood human annotation evaluation on targeted samples yielded Micro/Macro F1 0.6443/0.6118 and 0.6721/0.6473 for two annotators. Targeted samples are not representative of the entire catalog.

## Repository map

- `data/` — processed catalog, playlist splits, vectors and manifests.
- `source/` — source snapshots and provenance.
- `recommendation/` — recommenders, multimodal ranking, evaluation.
- `assistant/` — Vietnamese NLU, session state, filtering and local Web app.
- `scripts/` — data processing, training and evaluation scripts.
- `reports/tower_weight_search/serving.json` — active 12k configuration.
- `reports/experiment_12k/` — ranking, ablations and comparison with V7.
- `reports/final_12k/` — audit, frozen fresh sample, scores and blind study sheet.
- `reports/paper/` — ACL LaTeX report and compiled PDF.
- `reports/slides/` — Seminar slides and speaking notes.
- `EXPERIMENT_PLAN.md` — current experiment plan and reproduction commands.
- `SYSTEM_ARCHITECTURE.md` — older architecture notes; where they conflict, inspect current code and serving configuration.

## Running locally

From the repository root, with dependencies installed:

```powershell
python -m pip install -r requirements.txt
python -X utf8 -B -m assistant.lab --open
```

Open http://127.0.0.1:8765. Stop with Ctrl+C. Default chat does not require an LLM. To reproduce the frozen comparison:

```powershell
python -B -X utf8 -m scripts.compare_v7_12k
python -B -X utf8 -m scripts.score_fresh_12k --extended
python -B -X utf8 -m scripts.evaluate_web_use_cases --output reports/final_12k/web_rerun.json
```

Use an unused output filename for the Web evaluation. For LaTeX, compile `reports/paper/main.tex` with XeLaTeX and BibTeX. The upload-ready source set is `reports/overleaf_upload/`.

## Report guidance

Use the project name VieMuse. Prefer established English method names such as Collaborative Filtering, Content-Based Filtering, Two-Tower, Reciprocal Rank Fusion and Maximal Marginal Relevance. Write the surrounding prose in professional Vietnamese with compact paragraphs. Cite verified sources and distinguish the actual implementation from ideas in related papers. Do not invent metrics or claim that Audio, Lyrics, Mood or LLM independently improve the entire system without an appropriate controlled experiment.

The current recommendation is to retain the 12k configuration for the project while reporting the reduction in Recall and catalog coverage. Next steps are real blinded listener ratings, checking any remaining formatting issues and maintaining reproducibility. Do not tune on the frozen fresh sample.
