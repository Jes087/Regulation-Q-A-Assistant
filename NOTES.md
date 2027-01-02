# NOTES — dev log

Decisions, failures, and numbers, newest at the top. The goal is that any future
session (or interview walkthrough) starts from facts, not memory. Target: at least
five real decisions or failures by end of v1.

## 2027-01-02 — Reranker ships: hit@5 1.000, zero misses — ablation table complete

**Built:** `retrieval/reranker.py` (BaseReranker interface + LocalCrossEncoderReranker,
lru_cache singleton) using cross-encoder/ms-marco-MiniLM-L-6-v2 (~90 MB — the
stronger bge-reranker-base at ~1.1 GB risks OOM on this 5.9 GB box; it stays a
config swap). retrieve() mode="rerank" = funnel: hybrid fetches 50 candidates →
cross-encoder reads (question, chunk) pairs together → reorder → top-k.

**The full ablation table (16 answerable gold questions, same collection):**

| metric | dense | hybrid RRF | **rerank (hybrid candidates)** |
|---|---|---|---|
| hit@5 | 0.812 | 0.812 | **1.000** |
| hit@10 | 0.938 | 0.875 | **1.000** |
| MRR | 0.632 | 0.738 | **0.815** |
| recall@5 | 0.641 | 0.663 | **0.801** |
| recall@10 | 0.850 | 0.801 | **0.871** |
| misses | gold-004 | gold-004, gold-015 | **none** |

**Why it works (mechanism, verified on the diagnostic case):** gold-015's chunk
("promoter... brought down to 26 per cent") sat at dense rank 10 / hybrid rank 11 —
the query word "dilution" never appears in the text, so term-overlap signals
couldn't rescue it. The cross-encoder READ the passage against the question and
promoted it to rank 2. gold-004 (definition-style) recovered the same way.
Perfect hit@5/hit@10, zero misses.

**Production default flipped: RETRIEVAL_MODE=rerank.** Cost: one extra model
(~90 MB resident) + ~2-3 s per /ask question on CPU. Worth it — citation quality
is the product. Dense and hybrid stay one flag away for the ablation table.

**Session note:** OpenBLAS OOM struck again at 0.5 GB free RAM; the reranker
load squeezed through after closing apps. Standing constraint: two resident
models + torch on 5.9 GB is tight — fastembed/ONNX swap remains the structural
exit if memory tightens further.

**Next (week 2 close-out):** answer-mode eval — run the gold set THROUGH /ask and
score the LLM layer (citation accuracy, faithfulness, refusal accuracy with
LLM-as-judge sanity-checked against manual labels). Then week 3: streaming UI.

## 2026-12-29 — Hybrid retrieval (in-house BM25 + RRF): measured, tuned, shipped

**Built:** in-house BM25 sparse encoder (tokenize keeping digits; corpus-fit
vocab+IDF; k1=1.5, b=0.75; persisted vocab JSON) — owned, not imported, because
exact-term matching is the sparse half's whole job. Collection migrated to
named `dense` + `bm25` spaces via backup-and-stream (dense vectors read back
from Qdrant — 650 points/s, no 45-min re-embedding). retrieve() gained
`mode=dense|hybrid`: hybrid = two prefetches fused server-side with RRF.

**Ablation row 2 (same collection, apples-to-apples, 16 answerable questions):**

| metric | dense | hybrid RRF pf50 | hybrid RRF pf100 |
|---|---|---|---|
| hit@5 | 0.812 | 0.812 | 0.812 |
| hit@10 | **0.938** | 0.875 | 0.875 |
| MRR | 0.632 | 0.733 | **0.738** |
| recall@5 | 0.641 | 0.654 | **0.663** |
| recall@10 | **0.850** | 0.801 | 0.801 |

**Production decision: RETRIEVAL_MODE=hybrid (pf100).** Rationale: the LLM
consumes top-5 — at k=5 hybrid is never worse (same hit@5, +0.022 recall@5,
+0.106 MRR). The hit@10/recall@10 deficits matter only at k=10, which nothing
in production uses. Dense stays available via flag for the ablation table.

**Why hybrid loses at k=10 — diagnosed, not guessed:** gold-015's true chunk
("promoter shareholding... brought down to 26 per cent") sits at dense rank 10;
hybrid pushes it to rank 11 because the query word "dilution" never appears in
the chunk text, so BM25 can't rescue it and RRF's fused cutoff lands just
below. Deeper prefetch (100) can't fix it — the chunk was never outside the
prefetch pool; the fused top-10 competition is structural. THE RERANKER is the
designed fix (it reads actual content, not term overlap) — next experiment.

**Bugs of the session:** (1) infinite scroll loop — broke on empty points, but
the last page returns points WITH next_offset=None, so it re-fetched page 1
forever (83,307-line backup for 17,705 points) — fixed by breaking on
offset=None. (2) Dense query via the Query API needs `query=vec, using="dense"`
— prefetch-without-query is a 400. (3) Docker engine died mid-migration once;
the collection survived on the volume, and the migration is resumable by
design (backup file → skip scroll → rebuild). (4) qdrant-client 1.20.1 vs
server 1.12.4 version warning — pin client <1.14 next dependency touch.

**Dense sanity check after migration reproduced the baseline EXACTLY
(0.812/0.938/0.632/0.850)** — proof the named-vector migration was lossless
and the comparison was fair.

**Next:** reranker over hybrid candidates (cross-encoder) → ablation row 3;
then answer-mode eval (LLM judge) on the winning config.

## 2026-12-27 — Gold set + eval runner: dense-only baseline measured

**Artifacts:** `eval/gold_set.jsonl` (19 questions: 16 answerable, 3 out-of-scope;
every expected_source verified against actual chunk labels) + `backend/app/eval/`
(gold loader with validation, hit@k / MRR / recall@k, CLI runner writing
`eval/results/*.json`). This JSON file is the seed of the week-2 ablation table.

**Discovery — RBI's RE-wise template duplication shapes eval design:** the same
regulatory fact appears in SEVERAL RE-wise documents (the Small Account credit
limit lives in 7 KYC docs; the ₹50,000 CDD threshold in 20 chunks across 10 docs),
with drifting clause numbers between families (Clause 26 vs 27, CB KYC uses
Clause 92). Gold questions therefore need FAMILY-WIDE expected_sources: v1 with
one strict doc scored 0.647 hit@5, but retrieval was returning *semantically
correct* sibling-doc hits. After computing all true locations per fact:
hit@5 0.812, hit@10 0.938, MRR 0.632, recall@10 0.850. The "misses" were my
gold set's fault, not retrieval's — exactly the "evaluation fooling myself"
risk the plan warns about, caught by checking what was actually retrieved.

**One gold question dropped (gold-005):** "which paragraph specifies Small
Account operations?" has doc-variant-dependent answers (paragraph 27 in co-op
families, different numbering in Commercial Banks KYC) — a single-number
reference answer would be wrong for half the family. Rewriting it family-aware
is a TODO if the question type is worth keeping.

**Remaining miss (1/16):** the definition-style question ("How is a Small
Account defined?") retrieves the operational limit chunks, not the terse
definition chunk — short definition sentences carry weak dense-signal. Named
failure mode for week 2's hybrid (exact-term boost) + reranker ablation.

**Perf bug fixed:** the embedder was reloaded per call (model load ~8 s every
question/eval item) — now an lru_cache singleton keyed on (model, device,
batch). /ask latency should drop ~8 s → ~2-3 s; eval runs 4× faster.

**Next:** hybrid retrieval (sparse + fusion) → reranker → ablation table vs
this baseline; then answer-mode eval (LLM judge) on top.

## 2026-12-22 — First end-to-end grounded answer: /ask is live with citations + refusal

**Pipeline:** POST /ask → retrieve top-5 from Qdrant → grounded prompt (injection
fences, sources as data) → Gemini structured output → citation mapping → response.

**The anti-hallucination core:** the LLM outputs only source NUMBERS it used; the
pipeline maps numbers → stored payload metadata. Hallucinated citations are
structurally impossible, not merely discouraged. First answer demonstrated it:
the LLM used 2 of 5 retrieved sources and correctly ignored the Universal Bank
and WOS documents also in context.

**Numbers:**

- Grounded answer, end-to-end ~8s (embed ~1s, retrieval ~0.3s, Gemini ~6s).
  Question: SFB minimum capital → ₹300 crore + UCB-transition exception
  (₹150 crore → ₹300 crore in 5 years), cited to SFB Licensing Guidelines
  Clause 18 & 67 with official RBI source URLs. Correct.
- Refusal verified: SEBI expense-ratio question (out of corpus) → grounded=false,
  0 of 5 citations used, honest "sources do not contain" answer. This is the
  question that scored 0.780 in raw search — LLM-judged groundedness beat the
  naive score threshold exactly as the measurement predicted.

**Bugs caught in the first live test:**

1. `GenerateContentConfig(timeout=...)` rejected by this google-genai SDK version
   ("Extra inputs are not permitted") — timeout belongs on the HTTP layer
   (HttpOptions at client construction, ms, with a version-tolerant fallback).
2. `gemini-2.5-flash` is closed to NEW API users (404; Google's error names the
   replacement) → switched to `gemini-3.5-flash-lite`. Model names age fast;
   keep them in config, never hardcoded.

**Also fixed this session:** Docker Desktop doesn't auto-start on login here —
recurring friction; consider Settings → General → start-on-login.

**Next (week 2):** gold question set (50–100) → hybrid retrieval (sparse + fusion
+ rerank) → ablation table (vector-only vs hybrid vs hybrid+rerank) → eval runner.

## 2026-12-20 — Embeddings + Qdrant baseline: 17,705 points, first real retrieval

**Setup:** Docker Compose (Qdrant v1.12.4, Postgres 16, Redis 7) with healthchecks;
pydantic-settings config reading repo `.env`; thin embedding interface
(`embed_documents` vs `embed_query` — BGE models need a query-only instruction
prefix, hidden inside the implementation so callers can't get it wrong).

**Numbers:**

- Model: BAAI/bge-small-en-v1.5, 384-dim, cosine, normalized vectors, CPU.
- Full index: 17,705/17,705 points verified in Qdrant. ~45 min at ~6 chunks/s —
  CPU-bound at ~2k tokens/s sustained (chunks are ~1,000 chars). If re-indexing
  becomes a chore: smaller model, ONNX (fastembed), or GPU. Not blocking.
- Point IDs: UUIDv5 of chunk_id → re-runs upsert over the same points, never
  duplicate. Collection is dense-only for the week-1 baseline; hybrid (sparse)
  joins in week 2.

**First searches (the honest findings):**

- KYC question → top hits are the three KYC Master Directions (UCB/LAB/RRB),
  section path `CHAPTER VI - CDD Procedure > Clause 27`, score 0.771. Breadcrumbs
  work as citations.
- Gold-loan PSL limit → right document, WRONG clause ("Education ₹25 lakh" at
  0.777 instead of the gold-loan clause). Dense-only retrieval is domain-accurate
  but clause-imprecise — the empirical case for week 2's hybrid + rerank ablation.
- Out-of-corpus SEBI question → score **0.780** (an RBI chunk citing SEBI MF
  regulations), HIGHER than the good KYC hits. All-banking text lives in a narrow
  cosine band (~0.75–0.80), so score-only refusal thresholds are unsafe — the
  empirical case for week 3's refusal path (retrieval-score check AND LLM check).

**Small bugs caught by the smoke test:** Windows cp1252 console crashes printing
RBI en-dashes (fixed: force UTF-8 stdout/stderr in the CLI); `payload` typed
`dict | None` in qdrant-client stubs (fixed: `hit.payload or {}`).

**Next:** minimal FastAPI `/ask` (vector-only retrieval → grounded prompt →
citations) — then week 2: gold set, hybrid retrieval, ablation table.

## 2026-12-17 — Structure-aware chunking: 17,705 chunks, 5 bugs diagnosed and fixed

**Result:** all 367 docs → **17,705 chunks** (median 1,008 chars, p25 829, p75 1,550,
max 2,400; ~20.8M chars ≈ raw corpus size). 2.1% of chunks are preamble-only;
837 distinct top-level sections; 1,108 chunks carry rendered tables. Every chunk
carries: doc id/title, regulator, doc_type, category, block date, updated-as-on,
source URL, section path (e.g. `CHAPTER VI - Customer Due Diligence > Clause 8.2`),
chunk index. Output: `data/processed/rbi_master_directions/chunks.jsonl`.

**Chunking decisions (deliberate, to be revisited with eval numbers in week 2):**

- Structure detection is regex-based over text blocks (RBI's HTML has no semantic
  headings). Three heading styles handled: `CHAPTER – I TITLE`, `Chapter I: T`,
  `A) TITLE` (short docs), plus `ANNEX – II: T` / `Annex 1` and numbered clauses.
- Chunk = clause-group merged toward 1,500 chars, hard max 2,400, **no raw-text
  overlap** — context rides on section-path metadata instead (the overlap trade-off
  gets measured in the ablation, not guessed).
- Chunk metadata keeps the section path of its FIRST block; chunks may span clauses.
- Tables: RBI wraps whole documents in layout tables → unwrapped to text flow;
  genuine data tables rendered `cell | cell` per row, never split mid-row.

**The bug hunt (all found by testing on 3 sample docs before the full run):**

1. **Regex crash:** en/em dashes (`–`, `—`) inside a character class formed an
   invalid range (`—` to `:`). Fix: `–`/`—` escapes.
2. **Silent data doubling:** `--refresh` opened `chunks.jsonl` in append mode, so
   re-runs stacked duplicates (a doc counted 228+94 chunks). Fix: refresh truncates.
3. **Dead code path:** the orphan-chunk cleanup built `final` but the chunk loop
   still iterated `raw` — the merge result was computed and thrown away. Symptom:
   64-char chunks. Fix: one line, `raw = final`.
4. **Nested-table double emission:** layout-table recursion used `find_all('tr')`,
   which grabs rows at ALL depths — a nested table's content walked via the outer
   recursion AND again via its own node (198k chars emitted vs 86k actual). Fix:
   `_direct_rows()` — only each table's own rows, with a generic-recursion
   fallback for RBI's malformed `<table><table>` nesting (zero direct rows).
5. **Leaf flattening:** RBI wraps content in `<font>`/`<span>` leaves where line
   breaks are `<br>`s and the whole 86k-char body sat in ONE `<td>`. Splitting at
   `<br>` AND block-level descendants (p/table/tr/headings), with tables found in
   leaves rendered row-wise and fingerprint-deduped like everywhere else.

**Correction to an earlier claim (2026-12-18):** I first believed RBI "ships
duplicate content — one annex table appears 4× in the DOM". That was WRONG.
Verified against the raw HTML: the district table occurs exactly once in the
source bytes. The "4×" came from counting ancestor wrapper tables whose
`get_text()` includes nested descendants — 1 real table + 3 wrappers that
*contain* it. The actual output duplication (38,180 → 17,705 chunks) was caused
by the deep-row walk bug (#4) emitting nested-table content through multiple
tree paths, plus leaf flattening (#5) fragmenting cells. The real RBI quirk is
**malformed legacy HTML** — `<table>` directly inside `<table>`, unclosed tags,
the whole 86k-char body in one `<td>` — from a 2000s-era ASPX CMS; each parser
repairs it into a different tree. Lesson recorded: verify against the raw
source before blaming the data. (The table-fingerprint and ≥300-char block
dedupe stay in the code as safety nets; on the fixed parser they fire zero
times on the sample docs.)

**Next:** docker-compose (Qdrant, Postgres, Redis) → embed + index → vector-only
baseline retrieval → minimal `/ask`.

## 2026-12-16 — First ingestion: all 367 Master Directions downloaded, zero failures

**Numbers:**

- 367/367 documents (363 in the full run + 4 from sample tests), 0 failures.
  Run took ~16 min at a 1.2s + jitter politeness delay.
- Corpus: ~3.45M words total; median document ~6.7k words; largest ~117k words
  (701k chars); smallest ~835 words. No document under 5k chars — every doc has
  real text, confirming the "clean HTML" premise from the research pass.
- "Updated as on" stamps found on 201/367 docs (version metadata for free).
- Storage: `data/raw/rbi_master_directions/{html/, text/, metadata.jsonl,
  manifest.json}` — gitignored; raw regulator content stays local, never published.

**Two bugs the sample run caught before the full run (both would have corrupted
metadata silently across all 367 docs):**

1. The "Updated as on" stamp lives inside an `<img title='...'>` attribute, not in
   visible text — `soup.get_text()` can't see it. Fixed by regexing the raw HTML.
2. The date regex used 3-letter months (`[A-Z][a-z]{2}`), so "November 22, 2018"
   never matched. Fixed to full month names (`[A-Z][a-z]+`).

**Scope decision:** use all 367 (rationale in docs/DATA_SOURCES.md).

**Next:** structure-aware parse/chunk → docker-compose (Qdrant, Postgres, Redis) →
embed/index → vector-only baseline + `/ask` endpoint.

## 2026-12-16 — Data source locked: RBI Master Directions (v1)

**Decision:** one regulator for v1 — RBI Master Directions, scoped to a coherent
150–300 doc subset (banks/NBFC families). SEBI becomes the first post-v1 extra, not a
v1 feature. Full record: docs/DATA_SOURCES.md.

**Why (research-verified, not assumed):**

- MDs are server-rendered HTML full text → removes the scanned-PDF/OCR risk, which
  the plan flags as the #1 ingestion risk.
- ~15–18k words each, chapters + numbered paragraphs → real structure-aware chunking.
- Versioning is native ("Updated as on" stamps, amendment footnotes, supersession
  clauses).
- 368 unique MDs verified on the listing; SEBI has 2,807 circulars but most are 2–6
  pages — weaker exercise for structure-aware chunking.

**Surprises found by the research pass (would have been missed from memory):**

- rbidocs.rbi.org.in (the PDF host) is bot-walled with a JS challenge → stay on the
  HTML legacy pages entirely, never scrape the PDF host.
- DoCA (consumer protection) explicitly requires permission to reproduce → hard no.
- Kerala SGST circulars are ~2/3 image scans; corpus sits at the low bound (~95–105).
- SEBI's policy-page links are JS-rendered 404 shells — its reuse clause is unverified.

**Why not RBI + SEBI together in v1:** the gold set, ablations, and refusal path are
per-domain work — two domains double labeling effort with no extra learning, and it
muddies the story. As a post-v1 extra it becomes a generalization experiment instead.

**Numbers:** none yet (pre-build). Next: download script → first ingestion counts
go here.
