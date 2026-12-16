# NOTES — dev log

Decisions, failures, and numbers, newest at the top. The goal is that any future
session (or interview walkthrough) starts from facts, not memory. Target: at least
five real decisions or failures by end of v1.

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
