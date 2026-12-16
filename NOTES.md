# NOTES — dev log

Decisions, failures, and numbers, newest at the top. The goal is that any future
session (or interview walkthrough) starts from facts, not memory. Target: at least
five real decisions or failures by end of v1.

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
