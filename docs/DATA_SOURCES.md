# Data Sources

Decision record for the document corpus used by the Regulation Q&A Assistant.
Research verified live on 2026-12-15/16 via four parallel web-verification passes.
Downloaded on 2026-12-16 — see Download log below. Script:
`backend/app/ingestion/download_rbi.py` (resumable; rerun to pick up new/updated
documents).

## Decision

**Corpus for v1: RBI Master Directions, scoped to a coherent 150–300 document subset.**

Why RBI won (scored against the plan's section-3 criteria):

- **Clean text:** Master Directions are served as server-rendered HTML with full text
  and tables on the legacy site — no OCR, no scanned-image risk. This removes the
  project's #1 declared risk (poor PDF parsing).
- **Chunking-worthy length:** individual documents run ~15–18k words (~60+ pages).
- **Clear structure:** chapters, numbered paragraphs (1.1, 4.2, 9.5), indexes, annexes.
- **Versioning built in:** "Updated as on" stamps, amendment footnotes
  ("Substituted vide ... Amendment Directions, 2026 dated January 19, 2026"),
  explicit supersession clauses, appendices listing consolidated circulars.
- **Corpus size:** 368 unique Master Directions (verified by ID on the listing page).

## Proposed v1 scope (finalize at download time)

RE-wise families from the listing (verified counts): Commercial Banks 46, SFBs 42,
Payments Banks 28, LABs 33, RRBs 27, UCBs 36, Rural Co-operative Banks 30, AIFIs 23,
NBFCs 40, ARCs 5, CICs 5, KCC 4, Internal Ombudsman 7, other (Financial Market, PSL,
MSME, currency, payments, agency banks) ~36.

- Candidate scope A: all banking RE families ≈ 242 docs.
- Candidate scope B: banks + NBFCs + ARCs ≈ 287 docs.
- Outcome: the download-quality check passed for the ENTIRE listing (every document
  yielded clean text — smallest is ~5k chars), so v1 uses **all 367**. Still one
  regulator, one document family; the plan's 100–300 was a sizing guide, and a
  coherent 367 beats an arbitrary trim. Strict-scope fallback if ever needed:
  banks + NBFCs + ARCs ≈ 287 docs.

## Source URLs (legacy platform — pin these; the new portal is JS-only)

- Listing: https://www.rbi.org.in/Scripts/BS_ViewMasterDirections.aspx (368 unique IDs)
- Detail page pattern: https://www.rbi.org.in/Scripts/BS_ViewMasDirections.aspx?id=NNNN
  (HTML full text, incl. tables)
- Master Circulars archive (OUT OF SCOPE for v1):
  https://www.rbi.org.in/scripts/BS_ViewMasterCirculars.aspx
  — its PDFs live on rbidocs.rbi.org.in, which sits behind a JS bot challenge.

## Terms and reuse posture

Verified https://www.rbi.org.in/Scripts/Disclaimer.aspx ("Disclaimer and Website Policies"):

- "© Reserve Bank of India. All Rights Reserved." No explicit reuse/TDM license granted.
- Content provided "as is"; RBI "reserves all right to deny or restrict access ... or
  to block access from a particular Internet address ... without ascribing any reasons
  whatsoever."
- Linking policy prohibits caching and framing of the site; deep links require permission.

**Posture for this project (non-commercial, educational portfolio):**

- Store downloaded text locally for indexing and Q&A; do not republish full documents
  as downloads from our app.
- UI shows short quoted passages with a citation linking to the official RBI page.
- Visible disclaimer: "Not legal advice"; data snapshot date shown.
- Download date recorded per ingestion run (table below, once downloaded).
- If RBI requests removal, we comply and document it.

## Download log

| Date | Scope | Docs fetched | Notes |
| --- | --- | --- | --- |
| 2026-12-16 | Full listing (all categories) | 367/367, 0 failures | 363 in full run (~16 min) + 4 from sample tests. See results below. |

### Download results (2026-12-16)

- 367 documents, 0 failed. HTML snapshot + best-effort text for every document.
- Corpus size: ~20.7M chars ≈ **3.45M words**. Median document ~40.6k chars
  (~6.7k words); largest 701k chars; smallest 5.0k chars.
- "Updated as on" version stamp present on **201/367** documents.
- Layout (gitignored under `data/`): `data/raw/rbi_master_directions/`
  containing `html/{id}.html`, `text/{id}.txt`, `metadata.jsonl` (id, title,
  category, block date, updated-as-on, pdf url/size, sha256, fetch status),
  `manifest.json` (per-run summary), `listing.json` (parsed listing).

## Alternatives evaluated (and why not for v1)

- **SEBI circulars (sebi.gov.in)** — Strong runner-up: 2,807 active circulars,
  text-layer PDFs, explicit supersession chains, open robots.txt. Rejected for v1
  because most circulars are 2–6 pages (weak exercise for structure-aware chunking)
  and one domain keeps the gold set coherent. Planned as the FIRST post-v1 extra
  (second domain; tests whether retrieval quality generalizes). Note: SEBI's
  policy-page links are JS-rendered 404 shells, so its reuse clause stays unverified.
- **Kerala SGST circulars (keralataxes.gov.in)** — Moderate: ~2/3 of sampled PDFs are
  image scans needing OCR; corpus ~95–105 docs (low bound of target); listing gaps.
- **Consumer protection / DPDP** — Moderate: DPDP Act+Rules alone ≈ 6–10 docs (fails
  the 100–300 target); CPA/CCPA enforcement orders are mostly image scans; DoCA terms
  explicitly require permission to reproduce content.

## Known risks

- RBI is mid-platform-migration; legacy URLs may churn. Mitigation: pin document IDs,
  re-verify listing layout before each ingestion run.
- RBI amends Master Directions frequently. Mitigation: store "Updated as on" as
  metadata; re-ingestion is idempotent by document ID.
