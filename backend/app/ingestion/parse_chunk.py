"""Parse raw RBI Master Direction HTML into structure-aware chunks.

Week 1 ingestion, step 2: turn data/raw/rbi_master_directions/html/*.html into
chunks that respect document structure (chapters, numbered clauses, annexes,
lettered sections) and carry citation-grade metadata on every chunk.

Design decisions (deliberate, revisit with eval numbers in week 2):

- STRUCTURE DETECTION is regex-based over text blocks, because RBI's legacy HTML
  carries structure in plain <p> text, not semantic headings. Three heading
  styles are handled: "CHAPTER – I TITLE" (en/em dash variants), "Chapter I: T",
  lettered sections "A) TITLE" (short documents), "ANNEX – II: T" / "Annex 1".
- TOC DUPLICATION: most documents print an index/TOC, so heading lines appear
  twice. v1 accepts this: the later (body) occurrence wins as "current section",
  so the few chunks covering the TOC itself may carry a slightly early section
  label. Known limitation; noted in NOTES.md.
- CHUNK = consecutive clause/paragraph blocks merged toward `--target-chars`
  (default 1500, hard max 2400) with NO raw-text overlap: context is carried by
  the section breadcrumb metadata instead (overlap trade-off to be measured).
- TABLES: RBI's layout tables (whole documents live in them) are unwrapped to
  text flow; genuine data tables (most rows have >=2 short cells) are kept as
  one block rendered "cell | cell" per row, and never split mid-row.
- Chunk text is stored WITHOUT the breadcrumb; embeddings can prepend it at
  index time. metadata.jsonl from the download step supplies doc-level fields.

Usage (from backend/):
    python -m app.ingestion.parse_chunk --ids 12799,11322,13443
    python -m app.ingestion.parse_chunk                 # all docs
    python -m app.ingestion.parse_chunk --target-chars 1200 --refresh
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from bs4 import BeautifulSoup, Tag
from bs4.element import Comment, NavigableString

REPO_ROOT = Path(__file__).resolve().parents[3]
RAW_DIR = REPO_ROOT / "data" / "raw" / "rbi_master_directions"
OUT_DIR = REPO_ROOT / "data" / "processed" / "rbi_master_directions"

REGULATOR = "RBI"
DOC_TYPE = "master_direction"

# ---- structure patterns (verified against real corpus, see probe notes) ----
# en/em dashes are written as unicode escapes so regex character classes can
# never be mangled by file encoding; "-" is always last in a class (literal).
RE_CHAPTER = re.compile(
    r"(?i)^chapter\s*[–—:-]?\s*([ivxlc0-9]+)\b\s*[–—:.]?\s*(.*)$"
)
RE_ANNEX = re.compile(
    r"(?i)^annex(?:ure)?\s*[–—:-]?\s*([0-9ivxlc]+[a-z]?)\b\s*[:.–—-]?\s*(.*)$"
)
RE_LETTER_SECTION = re.compile(r"^([A-Z])\)\s+([A-Z].+)$")
RE_CLAUSE = re.compile(r"^(\d{1,2}(?:\.\d{1,3}){0,3})\s*[\.\)]?\s+(.+)$")
RE_SIZE_CHROME = re.compile(r"^\(?\s*[\d.]+\s*(kb|mb)\s*\)?$", re.I)
TRAILING_CHROME = {"archives", "more links :", "more links:", "follow rbi"}

MAX_BLOCK_CHARS = 2400  # single blocks bigger than this get sentence-split


# ------------------------------------------------------------------ html -> blocks


def _direct_rows(table: Tag) -> list[Tag]:
    """A table's OWN rows, not rows of tables nested inside its cells.

    Using find_all('tr') here was the source of a double-emission bug: rows of
    nested tables were walked via the outer layout recursion AND again when the
    nested <table> node itself was reached.
    """
    rows = table.find_all("tr", recursive=False)
    if not rows:
        rows = [
            r
            for section in table.find_all(["tbody", "thead", "tfoot"], recursive=False)
            for r in section.find_all("tr", recursive=False)
        ]
    return rows


def _is_data_table(table: Tag) -> bool:
    """Layout table (RBI wraps whole documents in them) vs genuine data table."""
    rows = _direct_rows(table)
    if len(rows) < 2:
        return False
    multi = [r for r in rows if len(r.find_all(["td", "th"], recursive=False)) >= 2]
    if len(multi) / len(rows) < 0.5:
        return False
    cell_texts = [
        c.get_text(" ", strip=True) for r in rows for c in r.find_all(["td", "th"], recursive=False)
    ]
    if not cell_texts:
        return False
    avg = sum(len(t) for t in cell_texts) / len(cell_texts)
    return avg < 150 and len(table.get_text()) < 8000


def _render_table(table: Tag) -> str:
    lines = []
    for row in _direct_rows(table):
        cells = [c.get_text(" ", strip=True) for c in row.find_all(["td", "th"], recursive=False)]
        if any(cells):
            lines.append(" | ".join(cells))
    return "\n".join(lines)


_SPLIT_TAGS = {"p", "table", "div", "ul", "ol", "tr", "td", "th", "h1", "h2", "h3", "h4", "h5", "h6"}


def _leaf_blocks(tag: Tag, seen_tables: set[str]) -> list[tuple[str, str]]:
    """Typed blocks from a leaf element, split at <br> AND block-level
    descendants (RBI wraps content in <font>/<span> leaves; line breaks are
    <br>s and real paragraphs may sit deeper than a direct-child scan sees).
    Data tables found down here are rendered row-wise and fingerprint-deduped
    exactly like tables met by walk()."""
    parts: list[tuple[str, str]] = []
    buf: list[str] = []

    def flush() -> None:
        text = " ".join("".join(buf).split())
        if text:
            parts.append(("para", text))
        buf.clear()

    def rec(node: Tag) -> None:
        for ch in node.children:
            if isinstance(ch, NavigableString):
                if not isinstance(ch, Comment):
                    buf.append(str(ch))
                continue
            if not isinstance(ch, Tag):
                continue  # narrows the type; also skips doctypes, PIs, etc.
            name = ch.name or ""
            if name == "br":
                flush()
            elif name in ("img", "hr", "input", "script", "style"):
                continue
            elif name == "table":
                fingerprint = _norm(ch.get_text(" "))
                if len(fingerprint) > 100 and fingerprint in seen_tables:
                    continue
                seen_tables.add(fingerprint)
                flush()
                if _is_data_table(ch):
                    rendered = _render_table(ch)
                    if rendered:
                        parts.append(("table", rendered))
                else:
                    rec(ch)
                flush()
            elif name in _SPLIT_TAGS:
                flush()
                rec(ch)
                flush()
            else:
                rec(ch)

    rec(tag)
    flush()
    return parts


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def walk(node: Tag, out: list[tuple[str, str]], seen_tables: set[str]) -> None:
    """Flatten DOM in document order into (block_type, text) blocks.

    Tables are fingerprinted and repeats skipped: RBI's malformed legacy HTML
    (e.g. <table> directly inside <table>) gets repaired differently by each
    parser, and without the guard the same table could be reached through
    more than one tree path and emitted twice. Verified against the raw
    source: the page itself does NOT duplicate table content.
    """
    for child in node.children:
        if isinstance(child, NavigableString):
            if not isinstance(child, Comment):
                text = str(child).strip()
                if text:
                    out.append(("text", text))
            continue
        if not isinstance(child, Tag):
            continue
        name = child.name or ""
        if name in ("script", "style", "hr", "img", "br", "input"):
            continue
        if name == "table":
            fingerprint = _norm(child.get_text(" "))
            if len(fingerprint) > 100 and fingerprint in seen_tables:
                continue
            seen_tables.add(fingerprint)
            if _is_data_table(child):
                rendered = _render_table(child)
                if rendered:
                    out.append(("table", rendered))
            else:  # layout table: recurse into cells to keep reading order
                rows = _direct_rows(child)
                if rows:
                    for row in rows:
                        for cell in row.find_all(["td", "th"], recursive=False):
                            walk(cell, out, seen_tables)
                else:
                    # malformed nesting (e.g. <table><table> with no rows):
                    # treat the table like a generic container and recurse
                    for sub in child.find_all(True, recursive=False):
                        walk(sub, out, seen_tables)
            continue
        if name in ("ul", "ol"):
            for li in child.find_all("li", recursive=False):
                text = li.get_text(" ", strip=True)
                if text:
                    out.append(("list", text))
            continue
        has_block_children = child.find(["table", "div", "p", "ul", "ol"], recursive=False)
        if has_block_children:
            walk(child, out, seen_tables)
            continue
        # leaf element: split into typed parts (br/paragraph/table aware)
        out.extend(_leaf_blocks(child, seen_tables))


def extract_blocks(html: str) -> list[tuple[str, str]]:
    soup = BeautifulSoup(html, "html.parser")
    # RBI pages carry hidden elements (e.g. year-filter dropdowns) — drop them
    for hidden in soup.find_all(style=re.compile(r"display\s*:\s*none|visibility\s*:\s*hidden", re.I)):
        hidden.decompose()
    container = soup.find("div", class_="right_blue_border") or soup.find("div", id="annual")
    if container is None:
        return []
    blocks: list[tuple[str, str]] = []
    walk(container, blocks, seen_tables=set())

    # safety net: drop long blocks repeated verbatim (no real cases found in
    # the corpus once the walk bugs were fixed, but malformed-HTML repairs
    # could still produce them on future re-ingestion)
    seen_long: set[str] = set()
    deduped: list[tuple[str, str]] = []
    for btype, text in blocks:
        if len(text) >= 300:
            fp = _norm(text)
            if fp in seen_long:
                continue
            seen_long.add(fp)
        deduped.append((btype, text))
    blocks = deduped

    # scrub size-chrome fragments in the document head: "( 817 kb )" may arrive
    # as one block or split into "(", "256 kb", ")" interleaved with the
    # download-link label. Only the first blocks are inspected (chrome never
    # appears mid-document).
    def _is_chrome(text: str) -> bool:
        return (
            bool(RE_SIZE_CHROME.fullmatch(text))
            or bool(re.fullmatch(r"[()\[\]]+", text))
            or text.strip().lower() == "master directions"
            or text.lower().startswith("master directions (")
        )

    head_end = min(12, len(blocks))
    head = [b for b in blocks[:head_end] if not _is_chrome(b[1])]
    blocks = head + blocks[head_end:]

    # cut trailing page chrome
    for i, (_, text) in enumerate(blocks):
        if text.strip().lower().rstrip(":") in {t.rstrip(":") for t in TRAILING_CHROME}:
            blocks = blocks[:i]
            break
    return blocks


# ---------------------------------------------------------------- blocks -> chunks


def _split_long(text: str, max_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    sentences = re.split(r"(?<=\.)\s+", text)
    parts: list[str] = []
    buf = ""
    for sentence in sentences:
        if len(sentence) > max_chars:  # pathological: split hard
            for i in range(0, len(sentence), max_chars):
                parts.append(sentence[i : i + max_chars])
        elif buf and len(buf) + len(sentence) + 1 > max_chars:
            parts.append(buf)
            buf = sentence
        else:
            buf = f"{buf} {sentence}".strip()
    if buf:
        parts.append(buf)
    return parts


class SectionState:
    """Tracks where we are in the document: chapter/annex/letter + clause no."""

    def __init__(self) -> None:
        self.chapter: str | None = None
        self.annex: str | None = None
        self.letter: str | None = None
        self.clause: str | None = None

    def path(self) -> list[str]:
        parts = []
        if self.chapter:
            parts.append(self.chapter)
        if self.annex:
            parts.append(f"Annex {self.annex}")
        if self.letter:
            parts.append(self.letter)
        if self.clause:
            parts.append(f"Clause {self.clause}")
        return parts or ["(preamble)"]

    def update(self, text: str, next_text: str | None) -> bool:
        """Try to interpret a block as a structural heading. Returns True if so."""
        first_line = text.splitlines()[0].strip() if text else ""

        m = RE_CHAPTER.match(first_line)
        if m:
            # strip leftover separator chars ("- Preliminary" when the raw
            # heading used a plain hyphen our separator class didn't consume)
            title = m.group(2).strip(" -:.–—")
            if not title and next_text and next_text.isupper() and len(next_text) < 90:
                title = next_text.strip(" -:.–—")
            self.chapter = f"CHAPTER {m.group(1).upper()}" + (f" - {title}" if title else "")
            self.annex = None
            self.letter = None
            self.clause = None
            return True

        m = RE_ANNEX.match(first_line)
        if m:
            title = m.group(2).strip()
            self.annex = m.group(1).upper() + (f" - {title}" if title else "")
            self.clause = None
            return True

        m = RE_LETTER_SECTION.match(first_line)
        if m:
            self.letter = f"{m.group(1)}) {m.group(2).strip()}"
            self.clause = None
            return True

        m = RE_CLAUSE.match(first_line)
        if m:
            self.clause = m.group(1)
            return True

        return False


def assemble_chunks(
    blocks: list[tuple[str, str]], doc_title: str, target_chars: int, max_chars: int
) -> list[dict[str, Any]]:
    # first pass: attach section context + split oversized blocks
    prepared: list[tuple[list[str], str, str]] = []  # (section_path, text, block_type)
    state = SectionState()
    for i, (btype, text) in enumerate(blocks):
        next_text = blocks[i + 1][1].splitlines()[0].strip() if i + 1 < len(blocks) else None
        state.update(text, next_text)
        for piece in _split_long(text, max_chars):
            prepared.append((state.path(), piece, btype))

    # second pass: greedy fill toward target; flush at section boundaries only
    # when the buffer is already reasonably full; hard cap at max_chars.
    # Chunk metadata keeps the section path of its FIRST block; chunks may span
    # several clauses (clause granularity is finer than chunk granularity).
    raw: list[dict[str, Any]] = []
    buf: dict[str, Any] | None = None
    comfortable = target_chars * 0.5
    for section_path, text, btype in prepared:
        if buf is None:
            buf = {"section_path": section_path, "text": text, "types": Counter([btype])}
            continue
        new_len = len(buf["text"]) + len(text) + 1
        boundary = section_path != buf["section_path"]
        if (boundary and len(buf["text"]) >= comfortable) or new_len > max_chars:
            raw.append(buf)
            buf = {"section_path": section_path, "text": text, "types": Counter([btype])}
        else:
            buf["text"] += "\n" + text
            buf["types"][btype] += 1
        if buf and len(buf["text"]) >= target_chars:
            raw.append(buf)
            buf = None
    if buf:
        raw.append(buf)

    # cleanup: fold orphan chunks (<200 chars) into neighbors — backward first
    # (grows the previous chunk), then forward for any that remain (start of doc)
    final: list[dict[str, Any]] = []
    for item in raw:
        if final and len(item["text"]) < 200 and len(final[-1]["text"]) + len(item["text"]) + 1 <= max_chars * 1.15:
            final[-1]["text"] += "\n" + item["text"]
        else:
            final.append(item)
    if len(final) >= 2 and len(final[0]["text"]) < 200:
        final[1]["text"] = final[0]["text"] + "\n" + final[1]["text"]
        final.pop(0)

    raw = final  # cleanup result replaces the raw sequence
    n = len(raw)
    chunks = []
    for idx, item in enumerate(raw):
        chunks.append(
            {
                "chunk_id": None,  # filled below once doc_id is known
                "section_path": item["section_path"],
                "text": item["text"].strip(),
                "block_types": {k: v for k, v in item["types"].items()},
                "char_count": len(item["text"]),
                "chunk_index": idx,
                "n_chunks": n,
            }
        )
    return chunks


# ------------------------------------------------------------------- cli / runner


def load_doc_metadata() -> dict[str, dict[str, Any]]:
    meta_path = RAW_DIR / "metadata.jsonl"
    records: dict[str, dict[str, Any]] = {}
    with meta_path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                record = json.loads(line)
                records[record["id"]] = record
    return records


def chunk_document(
    doc_id: str, doc_meta: dict[str, Any], target_chars: int, max_chars: int
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    html_path = RAW_DIR / "html" / f"{doc_id}.html"
    html = html_path.read_text(encoding="utf-8")

    blocks = extract_blocks(html)
    chunks = assemble_chunks(blocks, doc_meta.get("title", ""), target_chars, max_chars)

    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    common = {
        "doc_id": doc_id,
        "doc_title": doc_meta.get("title"),
        "regulator": REGULATOR,
        "doc_type": DOC_TYPE,
        "category": doc_meta.get("category"),
        "block_date": doc_meta.get("block_date"),
        "updated_as_on": doc_meta.get("updated_as_on"),
        "source_url": doc_meta.get("url"),
        "fetched_at": doc_meta.get("fetched_at"),
        "chunked_at": now,
    }
    for chunk in chunks:
        chunk["chunk_id"] = f"{doc_id}:{chunk['chunk_index']:04d}"
        chunk.update(common)

    stats = {
        "doc_id": doc_id,
        "blocks": len(blocks),
        "n_chunks": len(chunks),
        "char_count": sum(c["char_count"] for c in chunks),
    }
    return chunks, stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Chunk RBI Master Directions HTML into structured chunks.")
    parser.add_argument("--ids", default="", help="comma-separated doc ids (default: all)")
    parser.add_argument("--limit", type=int, default=0, help="process first N docs (0 = all)")
    parser.add_argument("--target-chars", type=int, default=1500)
    parser.add_argument("--max-chars", type=int, default=2400)
    parser.add_argument("--refresh", action="store_true", help="re-chunk even if output exists")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    log = logging.getLogger("parse_chunk")

    metadata = load_doc_metadata()
    doc_ids = sorted(metadata, key=int)
    if args.ids:
        id_set = {i.strip() for i in args.ids.split(",") if i.strip()}
        doc_ids = [d for d in doc_ids if d in id_set]
    if args.limit:
        doc_ids = doc_ids[: args.limit]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    chunks_path = OUT_DIR / "chunks.jsonl"

    existing: dict[str, int] = {}
    if chunks_path.exists() and not args.refresh:
        with chunks_path.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    record = json.loads(line)
                    existing[record["doc_id"]] = record["n_chunks"]
        log.info("existing chunks for %d docs (use --refresh to redo)", len(existing))

    all_stats: list[dict[str, Any]] = []
    total_chunks = 0
    # --refresh rewrites the whole file; without it, append only new docs
    out_mode = "w" if args.refresh else "a"
    with chunks_path.open(out_mode, encoding="utf-8") as out:
        for i, doc_id in enumerate(doc_ids, 1):
            if doc_id in existing and not args.refresh:
                total_chunks += existing[doc_id]
                continue
            chunks, stats = chunk_document(doc_id, metadata[doc_id], args.target_chars, args.max_chars)
            for chunk in chunks:
                out.write(json.dumps(chunk, ensure_ascii=False) + "\n")
            all_stats.append(stats)
            total_chunks += len(chunks)
            if i % 25 == 0 or i == len(doc_ids):
                log.info("[%d/%d] chunked %s -> %d chunks", i, len(doc_ids), doc_id, len(chunks))

    # aggregate stats
    if all_stats:
        sizes = []
        with chunks_path.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    sizes.append(json.loads(line)["char_count"])
        sizes.sort()
        summary = {
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "params": {"target_chars": args.target_chars, "max_chars": args.max_chars},
            "docs_processed_this_run": len(all_stats),
            "total_chunks_all_files": len(sizes),
            "chunk_chars": {
                "min": sizes[0],
                "p25": sizes[len(sizes) // 4],
                "median": sizes[len(sizes) // 2],
                "p75": sizes[3 * len(sizes) // 4],
                "max": sizes[-1],
            },
            "per_doc": all_stats,
        }
        (OUT_DIR / "chunking_stats.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        log.info(
            "done: %d chunks total | chars min/median/max = %d/%d/%d",
            len(sizes), sizes[0], sizes[len(sizes) // 2], sizes[-1],
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
