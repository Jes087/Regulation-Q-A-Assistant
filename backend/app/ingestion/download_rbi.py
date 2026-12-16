"""Download RBI Master Directions (HTML detail pages) into data/raw/.

Week 1 ingestion, step 1: build a local snapshot of one regulator's document
family so parsing/chunking can run offline. Raw HTML stays OUT of git
(`data/` is gitignored) -- only metadata summaries are committed.

The listing page groups documents as: category header -> date -> one or more
document rows (title link + PDF icon). We take the HTML detail pages, never
the rbidocs.rbi.org.in PDFs (that host is bot-walled).

Usage (from backend/):
    python -m app.ingestion.download_rbi --listing-only     # parse listing, no downloads
    python -m app.ingestion.download_rbi --limit 5          # sample run
    python -m app.ingestion.download_rbi                    # full run (resumable)
    python -m app.ingestion.download_rbi --category "Commercial Banks" --refresh
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from bs4 import BeautifulSoup

LISTING_URL = "https://www.rbi.org.in/Scripts/BS_ViewMasterDirections.aspx"
DETAIL_URL = "https://www.rbi.org.in/Scripts/BS_ViewMasDirections.aspx?id={doc_id}"

USER_AGENT = "regulation-qa-assistant/0.1 (educational portfolio project; non-commercial)"

# data lives at <repo>/data/raw/rbi_master_directions (gitignored)
DATA_DIR = Path(__file__).resolve().parents[3] / "data" / "raw" / "rbi_master_directions"

DATE_RE = re.compile(r"^[A-Z][a-z]{2} \d{1,2}, \d{4}$")
DOC_LINK_RE = re.compile(r"BS_ViewMasDirections\.aspx\?id=(\d+)")
UPDATED_AS_ON_RE = re.compile(r"Updated as on\s+([A-Z][a-z]+ \d{1,2}, \d{4})")

log = logging.getLogger("download_rbi")


# --------------------------------------------------------------------------- fetch


def make_session() -> requests.Session:
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT, "Accept-Language": "en-US,en;q=0.9"})
    return session


def fetch(session: requests.Session, url: str, tries: int = 3, timeout: float = 30.0) -> str:
    """GET with exponential backoff; raises after `tries` failed attempts."""
    last_error: Exception = RuntimeError("unreachable")
    for attempt in range(1, tries + 1):
        try:
            response = session.get(url, timeout=timeout)
            response.raise_for_status()
            return response.text
        except requests.RequestException as exc:
            last_error = exc
            if attempt < tries:
                backoff = 2**attempt + random.uniform(0, 1)
                log.warning("fetch failed (%s/%s): %s -- retrying in %.1fs", attempt, tries, exc, backoff)
                time.sleep(backoff)
    raise last_error


# ----------------------------------------------------------------------- listing parse


def parse_listing(html: str) -> list[dict[str, Any]]:
    """Walk the listing table: category header -> date -> doc rows.

    A document can appear under more than one category; the first category
    wins and later ones are appended to `also_under`.
    """
    soup = BeautifulSoup(html, "html.parser")
    table = soup.find("table", class_="tablebg")
    if table is None:
        raise ValueError("listing page: no <table class='tablebg'> found")

    records: list[dict[str, Any]] = []
    by_id: dict[str, dict[str, Any]] = {}
    category: str | None = None
    block_date: str | None = None

    for row in table.find_all("tr"):
        link = row.find("a", href=DOC_LINK_RE)
        text = row.get_text(" ", strip=True)

        if link:  # document row
            doc_id = DOC_LINK_RE.search(link["href"]).group(1)
            if doc_id in by_id:  # duplicate listing (e.g. under two categories)
                by_id[doc_id]["also_under"].append(category)
                continue
            pdf_anchor = row.find("a", href=re.compile(r"rbidocs"))
            size_span = row.find("span", id=re.compile(r"^SPDF_"))
            record = {
                "id": doc_id,
                "title": link.get_text(" ", strip=True),
                "category": category,
                "block_date": block_date,
                "pdf_url": pdf_anchor["href"] if pdf_anchor else None,
                "pdf_size": size_span.get_text(" ", strip=True) if size_span else None,
                "url": DETAIL_URL.format(doc_id=doc_id),
                "also_under": [],
            }
            records.append(record)
            by_id[doc_id] = record
        elif DATE_RE.fullmatch(text):  # date row preceding one or more docs
            block_date = text
        elif text and row.find("td"):  # category header row
            category = text

    return records


# ------------------------------------------------------------------------- detail parse


def extract_updated_as_on(html: str) -> str | None:
    """Search the RAW html: the stamp sits inside the PDF icon's title
    attribute (e.g. title='... (<span ...>Updated as on ...</span>)'), which
    soup.get_text() does not include."""
    match = UPDATED_AS_ON_RE.search(html)
    return match.group(1) if match else None


def extract_text(soup: BeautifulSoup) -> str:
    """Best-effort plain text of the document body.

    NOTE (week 1): this is a preview-quality extraction so we can eyeball the
    corpus. The dedicated parse/chunk step will do structure-aware extraction
    (chapters, numbered paragraphs) and is where quality is actually tuned.
    """
    container = soup.find("div", class_="right_blue_border") or soup.find("div", id="annual")
    if container is None:
        return ""
    # drop page chrome (page headings, related-links sections) inside the container
    for heading in container.find_all(["h1", "h2"]):
        heading.decompose()
    lines = [ln.strip() for ln in container.get_text("\n", strip=True).splitlines()]
    lines = [ln for ln in lines if ln]
    # cut trailing page chrome if any survived as plain text
    for marker in ("More Links :", "Follow RBI"):
        if marker in lines:
            lines = lines[: lines.index(marker)]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ------------------------------------------------------------------------------ io


def load_metadata(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    records: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                record = json.loads(line)
                records[record["id"]] = record
    return records


def save_metadata(path: Path, records: dict[str, dict[str, Any]]) -> None:
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for record in sorted(records.values(), key=lambda r: int(r["id"])):
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    tmp.replace(path)


# ------------------------------------------------------------------------------ cli


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download RBI Master Directions HTML pages.")
    parser.add_argument("--limit", type=int, default=0, help="download only first N docs (0 = all)")
    parser.add_argument("--ids", default="", help="comma-separated doc ids to download")
    parser.add_argument("--category", default="", help="substring filter on listing category")
    parser.add_argument("--delay", type=float, default=1.2, help="seconds between requests")
    parser.add_argument("--refresh", action="store_true", help="re-fetch even if HTML already exists")
    parser.add_argument("--listing-only", action="store_true", help="parse listing and exit (no downloads)")
    parser.add_argument("--no-text", action="store_true", help="skip best-effort text extraction")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    html_dir = DATA_DIR / "html"
    text_dir = DATA_DIR / "text"
    meta_path = DATA_DIR / "metadata.jsonl"
    manifest_path = DATA_DIR / "manifest.json"
    html_dir.mkdir(parents=True, exist_ok=True)
    text_dir.mkdir(parents=True, exist_ok=True)

    session = make_session()
    started = datetime.now(timezone.utc)

    log.info("fetching listing: %s", LISTING_URL)
    records = parse_listing(fetch(session, LISTING_URL))
    by_category = Counter(r["category"] for r in records)
    log.info("listing parsed: %d unique documents across %d categories", len(records), len(by_category))
    for cat, count in sorted(by_category.items(), key=lambda kv: -kv[1]):
        log.info("  %4d  %s", count, cat)

    if args.listing_only:
        (DATA_DIR / "listing.json").write_text(
            json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        log.info("wrote %s", DATA_DIR / "listing.json")
        return 0

    wanted = records
    if args.category:
        wanted = [r for r in wanted if args.category.lower() in (r["category"] or "").lower()]
        log.info("category filter %r: %d docs", args.category, len(wanted))
    if args.ids:
        id_set = {i.strip() for i in args.ids.split(",") if i.strip()}
        wanted = [r for r in wanted if r["id"] in id_set]
        log.info("id filter: %d docs", len(wanted))
    if args.limit:
        wanted = wanted[: args.limit]
        log.info("limit: %d docs", len(wanted))

    metadata = load_metadata(meta_path)
    fetched = skipped = failed = 0
    failed_ids: list[str] = []

    for index, record in enumerate(wanted, 1):
        doc_id = record["id"]
        html_path = html_dir / f"{doc_id}.html"
        entry = metadata.get(doc_id, dict(record))

        if html_path.exists() and not args.refresh:
            skipped += 1
            continue

        try:
            html = fetch(session, record["url"])
            time.sleep(args.delay + random.uniform(0, 0.4))  # politeness
            html_path.write_text(html, encoding="utf-8")

            soup = BeautifulSoup(html, "html.parser")
            entry.update(record)
            entry.update(
                {
                    "updated_as_on": extract_updated_as_on(html),
                    "html_bytes": html_path.stat().st_size,
                    "sha256": hashlib.sha256(html.encode("utf-8")).hexdigest(),
                    "fetch_status": "ok",
                    "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                }
            )
            if not args.no_text:
                text = extract_text(soup)
                (text_dir / f"{doc_id}.txt").write_text(text, encoding="utf-8")
                entry["text_chars"] = len(text)
            metadata[doc_id] = entry
            fetched += 1
            log.info(
                "[%d/%d] %s ok (updated_as_on=%s, text=%s chars)",
                index, len(wanted), doc_id, entry.get("updated_as_on"), entry.get("text_chars", "n/a"),
            )
        except Exception as exc:  # noqa: BLE001 -- log and continue with the rest
            failed += 1
            failed_ids.append(doc_id)
            entry.update({"fetch_status": "error", "error": str(exc)[:300]})
            metadata[doc_id] = entry
            log.error("[%d/%d] %s FAILED: %s", index, len(wanted), doc_id, exc)

        if index % 25 == 0:  # checkpoint so a crash keeps earlier work
            save_metadata(meta_path, metadata)

    save_metadata(meta_path, metadata)

    manifest = {
        "run_started_at": started.isoformat(timespec="seconds"),
        "run_finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": LISTING_URL,
        "documents_in_listing": len(records),
        "attempted": len(wanted),
        "fetched": fetched,
        "skipped_existing": skipped,
        "failed": failed,
        "failed_ids": failed_ids,
        "categories": dict(by_category),
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    log.info(
        "done: fetched=%d skipped=%d failed=%d -> %s", fetched, skipped, failed, DATA_DIR
    )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
