#!/usr/bin/env python3
"""Archive local evidence packs for Impact-page cases (data/industry.json).

Trigger: run after every edit to data/industry.json (new or revised Impact
case) — the same workflow step as regenerating the site. The command is
idempotent and incremental: each case's fingerprint is compared with
evidence-local/manifest.json and only new, changed or previously failed cases
are archived; re-running with no changes is a no-op. A full pack contains the
case record (meta.json), a bilingual source index (sources.md), a verification
note (notes.md) and an offline capture of every source page (HTML plus a
plain-text extraction, or the PDF itself).

evidence-local/ is git-ignored on purpose: the archive lives only on this
machine and must never be committed or pushed, so the repository stays small.

Usage:
  python3 tools/archive_impact_evidence.py              # archive new/changed/failed cases
  python3 tools/archive_impact_evidence.py --all        # force re-archive every case
  python3 tools/archive_impact_evidence.py --case ccnet # only cases whose slug matches
  python3 tools/archive_impact_evidence.py --check      # list stale cases; exit 1 if any
"""
import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "industry.json"
ARCHIVE = ROOT / "evidence-local"
MANIFEST = ARCHIVE / "manifest.json"
USER_AGENT = "xwcv-evidence-archiver/1.0 (+https://xwcv.github.io)"
MAX_BYTES = 40 * 1024 * 1024
CURL_TIMEOUT = 240
FETCH_DELAY = 0.4


def slugify(value):
    value = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return re.sub(r"-{2,}", "-", value)


def case_slug(record):
    org = record.get("org", "").split("·")[0].strip()
    return slugify(record.get("project", "case") + "--" + org)[:80].strip("-")


def fingerprint(record):
    blob = json.dumps(record, sort_keys=True, ensure_ascii=False)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()


def load_manifest():
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text(encoding="utf-8"))
    return {"version": 1, "cases": {}}


def save_manifest(manifest):
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


class TextExtractor(HTMLParser):
    """Minimal HTML -> plain text: drops script/style, breaks on block tags."""

    BLOCK = {"p", "div", "section", "article", "header", "footer", "li", "tr",
             "h1", "h2", "h3", "h4", "h5", "h6", "blockquote", "br", "table"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "noscript"):
            self.skip += 1
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style", "noscript") and self.skip:
            self.skip -= 1
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)

    def text(self):
        blob = "".join(self.parts)
        lines = [re.sub(r"[ \t]+", " ", line).strip() for line in blob.splitlines()]
        return "\n".join(line for line in lines if line)


def fetch(url, dest):
    """Download url to dest with curl. Returns (status, http_code, nbytes, sha1)."""
    result = subprocess.run(
        ["curl", "-sL", "--fail", "--max-time", str(CURL_TIMEOUT),
         "-A", USER_AGENT, "-w", "%{http_code}", "-o", str(dest), url],
        capture_output=True, text=True,
    )
    http_code = result.stdout.strip()[-3:] if result.stdout.strip() else "000"
    if result.returncode != 0 or not dest.exists() or dest.stat().st_size == 0:
        dest.unlink(missing_ok=True)
        return "failed", http_code, 0, ""
    size = dest.stat().st_size
    if size > MAX_BYTES:
        dest.unlink(missing_ok=True)
        return "too-large", http_code, size, ""
    return "ok", http_code, size, hashlib.sha1(dest.read_bytes()).hexdigest()


def source_hint(url, index):
    host = re.sub(r"^www\.", "", urlsplit_host(url))
    tail = re.sub(r"[^a-z0-9]+", "-", url.rstrip("/").rsplit("/", 1)[-1].lower())[:40].strip("-")
    return "src-%02d-%s%s" % (index, host, ("-" + tail) if tail else "")


def urlsplit_host(url):
    match = re.match(r"https?://([^/]+)", url)
    return match.group(1) if match else "source"


def archive_case(slug, record):
    case_dir = ARCHIVE / slug
    case_dir.mkdir(parents=True, exist_ok=True)
    sources = record.get("sources", [])
    fetched = []
    for i, src in enumerate(sources, 1):
        label_en, label_zh, url = (list(src) + ["", "", ""])[:3]
        base = source_hint(url, i)
        dest = case_dir / (base + ".bin")
        status, http_code, nbytes, sha1 = fetch(url, dest)
        local = ""
        if status == "ok":
            head = dest.read_bytes()[:512].lstrip()
            if head.startswith(b"%PDF"):
                local = base + ".pdf"
            else:
                local = base + ".html"
            dest.rename(case_dir / local)
            if local.endswith(".html"):
                parser = TextExtractor()
                parser.feed((case_dir / local).read_text(encoding="utf-8", errors="replace"))
                (case_dir / (local + ".txt")).write_text(parser.text() + "\n", encoding="utf-8")
        fetched.append({
            "label_en": label_en, "label_zh": label_zh, "url": url,
            "file": local, "status": status, "http": http_code,
            "bytes": nbytes, "sha1": sha1,
        })
        time.sleep(FETCH_DELAY)

    complete = all(s["status"] == "ok" for s in fetched) if fetched else True
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    (case_dir / "meta.json").write_text(json.dumps({
        "slug": slug,
        "fingerprint": fingerprint(record),
        "archived_at": now,
        "record": record,
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    lines = ["# Evidence sources: %s — %s (%s)" % (record.get("project", ""), record.get("org", ""), record.get("venue", "")), ""]
    for i, s in enumerate(fetched, 1):
        mark = "OK" if s["status"] == "ok" else s["status"].upper()
        lines.append("%d. [%s] %s / %s" % (i, mark, s["label_en"], s["label_zh"]))
        lines.append("   %s" % s["url"])
        if s["file"]:
            lines.append("   local: %s (%d bytes)" % (s["file"], s["bytes"]))
    (case_dir / "sources.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    note = [
        "# Verification note: %s — %s (%s)" % (record.get("project", ""), record.get("org", ""), record.get("venue", "")),
        "",
        "Archived: %s" % now,
        "",
        "## Claim (EN)",
        record.get("en", ""),
        "",
        "## 表述（中文）",
        record.get("zh", ""),
        "",
        "## What each source establishes",
    ]
    for s in fetched:
        note.append("- %s / %s — %s" % (s["label_en"], s["label_zh"], s["url"]))
    note += [
        "",
        "## Reviewer checklist",
        "- [ ] Actor / adopting institution verified from a first-party source",
        "- [ ] Evidence category matches what the source actually shows",
        "- [ ] Quantitative claims keep their original scope and conditions",
        "- [ ] Bilingual wording describes the same verified relationship",
    ]
    (case_dir / "notes.md").write_text("\n".join(note) + "\n", encoding="utf-8")

    return {"fingerprint": fingerprint(record), "archived_at": now,
            "complete": complete, "sources": fetched}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--all", action="store_true", help="force re-archive every case")
    parser.add_argument("--case", help="only cases whose slug contains this text")
    parser.add_argument("--check", action="store_true",
                        help="list cases needing archiving; exit 1 if any")
    args = parser.parse_args()

    records = json.loads(DATA.read_text(encoding="utf-8"))
    manifest = load_manifest()
    used = {}
    for record in records:
        slug = case_slug(record)
        if slug in used:
            used[slug] += 1
            slug = "%s-%d" % (slug, used[slug] + 1)
        else:
            used[slug] = 0
        record["_slug"] = slug

    if args.case:
        needle = slugify(args.case)
        records = [r for r in records if needle in r["_slug"]]
        if not records:
            print("no case matches --case %s" % args.case)
            return 1

    def stale(record):
        entry = manifest["cases"].get(record["_slug"])
        if args.all or not entry:
            return True
        return entry.get("fingerprint") != fingerprint(record) or not entry.get("complete", False)

    pending = [r for r in records if stale(r)]
    if args.check:
        if pending:
            print("%d case(s) need archiving:" % len(pending))
            for r in pending:
                print(" - %s (%s — %s)" % (r["_slug"], r.get("project", ""), r.get("org", "")))
            return 1
        print("all evidence packs are up to date")
        return 0

    if not pending:
        print("all evidence packs are up to date (%d cases)" % len(records))
        return 0

    print("archiving %d of %d case(s)..." % (len(pending), len(records)))
    failures = 0
    for i, record in enumerate(pending, 1):
        slug = record["_slug"]
        print("[%d/%d] %s" % (i, len(pending), slug))
        manifest["cases"][slug] = archive_case(slug, record)
        save_manifest(manifest)
        if not manifest["cases"][slug]["complete"]:
            failures += 1
            missing = [s["url"] for s in manifest["cases"][slug]["sources"] if s["status"] != "ok"]
            for url in missing:
                print("    FAILED: %s" % url)
    done = len(pending) - failures
    print("done: %d complete, %d with failed sources (re-run to retry)" % (done, failures))
    return 0 if not failures else 2


if __name__ == "__main__":
    sys.exit(main())
