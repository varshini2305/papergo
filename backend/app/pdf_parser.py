from __future__ import annotations
import io
import statistics
from collections import Counter
from typing import Dict, Tuple
import fitz  # PyMuPDF
import re

CAPTION_RE = re.compile(r"^(Figure|Fig\.|Table|Algorithm|Alg\.)\s*\d+[:\.]?\s*", re.I)
PAGENUM_RE = re.compile(r"^\s*\d+\s*$")


def extract_text_from_pdf(
    pdf_bytes: bytes,
    drop_headers_footers: bool = True,
    two_column: bool = True,
    drop_captions: bool = True,
    min_body_font_size: float = 9.5,
) -> Tuple[str, Dict]:
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    pages = len(doc)

    per_page_lines: list[list[tuple[str, float]]] = []  # [(line_text, avg_font_size)]
    top_lines: list[str] = []
    bot_lines: list[str] = []

    title = (doc.metadata.get("title") or "").strip()

    for p in doc:
        # Use dict mode to get spans with font sizes
        d = p.get_text("dict")
        lines: list[tuple[str, float, float, float]] = []  # (text, avg_size, x0, y0)
        for block in d.get("blocks", []):
            for line in block.get("lines", []):
                sizes = []
                text_parts = []
                x0 = None
                y0 = None
                for span in line.get("spans", []):
                    t = span.get("text", "")
                    if not t.strip():
                        continue
                    text_parts.append(t)
                    sizes.append(span.get("size", 0.0))
                    bbox = span.get("bbox", None)
                    if bbox is not None:
                        x0 = x0 if x0 is not None else bbox[0]
                        y0 = y0 if y0 is not None else bbox[1]
                if not text_parts:
                    continue
                text = "".join(text_parts).strip()
                avg_size = statistics.mean(sizes) if sizes else 0.0
                lines.append((text, avg_size, x0 or 0.0, y0 or 0.0))

        # Two-column heuristic: sort by y, then x; split by median x
        if two_column and lines:
            xs = [x for (_, _, x, _) in lines]
            midx = statistics.median(xs)
            left = [(t, s, x, y) for (t, s, x, y) in lines if x <= midx]
            right = [(t, s, x, y) for (t, s, x, y) in lines if x > midx]
            left.sort(key=lambda r: (r[3], r[2]))
            right.sort(key=lambda r: (r[3], r[2]))
            ordered = left + [("\n", 0.0, 0, 0)] + right
        else:
            ordered = sorted(lines, key=lambda r: (r[3], r[2]))

        # Collapse into pure text lines with avg font size
        page_lines: list[tuple[str, float]] = []
        for (t, s, x, y) in ordered:
            t = t.replace("\u00A0", " ").strip()
            if not t:
                continue
            page_lines.append((t, s))
        per_page_lines.append(page_lines)

        # Header/footer candidates
        if page_lines:
            for l, _ in page_lines[:2]:
                top_lines.append(l)
            for l, _ in page_lines[-2:]:
                bot_lines.append(l)

    # Detect repeating headers/footers
    headers: set[str] = set()
    footers: set[str] = set()
    if drop_headers_footers and pages > 3:
        topc = Counter(top_lines)
        botc = Counter(bot_lines)
        cut = max(2, int(0.3 * pages))
        headers = {k for k, v in topc.items() if v >= cut}
        footers = {k for k, v in botc.items() if v >= cut}

    # Body assembly with filters
    all_lines: list[str] = []
    # Compute dynamic body font threshold per doc
    body_sizes = [s for page in per_page_lines for (_, s) in page]
    body_median = statistics.median(body_sizes) if body_sizes else min_body_font_size
    size_floor = max(min_body_font_size, 0.85 * body_median)

    for page in per_page_lines:
        for text, fsize in page:
            if text in headers or text in footers:
                continue
            if PAGENUM_RE.match(text):
                continue
            if drop_captions and CAPTION_RE.match(text):
                continue
            if fsize < size_floor:
                # likely footnote/caption small text
                continue
            all_lines.append(text)

    joined = "\n".join(all_lines)

    # Trim to Abstract .. before References/Acknowledgments/Appendix
    start_idx = _find_any(joined, ["\nAbstract\n", "\nABSTRACT\n", "\nAbstract:\n"])
    if start_idx is not None:
        joined = joined[start_idx:]
    end_idx = _find_any(joined, ["\nReferences\n", "\nREFERENCES\n", "\nAcknowledgments\n", "\nAppendix\n"])
    if end_idx is not None:
        joined = joined[:end_idx]

    meta = {"title": title, "pages": pages}
    return joined.strip(), meta


def _find_any(s: str, tokens: list[str]) -> int | None:
    for tok in tokens:
        i = s.find(tok)
        if i != -1:
            return i
    return None
