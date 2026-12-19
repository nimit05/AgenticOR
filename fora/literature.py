"""Scholarly search for A1: OpenAlex, Semantic Scholar, arXiv. Standard library only. Owner: INFRA agent.

Only queries about the public problem leave the machine. Generic User-Agent; no personal details.
Failures of one service never fail the search.

The three services are queried in parallel (one thread each); within a service the queries run one after
another with a short pause, as their usage policies ask. A service that answers 429 (its anonymous quota
is used up; Semantic Scholar and OpenAlex both do this) is retried once after a short wait and otherwise
skipped for the rest of the search.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor

USER_AGENT = "fora-literature/0.1"
MAX_BYTES = 4 * 1024 * 1024
ABSTRACT_CHARS = 1200
PAUSE_S = {"openalex": 0.2, "semantic_scholar": 1.1, "arxiv": 3.0}  # between queries to one service
RETRY_429_S = 5.0  # longest wait before the one retry after a 429

_ATOM = "{http://www.w3.org/2005/Atom}"
_ARXIV = "{http://arxiv.org/schemas/atom}"


MAX_FAILURES = 2  # consecutive failures of one service before the search stops asking it


class _RateLimited(RuntimeError):
    pass


def search(queries: list[str], *, per_query: int = 5, timeout: float = 20, log=print) -> list[dict]:
    """Deduplicated results: {"title", "year", "venue", "authors", "abstract" (<= 1200 chars), "url",
    "citations", "source"}; most cited first."""
    queries = [" ".join(q.split()) for q in queries if q and q.strip()]
    if not queries:
        return []
    services = {"openalex": _openalex, "semantic_scholar": _semantic_scholar, "arxiv": _arxiv}

    def run(name: str) -> list[dict]:
        found: list[dict] = []
        failures = 0
        for i, query in enumerate(queries):
            if i:
                time.sleep(PAUSE_S[name])
            try:
                found += services[name](query, per_query, timeout)
                failures = 0
            except _RateLimited:
                log(f"literature: {name} is rate limiting anonymous requests; skipping it for this search")
                break
            except Exception as error:  # one service's failure never fails the search
                failures += 1
                log(f"literature: {name} failed for {query!r}: {type(error).__name__}: {str(error)[:160]}")
                if failures >= MAX_FAILURES:  # e.g. timing out: do not wait on it for every query
                    log(f"literature: {name} failed {failures} times in a row; skipping it for this search")
                    break
        return found

    with ThreadPoolExecutor(max_workers=len(services)) as pool:
        batches = list(pool.map(run, services))
    merged: dict[str, dict] = {}
    for batch in batches:
        for row in batch:
            key = _key(row["title"])
            if not key:
                continue
            if key not in merged:
                merged[key] = row
                continue
            kept = merged[key]  # same paper from another service: fill gaps, keep the higher count
            for field in ("year", "venue", "abstract", "url"):
                if not kept.get(field) and row.get(field):
                    kept[field] = row[field]
            if not kept.get("authors"):
                kept["authors"] = row.get("authors") or []
            kept["citations"] = max(kept.get("citations") or 0, row.get("citations") or 0)
    return sorted(merged.values(), key=lambda r: r.get("citations") or 0, reverse=True)


def digest(results: list[dict], limit: int = 25) -> str:
    """Prompt-ready list of the results (empty string when there are none)."""
    lines = []
    for i, r in enumerate(results[:limit], 1):
        authors = list(r.get("authors") or [])
        names = ", ".join(authors[:3]) + (" et al." if len(authors) > 3 else "")
        cited = f"cited {r['citations']}" if r.get("citations") else ""
        meta = [names, r.get("venue") or "", cited, r.get("url") or ""]
        lines.append(f"{i}. {r.get('title', '').strip()} ({r.get('year') or 'n.d.'})"
                     + (". " + "; ".join(m for m in meta if m) if any(meta) else ""))
        abstract = " ".join((r.get("abstract") or "").split())
        if abstract:
            lines.append(f"   Abstract: {abstract[:700]}" + ("..." if len(abstract) > 700 else ""))
    return "\n".join(lines)


# -------------------------------------------------------------------------------------------- services


def _get(url: str, timeout: float, accept: str = "application/json") -> bytes:
    """GET with a generic User-Agent. A 429 is retried once after a short wait; a second 429 raises
    _RateLimited so the caller skips that service for the rest of the search."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": accept})
    for attempt in range(2):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read(MAX_BYTES)
        except urllib.error.HTTPError as error:
            error.close()  # release the response it holds
            if error.code != 429:
                raise
            if attempt:
                raise _RateLimited() from None
            try:
                wait = float(error.headers.get("Retry-After") or RETRY_429_S)
            except (AttributeError, TypeError, ValueError):
                wait = RETRY_429_S
            time.sleep(max(0.0, min(wait, RETRY_429_S)))
    raise AssertionError("unreachable")


def _openalex(query: str, n: int, timeout: float) -> list[dict]:
    params = {"search": query, "per-page": str(n),
              "select": "id,doi,display_name,publication_year,cited_by_count,authorships,primary_location,"
                        "abstract_inverted_index"}
    data = json.loads(_get("https://api.openalex.org/works?" + urllib.parse.urlencode(params), timeout))
    rows = []
    for w in data.get("results") or []:
        source = ((w.get("primary_location") or {}).get("source") or {})
        rows.append(_row(
            title=w.get("display_name") or w.get("title"), year=w.get("publication_year"),
            venue=source.get("display_name"),
            authors=[(a.get("author") or {}).get("display_name") for a in w.get("authorships") or []],
            abstract=_inverted(w.get("abstract_inverted_index")), url=w.get("doi") or w.get("id"),
            citations=w.get("cited_by_count"), source="openalex"))
    return [r for r in rows if r]


def _semantic_scholar(query: str, n: int, timeout: float) -> list[dict]:
    params = {"query": query, "limit": str(n),
              "fields": "title,year,venue,authors,abstract,url,citationCount,externalIds"}
    url = "https://api.semanticscholar.org/graph/v1/paper/search?" + urllib.parse.urlencode(params)
    data = json.loads(_get(url, timeout))
    rows = []
    for p in data.get("data") or []:
        doi = (p.get("externalIds") or {}).get("DOI")
        rows.append(_row(
            title=p.get("title"), year=p.get("year"), venue=p.get("venue"),
            authors=[a.get("name") for a in p.get("authors") or []], abstract=p.get("abstract"),
            url=f"https://doi.org/{doi}" if doi else p.get("url"), citations=p.get("citationCount"),
            source="semantic_scholar"))
    return [r for r in rows if r]


def _arxiv(query: str, n: int, timeout: float) -> list[dict]:
    terms = [w for w in re.findall(r"[A-Za-z0-9]+", query) if len(w) > 2][:6]
    if not terms:
        return []
    params = {"search_query": " AND ".join(f"all:{t}" for t in terms), "start": "0", "max_results": str(n),
              "sortBy": "relevance"}
    root = ET.fromstring(_get("https://export.arxiv.org/api/query?" + urllib.parse.urlencode(params), timeout,
                              accept="application/atom+xml"))
    rows = []
    for e in root.findall(f"{_ATOM}entry"):
        published = e.findtext(f"{_ATOM}published") or ""
        rows.append(_row(
            title=e.findtext(f"{_ATOM}title"), year=int(published[:4]) if published[:4].isdigit() else None,
            venue=e.findtext(f"{_ARXIV}journal_ref") or "arXiv",
            authors=[a.findtext(f"{_ATOM}name") for a in e.findall(f"{_ATOM}author")],
            abstract=e.findtext(f"{_ATOM}summary"), url=e.findtext(f"{_ATOM}id"), citations=None, source="arxiv"))
    return [r for r in rows if r]


# ------------------------------------------------------------------------------------------- helpers


def _row(*, title, year, venue, authors, abstract, url, citations, source) -> dict | None:
    title = " ".join(str(title or "").split())
    if not title:
        return None
    abstract = " ".join(str(abstract or "").split())
    return {"title": title, "year": year if isinstance(year, int) else None,
            "venue": " ".join(str(venue or "").split()),
            "authors": [" ".join(str(a).split()) for a in authors if a][:20],
            "abstract": abstract[:ABSTRACT_CHARS], "url": url or "",
            "citations": citations if isinstance(citations, int) else 0, "source": source}


def _inverted(index) -> str:
    """OpenAlex stores abstracts as {word: [positions]}; rebuild the text."""
    if not isinstance(index, dict):
        return ""
    words: dict[int, str] = {}
    for word, positions in index.items():
        for p in positions or []:
            if isinstance(p, int) and 0 <= p < 20000:
                words[p] = word
    return " ".join(words[p] for p in sorted(words))


def _key(title: str) -> str:
    return re.sub(r"[^a-z0-9]", "", title.lower())[:120]
