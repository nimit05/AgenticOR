"""Scholarly retrieval for A1's literature stage. Standard library only. Owner: INFRA agent.

Services (each optional: one service's failure never fails the caller):
  crossref          keyless (public pool, about 1 request/s): identifies journal papers (INFORMS, Elsevier,
                    Springer, ...), checks DOIs in batches, topic search; abstracts for some publishers
  arxiv             keyless, 3 s between requests (its API terms): preprints, title checks
  opencitations     keyless: works that cite the source paper (follow-up research), with OpenCitations Meta titles
  openalex          only when OPENALEX_API_KEY is set (anonymous requests are answered 429)
  semantic_scholar  only when S2_API_KEY is set (anonymous requests are answered 429)
DBLP is not used: it answers non-browser clients with an anti-bot challenge page. Unpaywall is not used: it
requires an e-mail address.

Privacy: only queries about the public problem leave the machine, with a generic User-Agent; no e-mail, no
mailto parameter, no personal details. API keys are read from the environment, sent only to their own
service and never written to the cache or a log.

Cache: every answer (including "not found") is stored under <cache_dir>/http/<service>/ keyed by the URL
without keys, and reused for `cache_days`, so reruns and other problems do not query again.
Pacing: the service's minimum interval between request starts across all processes (a file lock under
<cache_dir>/pace/); within one Library, one request (and its retry) at a time per service.
Retry: one retry per request (after a 429 the Retry-After wait, capped at RETRY_S). A request that still fails
takes its service out for the rest of this Library's life (one problem's stage). `seconds` caps the whole
retrieval: after it, every call returns nothing.
"""

from __future__ import annotations

import fcntl
import hashlib
import html
import json
import os
import re
import threading
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from pathlib import Path

USER_AGENT = "fora-literature/0.2"
MAX_BYTES = 4 * 1024 * 1024
ABSTRACT_CHARS = 1200
SERVICES = ("crossref", "arxiv", "opencitations", "openalex", "semantic_scholar", "github")
SEARCH_SERVICES = ("crossref", "arxiv", "openalex", "semantic_scholar")
PAUSE_S = {"crossref": 1.05, "arxiv": 3.0, "opencitations": 1.0, "openalex": 0.2, "semantic_scholar": 1.1,
           "github": 1.1}
KEY_ENV = {"openalex": "OPENALEX_API_KEY", "semantic_scholar": "S2_API_KEY"}
RETRY_S = 5.0  # longest wait before the one retry
DOI_BATCH = 20  # DOIs per Crossref filter request
CROSSREF_TYPES = frozenset({"journal-article", "proceedings-article", "book-chapter", "book", "monograph",
                            "edited-book", "reference-book", "posted-content", "report"})
CROSSREF_SELECT = ("DOI,title,author,issued,published-print,published-online,container-title,abstract,"
                   "is-referenced-by-count,type")

_ATOM = "{http://www.w3.org/2005/Atom}"
_ARXIV = "{http://arxiv.org/schemas/atom}"
_STOP = frozenset("a an the and or of for to in on with by from at as is are its via using use based new".split())


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class _Unavailable(RuntimeError):
    """The service is out for this Library (failed after its retry, no key, or the time cap is reached)."""


class Library:
    """Retrieval for one problem's literature stage: cache, pacing, retry-then-skip and a time cap."""

    def __init__(self, cache_dir: Path | str | None = None, *, seconds: float | None = None, timeout: float = 20.0,
                 cache_days: float = 30.0, log=print, env: dict | None = None):
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.deadline = time.time() + float(seconds) if seconds else None
        self.timeout = float(timeout)
        self.cache_s = 86400.0 * float(cache_days)
        self.log = log
        self.started = time.time()
        env = os.environ if env is None else env
        self._keys = {s: str(env.get(k) or "").strip() for s, k in KEY_ENV.items()}
        self.stats = {s: {"requests": 0, "cache_hits": 0, "ok": 0, "not_found": 0, "rate_limited": 0,
                          "failures": 0, "time_capped": 0, "skipped": None} for s in SERVICES}
        self._down: dict[str, str] = {}
        self._capped = False
        self._paused: float | None = None
        self._paused_at = 0.0
        self._paused_s = 0.0  # time spent paused (not retrieval)
        self._lock = threading.Lock()
        self._service_locks = {s: threading.Lock() for s in SERVICES}
        self._last: dict[str, float] = {}
        for service, variable in KEY_ENV.items():
            if not self._keys[service]:
                self._skip(service, f"no {variable} (anonymous requests are rate limited)", quiet=True)

    # ------------------------------------------------------------------------------------ status

    def available(self, service: str) -> bool:
        return service not in self._down and self._remaining() > 0.5

    def pause(self) -> None:
        """Stop the retrieval clock (e.g. while a model call runs); resume() restarts it."""
        if self._paused is None:
            self._paused = max(0.0, self.deadline - time.time()) if self.deadline is not None else 0.0
            self._paused_at = time.time()

    def resume(self, minimum: float = 0.0) -> None:
        if self._paused is not None:
            if self.deadline is not None:
                self.deadline = time.time() + max(self._paused, minimum)
            self._paused_s += time.time() - self._paused_at
            self._paused = None
            self._capped = False

    def summary(self) -> dict:
        paused = self._paused_s + (time.time() - self._paused_at if self._paused is not None else 0.0)
        return {"seconds": round(time.time() - self.started - paused, 1),
                "services": json.loads(json.dumps(self.stats))}

    def _skip(self, service: str, reason: str, quiet: bool = False) -> None:
        with self._lock:
            if service in self._down:
                return
            self._down[service] = reason
            self.stats[service]["skipped"] = reason
        if not quiet:
            self.log(f"literature: {service} skipped for this problem: {reason}")

    def _count(self, service: str, key: str) -> None:
        with self._lock:
            self.stats[service][key] += 1

    def _remaining(self) -> float:
        return float("inf") if self.deadline is None else self.deadline - time.time()

    # ------------------------------------------------------------------------------- transport

    def _cache_path(self, service: str, public_url: str) -> Path | None:
        if self.cache_dir is None:
            return None
        key = hashlib.sha256(public_url.encode()).hexdigest()
        return self.cache_dir / "http" / service / key[:2] / f"{key}.json"

    def _cached(self, service: str, public_url: str) -> tuple[bool, bytes | None]:
        path = self._cache_path(service, public_url)
        if path is None or not path.is_file():
            return False, None
        try:
            row = json.loads(path.read_text())
            if time.time() - float(row["time"]) > self.cache_s:
                return False, None
            body = row.get("body")
            return True, (body.encode() if isinstance(body, str) else None)
        except (OSError, ValueError, KeyError, TypeError):
            return False, None

    def _store(self, service: str, public_url: str, status: int, body: bytes | None) -> None:
        path = self._cache_path(service, public_url)
        if path is None:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            row = {"url": public_url, "time": time.time(), "status": status,
                   "body": body.decode("utf-8", "replace") if body is not None else None}
            tmp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
            tmp.write_text(json.dumps(row))
            tmp.replace(path)
        except OSError:
            pass  # the cache is an aid; never fail a search on it

    def _pace(self, service: str) -> None:
        """At least PAUSE_S[service] between the starts of two requests to this service, across processes
        (file lock). The caller holds the service's thread lock."""
        interval = PAUSE_S.get(service, 1.0)
        if self.cache_dir is None:
            wait = self._last.get(service, 0.0) + interval - time.time()
            if wait > 0:
                time.sleep(min(wait, max(0.0, self._remaining())))
            self._last[service] = time.time()
            return
        path = self.cache_dir / "pace" / f"{service}.time"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)  # released when the file closes
            f.seek(0)
            try:
                last = float(f.read().strip() or 0.0)
            except ValueError:
                last = 0.0
            wait = last + interval - time.time()
            if wait > 0:
                time.sleep(min(wait, max(0.0, self._remaining())))
            f.seek(0)
            f.truncate()
            f.write(f"{time.time():.3f}")
            f.flush()

    def _fetch(self, service: str, url: str, *, public_url: str | None = None, headers: dict | None = None,
               accept: str = "application/json") -> bytes | None:
        """The body of a GET (None: not found). Raises _Unavailable when the service is out."""
        if service in self._down:
            raise _Unavailable(self._down[service])
        public_url = public_url or url
        hit, body = self._cached(service, public_url)
        if hit:
            self._count(service, "cache_hits")
            return body
        with self._service_locks[service]:  # one request (and its retry) at a time per service and Library
            return self._request(service, url, public_url, headers, accept)

    def _request(self, service: str, url: str, public_url: str, headers: dict | None, accept: str) -> bytes | None:
        hit, body = self._cached(service, public_url)  # another thread may have fetched it meanwhile
        if hit:
            self._count(service, "cache_hits")
            return body
        failure = ""
        for attempt in range(2):
            if service in self._down:  # another thread's request has just taken the service out
                raise _Unavailable(self._down[service])
            remaining = self._remaining()
            if remaining <= 0.5:
                self._count(service, "time_capped")
                if not self._capped:
                    self._capped = True
                    self.log("literature: the retrieval time cap is reached; further requests are skipped")
                raise _Unavailable("time cap")
            self._pace(service)
            self._count(service, "requests")
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": accept,
                                                           **(headers or {})})
            wait = 1.0
            try:
                get = (urllib.request.build_opener(_NoRedirect).open if service == "github" else urllib.request.urlopen)
                with get(request, timeout=max(1.0, min(self.timeout, remaining))) as response:
                    body = response.read(MAX_BYTES)
                if accept == "application/json" and body.lstrip()[:1] == b"<":  # an HTML challenge page
                    raise ValueError("an HTML page instead of JSON (anti-bot challenge?)")
                self._count(service, "ok")
                self._store(service, public_url, 200, body)
                return body
            except urllib.error.HTTPError as error:
                code = error.code
                retry_after = error.headers.get("Retry-After") if error.headers else None
                error.close()
                if code in (400, 404, 410):  # not found or a query the service cannot answer: not a failure
                    self._count(service, "not_found")
                    self._store(service, public_url, code, None)
                    return None
                if code == 429:
                    self._count(service, "rate_limited")
                    try:
                        wait = float(retry_after or RETRY_S)
                    except (TypeError, ValueError):
                        wait = RETRY_S
                failure = f"HTTP {code}"
            except Exception as error:  # timeouts, connection errors, unreadable bodies
                failure = f"{type(error).__name__}: {str(error)[:160]}"
            self._count(service, "failures")
            if attempt == 0:
                time.sleep(max(0.0, min(wait, RETRY_S, self._remaining())))
        self._skip(service, f"failed after one retry ({failure})")
        raise _Unavailable(failure)

    def _json(self, service: str, url: str, **kw) -> dict | list | None:
        body = self._fetch(service, url, **kw)
        if body is None:
            return None
        try:
            return json.loads(body)
        except ValueError:
            self._skip(service, "unreadable JSON answer")
            raise _Unavailable("unreadable JSON") from None

    def github(self, path: str, **params) -> dict:
        """Read one public GitHub API object. No tokens, HTML, redirects, or model-supplied hosts."""
        url = "https://api.github.com/" + path
        if params:
            url += "?" + urllib.parse.urlencode(params)
        data = self._json("github", url)
        return data if isinstance(data, dict) else {}

    # -------------------------------------------------------------------------------- crossref

    def crossref_search(self, query: str = "", rows: int = 6, *, author: str | None = None,
                        years: tuple[int, int] | None = None, bibliographic: bool = True,
                        issn: str | None = None) -> list[dict]:
        """Crossref works matching a citation-like string (bibliographic) or free text, optionally by author
        surname and publication years."""
        params = {"rows": str(max(1, min(int(rows), 20))), "select": CROSSREF_SELECT}
        if query.strip():
            params["query.bibliographic" if bibliographic else "query"] = " ".join(query.split())[:300]
        if author:
            params["query.author"] = author
        if years:
            params["filter"] = f"from-pub-date:{years[0]}-01-01,until-pub-date:{years[1]}-12-31"
        if issn:
            params["filter"] = ",".join(filter(None, (params.get("filter"), "issn:" + issn)))
        if len(params) == 2:
            return []
        try:
            data = self._json("crossref", "https://api.crossref.org/works?" + urllib.parse.urlencode(params))
        except _Unavailable:
            return []
        items = ((data or {}).get("message") or {}).get("items") or []
        return [r for r in (_crossref_row(it) for it in items if it.get("type") in CROSSREF_TYPES) if r]

    def crossref_dois(self, dois: list[str]) -> dict[str, dict]:
        """Crossref records of the given DOIs, keyed by lower-case DOI (missing DOIs are absent)."""
        wanted = []
        for doi in dois:
            d = normalize_doi(doi)
            if d and d not in wanted:
                wanted.append(d)
        found: dict[str, dict] = {}
        for i in range(0, len(wanted), DOI_BATCH):
            batch = wanted[i:i + DOI_BATCH]
            params = {"filter": ",".join(f"doi:{d}" for d in batch), "rows": str(len(batch)),
                      "select": CROSSREF_SELECT}
            try:
                data = self._json("crossref", "https://api.crossref.org/works?" + urllib.parse.urlencode(params))
            except _Unavailable:
                break
            for item in ((data or {}).get("message") or {}).get("items") or []:
                row = _crossref_row(item)
                if row and row.get("doi"):
                    found[row["doi"]] = row
        return found

    # ----------------------------------------------------------------------------------- arxiv

    def arxiv_search(self, query: str, n: int = 5, *, title: bool = False) -> list[dict]:
        """arXiv entries: all terms of `query` (AND), or a phrase in the title when `title`."""
        if title:
            words = _words(query)[:10]
            if not words:
                return []
            search = 'ti:"' + " ".join(words) + '"'
        else:
            terms = [w for w in re.findall(r"[A-Za-z0-9]+", query) if len(w) > 2][:6]
            if not terms:
                return []
            search = " AND ".join(f"all:{t}" for t in terms)
        params = {"search_query": search, "start": "0", "max_results": str(max(1, min(int(n), 20))),
                  "sortBy": "relevance"}
        try:
            body = self._fetch("arxiv", "https://export.arxiv.org/api/query?" + urllib.parse.urlencode(params),
                               accept="application/atom+xml")
        except _Unavailable:
            return []
        if body is None:
            return []
        try:
            root = ET.fromstring(body)
        except ET.ParseError:
            return []
        rows = []
        for e in root.findall(f"{_ATOM}entry"):
            published = e.findtext(f"{_ATOM}published") or ""
            doi = e.findtext(f"{_ARXIV}doi") or ""
            rows.append(_row(
                title=e.findtext(f"{_ATOM}title"), year=int(published[:4]) if published[:4].isdigit() else None,
                venue=e.findtext(f"{_ARXIV}journal_ref") or "arXiv",
                authors=[a.findtext(f"{_ATOM}name") for a in e.findall(f"{_ATOM}author")],
                abstract=e.findtext(f"{_ATOM}summary"), url=e.findtext(f"{_ATOM}id"), citations=None,
                source="arxiv", doi=doi, kind="preprint"))
        return [r for r in rows if r]

    # --------------------------------------------------------------------- keyed services (optional)

    def openalex_search(self, query: str, n: int = 5) -> list[dict]:
        if not self.available("openalex"):
            return []
        params = {"search": query, "per-page": str(n),
                  "select": "id,doi,display_name,publication_year,cited_by_count,authorships,primary_location,"
                            "abstract_inverted_index,type"}
        public = "https://api.openalex.org/works?" + urllib.parse.urlencode(params)
        try:
            data = self._json("openalex", public + "&" + urllib.parse.urlencode({"api_key": self._keys["openalex"]}),
                              public_url=public)
        except _Unavailable:
            return []
        rows = []
        for w in (data or {}).get("results") or []:
            source = ((w.get("primary_location") or {}).get("source") or {})
            rows.append(_row(
                title=w.get("display_name") or w.get("title"), year=w.get("publication_year"),
                venue=source.get("display_name"),
                authors=[(a.get("author") or {}).get("display_name") for a in w.get("authorships") or []],
                abstract=_inverted(w.get("abstract_inverted_index")), url=w.get("doi") or w.get("id"),
                citations=w.get("cited_by_count"), source="openalex", doi=w.get("doi") or "", kind=w.get("type")))
        return [r for r in rows if r]

    def s2_search(self, query: str, n: int = 5) -> list[dict]:
        if not self.available("semantic_scholar"):
            return []
        params = {"query": query, "limit": str(n),
                  "fields": "title,year,venue,authors,abstract,url,citationCount,externalIds"}
        url = "https://api.semanticscholar.org/graph/v1/paper/search?" + urllib.parse.urlencode(params)
        try:
            data = self._json("semantic_scholar", url, headers={"x-api-key": self._keys["semantic_scholar"]})
        except _Unavailable:
            return []
        rows = []
        for p in (data or {}).get("data") or []:
            doi = (p.get("externalIds") or {}).get("DOI") or ""
            rows.append(_row(
                title=p.get("title"), year=p.get("year"), venue=p.get("venue"),
                authors=[a.get("name") for a in p.get("authors") or []], abstract=p.get("abstract"),
                url=f"https://doi.org/{doi}" if doi else p.get("url"), citations=p.get("citationCount"),
                source="semantic_scholar", doi=doi))
        return [r for r in rows if r]

    # --------------------------------------------------------------------------- opencitations

    def citing(self, doi: str, limit: int = 100) -> list[dict]:
        """Works citing `doi` (newest first, at most `limit`), with titles from OpenCitations Meta."""
        doi = normalize_doi(doi)
        if not doi:
            return []
        try:
            data = self._json("opencitations", f"https://api.opencitations.net/index/v2/citations/doi:{doi}")
        except _Unavailable:
            return []
        rows = []
        for row in data or []:
            match = re.search(r"doi:(\S+)", str(row.get("citing", "")))
            if match:
                rows.append((str(row.get("creation") or ""), normalize_doi(match.group(1))))
        rows.sort(reverse=True)
        dois = []
        for _, d in rows:
            if d and d not in dois:
                dois.append(d)
        dois = dois[:max(0, int(limit))]
        out = []
        for i in range(0, len(dois), 50):
            ids = "__".join(f"doi:{d}" for d in dois[i:i + 50])
            try:
                meta = self._json("opencitations", f"https://api.opencitations.net/meta/v1/metadata/{ids}")
            except _Unavailable:
                break
            for m in meta or []:
                found = re.search(r"doi:(\S+)", str(m.get("id", "")))
                date = str(m.get("pub_date") or "")
                authors = [re.sub(r"\s*\[.*?\]", "", a).strip() for a in str(m.get("author") or "").split(";")]
                authors = [" ".join(reversed([p.strip() for p in a.split(",", 1)])) for a in authors if a]
                row = _row(title=m.get("title"), year=int(date[:4]) if date[:4].isdigit() else None,
                           venue=re.sub(r"\s*\[.*?\]", "", str(m.get("venue") or "")),
                           authors=authors, abstract="", url=f"https://doi.org/{found.group(1)}" if found else "",
                           citations=None, source="opencitations", doi=found.group(1) if found else "",
                           kind=str(m.get("type") or ""))
                if row:
                    out.append(row)
        return out

    # ----------------------------------------------------------------------- search and verify

    def search(self, queries: list[str], per_query: int = 5) -> list[dict]:
        """Every available search service for every query, deduplicated (fields merged), most cited first."""
        queries = [" ".join(q.split()) for q in queries if q and q.strip()]
        if not queries:
            return []
        jobs = {"crossref": lambda q: self.crossref_search(q, per_query, bibliographic=False),
                "arxiv": lambda q: self.arxiv_search(q, per_query),
                "openalex": lambda q: self.openalex_search(q, per_query),
                "semantic_scholar": lambda q: self.s2_search(q, per_query)}

        def run(name: str) -> list[dict]:
            found: list[dict] = []
            for query in queries:
                if not self.available(name):
                    break
                found += jobs[name](query)
            return found

        names = [s for s in SEARCH_SERVICES if self.available(s)]
        if not names:
            return []
        with ThreadPoolExecutor(max_workers=len(names)) as pool:
            batches = list(pool.map(run, names))
        return merge(row for batch in batches for row in batch)

    def verify(self, claim: dict) -> dict:
        return self.verify_many([claim])[0]

    def verify_many(self, claims: list[dict]) -> list[dict]:
        """Check claimed works {"title", "authors", "year", "doi"} against bibliographic metadata.
        Each result: {"status": "verified" | "unverified", "record": matched record or None, "via": service,
        "score": title similarity, "note": why}. DOIs are checked in batches first; then a Crossref
        citation search, an arXiv title search and the keyed services, in that order."""
        results: list[dict | None] = [None] * len(claims)
        by_doi = self.crossref_dois([c.get("doi") or "" for c in claims if c.get("doi")])
        for i, claim in enumerate(claims):
            record = by_doi.get(normalize_doi(claim.get("doi") or ""))
            if record:
                judged = judge(claim, record, "crossref (DOI)")
                if judged["status"] == "verified":
                    results[i] = judged
        for i, claim in enumerate(claims):
            if results[i] is not None:
                continue
            title = " ".join(str(claim.get("title") or "").split())
            if not title:
                results[i] = {"status": "unverified", "record": None, "via": "", "score": 0.0, "note": "no title"}
                continue
            surnames = [surname(a) for a in claim.get("authors") or []][:3]
            year = claim.get("year") if isinstance(claim.get("year"), int) else None
            best = None
            attempts = (
                ("crossref", lambda: self.crossref_search(" ".join([title, *surnames, str(year or "")]), 4)),
                ("arxiv", lambda: self.arxiv_search(title, 3, title=True)),
                ("openalex", lambda: self.openalex_search(title, 3)),
                ("semantic_scholar", lambda: self.s2_search(title, 3)),
            )
            for service, fetch in attempts:
                if not self.available(service):
                    continue
                for record in fetch():
                    judged = judge(claim, record, service)
                    rank = (judged["status"] == "verified", judged["score"])
                    if best is None or rank > (best["status"] == "verified", best["score"]):
                        best = judged
                if best is not None and best["status"] == "verified":
                    break
            if best is None:
                best = {"status": "unverified", "record": None, "via": "", "score": 0.0,
                        "note": "not found on " + ", ".join(s for s in ("crossref", "arxiv", "openalex",
                                                                        "semantic_scholar") if self.available(s))
                                or "no service available"}
            elif best["status"] != "verified":
                best = dict(best, record=None)
            results[i] = best
        return [r for r in results if r is not None]


# ---------------------------------------------------------------------------- module-level search


def search(queries: list[str], *, per_query: int = 5, timeout: float = 20, log=print,
           cache_dir: Path | str | None = None) -> list[dict]:
    """Deduplicated results of every available service: {"title", "year", "venue", "authors", "abstract"
    (<= 1200 chars), "url", "doi", "citations", "source", "type"}; most cited first."""
    return Library(cache_dir, timeout=timeout, log=log).search(queries, per_query)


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


def merge(rows) -> list[dict]:
    """Deduplicate by DOI or normalized title; fill missing fields from duplicates; most cited first."""
    merged: dict[str, dict] = {}
    alias: dict[str, str] = {}
    for row in rows:
        keys = [k for k in (("doi:" + row["doi"]) if row.get("doi") else "", "t:" + _key(row.get("title", ""))) if k
                and k != "t:"]
        known = next((alias[k] for k in keys if k in alias), None)
        if known is None:
            known = keys[0] if keys else None
            if known is None:
                continue
            merged[known] = dict(row)
            for k in keys:
                alias[k] = known
            continue
        kept = merged[known]
        for field in ("year", "venue", "abstract", "url", "doi", "type"):
            if not kept.get(field) and row.get(field):
                kept[field] = row[field]
        if not kept.get("authors"):
            kept["authors"] = row.get("authors") or []
        kept["citations"] = max(kept.get("citations") or 0, row.get("citations") or 0)
        for k in keys:
            alias.setdefault(k, known)
    return sorted(merged.values(), key=lambda r: r.get("citations") or 0, reverse=True)


# ------------------------------------------------------------------------------------ matching


def normalize(text: str) -> str:
    """Lower-case ASCII words of a title (accents, markup and punctuation removed)."""
    text = html.unescape(re.sub(r"<[^>]+>", " ", str(text or "")))
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def _words(text: str) -> list[str]:
    return normalize(text).split()


def keywords(text: str) -> set[str]:
    """Content words of at least 3 letters, with a plural -s removed (heuristics -> heuristic)."""
    return {w[:-1] if len(w) > 4 and w.endswith("s") and not w.endswith("ss") else w
            for w in _words(text) if len(w) > 2 and w not in _STOP}


def title_similarity(a: str, b: str) -> float:
    a, b = normalize(a), normalize(b)
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    ratio = SequenceMatcher(None, a, b).ratio()
    short, long = sorted((a, b), key=len)
    if len(short.split()) >= 4 and (long.startswith(short + " ") or long.endswith(" " + short)):
        ratio = max(ratio, 0.9)  # a subtitle or series prefix left out
    return round(ratio, 3)


def surname(name: str) -> str:
    """The family name of "Karla L. Hoffman", "Hoffman, K. L." or "Hoffman"."""
    name = str(name or "").strip()
    if "," in name:
        name = name.split(",", 1)[0]
        return normalize(name)
    words = normalize(name).split()
    return words[-1] if words else ""


def authors_agree(claimed: list[str], record: list[str]) -> bool | None:
    """True if a claimed surname appears among the record's authors; None when either list is empty."""
    names = [surname(a) for a in claimed or [] if surname(a)]
    if not names or not record:
        return None
    text = " " + " ".join(normalize(a) for a in record) + " "
    return any(f" {n} " in text for n in names)


def judge(claim: dict, record: dict, via: str) -> dict:
    """Does `record` match the claimed work? verified: title similarity >= 0.85 and the authors agree (or,
    with no author to compare, the year is within 1 and the title similarity >= 0.92)."""
    score = title_similarity(claim.get("title") or "", record.get("title") or "")
    if score < 0.85 and claim.get("doi") and normalize_doi(claim["doi"]) == record.get("doi"):
        score = max(score, 0.85 if authors_agree(claim.get("authors") or [], record.get("authors") or []) else 0.0)
    year, found = claim.get("year"), record.get("year")
    year_ok = None if not (isinstance(year, int) and isinstance(found, int)) else abs(year - found) <= 2
    authors_ok = authors_agree(claim.get("authors") or [], record.get("authors") or [])
    verified = score >= 0.85 and (authors_ok is True or (authors_ok is None and year_ok is not False and score >= 0.92))
    if verified and year_ok is False:
        verified = False
    notes = []
    if score < 0.85:
        notes.append(f"closest title differs (similarity {score:.2f})")
    if authors_ok is False:
        notes.append("authors differ")
    if year_ok is False:
        notes.append(f"year {found} vs claimed {year}")
    return {"status": "verified" if verified else "unverified", "record": record, "via": via, "score": score,
            "note": "; ".join(notes) or "title, authors and year agree"}


def normalize_doi(doi: str) -> str:
    doi = str(doi or "").strip().lower()
    doi = re.sub(r"^(https?://)?(dx\.)?doi\.org/", "", doi)
    doi = re.sub(r"^doi:\s*", "", doi)
    return doi if re.match(r"^10\.\d{4,9}/\S+$", doi) else ""


# ------------------------------------------------------------------------------------- records


def _crossref_row(item: dict) -> dict | None:
    years = []
    for key in ("issued", "published-print", "published-online"):
        parts = ((item.get(key) or {}).get("date-parts") or [[None]])[0]
        if parts and isinstance(parts[0], int):
            years.append(parts[0])
    authors = []
    for a in item.get("author") or []:
        name = " ".join(x for x in (a.get("given"), a.get("family")) if x) or a.get("name")
        if name:
            authors.append(name)
    doi = normalize_doi(item.get("DOI") or "")
    return _row(title=" ".join(item.get("title") or []), year=min(years) if years else None,
                venue=" ".join((item.get("container-title") or [])[:1]), authors=authors,
                abstract=_clean(item.get("abstract")), url=f"https://doi.org/{doi}" if doi else "",
                citations=item.get("is-referenced-by-count"), source="crossref", doi=doi, kind=item.get("type"))


def _clean(text) -> str:
    text = html.unescape(re.sub(r"<[^>]+>", " ", str(text or "")))
    text = re.sub(r"^\s*(abstract|summary)\s*[:.]?\s+", "", " ".join(text.split()), flags=re.I)
    return text


def _row(*, title, year, venue, authors, abstract, url, citations, source, doi="", kind=None) -> dict | None:
    title = " ".join(html.unescape(re.sub(r"<[^>]+>", " ", str(title or ""))).split())
    if not title:
        return None
    abstract = " ".join(str(abstract or "").split())
    return {"title": title, "year": year if isinstance(year, int) else None,
            "venue": " ".join(html.unescape(str(venue or "")).split()),
            "authors": [" ".join(str(a).split()) for a in authors if a][:20],
            "abstract": abstract[:ABSTRACT_CHARS], "url": url or "", "doi": normalize_doi(doi),
            "citations": citations if isinstance(citations, int) else 0, "source": source,
            "type": str(kind or "")}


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
    return re.sub(r"[^a-z0-9]", "", normalize(title))[:120]
