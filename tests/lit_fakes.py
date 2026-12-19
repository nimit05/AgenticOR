"""Offline fakes for the literature tests: a urlopen replacement answering like Crossref, arXiv, OpenCitations,
OpenAlex and Semantic Scholar (no network), and canned model replies for the literature stage."""

import email.message
import io
import json
import urllib.error
import urllib.parse

SOURCE = {"DOI": "10.1000/knap.1999", "title": ["Dynamic programming and branch-and-bound for the 0-1 knapsack problem"],
          "author": [{"given": "Ann", "family": "Toyman"}, {"given": "Bo", "family": "Second"}],
          "issued": {"date-parts": [[1999, 3]]}, "published-online": {"date-parts": [[1998, 11]]},
          "container-title": ["Operations Research"],
          "abstract": "<jats:p>We solve the <jats:italic>knapsack</jats:italic> problem by dynamic programming.</jats:p>",
          "is-referenced-by-count": 321, "type": "journal-article"}
SURVEY = {"DOI": "10.1000/kp.survey", "title": ["Knapsack problems: a survey of exact and heuristic methods"],
          "author": [{"given": "Carl", "family": "Survey"}], "issued": {"date-parts": [[2004]]},
          "container-title": ["Computers & Operations Research"], "is-referenced-by-count": 900,
          "type": "journal-article"}
COVER = {"DOI": "10.1000/cover", "title": ["Lifted cover inequalities for 0-1 knapsack polytopes"],
         "author": [{"given": "Dana", "family": "Cover"}], "issued": {"date-parts": [[1998]]},
         "container-title": ["Mathematical Programming"], "is-referenced-by-count": 150, "type": "journal-article"}
GREEDY = {"DOI": "10.1000/greedy", "title": ["A greedy heuristic with local search for knapsack problems"],
          "author": [{"given": "Eve", "family": "Greedy"}], "issued": {"date-parts": [[2010]]},
          "container-title": ["European Journal of Operational Research"], "is-referenced-by-count": 40,
          "type": "journal-article"}
COMPONENT = {"DOI": "10.1000/fig", "title": ["Figure 3: knapsack results"], "type": "component"}
WORKS = {w["DOI"]: w for w in (SOURCE, SURVEY, COVER, GREEDY)}

ARXIV = b"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>http://arxiv.org/abs/2101.00001v1</id>
    <published>2021-01-01T00:00:00Z</published>
    <title>Learning to separate
      knapsack cover cuts</title>
    <summary>  We learn separation routines for knapsack covers.  </summary>
    <author><name>Fay Learner</name></author>
  </entry>
</feed>"""
ARXIV_EMPTY = b"""<?xml version="1.0" encoding="UTF-8"?><feed xmlns="http://www.w3.org/2005/Atom"></feed>"""

CITATIONS = [
    {"citing": "omid:br/1 doi:10.1000/citing.new openalex:W1", "cited": "doi:10.1000/knap.1999", "creation": "2024-01-02"},
    {"citing": "omid:br/2 doi:10.1000/citing.old", "cited": "doi:10.1000/knap.1999", "creation": "2001-05-01"},
    {"citing": "omid:br/3 doi:10.1000/citing.offtopic", "cited": "doi:10.1000/knap.1999", "creation": "2020-05-01"},
]
META = [
    {"id": "doi:10.1000/citing.new omid:br/1", "title": "Fast Knapsack Heuristics With Core Problems",
     "author": "Newman, Gil [orcid:0000]; Other, Hal", "pub_date": "2024-01", "venue": "Informs Journal On Computing [issn:1]",
     "type": "journal article"},
    {"id": "doi:10.1000/citing.old", "title": "Core Knapsack Algorithms", "author": "Oldman, Ida",
     "pub_date": "2001", "venue": "Management Science", "type": "journal article"},
    {"id": "doi:10.1000/citing.offtopic", "title": "Protein Folding Benchmarks", "author": "Bio, Jo",
     "pub_date": "2020", "venue": "Nature", "type": "journal article"},
]


def _match(item: dict, text: str) -> int:
    words = {w for w in text.lower().replace("-", " ").split() if len(w) > 3}
    title = " ".join(item.get("title") or []).lower().replace("-", " ")
    return sum(w in title for w in words)


class FakeNet:
    """urlopen replacement. Records every request; can fail a host, answer 429 n times, or serve HTML."""

    def __init__(self, fail=(), limited=None, html=()):
        self.requests = []
        self.fail = set(fail)
        self.limited = dict(limited or {})
        self.html = set(html)

    def hosts(self) -> list[str]:
        return [h for h, *_ in self.requests]

    def __call__(self, request, timeout=None):
        url = request.full_url
        parsed = urllib.parse.urlparse(url)
        host, query = parsed.hostname, urllib.parse.parse_qs(parsed.query)
        self.requests.append((host, url, dict(request.header_items()), timeout))
        if host in self.fail:
            raise urllib.error.URLError("unreachable")
        if self.limited.get(host):
            self.limited[host] -= 1
            headers = email.message.Message()
            headers["Retry-After"] = "0"
            raise urllib.error.HTTPError(url, 429, "Too Many Requests", headers, io.BytesIO(b""))
        if host in self.html:
            return io.BytesIO(b"<!doctype html><html><title>Making sure you're not a bot!</title></html>")
        if host == "api.crossref.org":
            return io.BytesIO(json.dumps({"status": "ok", "message": {"items": self._crossref(query)}}).encode())
        if host == "export.arxiv.org":
            text = query.get("search_query", [""])[0].lower()
            return io.BytesIO(ARXIV if "knapsack" in text or "cover" in text else ARXIV_EMPTY)
        if host == "api.opencitations.net":
            if "/index/" in parsed.path:
                return io.BytesIO(json.dumps(CITATIONS if "knap.1999" in parsed.path else []).encode())
            return io.BytesIO(json.dumps([m for m in META if m["id"].split()[0][4:] in parsed.path]).encode())
        if host == "api.openalex.org":
            return io.BytesIO(json.dumps({"results": [{
                "id": "https://openalex.org/W9", "doi": "https://doi.org/10.1000/oa", "display_name": "OpenAlex knapsack work",
                "publication_year": 2012, "cited_by_count": 7, "authorships": [{"author": {"display_name": "Kim Open"}}],
                "primary_location": {"source": {"display_name": "Networks"}},
                "abstract_inverted_index": {"Knapsack": [0], "again.": [1]}}]}).encode())
        if host == "api.semanticscholar.org":
            return io.BytesIO(json.dumps({"data": [{"title": "Semantic knapsack work", "year": 2015, "venue": "Networks",
                                                    "authors": [{"name": "Lee Sem"}], "abstract": "S2 abstract.",
                                                    "citationCount": 3, "externalIds": {"DOI": "10.1000/s2"}}]}).encode())
        raise AssertionError(f"unexpected host {host}")

    @staticmethod
    def _crossref(query: dict) -> list[dict]:
        if "filter" in query and "doi:" in query["filter"][0]:
            dois = [d.split(":", 1)[1] for d in query["filter"][0].split(",")]
            return [WORKS[d] for d in dois if d in WORKS]
        text = (query.get("query.bibliographic") or query.get("query") or [""])[0]
        author = (query.get("query.author") or [""])[0].lower()
        pool = list(WORKS.values()) + [COMPONENT]
        if author:
            pool = [w for w in pool if any(a.get("family", "").lower() == author for a in w.get("author", []))]
        scored = sorted(((_match(w, text), w) for w in pool), key=lambda s: -s[0])
        return [w for s, w in scored if s > 0 or author][:int((query.get("rows") or ["5"])[0])]


def lit_plan(**changes) -> dict:
    plan = {
        "problem_class": "0-1 knapsack",
        "source": {"title": "Dynamic programming and branch-and-bound for the 0-1 knapsack problem",
                   "authors": ["Toyman", "Second"], "year": 1999, "venue": "Operations Research", "doi": ""},
        "known_works": [
            {"title": "Knapsack problems: a survey of exact and heuristic methods", "authors": ["Survey"], "year": 2004,
             "venue": "C&OR", "doi": "10.1000/kp.survey", "topic": "survey", "why": "overview"},
            {"title": "Lifted cover inequalities for 0-1 knapsack polytopes", "authors": ["Cover"], "year": 1998,
             "venue": "Math Programming", "doi": "", "topic": "inequalities", "why": "cover cuts"},
            {"title": "A quantum annealing approach that does not exist", "authors": ["Ghost"], "year": 2015,
             "venue": "Nowhere", "doi": "10.9999/invented", "topic": "heuristic", "why": "invented"},
        ],
        "queries": ["knapsack greedy heuristic local search"],
    }
    plan.update(changes)
    return plan


def lit_synthesis(**changes) -> dict:
    """Refers to C ids as the stage numbers them for lit_plan() with FakeNet: C1 source, C2 survey, C3 cover,
    C4 the unverified ghost, then citing works and topic results."""
    data = {
        "problem_class": "0-1 knapsack problem",
        "source": "C1",
        "variant_differences": [{"text": "The paper allows bounded multiplicities; the challenge is 0-1.",
                                 "basis": "model knowledge"}],
        "entries": [{"ref": "C2", "role": "survey", "contribution": "Ranks exact and heuristic methods.", "basis": "abstract"},
                    {"ref": "C3", "role": "inequalities", "contribution": "Lifted cover cuts.", "basis": "model knowledge"},
                    {"ref": "C4", "role": "heuristic", "contribution": "Annealing.", "basis": "model knowledge"},
                    {"ref": "C99", "role": "related", "contribution": "Does not exist.", "basis": "abstract"}],
        "extra_works": [{"ref": "X1", "title": "A greedy heuristic with local search for knapsack problems",
                         "authors": ["Greedy"], "year": 2010, "venue": "EJOR", "doi": "", "role": "heuristic",
                         "contribution": "Ratio greedy plus swaps.", "basis": "model knowledge"},
                        {"ref": "X2", "title": "An imaginary paper on knapsack magic", "authors": ["Nobody"],
                         "year": 2001, "venue": "Imaginary", "doi": "10.9999/magic", "role": "heuristic",
                         "contribution": "Magic.", "basis": "model knowledge"}],
        "methods": [{"name": "greedy ratio + swap local search", "kind": "heuristic", "summary": "Sort by ratio.",
                     "fit": "O(n log n), fits 60 s easily", "implementation_notes": "Use numpy argsort; swap pairs.",
                     "sources": ["X1", "C2"]},
                    {"name": "DP over capacity", "kind": "exact", "summary": "Pseudo-polynomial DP.",
                     "fit": "Only for small capacity", "implementation_notes": "Bitset DP.", "sources": ["C1"]},
                    {"name": "magic search", "kind": "metaheuristic", "summary": "Unproven.", "fit": "unknown",
                     "implementation_notes": "none", "sources": ["X2", "C77"]}],
        "ideas": {"construction": [{"text": "Greedy by profit/weight ratio", "sources": ["X1"]}],
                  "neighbourhoods": [{"text": "1-1 swap of a packed and an unpacked item", "sources": []}],
                  "repair": [{"text": "Drop the worst-ratio item until feasible", "sources": ["C2"]}]},
        "inequalities": [{"family": "lifted cover", "statement": "sum_{C} x <= |C|-1", "validity": "minimal covers",
                          "separation": "greedy on LP values", "sources": ["C3"]}],
        "decompositions": [{"name": "Lagrangian relaxation", "summary": "Relax capacity", "fit": "bound only",
                            "sources": []}],
        "preprocessing": [{"text": "Fix items heavier than the capacity to 0", "sources": ["C1"]}],
        "bounds": [{"text": "Dantzig bound from the LP", "sources": ["C2"]}],
        "benchmarks": {"literature": "n up to 10000", "challenge": "n = 3", "implications": "DP is fine"},
    }
    data.update(changes)
    return data
