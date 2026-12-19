"""fora.literature: parsing and robustness with canned service responses (offline; urlopen is mocked)."""

import email.message
import io
import json
import unittest
import urllib.error
import urllib.parse
from unittest import mock

from fora import literature

OPENALEX = {"results": [
    {"id": "https://openalex.org/W1", "doi": "https://doi.org/10.1/bp", "display_name": "Using Branch-and-Price-and-Cut to Solve Origin-Destination Integer Multicommodity Flow Problems",
     "publication_year": 2000, "cited_by_count": 420,
     "authorships": [{"author": {"display_name": "Cynthia Barnhart"}}, {"author": {"display_name": "Christopher Hane"}},
                     {"author": {"display_name": "Pamela Vance"}}, {"author": {"display_name": "Fourth Author"}}],
     "primary_location": {"source": {"display_name": "Operations Research"}},
     "abstract_inverted_index": {"We": [0], "present": [1], "a": [2, 5], "method": [3], "with": [4], "twist.": [6]}},
    {"id": "https://openalex.org/W2", "doi": None, "display_name": "Lifted cover inequalities", "publication_year": 1998,
     "cited_by_count": 50, "authorships": [], "primary_location": None, "abstract_inverted_index": None},
]}
S2 = {"total": 2, "data": [
    {"paperId": "p1", "title": "A survey of unsplittable flow", "year": 2015, "venue": "Networks",
     "authors": [{"name": "A. Author"}], "abstract": "x" * 2000, "url": "https://www.semanticscholar.org/p1",
     "citationCount": 900, "externalIds": {}},
    {"paperId": "p2", "title": "Lifted Cover Inequalities.", "year": 1998, "venue": "Math Programming",
     "authors": [{"name": "B. Author"}], "abstract": "Covers lifted.", "url": "https://www.semanticscholar.org/p2",
     "citationCount": 75, "externalIds": {"DOI": "10.2/lci"}},
]}
ARXIV = b"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>http://arxiv.org/abs/2101.00001v1</id>
    <published>2021-01-01T00:00:00Z</published>
    <title>Learning to separate
      cover cuts</title>
    <summary>  We learn separation routines.  </summary>
    <author><name>C. Author</name></author>
    <author><name>D. Author</name></author>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/1801.00002v2</id>
    <published>2018-05-01T00:00:00Z</published>
    <title>Using branch-and-price-and-cut to solve origin-destination integer multicommodity flow problems</title>
    <summary>Preprint version.</summary>
    <arxiv:journal_ref>Operations Research 48(2)</arxiv:journal_ref>
    <author><name>Cynthia Barnhart</name></author>
  </entry>
</feed>"""


class FakeNet:
    """urlopen replacement: answers by host, records requests, can fail a service or answer 429 n times."""

    def __init__(self, fail=None, limited=None):
        self.requests = []
        self.fail = fail or set()
        self.limited = dict(limited or {})  # host -> how many 429 answers to give first

    def __call__(self, request, timeout=None):
        url = request.full_url
        host = urllib.parse.urlparse(url).hostname
        self.requests.append((host, url, dict(request.header_items()), timeout))
        if host in self.fail:
            raise urllib.error.URLError("unreachable")
        if self.limited.get(host):
            self.limited[host] -= 1
            headers = email.message.Message()
            headers["Retry-After"] = "0"
            raise urllib.error.HTTPError(url, 429, "Too Many Requests", headers, io.BytesIO(b""))
        if host == "api.openalex.org":
            return io.BytesIO(json.dumps(OPENALEX).encode())
        if host == "api.semanticscholar.org":
            return io.BytesIO(json.dumps(S2).encode())
        if host == "export.arxiv.org":
            return io.BytesIO(ARXIV)
        raise AssertionError(f"unexpected host {host}")


class LiteratureTest(unittest.TestCase):
    def setUp(self):
        patches = [mock.patch.object(literature, "PAUSE_S", {k: 0 for k in literature.PAUSE_S}),
                   mock.patch.object(literature, "RETRY_429_S", 0)]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.logs = []

    def search(self, net, queries=("unsplittable multicommodity flow",), **kw):
        with mock.patch.object(literature.urllib.request, "urlopen", net):
            return literature.search(list(queries), log=self.logs.append, **kw)

    def test_parses_merges_and_sorts(self):
        net = FakeNet()
        results = self.search(net, per_query=4, timeout=7)
        titles = [r["title"] for r in results]
        self.assertEqual(len(titles), 4, titles)  # 2 + 2 + 2 minus two duplicates
        self.assertEqual([r["citations"] for r in results], sorted([r["citations"] for r in results], reverse=True))
        bp = next(r for r in results if r["title"].startswith("Using Branch"))
        self.assertEqual(bp["abstract"], "We present a method with a twist.")  # rebuilt from the inverted index
        self.assertEqual(bp["authors"][:2], ["Cynthia Barnhart", "Christopher Hane"])
        self.assertEqual((bp["venue"], bp["year"], bp["url"], bp["source"]),
                         ("Operations Research", 2000, "https://doi.org/10.1/bp", "openalex"))
        lci = next(r for r in results if r["title"].lower().startswith("lifted cover"))
        self.assertEqual(lci["citations"], 75)  # the higher count of the two services
        self.assertEqual(lci["abstract"], "Covers lifted.")  # filled from Semantic Scholar
        survey = next(r for r in results if "survey" in r["title"])
        self.assertEqual(len(survey["abstract"]), literature.ABSTRACT_CHARS)
        arxiv = next(r for r in results if r["source"] == "arxiv")
        self.assertEqual((arxiv["title"], arxiv["year"], arxiv["venue"], arxiv["abstract"]),
                         ("Learning to separate cover cuts", 2021, "arXiv", "We learn separation routines."))
        self.assertEqual(arxiv["authors"], ["C. Author", "D. Author"])
        self.assertEqual(set(results[0]), {"title", "year", "venue", "authors", "abstract", "url", "citations", "source"})

    def test_requests_are_generic(self):
        net = FakeNet()
        self.search(net, per_query=3, timeout=7)
        self.assertEqual({h for h, *_ in net.requests}, {"api.openalex.org", "api.semanticscholar.org", "export.arxiv.org"})
        for _host, url, headers, timeout in net.requests:
            self.assertEqual(headers.get("User-agent"), "fora-literature/0.1")
            self.assertEqual(timeout, 7)
            self.assertNotIn("mailto", url)
            self.assertNotIn("@", urllib.parse.unquote(url))
        arxiv_url = next(url for host, url, *_ in net.requests if host == "export.arxiv.org")
        self.assertIn("all%3Aunsplittable+AND+all%3Amulticommodity+AND+all%3Aflow", arxiv_url)
        self.assertIn("max_results=3", arxiv_url)

    def test_one_failing_service_does_not_fail_the_search(self):
        results = self.search(FakeNet(fail={"api.openalex.org"}))
        self.assertTrue(results)
        self.assertNotIn("openalex", {r["source"] for r in results})
        self.assertTrue(any("openalex failed" in line for line in self.logs))

    def test_a_service_failing_repeatedly_is_skipped(self):
        net = FakeNet(fail={"export.arxiv.org"})  # e.g. timing out on every request
        results = self.search(net, queries=["q one", "q two", "q three", "q four"])
        self.assertTrue(results)
        self.assertEqual(sum(h == "export.arxiv.org" for h, *_ in net.requests), literature.MAX_FAILURES)
        self.assertEqual(sum(h == "api.openalex.org" for h, *_ in net.requests), 4)
        self.assertTrue(any("arxiv failed 2 times in a row" in line for line in self.logs))

    def test_rate_limits(self):
        net = FakeNet(limited={"api.semanticscholar.org": 1})  # one 429, then the retry succeeds
        results = self.search(net)
        self.assertIn("semantic_scholar", {r["source"] for r in results})
        # still limited after the retry: skipped for the rest of the search, the others go on
        net = FakeNet(limited={"api.semanticscholar.org": 99, "api.openalex.org": 99})
        results = self.search(net, queries=["first query", "second query"])
        self.assertEqual({r["source"] for r in results}, {"arxiv"})
        self.assertEqual(sum(h == "api.semanticscholar.org" for h, *_ in net.requests), 2)
        self.assertEqual(sum(h == "api.openalex.org" for h, *_ in net.requests), 2)
        self.assertEqual(sum(h == "export.arxiv.org" for h, *_ in net.requests), 2)
        self.assertEqual(sum("rate limiting" in line for line in self.logs), 2)

    def test_no_queries_no_requests(self):
        net = FakeNet()
        self.assertEqual(self.search(net, queries=["", "   "]), [])
        self.assertEqual(net.requests, [])

    def test_digest(self):
        self.assertEqual(literature.digest([]), "")
        text = literature.digest(self.search(FakeNet()), limit=2)
        lines = text.splitlines()
        self.assertTrue(lines[0].startswith("1. A survey of unsplittable flow (2015). A. Author; Networks; cited 900"))
        self.assertIn("Abstract: " + "x" * 700 + "...", text)
        self.assertTrue(any(line.startswith("2. ") for line in lines))
        self.assertFalse(any(line.startswith("3. ") for line in lines))
        four = literature.digest([{"title": "T", "year": None, "authors": ["a", "b", "c", "d"], "citations": 0}])
        self.assertEqual(four, "1. T (n.d.). a, b, c et al.")


if __name__ == "__main__":
    unittest.main()
