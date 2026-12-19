"""fora.literature: services, privacy, cache, pacing, retry-then-skip and the time cap, with a fake HTTP layer
(urlopen is replaced; nothing reaches the network)."""

import json
import tempfile
import threading
import time
import unittest
import urllib.parse
from pathlib import Path
from unittest import mock

from fora import literature
from tests.lit_fakes import FakeNet


class LibraryCase(unittest.TestCase):
    def setUp(self):
        self.cache = Path(tempfile.mkdtemp(prefix="fora-lit-cache-"))
        self.logs = []
        patches = [mock.patch.object(literature, "PAUSE_S", {k: 0 for k in literature.PAUSE_S}),
                   mock.patch.object(literature, "RETRY_S", 0)]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def lib(self, net, *, env=None, cache=True, **kw) -> literature.Library:
        patcher = mock.patch.object(literature.urllib.request, "urlopen", net)
        patcher.start()
        self.addCleanup(patcher.stop)
        return literature.Library(self.cache if cache else None, log=self.logs.append, env=env or {}, **kw)


class ServicesTest(LibraryCase):
    def test_crossref_records(self):
        rows = self.lib(FakeNet()).crossref_search("knapsack dynamic programming", 10)
        titles = [r["title"] for r in rows]
        self.assertNotIn("Figure 3: knapsack results", titles)  # Crossref components are not works
        source = next(r for r in rows if r["doi"] == "10.1000/knap.1999")
        self.assertEqual(source["abstract"], "We solve the knapsack problem by dynamic programming.")  # JATS removed
        self.assertEqual((source["year"], source["venue"], source["citations"], source["type"]),
                         (1998, "Operations Research", 321, "journal-article"))
        self.assertEqual(source["authors"], ["Ann Toyman", "Bo Second"])
        self.assertEqual(source["url"], "https://doi.org/10.1000/knap.1999")
        self.assertEqual(set(source), {"title", "year", "venue", "authors", "abstract", "url", "doi", "citations",
                                       "source", "type"})

    def test_doi_batch(self):
        net = FakeNet()
        found = self.lib(net).crossref_dois(["https://doi.org/10.1000/KNAP.1999", "doi:10.1000/cover",
                                             "10.9999/invented", "not a doi"])
        self.assertEqual(set(found), {"10.1000/knap.1999", "10.1000/cover"})
        self.assertEqual(len(net.requests), 1)  # one filter request for all DOIs
        self.assertIn("doi%3A10.1000%2Fknap.1999%2Cdoi%3A10.1000%2Fcover", net.requests[0][1])

    def test_arxiv(self):
        net = FakeNet()
        lib = self.lib(net)
        rows = lib.arxiv_search("knapsack cover separation")
        self.assertEqual((rows[0]["title"], rows[0]["year"], rows[0]["venue"], rows[0]["abstract"]),
                         ("Learning to separate knapsack cover cuts", 2021, "arXiv",
                          "We learn separation routines for knapsack covers."))
        lib.arxiv_search("Learning to separate knapsack cover cuts", title=True)
        query = urllib.parse.parse_qs(urllib.parse.urlparse(net.requests[-1][1]).query)["search_query"][0]
        self.assertEqual(query, 'ti:"learning to separate knapsack cover cuts"')

    def test_citing(self):
        rows = self.lib(FakeNet()).citing("10.1000/knap.1999", limit=2)
        self.assertEqual([r["doi"] for r in rows], ["10.1000/citing.new", "10.1000/citing.offtopic"])  # newest
        self.assertEqual(rows[0]["authors"], ["Gil Newman", "Hal Other"])
        self.assertEqual((rows[0]["venue"], rows[0]["year"]), ("Informs Journal On Computing", 2024))

    def test_search_merges_services(self):
        net = FakeNet()
        rows = self.lib(net).search(["knapsack cover", "knapsack heuristic"])
        self.assertEqual({r["source"] for r in rows}, {"crossref", "arxiv"})
        self.assertEqual(len({r["doi"] or r["title"] for r in rows}), len(rows))  # deduplicated
        self.assertEqual([r["citations"] for r in rows], sorted((r["citations"] for r in rows), reverse=True))
        self.assertEqual(self.lib(FakeNet()).search(["", "  "]), [])


class PrivacyTest(LibraryCase):
    def test_keyless_by_default_and_generic(self):
        net = FakeNet()
        lib = self.lib(net)
        lib.search(["knapsack"])
        lib.verify({"title": "Lifted cover inequalities for 0-1 knapsack polytopes", "authors": ["Cover"]})
        self.assertEqual(set(net.hosts()), {"api.crossref.org", "export.arxiv.org"})
        self.assertIn("OPENALEX_API_KEY", lib.summary()["services"]["openalex"]["skipped"])
        for _host, url, headers, _timeout in net.requests:
            self.assertEqual(headers.get("User-agent"), "fora-literature/0.2")
            self.assertNotIn("mailto", url)
            self.assertNotIn("@", urllib.parse.unquote(url))
            self.assertNotIn("email", url.lower())

    def test_keys_are_used_but_never_stored(self):
        net = FakeNet()
        lib = self.lib(net, env={"OPENALEX_API_KEY": "oa-secret-1", "S2_API_KEY": "s2-secret-2"})
        rows = lib.search(["knapsack"])
        self.assertTrue({"openalex", "semantic_scholar"} <= {r["source"] for r in rows})
        oa = next(url for host, url, *_ in net.requests if host == "api.openalex.org")
        self.assertIn("api_key=oa-secret-1", oa)
        s2 = next(h for host, _url, h, _ in net.requests if host == "api.semanticscholar.org")
        self.assertEqual(s2.get("X-api-key"), "s2-secret-2")
        stored = "".join(p.read_text() for p in self.cache.rglob("*.json"))
        self.assertNotIn("oa-secret-1", stored)
        self.assertNotIn("s2-secret-2", stored)
        self.assertFalse(any("secret" in line for line in self.logs))


class VerifyTest(LibraryCase):
    def test_verify_many(self):
        net = FakeNet()
        lib = self.lib(net)
        results = lib.verify_many([
            {"title": "Knapsack problems: a survey of exact and heuristic methods", "authors": ["C. Survey"],
             "year": 2004, "doi": "10.1000/kp.survey"},
            {"title": "Lifted cover inequalities for 0-1 knapsack polytopes", "authors": ["Dana Cover"], "year": 1998},
            {"title": "Lifted cover inequalities for 0-1 knapsack polytopes", "authors": ["Someone Else"], "year": 1998},
            {"title": "Learning to separate knapsack cover cuts", "authors": ["Learner"], "year": 2021},
            {"title": "A paper nobody wrote about knapsacks", "authors": ["Ghost"], "year": 1990,
             "doi": "10.1000/cover"},
        ])
        self.assertEqual([r["status"] for r in results],
                         ["verified", "verified", "unverified", "verified", "unverified"])
        self.assertEqual(results[0]["via"], "crossref (DOI)")
        self.assertEqual(results[1]["record"]["doi"], "10.1000/cover")
        self.assertIn("authors differ", results[2]["note"])
        self.assertIsNone(results[2]["record"])  # an unverified result does not offer a record as fact
        self.assertEqual(results[3]["via"], "arxiv")  # not on Crossref: found on arXiv
        self.assertIn("closest title differs", results[4]["note"])  # a real DOI with a wrong title

    def test_matching_helpers(self):
        self.assertEqual(literature.title_similarity("Solving <i>Airline</i> Crew Scheduling!",
                                                     "solving airline crew scheduling"), 1.0)
        self.assertGreaterEqual(literature.title_similarity(
            "The vehicle routing problem with divisible deliveries and pickups",
            "The vehicle routing problem with divisible deliveries and pickups: a tabu search"), 0.9)
        self.assertEqual(literature.surname("Hoffman, K. L."), "hoffman")
        self.assertEqual(literature.surname("Juan José Salazar González"), "gonzalez")
        self.assertTrue(literature.authors_agree(["Salazar González"], ["Juan José Salazar-González"]))
        self.assertTrue(literature.authors_agree(["Padberg"], ["Karla L. Hoffman", "Manfred Padberg"]))
        self.assertIsNone(literature.authors_agree([], ["X"]))
        self.assertEqual(literature.normalize_doi("https://dx.doi.org/10.1287/MNSC.39.6.657"), "10.1287/mnsc.39.6.657")
        self.assertEqual(literature.normalize_doi("10.12/x y"), "")
        claim = {"title": "Dancing links", "authors": ["Knuth"], "year": 2000}
        self.assertEqual(literature.judge(claim, {"title": "Dancing Links", "authors": ["Donald E. Knuth"],
                                                  "year": 2000}, "x")["status"], "verified")
        self.assertEqual(literature.judge(claim, {"title": "Dancing Links", "authors": ["Donald E. Knuth"],
                                                  "year": 1960}, "x")["status"], "unverified")
        self.assertEqual(literature.keywords("Heuristics for the problems of routing"), {"heuristic", "problem",
                                                                                         "routing"})


class RobustnessTest(LibraryCase):
    def test_cache(self):
        net = FakeNet()
        self.lib(net).crossref_search("knapsack survey")
        self.lib(net).crossref_dois(["10.9999/none"])  # an empty answer is cached as well
        count = len(net.requests)
        again = self.lib(net)
        again.crossref_search("knapsack survey")
        again.crossref_dois(["10.9999/none"])
        self.assertEqual(len(net.requests), count)
        self.assertEqual(again.summary()["services"]["crossref"]["cache_hits"], 2)
        expired = self.lib(net, cache_days=0)
        expired.crossref_search("knapsack survey")
        self.assertEqual(len(net.requests), count + 1)

    def test_retry_then_skip(self):
        net = FakeNet(limited={"api.crossref.org": 1})  # one 429, the retry succeeds
        lib = self.lib(net, cache=False)
        self.assertTrue(lib.crossref_search("knapsack survey"))
        self.assertEqual(lib.stats["crossref"]["rate_limited"], 1)
        net = FakeNet(fail={"api.crossref.org"})
        lib = self.lib(net, cache=False)
        self.assertEqual(lib.crossref_search("knapsack"), [])
        self.assertEqual(lib.crossref_dois(["10.1000/cover"]), {})
        self.assertEqual(net.hosts().count("api.crossref.org"), 2)  # one retry, then skipped for good
        self.assertFalse(lib.available("crossref"))
        self.assertTrue(any("crossref skipped" in line for line in self.logs))
        self.assertTrue(lib.arxiv_search("knapsack cover"))  # the others go on

    def test_html_challenge_page_is_a_failure(self):
        lib = self.lib(FakeNet(html={"api.crossref.org"}), cache=False)
        self.assertEqual(lib.crossref_search("knapsack"), [])
        self.assertIn("HTML page", lib.stats["crossref"]["skipped"])

    def test_time_cap_and_pause(self):
        net = FakeNet()
        lib = self.lib(net, cache=False, seconds=0.2)
        time.sleep(0.25)
        self.assertEqual(lib.crossref_search("knapsack"), [])
        self.assertEqual(net.requests, [])
        self.assertTrue(any("time cap" in line for line in self.logs))
        lib = self.lib(net, cache=False, seconds=5)
        lib.pause()
        time.sleep(0.2)
        lib.resume()
        self.assertGreater(lib.deadline - time.time(), 4.5)  # paused time does not count
        lib.pause()
        lib.deadline = time.time()  # what is left when paused is restored on resume
        lib.resume(minimum=3)
        self.assertTrue(lib.crossref_search("knapsack"))
        self.assertLess(lib.summary()["seconds"], 1.0)

    def test_pacing_is_shared_across_libraries(self):
        net = FakeNet()
        stamps = []

        def recording(request, timeout=None):
            stamps.append(time.time())
            return net(request, timeout)

        with mock.patch.object(literature, "PAUSE_S", dict(literature.PAUSE_S, crossref=0.15)):
            first = self.lib(recording)
            second = literature.Library(self.cache, log=self.logs.append, env={})
            threads = [threading.Thread(target=lib.crossref_search, args=(f"knapsack {k}",))
                       for k, lib in enumerate((first, second, first, second))]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        stamps.sort()
        self.assertEqual(len(stamps), 4)
        self.assertGreaterEqual(min(b - a for a, b in zip(stamps, stamps[1:])), 0.14)
        self.assertTrue((self.cache / "pace" / "crossref.time").is_file())


class CompatibilityTest(LibraryCase):
    def test_module_search_and_digest(self):
        with mock.patch.object(literature.urllib.request, "urlopen", FakeNet()):
            results = literature.search(["knapsack cover"], per_query=3, log=self.logs.append)
        self.assertTrue(results)
        self.assertEqual(literature.digest([]), "")
        text = literature.digest(results, limit=1)
        self.assertTrue(text.startswith("1. "))
        self.assertFalse(any(line.startswith("2. ") for line in text.splitlines()))
        four = literature.digest([{"title": "T", "year": None, "authors": ["a", "b", "c", "d"], "citations": 0}])
        self.assertEqual(four, "1. T (n.d.). a, b, c et al.")
        merged = literature.merge([{"title": "A", "doi": "10.1/a", "citations": 1, "venue": ""},
                                   {"title": "A.", "doi": "", "citations": 5, "venue": "V"}])
        self.assertEqual((len(merged), merged[0]["citations"], merged[0]["venue"]), (1, 5, "V"))
        self.assertEqual(json.loads(json.dumps(merged))[0]["doi"], "10.1/a")


if __name__ == "__main__":
    unittest.main()
