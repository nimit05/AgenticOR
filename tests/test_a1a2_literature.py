"""A1's literature stage and the dossier it hands to A1-A4 (offline: fake model, fake HTTP layer)."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fora import config, dossier, literature, llm
from fora.agents import a1_formulation as a1
from fora.agents import a1_literature as lit
from fora.agents import a2_prompts, a3_evolution, a4_research
from fora.types import Budget, Candidate, Method, Strengthening
from tests.lit_fakes import FakeNet, lit_plan, lit_synthesis
from tests.support import Script, as_json, make_ctx, toy_problem
from tests.test_a1a2_samples import FORMULATION, formulation_json


class Memory:
    def __init__(self):
        self.added = []

    def add(self, kind, record, *, problem=None, private=False):
        self.added.append((kind, record, problem))
        return str(len(self.added))

    def digest(self, text, *, exclude_problem=None, limit=8):
        return ""


class StageCase(unittest.TestCase):
    """Fake network (urlopen), no pauses, state folder in a temporary directory."""

    def setUp(self):
        self.state = Path(tempfile.mkdtemp(prefix="fora-lit-state-"))
        self.net = FakeNet()
        patches = [mock.patch.object(literature, "PAUSE_S", {k: 0 for k in literature.PAUSE_S}),
                   mock.patch.object(literature, "RETRY_S", 0),
                   mock.patch.object(literature.urllib.request, "urlopen", self.net),
                   mock.patch.object(lit, "_state_dir", lambda ctx: self.state)]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def tearDown(self):
        llm.set_responder(None)

    def ctx(self, replies, **overrides):
        self.fake = Script(replies)
        ctx = make_ctx(self.fake, overrides={"run": {"literature": True, "docker": False}} | overrides)
        ctx.memory = Memory()
        return ctx

    def stage_replies(self, plan=None, synthesis=None):
        return {"literature:plan": [as_json(plan or lit_plan())],
                "literature:synthesize": [as_json(synthesis or lit_synthesis())]}


class DossierStageTest(StageCase):
    def test_builds_a_checked_dossier(self):
        ctx = self.ctx(self.stage_replies())
        result = lit.review(toy_problem(), ctx)

        self.assertEqual([r[0] for r in self.fake.requests], ["literature:plan", "literature:synthesize"])
        self.assertEqual(ctx.budget.used, {"literature": 2})
        source = result["source"]
        self.assertEqual((source["status"], source["id"], source["doi"]), ("found", "L1", "10.1000/knap.1999"))
        self.assertEqual(source["year"], 1998)  # the earliest of issued / online / print
        entries = {e["title"]: e for e in result["entries"]}
        self.assertEqual(entries["Knapsack problems: a survey of exact and heuristic methods"]["status"], "verified")
        ghost = entries["A quantum annealing approach that does not exist"]
        self.assertEqual((ghost["status"], ghost["doi"]), ("unverified", ""))  # its invented DOI is not repeated
        greedy = entries["A greedy heuristic with local search for knapsack problems"]
        self.assertEqual((greedy["status"], greedy["origin"]), ("verified", "model, checked"))
        self.assertIn("10.1000/greedy", {r["doi"] for r in result["ejor"]["records"]})
        self.assertTrue(any("issn%3A0377-2217" in url for _, url, *_ in self.net.requests))
        self.assertTrue((ctx.run_dir / "literature" / "ejor.json").is_file())
        self.assertEqual(entries["An imaginary paper on knapsack magic"]["status"], "unverified")
        self.assertEqual(result["entries"][0]["role"], "source")
        self.assertEqual([e["id"] for e in result["entries"]], [f"L{k}" for k in range(1, len(result["entries"]) + 1)])
        # sources mapped to dossier ids; evidence labels
        methods = {m["name"]: m for m in result["methods"]}
        greedy_id = greedy["id"]
        self.assertEqual(methods["greedy ratio + swap local search"]["sources"][0], greedy_id)
        self.assertEqual(methods["greedy ratio + swap local search"]["evidence"], "cited")
        self.assertEqual(methods["magic search"]["evidence"], "unverified")  # only an unverified source left
        self.assertTrue(any("C77" in w for w in result["warnings"]))
        self.assertTrue(any("C99" in w for w in result["warnings"]))
        self.assertEqual(result["ideas"]["neighbourhoods"][0]["evidence"], "unverified")  # no source
        self.assertEqual(result["inequalities"][0]["sources"], [entries["Lifted cover inequalities for 0-1 knapsack "
                                                                       "polytopes"]["id"]])
        # files, cache, memory
        self.assertTrue((ctx.run_dir / "literature" / "dossier.json").is_file())
        md = (ctx.run_dir / "literature" / "dossier.md").read_text()
        self.assertIn("UNVERIFIED", md)
        self.assertIn("doi:10.1000/knap.1999", md)
        self.assertTrue((ctx.run_dir / "literature" / "retrieval.json").is_file())
        self.assertEqual(len(list((self.state / "dossiers").glob("toyknap-*.json"))), 1)
        self.assertTrue(list((self.state / "http" / "crossref").rglob("*.json")))
        kinds = [k for k, *_ in ctx.memory.added]
        self.assertEqual(kinds, ["literature"])
        record = ctx.memory.added[0][1]
        self.assertEqual(record["source"]["doi"], "10.1000/knap.1999")
        self.assertIn("unverified", {w["status"] for w in record["works"]})
        # no personal details, no unkeyed services
        hosts = set(self.net.hosts())
        self.assertLessEqual(hosts, {"api.crossref.org", "export.arxiv.org", "api.opencitations.net"})
        for _host, url, headers, _timeout in self.net.requests:
            self.assertNotIn("mailto", url)
            self.assertNotIn("@", url)
            self.assertEqual(headers.get("User-agent"), literature.USER_AGENT)

    def test_citing_works_and_text_ids(self):
        synthesis = lit_synthesis(variant_differences=[{"text": "C1 studies a bounded variant; C2 agrees.",
                                                        "basis": "abstract"}])
        ctx = self.ctx(self.stage_replies(synthesis=synthesis))
        result = lit.review(toy_problem(), ctx)
        text = result["variant_differences"][0]["text"]
        self.assertTrue(text.startswith("L1 studies"), text)
        self.assertNotIn("C2", text)
        pool = json.loads((ctx.run_dir / "literature" / "retrieval.json").read_text())["pool"]
        citing = [r["title"] for r in pool if r.get("origin") == "citing"]
        self.assertIn("Fast Knapsack Heuristics With Core Problems", citing)  # relevant follow-up work
        self.assertNotIn("Protein Folding Benchmarks", citing)  # cites the source, off topic
        first = next(r for r in pool if r["title"].startswith("Fast Knapsack"))
        self.assertEqual(first["authors"][0], "Gil Newman")
        self.assertNotIn("Figure 3: knapsack results", [r["title"] for r in pool])  # Crossref components dropped

    def test_resume_and_reuse(self):
        problem = toy_problem()
        ctx = self.ctx(self.stage_replies())
        first = lit.review(problem, ctx)
        again = lit.review(problem, ctx)  # same run: loaded from the run folder
        self.assertEqual(again["entries"], first["entries"])
        self.assertEqual(len(self.fake.requests), 2)
        other = self.ctx({})  # a new run: reused from the state cache, no model call, no request
        before = len(self.net.requests)
        reused = lit.review(problem, other)
        self.assertEqual(reused["entries"], first["entries"])
        self.assertIn("reused_from", reused)
        self.assertEqual(len(self.net.requests), before)
        self.assertEqual(other.memory.added, [])
        self.assertTrue((other.run_dir / "literature" / "dossier.md").is_file())
        fresh = self.ctx(self.stage_replies(), literature={"reuse": False})  # reuse off: built again
        self.assertIsNone(lit.review(problem, fresh).get("reused_from"))
        self.assertEqual(len(self.fake.requests), 2)

    def test_http_cache_avoids_requests_on_rebuild(self):
        problem = toy_problem()
        lit.review(problem, self.ctx(self.stage_replies()))
        count = len(self.net.requests)
        lit.review(problem, self.ctx(self.stage_replies()), force=True)
        self.assertEqual(len(self.net.requests), count)  # every answer came from the cache

    def test_failures_return_none(self):
        problem = toy_problem()
        ctx = self.ctx({"literature:plan": ["no json", "still no json"]})
        self.assertIsNone(lit.review(problem, ctx))
        self.assertFalse((ctx.run_dir / "literature" / "dossier.json").exists())
        self.assertTrue((ctx.run_dir / "literature" / "ejor.json").is_file())
        ctx = self.ctx(self.stage_replies())
        ctx.budget = Budget({"literature": 1})  # the synthesis would be the second call
        self.assertIsNone(lit.review(problem, ctx))

    def test_failed_planner_preserves_journal_results_in_combined_mode(self):
        ctx = self.ctx({"literature:plan": ["no json", "no json"]},
                       combined={"enabled": True, "implementation_review": False})
        result = lit.review(toy_problem(), ctx)
        self.assertEqual(result["ejor"]["status"], "verified")
        self.assertIn("10.1000/greedy", dossier.section(ctx.run_dir, "a3"))
        self.assertFalse(result["experiments"])

    def test_verified_ejor_articles_survive_omission_in_synthesis(self):
        ctx = self.ctx(self.stage_replies(synthesis={"entries": [], "methods": []}))
        result = lit.review(toy_problem(), ctx)
        entries = [row for row in result["entries"] if row["doi"] == "10.1000/greedy"]
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["basis"], "title only")
        self.assertIn("EJOR review", dossier.markdown(result))

    def test_services_down_still_gives_a_dossier(self):
        self.net.fail = {"api.crossref.org", "export.arxiv.org", "api.opencitations.net"}
        with mock.patch.object(lit, "paper_hint", return_value="Toyman 1999"):
            result = lit.review(toy_problem(), self.ctx(self.stage_replies(synthesis=lit_synthesis(source=None))))
        self.assertEqual(result["source"]["status"], "not found")
        self.assertTrue(all(e["status"] == "unverified" for e in result["entries"]))
        self.assertEqual(result["retrieval"]["services"]["crossref"]["requests"], 2)  # one retry, then skipped
        self.assertIn("failed after one retry", result["retrieval"]["services"]["crossref"]["skipped"])
        self.assertTrue(all(m["evidence"] == "unverified" for m in result["methods"]))

    def test_no_author_year_in_the_id(self):
        with mock.patch.object(lit, "paper_hint", return_value=None):
            result = lit.review(toy_problem(), self.ctx(self.stage_replies(plan=lit_plan(source=None))))
        self.assertEqual(result["source"]["status"], "no author-year hint in the problem id")

    def test_paper_hint(self):
        self.assertEqual(lit.paper_hint("hoffman1993"), "Hoffman 1993")
        self.assertEqual(lit.paper_hint("wang2019_lmts"), "Wang 2019")
        self.assertIsNone(lit.paper_hint("toyknap"))
        self.assertIs(a1.paper_hint, lit.paper_hint)


class FormulateWithDossierTest(StageCase):
    def methods(self, *sources):
        rows = json.loads(json.dumps(FORMULATION["methods"]))
        for row, src in zip(rows, sources):
            if src is not None:
                row["sources"] = src
        return rows

    def test_methods_cite_the_dossier(self):
        replies = self.stage_replies() | {"a1": [
            as_json(formulation_json(methods=self.methods(["L2"], ["L99"]))),  # unknown id: sent back
            as_json(formulation_json(methods=self.methods([], []))),  # no citation at all: sent back
            as_json(formulation_json(methods=self.methods(["l2", "L2"], ["L1"]))),
        ]}
        ctx = self.ctx(replies)
        formulation = a1.formulate(toy_problem(), ctx)

        roles = [r[0] for r in self.fake.requests]
        self.assertEqual(roles, ["literature:plan", "literature:synthesize"] + ["a1:formulate"] * 3)
        prompt = self.fake.requests[2][1][-1]["content"]
        self.assertIn("## Literature dossier", prompt)
        self.assertIn("[L1 verified, source]", prompt)
        self.assertIn("UNVERIFIED", prompt)
        self.assertIn("unknown dossier ids ['L99']", self.fake.requests[3][1][-1]["content"])
        self.assertIn("no method cites the literature dossier", self.fake.requests[4][1][-1]["content"])
        # FORMULATION lists mip-cuts (rank 2) first: it cites L2 (given twice), greedy-ratio (rank 1) cites L1
        self.assertEqual([(m.name, m.sources) for m in formulation.methods], [("greedy-ratio", ["L1"]),
                                                                              ("mip-cuts", ["L2"])])
        self.assertEqual([row["id"] for row in formulation.literature], ["L1", "L2"])
        self.assertEqual(formulation.literature[0]["status"], "verified")
        saved = json.loads((ctx.run_dir / "a1" / "literature.json").read_text())
        self.assertEqual(saved["methods"]["mip-cuts"][0]["id"], "L2")
        self.assertIn("source paper found", saved["dossier"])
        self.assertEqual([k for k, *_ in ctx.memory.added], ["literature", "mathematics"])  # no duplicate record
        stored = json.loads((ctx.run_dir / "a1" / "formulation-v1.json").read_text())
        self.assertEqual(stored["methods"][0]["sources"], ["L1"])

    def test_stage_failure_does_not_fail_a1(self):
        ctx = self.ctx({"literature:plan": ["?", "?"], "a1:plan": [as_json({"problem_class": "knapsack"})],
                        "a1": [as_json(FORMULATION)]})
        formulation = a1.formulate(toy_problem(), ctx)
        self.assertEqual(formulation.version, 1)
        self.assertEqual([m.sources for m in formulation.methods], [[], []])
        self.assertNotIn("Literature dossier", self.fake.requests[-1][1][-1]["content"])

    def test_revision_keeps_sources(self):
        ctx = self.ctx(self.stage_replies() | {"a1": [as_json(formulation_json(methods=self.methods(["L2"], ["L1"])))]})
        first = a1.formulate(toy_problem(), ctx)
        from fora.types import REVISE, Finding, Review

        review = Review("C0", REVISE, "formulation v1", [Finding("capacity unclear", "A1", requirement="R1")])
        revised = formulation_json(methods=json.loads(json.dumps(FORMULATION["methods"])))  # "sources" left out
        revised["responses"] = [{"finding": "F1", "action": "explained", "detail": "C1 enforces R1"}]
        llm.set_responder(Script({"a1": [as_json(revised)]}))
        second = a1.revise(toy_problem(), first, review, ctx)
        self.assertEqual([m.sources for m in second.methods], [["L1"], ["L2"]])
        bad = dict(revised, methods=self.methods(["L42"], None))
        llm.set_responder(Script({"a1": [as_json(bad), as_json(revised)]}))
        third = a1.revise(toy_problem(), second, review, ctx)
        self.assertEqual(third.version, 3)


class ConsumersTest(unittest.TestCase):
    """The shared helper puts the right part of the dossier into each author's prompt; A5 gets none."""

    def setUp(self):
        self.run_dir = Path(tempfile.mkdtemp(prefix="fora-dossier-"))
        self.dossier = {
            "version": 1, "problem": "toyknap", "name": "Toy knapsack", "problem_class": "0-1 knapsack",
            "source": {"status": "found", "id": "L1", "doi": "10.1000/knap.1999", "title": "DP for knapsack",
                       "year": 1999, "how": "test"},
            "variant_differences": [{"text": "paper is bounded, challenge is 0-1", "basis": "abstract"}],
            "entries": [{"id": "L1", "title": "DP for knapsack", "authors": ["Ann Toyman"], "year": 1999,
                         "doi": "10.1000/knap.1999", "status": "verified", "role": "source", "contribution": "DP"},
                        {"id": "L2", "title": "Ghost heuristics", "authors": ["Ghost"], "year": 2015, "doi": "",
                         "status": "unverified", "role": "heuristic", "contribution": "annealing"}],
            "methods": [{"name": "greedy plus swaps", "kind": "heuristic", "summary": "ratio greedy",
                         "fit": "fast", "implementation_notes": "argsort by ratio, then 1-1 swaps",
                         "sources": ["L1"], "evidence": "cited"},
                        {"name": "annealing", "kind": "metaheuristic", "summary": "SA", "fit": "ok",
                         "implementation_notes": "geometric cooling", "sources": ["L2"], "evidence": "unverified"}],
            "ideas": {"construction": [{"text": "ratio order", "sources": ["L1"], "evidence": "cited"}],
                      "neighbourhoods": [{"text": "1-1 swap", "sources": [], "evidence": "unverified"}],
                      "repair": [{"text": "drop worst ratio", "sources": ["L2"], "evidence": "unverified"}]},
            "inequalities": [{"family": "lifted cover", "statement": "sum x <= |C|-1", "validity": "minimal covers",
                              "separation": "greedy", "sources": ["L1"], "evidence": "cited"}],
            "decompositions": [{"name": "Lagrangian", "summary": "relax capacity", "sources": [],
                                "evidence": "unverified"}],
            "preprocessing": [], "bounds": [{"text": "Dantzig bound", "sources": ["L1"], "evidence": "cited"}],
            "benchmarks": {"literature": "n up to 10000"}, "warnings": [],
        }
        dossier.save(self.run_dir, self.dossier)

    def test_sections(self):
        a1_text = dossier.section(self.run_dir, "a1")
        for fragment in ("[L1 verified, source]", "[L2 UNVERIFIED, heuristic]", "paper is bounded",
                         "lifted cover", "Dantzig bound", "n up to 10000", "(no source: model knowledge, UNVERIFIED)"):
            self.assertIn(fragment, a1_text)
        self.assertNotIn("argsort by ratio", a1_text)  # implementation notes are A2's, not in A1's compact view
        many = dict(self.dossier, bounds=[{"text": f"bound {k}", "sources": ["L1"]} for k in range(9)])
        compact = dossier.for_a1(many)
        self.assertIn("bound 5", compact)
        self.assertNotIn("bound 6", compact)  # at most 6 items per list in A1's prompt
        self.assertIn("bound 8", dossier.markdown(many))  # the markdown keeps everything
        self.assertIn("argsort by ratio", dossier.markdown(many))
        method = Method("greedy plus swaps", "heuristic", "plan", "a", "r", "p", "e", sources=["L1"])
        a2_text = dossier.section(self.run_dir, "a2", method=method)
        self.assertIn("argsort by ratio", a2_text)
        self.assertIn("The method follows: L1 verified", a2_text)
        self.assertNotIn("geometric cooling", a2_text)  # an unrelated method (other name, kind and sources)
        annealer = Method("simulated annealing", "metaheuristic", "plan", "a", "r", "p", "e", sources=["L2"])
        self.assertIn("geometric cooling", dossier.for_a2(self.dossier, annealer, top=1))
        swap = Method("swap local search", "local-search", "plan", "a", "r", "p", "e", sources=[])
        self.assertIn("argsort by ratio", dossier.for_a2(self.dossier, swap, top=1))  # matched by name words
        a3_text = dossier.section(self.run_dir, "a3")
        for fragment in ("ratio order", "1-1 swap", "drop worst ratio", "annealing", "L2 UNVERIFIED"):
            self.assertIn(fragment, a3_text)
        self.assertNotIn("lifted cover", a3_text)
        a4_text = dossier.section(self.run_dir, "a4")
        self.assertIn("lifted cover", a4_text)
        self.assertIn("Lagrangian", a4_text)
        self.assertNotIn("1-1 swap", a4_text)
        self.assertEqual(dossier.section(self.run_dir, "a5"), "")  # the independent checker gets nothing
        self.assertEqual(dossier.section(Path(tempfile.mkdtemp()), "a1"), "")
        (self.run_dir / "literature" / "dossier.json").write_text("{broken")
        self.assertEqual(dossier.section(self.run_dir, "a3"), "")

    def test_prompts_receive_it(self):
        problem = toy_problem()
        formulation = a1.parse_formulation(FORMULATION, version=1)
        method = formulation.methods[0]
        method.sources = ["L1"]
        text = dossier.section(self.run_dir, "a2", method=method)
        build = a2_prompts.build_messages(problem, formulation, method, [], text)[1]["content"]
        self.assertIn("## Implementation notes from the literature (for the method above)", build)
        self.assertIn("Literature dossier ids: L1", build)
        self.assertNotIn("Implementation notes from the literature", a2_prompts.build_messages(
            problem, formulation, method, [])[1]["content"])

        ctx = make_ctx(None)
        ctx.run_dir = self.run_dir
        baseline = Candidate(solver="def solve(instance, time_limit_s):\n    return {}\n", origin="A2")
        job = a3_evolution.build_job(problem, baseline, formulation, list(problem.public), {}, ctx,
                                     out_dir=self.run_dir / "evo", iterations=2, top=1, max_calls=2)
        systems = {p["name"]: p["system"] for p in job["phases"]}
        self.assertNotIn("Ideas from the literature", systems["parameters"])
        for name in ("components", "strategy"):
            self.assertIn("# Ideas from the literature", systems[name])
            self.assertIn("1-1 swap", systems[name])

        seed = a4_research._seed_prompt(problem, formulation, baseline, dossier.section(self.run_dir, "a4"))
        self.assertIn("# From the literature dossier", seed)
        self.assertIn("lifted cover", seed)
        research = a4_research.research_system(problem, formulation, baseline,
                                               Strengthening("", ["cover"], {"cover": "valid"}),
                                               dossier.section(self.run_dir, "a4"))
        self.assertIn("Lagrangian", research)

    def test_a5_never_sees_the_dossier(self):
        source = Path(__file__).resolve().parent.parent / "fora" / "agents" / "a5_checker.py"
        self.assertNotIn("dossier", source.read_text())
        self.assertNotIn("literature", source.read_text().lower().replace("literature-free", ""))

    def test_summary_and_cited(self):
        self.assertIn("source paper found: 10.1000/knap.1999; 1/2 references verified", dossier.summary(self.dossier))
        self.assertEqual(dossier.summary(None), "no literature dossier")
        rows = dossier.cited(self.dossier, ["L2", "L9"])
        self.assertEqual([(r["id"], r["status"]) for r in rows], [("L2", "unverified")])


class ConfigTest(unittest.TestCase):
    def test_literature_role(self):
        settings = config.load()
        self.assertEqual(settings.models("literature"), settings.literature["models"])
        self.assertIn("literature", settings.budget["calls"])
        self.assertTrue(settings.literature["reuse"])
        toml = Path(tempfile.mkdtemp()) / "fora.toml"
        text = (config.ROOT / "fora.toml").read_text()
        start = text.index("[literature]")
        toml.write_text(text[:start] + text[text.index("[budget]"):])  # an older file without the section
        old = config.load(toml)
        self.assertEqual(old.models("literature"), old.models("a1"))
        self.assertEqual(old.budget["calls"]["literature"], config.LITERATURE["calls"])
        self.assertEqual(old.literature["seconds"], config.LITERATURE["seconds"])


if __name__ == "__main__":
    unittest.main()
