"""A0. Freeze problem-specific research questions and tie references to testable changes."""

from __future__ import annotations

import re
from collections import Counter

from fora import experience, literature

EJOR = "European Journal of Operational Research"
ISSN = "0377-2217"

# Bibliography only. These verified titles are leads for a domain, never evidence for a change.
# The first two are indexed at ideas.repec.org/a/eee/ejores/v217y2012i2p278-286.html and
# ideas.repec.org/a/eee/ejores/v267y2018i2p428-438.html. The rest come from prior verified dossiers.
READING = (
    (
        "multicommodity flow",
        "10.1016/j.ejor.2011.10.001",
        "Comparing branch-and-price algorithms for the Multi-Commodity k-splittable Maximum Flow Problem",
    ),
    (
        "airline crew",
        "10.1016/j.ejor.2017.11.046",
        "Two-level decomposition-based matheuristic for airline crew rostering problems with fair working time",
    ),
    (
        "capacitated facility location",
        "10.1016/j.ejor.2005.03.078",
        "A branch-and-price algorithm for the capacitated facility location problem",
    ),
    ("dial a ride", "10.1016/0377-2217(91)90319-q", "The pickup and delivery problem with time windows"),
    ("orienteering", "10.1016/j.ejor.2010.03.045", "The orienteering problem: A survey"),
    (
        "vehicle routing",
        "10.1016/j.ejor.2002.11.003",
        "Heuristic algorithms for single and multiple depot vehicle routing problems with pickups and deliveries",
    ),
    (
        "joint replenishment",
        "10.1016/j.ejor.2007.03.007",
        "A review of the joint replenishment problem literature: 1989–2005",
    ),
    (
        "shuttle routing",
        "10.1016/j.ejor.2005.02.030",
        "A time–space network based exact optimization model for multi-depot bus scheduling",
    ),
)


def agenda(notes):
    """Never include solver text, identifiers, hidden examples or external scores."""
    data = notes or {}
    archive = data.get("archive", {})
    past = archive.get("previous_baselines", [])
    current = data.get("incumbent") or next(iter(past), "")
    failures = Counter()
    for row in data.get("methods", {}).values():
        failures.update(row.get("failures", {}))
    # Do not count the same trial again when it occurs in the legacy and compatible summaries.
    failures |= Counter(archive.get("failures", {}))
    targets = list(dict.fromkeys([current, *past]))
    targets = list(filter(None, map(experience.label, targets)))[:5]
    plan = {
        "preserve": targets,
        "earlier_builds": [m for m in archive.get("built", []) if m not in targets][:5],
        "component_clues": archive.get("components", []),
        "failure_signals": dict(failures.most_common(5)),
        "unexplored": data.get("unexplored", []),
        "unbuilt": archive.get("proposed", []),
        "previous_papers": archive.get("prior_titles", []),
        "earlier_trials": archive.get("lessons", []),
        "past_revisions": archive.get("revised", []),
        "questions": [],
    }
    baseline = current or "the best feasible construction under the published constraints"
    plan["questions"].append(
        f"Which component of {baseline} limits solution quality or scalability? "
        "Propose one change and a comparison keeping other components fixed."
    )
    if failures:
        plan["questions"].append(
            "Which invariant or recovery mechanism addresses "
            + ", ".join(plan["failure_signals"])
            + " without repeating the failed approach?"
        )
    if plan["unexplored"]:
        plan["questions"].append(
            "Which of "
            + ", ".join(plan["unexplored"])
            + " transfers to the current formulation, and what could disprove the benefit?"
        )
    plan["questions"].append(
        "Which bounds, neighborhoods or decomposition can improve this method under the time limit?"
    )
    return plan


def text(plan):
    fields = (
        "preserve",
        "earlier_builds",
        "component_clues",
        "failure_signals",
        "unexplored",
        "unbuilt",
        "previous_papers",
        "earlier_trials",
        "past_revisions",
        "questions",
    )
    return "A0 research priorities (historical clues require validation)\n" + "\n".join(
        f"{k.replace('_', ' ')} — " + " | ".join(str(x) for x in plan[k]) for k in fields if plan.get(k)
    )


def is_ejor(row):
    return (
        literature.normalize(row.get("venue", "")) == literature.normalize(EJOR)
        and bool(re.fullmatch(r"10\.\d{4,9}/[^\s]+", row.get("doi") or "", re.I))
        and bool(row.get("title"))
    )


def journal(lib, problem, plan, priorities):
    """Use a journal filter, then independently check venue, DOI, title and topical overlap."""
    topic = str(plan.get("problem_class") or problem.name)[:160]
    generic = {
        "problem",
        "optimization",
        "programming",
        "algorithm",
        "algorithms",
        "method",
        "methods",
        "model",
        "models",
        "solution",
        "solutions",
        "research",
        "using",
        "approach",
        "approaches",
        "operational",
    }
    words = literature.keywords(topic + " " + problem.name) - generic
    queries = [topic, *plan.get("queries", [])[:2]]
    # Component clues come from the archive's fixed list of algorithm names.
    method = " ".join(priorities.get("component_clues", [])[:2]) or "local search"
    queries += [topic[:100] + " " + method, topic[:100] + " matheuristic decomposition"]
    checked, hits, errors = [], {}, []
    for query in dict.fromkeys(queries):
        if not lib.available("crossref"):
            errors.append("Crossref unavailable or time allowance exhausted")
            break
        checked.append(query)
        try:
            candidates = lib.crossref_search(query, rows=10, issn=ISSN, bibliographic=False)
        except (OSError, ValueError, TypeError, literature._Unavailable) as exc:
            errors.append(type(exc).__name__)
            continue
        for rec in candidates:
            if not is_ejor(rec):
                continue
            overlap = words & literature.keywords(rec["title"] + " " + (rec.get("abstract") or "")[:1200])
            if not overlap:
                continue
            hits[rec["doi"]] = rec | {"overlap": len(overlap)}
    ordered = sorted(hits.values(), key=lambda r: (-r["overlap"], not r.get("abstract"), r["doi"]))[:5]
    status = (
        "verified" if ordered else "unavailable" if errors or not lib.available("crossref") else "no relevant hits"
    )
    live = len(ordered)
    for domain, doi, title in READING:
        if len(ordered) < 3 and domain in literature.normalize(problem.name) and doi not in hits:
            ordered.append(
                {
                    "title": title,
                    "venue": EJOR,
                    "doi": doi,
                    "source": "curated bibliography",
                    "url": "https://doi.org/" + doi,
                    "reading_only": True,
                }
            )
    return {
        "journal": EJOR,
        "issn": ISSN,
        "queries": checked,
        "status": status,
        "errors": errors,
        "records": ordered,
        "live_hits": live,
        "reading_leads": len(ordered) - live,
        "target": 3,
    }


def experiments(dossier, plan):
    """Only bind ids from verified records. A title alone gives a reading lead, never an attributed method."""
    refs = {
        r["id"]: r
        for r in dossier.get("entries", [])
        if r.get("status") == "verified" and r.get("basis") != "title only"
    }
    proposals = []
    base = next(iter(plan.get("preserve", [])), "current feasible parent")

    def add(source, change, owner, test, basis):
        if change:
            proposals.append(
                {
                    "id": f"H{len(proposals)+1}",
                    "source": source,
                    "change": str(change)[:400],
                    "parent": base,
                    "owner": owner,
                    "basis": basis,
                    "status": "proposed",
                    "test": test
                    or "Change only this component. Compare feasibility, quality and time "
                    "against the unchanged parent on matched fresh inputs.",
                }
            )

    for finding in (dossier.get("implementations") or {}).get("findings", []):
        add(finding["id"], finding["adaptation"], "A3", finding["test"], "reviewed excerpt")
    for key, owner in (
        ("methods", "A2"),
        ("inequalities", "A4"),
        ("decompositions", "A4"),
        ("preprocessing", "A2"),
        ("bounds", "A4"),
    ):
        for row in dossier.get(key, []):
            ids = [r for r in row.get("sources", []) if r in refs]
            if ids:
                add(
                    ids[0],
                    row.get("implementation_notes")
                    or row.get("summary")
                    or row.get("statement")
                    or row.get("text")
                    or row.get("fit"),
                    owner,
                    "",
                    "hypothesis from synthesis",
                )
    for items in (dossier.get("ideas") or {}).values():
        for row in items:
            ids = [r for r in row.get("sources", []) if r in refs]
            if ids:
                add(ids[0], row.get("text"), "A3", "", "hypothesis from synthesis")
    return proposals


def guidance(dossier, owner=None):
    lines = []
    if journal := dossier.get("ejor"):
        lines.append(
            "EJOR review — " + journal["status"] + f" · {journal.get('live_hits',0)} search results"
            f" · {journal.get('reading_leads',0)} offline reading leads"
        )
        for row in dossier.get("entries", []):
            if row.get("status") == "verified" and is_ejor(row):
                lines.append(f"{row['id']} {row['title']} ({row['doi']})")
    for item in dossier.get("experiments", []):
        if not owner or item["owner"].lower() == owner:
            lines.append(
                f"{item['id']} [{item['source']}] {item['owner']} proposal for {item['parent']} — "
                f"{item['change']} Test — {item['test']}"
            )
    return "\n".join(lines)
