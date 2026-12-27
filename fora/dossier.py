"""The literature dossier: storage, markdown and the prompt sections each author agent receives. Standard
library only. Written by A1's literature stage (fora/agents/a1_literature.py) to <run>/literature/.

One shared helper hands the dossier to the authors, each with the part it needs:
  a1  everything: source paper, variant differences, cited works, methods, ideas, inequalities, benchmarks
  a2  the implementation notes of the method being built (its cited entries and the matching methods)
  a3  algorithmic ideas: construction, neighbourhoods, repair, heuristic and metaheuristic strategies
  a4  valid inequality families, decompositions, preprocessing and bounds
A5 never receives it: the independent checker works from the specification alone.

Every item carries its sources (dossier ids L1, L2, ...) and every entry its verification status:
"verified" means a bibliographic record with the same title and authors was found (Crossref, arXiv or a keyed
service), "unverified" means none was. Content claims come from abstracts or model knowledge and are
labelled with their basis. `section()` never raises: a missing or broken dossier gives "".
"""

from __future__ import annotations

import json
import re
from pathlib import Path

FOLDER = "literature"
FILE = "dossier.json"
CHARS = {"a1": 28000, "a2": 4000, "a3": 4000, "a4": 5000}

LEGEND = ("Labels: 'verified' = the cited work exists (title and authors checked against Crossref or arXiv "
          "metadata); what it contains is taken from its abstract or from model knowledge and may be imprecise. "
          "'UNVERIFIED' = no matching record was found: treat the claim as a hypothesis, not as fact. Literature "
          "is guidance only: the challenge statement, schemas and the reviewed formulation decide.")


# ------------------------------------------------------------------------------------- storage


def path(run_dir: Path | str) -> Path:
    return Path(run_dir) / FOLDER / FILE


def load(run_dir: Path | str) -> dict | None:
    """The run's dossier, or None when there is none or it cannot be read."""
    try:
        data = json.loads(path(run_dir).read_text())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) and isinstance(data.get("entries"), list) else None


def save(run_dir: Path | str, dossier: dict) -> Path:
    """Write dossier.json and dossier.md under <run>/literature/."""
    target = path(run_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(dossier, indent=1, ensure_ascii=False))
    target.with_suffix(".md").write_text(markdown(dossier))
    return target


def ids(dossier: dict | None) -> list[str]:
    return [e["id"] for e in (dossier or {}).get("entries", []) if isinstance(e, dict) and e.get("id")]


def entry(dossier: dict | None, eid: str) -> dict | None:
    return next((e for e in (dossier or {}).get("entries", []) if e.get("id") == eid), None)


def verified(dossier: dict | None) -> list[dict]:
    return [e for e in (dossier or {}).get("entries", []) if e.get("status") == "verified"]


def summary(dossier: dict | None) -> str:
    """One line for logs and state: source paper found or not, verified references."""
    if not dossier:
        return "no literature dossier"
    source = dossier.get("source") or {}
    found = source.get("status") == "found"
    entries = dossier.get("entries") or []
    return (f"source paper {'found: ' + (source.get('doi') or source.get('title') or '') if found else source.get('status', 'not found')}; "
            f"{len(verified(dossier))}/{len(entries)} references verified; "
            f"{sum(bool(e.get('abstract')) for e in entries if isinstance(e, dict))} abstracts available; "
            f"{len(dossier.get('methods') or [])} methods, {len(dossier.get('inequalities') or [])} inequality "
            f"families" + (f"; reused from {dossier['reused_from']}" if dossier.get("reused_from") else ""))


def cited(dossier: dict | None, sources: list[str]) -> list[dict]:
    """Formulation.literature rows for the given dossier ids (unknown ids are skipped)."""
    rows = []
    for eid in sources:
        e = entry(dossier, eid)
        if e:
            rows.append({"id": e["id"], "title": e.get("title", ""), "year": e.get("year"),
                         "url": e.get("url") or (f"https://doi.org/{e['doi']}" if e.get("doi") else ""),
                         "doi": e.get("doi", ""), "status": e.get("status", "unverified"),
                         "relevance": e.get("contribution", "")})
    return rows


# --------------------------------------------------------------------------------- formatting


def label(dossier: dict | None, eid: str) -> str:
    e = entry(dossier, eid)
    if e is None:
        return f"{eid} (unknown id)"
    return f"{eid} {'verified' if e.get('status') == 'verified' else 'UNVERIFIED'}"


def _sources(dossier: dict, item: dict) -> str:
    srcs = [s for s in item.get("sources") or [] if isinstance(s, str)]
    if not srcs:
        return "(no source: model knowledge, UNVERIFIED)"
    text = "; ".join(label(dossier, s) for s in srcs)
    return f"(sources: {text})" if item.get("evidence") != "unverified" else f"(sources: {text}; UNVERIFIED claim)"


def _cite(e: dict) -> str:
    authors = list(e.get("authors") or [])
    names = ", ".join(authors[:3]) + (" et al" if len(authors) > 3 else "")
    where = "; ".join(x for x in (e.get("venue") or "", f"doi:{e['doi']}" if e.get("doi") else
                                  (e.get("url") or "")) if x)
    names = names.rstrip(".")
    return (f"{names + '. ' if names else ''}{e.get('title', '').strip()} ({e.get('year') or 'n.d.'})"
            + (f". {where}" if where else ""))


def _short(text, width: int) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= width else text[: width - 3].rstrip() + "..."


def entry_line(e: dict, *, abstract: int = 0, width: int = 2000) -> str:
    status = "verified" if e.get("status") == "verified" else "UNVERIFIED"
    line = f"- [{e['id']} {status}, {e.get('role') or 'related'}] {_cite(e)}"
    if e.get("contribution"):
        line += f"\n  Use: {_short(e['contribution'], width)} (basis: {e.get('basis') or 'model knowledge'})"
    if abstract and e.get("abstract"):
        text = " ".join(e["abstract"].split())
        line += f"\n  Abstract: {text[:abstract]}{'...' if len(text) > abstract else ''}"
    return line


def _items(dossier: dict, rows: list, fields: tuple[str, ...], width: int = 2000) -> list[str]:
    out = []
    for item in rows or []:
        if not isinstance(item, dict):
            continue
        head = _short(item.get(fields[0]) or "", width)
        rest = [f"{k}: {_short(item[k], width)}" for k in fields[1:] if item.get(k)]
        out.append(f"- {head}" + (" - " + "; ".join(rest) if rest else "") + " " + _sources(dossier, item))
    return out


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 40].rstrip() + "\n... (dossier section truncated)"


def _source_text(dossier: dict) -> str:
    source = dossier.get("source") or {}
    if source.get("status") == "found":
        e = entry(dossier, source.get("id") or "") or source
        return (f"Source paper ({source.get('id')}, verified via {source.get('how') or 'metadata'}): {_cite(e)}")
    return f"Source paper: {source.get('status') or 'not found'}" + (f" ({source['note']})" if source.get("note") else "")


def implementation_text(dossier: dict | None, *, full: bool = False) -> str:
    """Design ideas, never excerpts. Keep G references separate from the L citation namespace."""
    report = (dossier or {}).get("implementations") or {}
    if not report:
        return ""
    lines = []
    if full:
        lines.append("## Implementation review")
        lines.append(f"Status: {report.get('status')}")
        for key, row in report["sources"].items():
            line = f"#L{row['line']}" if row.get("line") else ""
            lines.append(f"- [{key} · {row['repository']} · {row['license']}]({row['url']}{line})")
    if report["findings"]:
        lines.append("Transfer hypotheses from source excerpts (G) and abstracts (L). Check assumptions, "
                     "derive independently. G ids are not paper citations. Do not copy source or add dependencies.")
    for row in report["findings"]:
        lines.append(f"- {row['id']} · {row['mechanism']} Adaptation: {row['adaptation']} "
                     f"Risk: {row['risk']} Test: {row['test']}")
    text = "\n".join(lines)
    return text if full else _clip(text, 1800)


def for_a1(dossier: dict) -> str:
    """Everything, compact: one line per item with the fields A1 needs to choose and cite methods (the
    implementation notes go to A2, the abstracts stay in dossier.md)."""
    from fora import research
    return _clip("\n\n".join([LEGEND, _source_text(dossier), implementation_text(dossier), research.guidance(dossier)[:2000]]
                            + _a1_parts(dossier, compact=True)), CHARS["a1"])


# Per part: the fields shown and their width; compact (A1's prompt) and full (dossier.md).
_COMPACT = {"variant": 320, "use": 200, "methods": (("name", "kind", "summary", "fit"), 240),
            "ideas": 180, "inequalities": (("family", "statement", "validity"), 200),
            "decompositions": (("name", "summary"), 220), "preprocessing": (("text",), 180),
            "bounds": (("text",), 180), "benchmarks": 400}
_FULL = {"variant": 4000, "use": 4000, "methods": (("name", "kind", "summary", "fit", "implementation_notes"), 4000),
         "ideas": 4000, "inequalities": (("family", "statement", "validity", "separation"), 4000),
         "decompositions": (("name", "summary", "fit"), 4000), "preprocessing": (("text",), 4000),
         "bounds": (("text",), 4000), "benchmarks": 4000}


def _a1_parts(dossier: dict, abstract: int = 0, compact: bool = False) -> list[str]:
    w = _COMPACT if compact else _FULL
    most = 6 if compact else None  # items per list in A1's prompt (the most promising come first)
    parts = []
    if dossier.get("variant_differences"):
        parts.append("Where the challenge differs from the published variant (follow the challenge):\n" + "\n".join(
            f"- {_short(d.get('text', d) if isinstance(d, dict) else d, w['variant'])}"
            + (f" (basis: {d.get('basis')})" if isinstance(d, dict) and d.get("basis") else "")
            for d in dossier["variant_differences"]))
    entries = dossier.get("entries") or []
    if entries:
        parts.append("Works (cite them by id):\n" + "\n".join(entry_line(e, abstract=abstract, width=w["use"])
                                                                for e in entries))
    methods = dossier.get("methods") or []
    if methods:
        fields, width = w["methods"]
        parts.append("Methods from the literature (most promising first):\n"
                     + "\n".join(_items(dossier, methods, fields, width)))
    ideas = dossier.get("ideas") or {}
    for key, title in (("construction", "Construction"), ("neighbourhoods", "Neighbourhoods and moves"),
                       ("repair", "Repair")):
        if ideas.get(key):
            parts.append(f"{title} ideas:\n" + "\n".join(_items(dossier, ideas[key], ("text",), w["ideas"])[:most]))
    for key, title in (("inequalities", "Valid inequality families"), ("decompositions", "Decompositions"),
                       ("preprocessing", "Preprocessing"), ("bounds", "Bounds")):
        if dossier.get(key):
            fields, width = w[key]
            parts.append(f"{title}:\n" + "\n".join(_items(dossier, dossier[key], fields, width)[:most]))
    bench = dossier.get("benchmarks") or {}
    if any(bench.get(k) for k in ("literature", "challenge", "implications")):
        parts.append("Benchmarks and instance sizes: " + " ".join(
            f"{k}: {_short(bench[k], w['benchmarks'])}" for k in ("literature", "challenge", "implications")
            if bench.get(k)))
    return parts


def _words(text: str) -> set[str]:
    stop = {"the", "and", "with", "for", "from", "plus", "full", "model", "method", "search", "based"}
    return {w[:-1] if len(w) > 4 and w.endswith("s") and not w.endswith("ss") else w
            for w in re.findall(r"[a-z0-9]+", str(text or "").lower()) if len(w) > 2 and w not in stop}


def for_a2(dossier: dict, method=None, *, top: int = 2) -> str:
    """Implementation notes for the method A2 builds: its cited entries and the `top` dossier methods closest
    to it (words of the name and plan in common, then shared sources other than the source paper, then the
    same kind)."""
    srcs = [s for s in (getattr(method, "sources", None) or []) if isinstance(s, str)]
    source_id = (dossier.get("source") or {}).get("id")
    words = _words(f"{getattr(method, 'name', '')} {getattr(method, 'plan', '')[:600]}")
    family = set(re.findall(r"[a-z0-9]+", (getattr(method, "family", "") or "").lower()))
    scored = []
    for k, m in enumerate(dossier.get("methods") or []):
        if not isinstance(m, dict):
            continue
        overlap = len(words & _words(m.get("name", "")))
        shared = len((set(m.get("sources") or []) & set(srcs)) - {source_id})
        kind = len(family & set(re.findall(r"[a-z0-9]+", str(m.get("kind", "")).lower())))
        if overlap or shared or kind:
            scored.append((overlap, shared, kind, -k, m))
    scored.sort(key=lambda s: s[:4], reverse=True)
    matched = [s[-1] for s in scored[:top]]
    lines = list(filter(None, [implementation_text(dossier)]))
    if srcs:
        lines.append("The method follows: " + "; ".join(
            f"{label(dossier, s)}: {_short(_cite(entry(dossier, s)), 160)}" for s in srcs if entry(dossier, s)))
    if matched:
        lines.append("Implementation notes from the literature (closest methods):\n" + "\n".join(_items(
            dossier, matched, ("name", "implementation_notes", "fit"), 900)))
    ideas = dossier.get("ideas") or {}
    construction = _items(dossier, ideas.get("construction") or [], ("text",), 400)[:3]
    if construction:
        lines.append("Construction ideas (for the feasibility-first phase):\n" + "\n".join(construction))
    repair = _items(dossier, ideas.get("repair") or [], ("text",), 400)[:3]
    if repair:
        lines.append("Repair of infeasible or partial solutions (when the construction fails):\n" + "\n".join(repair))
    if dossier.get("preprocessing"):
        lines.append("Preprocessing:\n" + "\n".join(_items(dossier, dossier["preprocessing"], ("text",), 400)[:3]))
    if not lines:
        return ""
    return _clip(LEGEND + "\n" + "\n".join(lines), CHARS["a2"])


def for_a3(dossier: dict) -> str:
    ideas = dossier.get("ideas") or {}
    lines = list(filter(None, [implementation_text(dossier)]))
    for key, title in (("construction", "Construction"), ("neighbourhoods", "Neighbourhoods and moves"),
                       ("repair", "Repair of infeasible or partial solutions")):
        if ideas.get(key):
            lines.append(f"{title}:\n" + "\n".join(_items(dossier, ideas[key], ("text",), 450)))
    strategies = [m for m in dossier.get("methods") or [] if isinstance(m, dict)
                  and any(k in str(m.get("kind", "")).lower() for k in ("heuristic", "search", "metaheuristic",
                                                                        "matheuristic", "construct"))]
    if strategies:
        lines.append("Search strategies:\n" + "\n".join(_items(dossier, strategies, ("name", "summary"), 400)))
    if not lines:
        return ""
    return _clip(LEGEND + "\n" + "\n".join(lines), CHARS["a3"])


def for_a4(dossier: dict) -> str:
    lines = list(filter(None, [implementation_text(dossier)]))
    for key, title, fields in (("inequalities", "Valid inequality families",
                                ("family", "statement", "validity", "separation")),
                               ("decompositions", "Decompositions and reformulations", ("name", "summary", "fit")),
                               ("preprocessing", "Preprocessing", ("text",)), ("bounds", "Bounds", ("text",))):
        if dossier.get(key):
            lines.append(f"{title}:\n" + "\n".join(_items(dossier, dossier[key], fields, 450)))
    if not lines:
        return ""
    return _clip(LEGEND + "\n" + "\n".join(lines), CHARS["a4"])


def section(run_dir: Path | str, consumer: str, **kw) -> str:
    """The prompt section for `consumer` ("a1" | "a2" | "a3" | "a4") from the run's dossier; "" when there is
    no dossier or nothing for that consumer. Never raises (the dossier is an aid)."""
    if consumer not in CHARS:
        return ""  # in particular a5: the checker stays independent
    try:
        dossier = load(run_dir)
        if not dossier:
            return ""
        render = {"a1": for_a1, "a2": for_a2, "a3": for_a3, "a4": for_a4}[consumer]
        from fora import research
        body = render(dossier, **kw)
        return body if consumer == "a1" else "\n".join(filter(None,(body, research.guidance(dossier, consumer)[:1800])))
    except Exception:  # noqa: BLE001 - never fail a prompt on the dossier
        return ""


def guidance(ctx, consumer: str, **kw) -> str:
    """Developer prompts get the research and the frozen experiments even if one source is absent."""
    from fora import experience

    if consumer not in ("a2", "a3", "a4"):
        return ""
    return "\n\n".join(filter(None, (section(ctx.run_dir, consumer, **kw),
                                     experience.brief(getattr(ctx, "experience", None), consumer=consumer))))


def markdown(dossier: dict) -> str:
    source = dossier.get("source") or {}
    head = [f"# Literature dossier: {dossier.get('problem', '')} - {dossier.get('name', '')}", "",
            f"Problem class: {dossier.get('problem_class') or 'n/a'}  ",
            f"Paper hint from the id: {dossier.get('paper_hint') or 'none'}  ",
            f"{_source_text(dossier)}  ", f"Summary: {summary(dossier)}", "", LEGEND]
    if source.get("status") != "found" and source.get("candidates"):
        head += ["", "Closest records checked for the source paper: " + "; ".join(source["candidates"][:3])]
    from fora import research
    full = "\n".join(head) + "\n\n" + "\n\n".join(_a1_parts(dossier, abstract=1200))
    if guidance := research.guidance(dossier):
        full += "\n\n## Journal coverage and proposed experiments\n\n" + guidance
    if dossier.get("implementations"):
        full += "\n\n" + implementation_text(dossier, full=True)
    warnings = dossier.get("warnings") or []
    if warnings:
        full += "\n\n## Warnings\n" + "\n".join(f"- {w}" for w in warnings)
    retrieval = dossier.get("retrieval") or {}
    services = retrieval.get("services") or {}
    if services:
        full += "\n\n## Retrieval\n" + "\n".join(
            f"- {name}: {s.get('requests', 0)} requests, {s.get('cache_hits', 0)} cached, {s.get('rate_limited', 0)} "
            f"rate-limited, {s.get('failures', 0)} failures" + (f"; skipped: {s['skipped']}" if s.get("skipped") else "")
            for name, s in services.items())
    return full + "\n"


def memory_record(dossier: dict) -> dict:
    """The research-memory record (kind "literature") for later problems."""
    source = dossier.get("source") or {}
    return {
        "summary": f"{dossier.get('name', '')}: literature dossier ({dossier.get('problem_class', '')})",
        "problem_class": dossier.get("problem_class", ""),
        "source": {k: source.get(k) for k in ("status", "title", "year", "doi")},
        "works": [{"id": e.get("id"), "title": e.get("title"), "year": e.get("year"), "doi": e.get("doi"),
                   "status": e.get("status"), "role": e.get("role")} for e in dossier.get("entries") or []],
        "methods": [{"name": m.get("name"), "kind": m.get("kind"), "fit": m.get("fit"), "sources": m.get("sources"),
                     "evidence": m.get("evidence")} for m in dossier.get("methods") or [] if isinstance(m, dict)],
        "inequalities": [i.get("family") for i in dossier.get("inequalities") or [] if isinstance(i, dict)],
        "variant_assumptions": [d.get("text", d) if isinstance(d, dict) else d
                                for d in dossier.get("variant_differences") or []],
        "evidence": "citations checked against Crossref/arXiv metadata (status per work); content from abstracts "
                    "and model knowledge, not full texts",
    }
