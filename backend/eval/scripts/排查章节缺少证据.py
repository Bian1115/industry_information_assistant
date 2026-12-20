"""只读复核既有运行；保存逐章搜索、读取、抽取和写作入口的可追溯证据。"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import shutil
from collections import Counter
from datetime import datetime
from typing import Any, List
from zoneinfo import ZoneInfo
import zipfile


ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "backend/eval/data/中文验证集60分交付验证-20261116-225728"
OUT = ROOT / "backend/eval/data/章节缺少证据排查-20261116"
TARGETS = {10: "sec_3", 38: "sec_4", 13: "sec_2"}


def read(path):
    return json.loads(path.read_text())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def functions_from_source(source, filename, names, namespace):
    tree = ast.parse(source)
    nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in names]
    assert len(nodes) == len(names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), filename, "exec"), namespace)
    return namespace


def main():
    OUT.mkdir(exist_ok=True)
    now = datetime.now(ZoneInfo("Asia/Singapore")).isoformat()
    observations = {}
    trace_bytes = (RUN / "完整过程埋点.jsonl").read_bytes()
    for lineno, line in enumerate(trace_bytes.splitlines(), 1):
        try:
            row = json.loads(line)
        except ValueError:
            continue  # 采集器仍在运行；不读取其尚未写完的行。
        if not any((row.get("session_id") or "").endswith(f"_{n}") for n in TARGETS):
            continue
        record = observations.setdefault(row["observation_id"], {"trace_lines": []})
        record["trace_lines"].append(lineno)
        record.update(row)
    # 历史诊断使用该次运行冻结的实现，生产删除函数后仍可复核当时行为。
    scout_name = "backend/app/service/deep_research_v2/agents/scout.py"
    with zipfile.ZipFile(RUN / "运行源码快照.zip") as archive:
        namespace = functions_from_source(archive.read(scout_name).decode(), scout_name,
            {"expand_search_queries"}, {"re": re, "Any": Any, "List": List})
    web_path = ROOT / "backend/app/service/web_document.py"
    spec = importlib.util.spec_from_file_location("diagnostic_web_document", web_path)
    web = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(web)
    code_checks = []
    with zipfile.ZipFile(RUN / "运行源码快照.zip") as archive:
        for filename in archive.namelist():
            if filename.endswith(("agents/scout.py", "agents/writer.py", "outline_evidence.py", "writer_claims.py", "graph.py", "quality_pipeline.py", "web_document.py", "web_reader_service.py")):
                current = ROOT / filename
                code_checks.append({"path": filename, "snapshot_sha256": sha(archive.read(filename)),
                    "current_sha256": sha(current.read_bytes()), "equal": current.read_bytes() == archive.read(filename)})
    results = []
    for n, blocked in TARGETS.items():
        directory = RUN / f"题目{n}"
        saved = OUT / f"题目{n}"
        saved.mkdir(exist_ok=True)
        for name in ["最终检查点.json", "运行结果.json", "研究事件.jsonl"]:
            shutil.copyfile(directory / name, saved / name)
        state = read(saved / "最终检查点.json")["channel_values"]["research"]
        events = [json.loads(line) for line in (saved / "研究事件.jsonl").read_text().splitlines()]
        obs = [o for o in observations.values() if o.get("session_id", "").endswith(f"_{n}")]
        searches = [o for o in obs if o.get("name") == "Bocha.search"]
        http = [o for o in obs if o.get("name") == "Bocha.http"]
        extracts = []
        for o in obs:
            messages = o.get("input")
            if o.get("name") != "DeepScout" or not isinstance(messages, list):
                continue
            if not messages or "你负责从网页原文抽取用于研究大纲的证据" not in messages[0].get("content", ""):
                continue
            packet = json.loads(messages[-1]["content"])
            extracts.append((o, packet))
        source_rows = []
        for source in state["raw_sources"]:
            locator = source["snapshot_locator"]
            path = Path.home() / ".local/share/industry_information_assistant/研究原文档案" / sha(locator["owner"].encode())[:32] / sha(locator["session_id"].encode())[:32] / (locator["document_id"] + "-" + locator["sha256"] + ".json")
            data = path.read_bytes()
            assert sha(data) == locator["sha256"]
            saved_source = saved / ("原文-" + locator["document_id"] + ".json")
            saved_source.write_bytes(data)
            full = json.loads(data)["source"]
            sentences = [{"id": s["id"], "text": s["text"]} for s in web.sentence_records(full)]
            matching = [(o, p) for o, p in extracts if p["sentences"] == sentences]
            assert len(matching) == 1, (n, source["document_id"], len(matching))
            extraction, packet = matching[0]
            parsed = json.loads(extraction["output"])
            facts = [f for f in state["facts"] if f["document_id"] == source["document_id"]]
            trace_path = saved / ("抽取调用-" + source["document_id"] + ".json")
            dump(trace_path, extraction)
            source_rows.append({"document_id": source["document_id"], "url": source["url"], "title": source["title"],
                "source_sections": source["related_sections"], "body_chars": len(full["content"]),
                "body_quality": source["body_quality"], "read_status": source["read_status"],
                "extraction_status": source["extraction_status"], "proposed": len(parsed["facts"]),
                "accepted": len(facts), "fact_section_counts": dict(Counter(s for f in facts for s in f["related_sections"])),
                "snapshot_path": str(saved_source.relative_to(ROOT)), "original_snapshot": str(path),
                "snapshot_sha256": sha(data), "extraction_observation_id": extraction["observation_id"],
                "trace_lines": extraction["trace_lines"], "complete_numbered_body_in_input": True,
                "extraction_path": str(trace_path.relative_to(ROOT)),
                "body_quality_replay": web.assess_body(full["content"], full["title"])[1]})
        sections = []
        for section in state["outline"]:
            sid = section["id"]
            initial = namespace["expand_search_queries"](section["search_queries"], limit=2)
            replacement = f"{section['title']} 官方 原始报告 数据 PDF"
            calls = [o for o in searches if o["input"]["query"] in initial + [replacement]]
            urls = set()
            for call in calls:
                urls.update(x["url"] for x in call["output"])
            attempts = [a for a in state["web_reader_attempts"] if a["section_id"] == sid]
            latest = {a["url"]: a for a in attempts}
            sources = [r for r in source_rows if sid in r["source_sections"]]
            facts = [f for f in state["facts"] if sid in f["related_sections"]]
            sections.append({"id": sid, "title": section["title"], "description": section["description"],
                "planned_queries": section["search_queries"], "actual_initial_queries": initial,
                "actual_search_calls": [{"query": o["input"]["query"], "returned": len(o["output"]),
                    "observation_id": o["observation_id"], "trace_lines": o["trace_lines"], "results": o["output"]} for o in calls],
                "search_unique_urls": len(urls), "read_attempts": len(attempts), "read_unique_urls": len(latest),
                "read_failure_categories": dict(Counter(a.get("failure_category") or "none" for a in latest.values())),
                "admitted_sources": len(sources), "zero_fact_sources": sum(r["accepted"] == 0 for r in sources),
                "bound_facts": len(facts), "fact_ids": [f["id"] for f in facts],
                "blocked_section": sid == blocked})
        dump(saved / "搜索与读取原始调用.json", [o for o in obs if o.get("name") in {"Bocha.search", "Bocha.http", "WebReader.read_many"}])
        metrics = state["evidence_extraction_metrics"]
        results.append({"question_id": n, "query": state["query"], "blocked_section_id": blocked,
            "error": read(saved / "运行结果.json")["_meta"]["error"],
            "source_counts": len(source_rows), "fact_counts": len(state["facts"]),
            "web_reader_stats": state["web_reader_stats"], "search_budget": state["search_budget"],
            "http_status_counts": dict(Counter(o["output"]["http_status"] for o in http)),
            "extraction_batches": len(metrics), "zero_batches": sum(m["proposed"] == 0 for m in metrics),
            "extraction_status_counts": dict(Counter(m["status"] for m in metrics)),
            "rejected_proposals": sum(len(m["rejected"]) for m in metrics),
            "total_proposed": sum(m["proposed"] for m in metrics),
            "evidence_coverage": {k: v for k, v in state["evidence_coverage"].items() if k != "web_reader"},
            "drafted_sections_from_events": [e.get("data") for e in events if e["type"] == "section_content"],
            "sections": sections, "sources": source_rows,
            "checkpoint_sha256": sha((saved / "最终检查点.json").read_bytes())})
    run_snapshot = []
    for path in RUN.glob("题目*/运行结果.json"):
        result = read(path)
        run_snapshot.append({"id": result["id"], "meta": result["_meta"], "article_chars": len(result.get("article", ""))})
    summary = {"analysis_time": now, "scope": "截图中的三道缺证据失败题；只读历史轨迹和原文，未调用搜索或模型，未修改生产实现",
        "run_directory": str(RUN.relative_to(ROOT)), "trace_prefix_bytes": len(trace_bytes),
        "trace_prefix_sha256": sha(trace_bytes), "source_code_checks": code_checks,
        "totals": {"questions": len(results), "search_calls": sum(r["search_budget"]["used"] for r in results),
            "sources": sum(r["source_counts"] for r in results), "facts": sum(r["fact_counts"] for r in results),
            "extraction_batches": sum(r["extraction_batches"] for r in results),
            "zero_batches": sum(r["zero_batches"] for r in results),
            "rejected_proposals": sum(r["rejected_proposals"] for r in results)},
        "questions": results, "run_results_at_capture": run_snapshot}
    dump(OUT / "逐题链路诊断.json", summary)
    shutil.copyfile(Path(__file__), OUT / "诊断脚本快照.py")
    print(json.dumps({"output": str(OUT), "totals": summary["totals"], "source_code_matches": all(c["equal"] for c in code_checks),
        "sections": {r["question_id"]: [{k: s[k] for k in ["id", "search_unique_urls", "read_unique_urls", "admitted_sources", "zero_fact_sources", "bound_facts"]} for s in r["sections"]] for r in results}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
