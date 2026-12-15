"""用现有任务 API、执行器与订阅记录步骤 4 指标。默认只跑内存替身。"""

import argparse
import asyncio
from collections import Counter
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
from secrets import token_hex
import signal
import sys
from urllib.parse import parse_qs
from uuid import UUID, uuid4

BACKEND = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(BACKEND), str(BACKEND / "app")]

MODEL = "qwen3.7-plus"
BASELINE = {"事件总数": 117, "历史字节数": 370504}
PROBE_AGENT = "step4-acceptance"


def now():
    return datetime.now(timezone.utc).isoformat()


def save(output, filename, value):
    output.mkdir(parents=True, exist_ok=True)
    (output / filename).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


async def subscribe(client, path, *, cursor=None, last_event_id=None, stop_at_section=False):
    params = {"after_seq": str(cursor)} if cursor is not None else {}
    headers = {"Last-Event-ID": str(last_event_id)} if last_event_id is not None else {}
    seen, heartbeats = [], 0
    async with client.stream("GET", path, params=params, headers=headers) as response:
        response.raise_for_status()
        frame = {}
        async for line in response.aiter_lines():
            if line:
                key, _, value = line.partition(":")
                frame[key] = value.lstrip(" ")
                continue
            if frame.get("event") == "heartbeat" or frame.get("") == "heartbeat":
                heartbeats += 1
            if "id" in frame:
                event = json.loads(frame["data"])
                if int(frame["id"]) != event["seq"]:
                    raise AssertionError("SSE 帧编号与事件账本序号不一致")
                seen.append({"收到时间": now(), "事件": event})
                if stop_at_section and event["event_type"] == "content_delta" and event["item_type"] == "section":
                    break
            frame = {}
    return seen, heartbeats


async def sample_reconnect(client, path, output):
    first, first_heartbeats = await subscribe(client, path, stop_at_section=True)
    save(output, "首次订阅.json", first)
    if not first:
        raise AssertionError("首次订阅未返回业务事件")
    cursor = first[-1]["事件"]["seq"]
    # 同时给一个更早的查询游标，验证 Last-Event-ID 在重新连接时生效。
    resumed, resumed_heartbeats = await subscribe(client, path, cursor=0, last_event_id=cursor)
    save(output, "断线续传.json", resumed)
    via_query, query_heartbeats = await subscribe(client, path, cursor=cursor)
    save(output, "查询游标续传.json", via_query)
    combined = first + resumed
    events = [sample["事件"] for sample in combined]
    assert events[-1]["event_type"] == "task_completed", events[-1]
    assert [event["seq"] for event in events] == list(range(1, len(events) + 1))
    assert [sample["事件"] for sample in resumed] == [sample["事件"] for sample in via_query]
    assert resumed, "首个章节增量之后没有可供续传的事件"
    return combined, {
        "断线位置": cursor, "续传条数": len(resumed), "首次订阅心跳": first_heartbeats,
        "续传心跳": resumed_heartbeats, "查询游标续传心跳": query_heartbeats,
    }


def summarize(samples, sizes, reconnect, *, model):
    events = [sample["事件"] for sample in samples]
    counts = Counter(event["event_type"] for event in events)
    objects = Counter(f"{event['item_type']} / {event['event_type']}" for event in events)
    writing = next(sample for sample in samples
                   if sample["事件"]["event_type"] == "content_delta" and sample["事件"]["item_type"] == "section")
    event = writing["事件"]
    created = datetime.fromisoformat(event["created_at"])
    received = datetime.fromisoformat(writing["收到时间"])
    return {
        "模型": model, "事件总数": len(events), "逐段事件数": counts["content_delta"], "按类型计数": counts, "按对象和类型计数": objects,
        "事件表统计": sizes, "历史基线": BASELINE, "续传": reconnect,
        "首个章节增量": {"序号": event["seq"], "事件时间": event["created_at"],
                          "时间来源": "数据库事件行 created_at" if sizes else "内存记录器",
                          "订阅到达时间": writing["收到时间"],
                          "事件时间至订阅毫秒": (received - created).total_seconds() * 1000},
    }


async def offline(output):
    import httpx
    from fastapi import FastAPI, Request
    from fastapi.responses import StreamingResponse
    from langgraph.checkpoint.memory import InMemorySaver
    from service.deep_research_v2.agents.architect import ChiefArchitect
    from service.deep_research_v2.agents.writer import LeadWriter
    from service.deep_research_v2.checkpoint_events import committed_stream
    from service.deep_research_v2.graph import build_graph, graph_config, pack_state
    from service.deep_research_v2.delivery import build_complete_event, checkpoint_id_of
    from service.deep_research_v2.outline_evidence import extract_source
    from service.deep_research_v2.state import create_initial_state
    from service.research_events import ResearchEventRecorder, task_event
    from service.任务事件订阅 import event_stream, parse_start
    from service import 任务事件订阅 as subscription
    from service.web_document import index_document
    from unittest.mock import patch
    from types import SimpleNamespace

    app = FastAPI()
    task_id, session_id = "验收任务", "验收会话"
    architect = ChiefArchitect("fixture", "https://offline.invalid", MODEL)
    writer = LeadWriter("fixture", "https://offline.invalid", MODEL)
    outline = [{"id": f"sec_{i}", "title": f"章节 {i}", "description": f"研究项目 {i}"}
               for i in range(1, 4)]
    url, body = "https://example.com/report", "甲公司2025年营业收入十亿元。"
    source = {"id": "source_fixture", "url": url, "title": "年度报告", "content": body,
              "read_status": "success", **index_document(body, url)}

    async def stream(value, callback):
        raw = json.dumps(value, ensure_ascii=True)
        for start in range(0, len(raw), 11):
            await callback(raw[start:start + 11])
        return raw

    async def plan(**kwargs):
        return await stream({"outline": outline, "research_contract": {}}, kwargs["on_delta"])

    async def write(**kwargs):
        if "主编" in kwargs["system_prompt"]:
            value = {"executive_summary": "甲公司收入十亿元", "conclusions": [{"text": "以年度报告为准"}],
                     "outlook": "后续跟踪下一年度", "claims": []}
        else:
            value = {"content": f"甲公司2025年营业收入十亿元。[年度报告]({url})", "claims": []}
        return await stream(value, kwargs["on_delta"])

    class Scout:
        name = "DeepScout"

        def _output_limit(self):
            return 500

        async def call_llm(self, system, prompt, **kwargs):
            return await stream({"facts": [{"content": body, "sentence_ids": ["s000001"],
                "related_sections": [section["id"] for section in outline]}]}, kwargs["on_delta"])

        async def process(self, state):
            document = dict(source)
            state["raw_sources"] = [document]
            await extract_source(self, state, document)
            return state

    async def unchanged(state):
        return state

    async def stage(action, state, phase):
        return await action(state)

    architect.call_llm, writer.call_llm = plan, write
    graph_saver = InMemorySaver()
    cfg = graph_config(task_id)
    graph = build_graph({"architect": architect, "scout": Scout(), "writer": writer,
                         "data_analyst": SimpleNamespace(process=unchanged), "critic": SimpleNamespace(process=unchanged)},
                        graph_saver, task_id=task_id, user_id="验收用户", session_id=session_id, execute_stage=stage)
    recorder = ResearchEventRecorder(session_id=session_id, task_id=task_id, persist=False)
    state = create_initial_state("比较公司营业收入", session_id, [], critic_enabled=False)
    state["citation_verification_config"] = {"report_claims": False}
    source_stream = graph.astream(pack_state(state), cfg, stream_mode="custom", durability="sync")
    try:
        with patch("service.qwen_token_counter.get_qwen_token_counter",
                   lambda: SimpleNamespace(count_messages=lambda messages: 300)):
            started = recorder.record(task_event(task_id, 1, "item_started", query=state["query"]))
            events = [started.to_wire()]
            events.extend([row.to_wire() async for row in committed_stream(source_stream, recorder, graph_saver,
                                                                           after_seq=started.seq)])
        snapshot = await graph.aget_state(cfg)
        assert snapshot.values["research"]["final_report"]
        events.append(recorder.record(build_complete_event(
            snapshot.values["research"], task_id=task_id, checkpoint_id=checkpoint_id_of(snapshot), attempt=1,
        )).to_wire())
    finally:
        await architect.client.close()
        await writer.client.close()

    def read_batch(uid, sid, tid, cursor, limit):
        return {"status": "completed", "events": events[cursor:cursor + limit]}

    @app.get("/stream")
    async def stream(request: Request, after_seq: str | None = None):
        start = parse_start(request.headers.get("last-event-id"), after_seq, len(events))
        return StreamingResponse(event_stream("用户", "会话", "任务", start, request.is_disconnected,
                  config={"TASK_STREAM_BATCH_SIZE": 3, "TASK_STREAM_POLL_SECONDS": 0.01,
                          "TASK_STREAM_HEARTBEAT_SECONDS": 1}), media_type="text/event-stream")

    with patch.object(subscription, "read_batch", read_batch):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://offline") as client:
            samples, reconnect = await sample_reconnect(client, "/stream", output)
    assert len(samples) == len(events) and len(samples) > 3
    save(output, "验收指标.json", summarize(samples, {}, reconnect, model="内存替身"))


def database_sizes(task_id):
    from core.database import SessionLocal
    from sqlalchemy import text

    with SessionLocal() as db:
        row = db.execute(text("""
            SELECT count(*) AS events, coalesce(sum(pg_column_size(e)), 0) AS row_bytes,
                   coalesce(sum(octet_length(e.payload::text)), 0) AS payload_bytes,
                   pg_total_relation_size('task_events') AS relation_bytes
            FROM task_events e WHERE task_id=:task_id
        """), {"task_id": UUID(task_id)}).mappings().one()
        ids = db.execute(text(
            "SELECT seq FROM task_events WHERE task_id=:task_id ORDER BY seq"
        ), {"task_id": UUID(task_id)}).scalars().all()
    return dict(row), ids


class BrowserStreamLog:
    def __init__(self, app, output):
        self.app, self.output = app, output

    async def __call__(self, scope, receive, send):
        headers = dict(scope.get("headers", []))
        if (scope["type"] != "http" or not scope["path"].endswith("/stream")
                or headers.get(b"user-agent") == PROBE_AGENT.encode()):
            await self.app(scope, receive, send)
            return
        row = {"时间": now(), "路径": scope["path"], "查询": scope["query_string"].decode("ascii"),
               "Last-Event-ID": headers.get(b"last-event-id", b"").decode("ascii"), "序号": []}

        async def capture(message):
            if message["type"] == "http.response.body":
                row["序号"].extend(int(seq) for seq in re.findall(rb"(?m)^id: (\d+)$", message.get("body", b"")))
            elif message["type"] == "http.response.start":
                row["HTTP状态"] = message["status"]
            await send(message)

        try:
            await self.app(scope, receive, capture)
        finally:
            with (self.output / "页面订阅.jsonl").open("a", encoding="utf-8") as fp:
                fp.write(json.dumps(row, ensure_ascii=False) + "\n")


async def real_run(args, output, checkpoint_url):
    import httpx
    import uvicorn
    from fastapi import Depends, FastAPI
    from fastapi.responses import FileResponse
    from fastapi.staticfiles import StaticFiles
    from core.cookie_auth import AUTH_COOKIE_NAME, configure_browser_security
    from core.database import SessionLocal
    from core.security import create_access_token, get_password_hash
    from models import ChatSession, Task, User
    from sqlalchemy import select
    from router.auth_router import get_current_user_required, router as auth_router
    from router.session_router import router as session_router
    from router.任务路由 import router as task_router
    from service.deep_research_v2.checkpointer import checkpointer_lifespan
    from service.任务执行器 import TaskExecutor

    uid, sid = uuid4(), uuid4()
    username = f"step4-{uid.hex[:8]}"
    password = os.getenv("RESEARCH_ACCEPTANCE_BROWSER_PASSWORD") or token_hex(24)
    with SessionLocal.begin() as db:
        db.add(User(id=uid, username=username, email=f"{uid}@example.com", hashed_password=get_password_hash(password)))
        db.flush()
        db.add(ChatSession(id=sid, user_id=uid, title="步骤 4 流式验收"))

    api = FastAPI()
    configure_browser_security(api)
    api.add_middleware(BrowserStreamLog, output=output)
    api.include_router(auth_router)
    api.include_router(session_router, dependencies=[Depends(get_current_user_required)])
    api.include_router(task_router, dependencies=[Depends(get_current_user_required)])

    @asynccontextmanager
    async def lifespan(app):
        async with checkpointer_lifespan(api, checkpoint_url) as saver:
            executor = TaskExecutor(saver)
            await executor.start()
            try:
                yield
            finally:
                await executor.stop()

    app = FastAPI(lifespan=lifespan)
    app.mount("/api", api)
    if args.页面:
        app.mount("/assets", StaticFiles(directory=args.页面 / "assets"), name="assets")

        @app.get("/{path:path}")
        async def page(path: str):
            return FileResponse(args.页面 / "index.html")

    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=args.端口, log_level="warning"))
    running = asyncio.create_task(server.serve())
    try:
        while not server.started:
            if running.done():
                await running
                raise RuntimeError("验收 HTTP 服务未启动")
            await asyncio.sleep(0.03)
        port = server.servers[0].sockets[0].getsockname()[1]
        base = f"http://localhost:{port}"
        access = create_access_token({"sub": str(uid), "token_version": 0})
        headers = {"Cookie": f"{AUTH_COOKIE_NAME}={access}", "Origin": base, "User-Agent": PROBE_AGENT}
        async with httpx.AsyncClient(base_url=base, headers=headers, timeout=args.超时, trust_env=False) as client:
            if args.页面:
                print(f"用户名 {username}。使用 RESEARCH_ACCEPTANCE_BROWSER_PASSWORD 登录。"
                      f"打开 {base}/chat/{sid}，打开深度研究并提交下列问题，运行中刷新一次。\n{args.问题}",
                      flush=True)

                def browser_task():
                    with SessionLocal() as db:
                        return db.scalar(select(Task.id).where(Task.session_id == sid, Task.task_type == "research")
                                         .order_by(Task.created_at).limit(1))

                async with asyncio.timeout(args.超时):
                    while (task_id := await asyncio.to_thread(browser_task)) is None:
                        await asyncio.sleep(0.2)
                task_id = str(task_id)
                submitted = {"task_id": task_id, "入口": "现有研究页面"}
            else:
                payload = {"query": args.问题, "allowed_domains": args.限定网站}
                response = await client.post(f"/api/sessions/{sid}/tasks",
                        json={"task_type": "research", "turn_id": str(uuid4()), "input": payload})
                response.raise_for_status()
                submitted = response.json()
                if submitted.get("kind") != "task":
                    save(output, "任务提交.json", submitted)
                    raise RuntimeError("本次问题返回澄清，未创建研究任务")
                task_id = submitted["task_id"]
            save(output, "任务提交.json", submitted)
            async with asyncio.timeout(args.超时):
                samples, reconnect = await sample_reconnect(client, f"/api/sessions/{sid}/tasks/{task_id}/stream", output)
            sizes, ids = await asyncio.to_thread(database_sizes, task_id)
            assert [sample["事件"]["seq"] for sample in samples] == ids
            result = summarize(samples, sizes, reconnect, model=MODEL)
            save(output, "验收指标.json", result)
            if args.页面 and args.保留页面秒数 > 0:
                print(f"研究已完成，页面再保留 {args.保留页面秒数:g} 秒用于历史补发验收。", flush=True)
                await asyncio.sleep(args.保留页面秒数)
    finally:
        server.should_exit = True
        await running
    if args.页面:
        log = output / "页面订阅.jsonl"
        connections = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []
        connections = [row for row in connections if row["路径"].endswith(f"/{task_id}/stream")]
        for row in connections:
            after = row["Last-Event-ID"] or parse_qs(row["查询"]).get("after_seq", ["0"])[0]
            seqs = row["序号"]
            row["序号连续"] = row["HTTP状态"] == 200 and seqs == list(range(int(after) + 1, int(after) + 1 + len(seqs)))
        save(output, "页面续传统计.json", {"订阅连接数": len(connections), "连接记录": connections})
        assert len(connections) >= 2 and all(row["序号连续"] for row in connections), "缺少两次连续的页面订阅"


def parser():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--输出目录", required=True, type=Path)
    args.add_argument("--真实模型", action="store_true", help=f"显式启用真实研究，模型 {MODEL}")
    args.add_argument("--管理连接环境变量", default="STAGE2_POSTGRES_ADMIN_URL")
    args.add_argument("--问题", default="根据国家统计局公开数据，比较中国2023年和2024年年末人口总量、人口结构和出生人口变化，并说明统计口径。")
    args.add_argument("--限定网站", action="append", default=[])
    args.add_argument("--超时", type=float, default=7200)
    args.add_argument("--端口", type=int, default=0)
    args.add_argument("--保留页面秒数", type=float, default=0, help="研究完成后保留页面和临时库的时长")
    args.add_argument("--页面", type=Path, help="现有前端的构建目录，供本次研究中途刷新")
    args.add_argument("--临时库子进程", action="store_true", help=argparse.SUPPRESS)
    return args


def main():
    cli = parser()
    args = cli.parse_args()
    if not args.真实模型:
        if args.临时库子进程 or args.页面:
            cli.error("浏览器和临时库子进程仅用于显式真实研究")
        asyncio.run(offline(args.输出目录))
        return 0
    if args.页面 and (not (args.页面 / "index.html").is_file()
                     or not (args.页面 / "assets").is_dir()
                     or not os.getenv("RESEARCH_ACCEPTANCE_BROWSER_PASSWORD")):
        cli.error("页面模式需要已构建的前端目录和 RESEARCH_ACCEPTANCE_BROWSER_PASSWORD")
    if not args.临时库子进程:
        from eval.scripts.验收临时库 import run_in_temporary_database
        previous = signal.signal(signal.SIGTERM, lambda *_: signal.raise_signal(signal.SIGINT))
        try:
            return run_in_temporary_database(
                os.getenv(args.管理连接环境变量, ""), args.输出目录,
                [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--临时库子进程"],
            ).returncode
        finally:
            signal.signal(signal.SIGTERM, previous)
    from dotenv import load_dotenv
    from eval.runtime.数据库护栏 import 验收库前缀, validate_database_target, validate_sqlalchemy_target
    target = validate_sqlalchemy_target(os.environ["DATABASE_URL"], source="步骤4验收启动")
    name = target.database or ""
    if not re.fullmatch(re.escape(验收库前缀) + r"[0-9a-f]{16}", name):
        cli.error("真实研究只允许工具创建的随机验收库")
    if os.environ["POSTGRES_DB"] != name or os.environ["PGDATABASE"] != name:
        cli.error("业务库和直连库必须与本次验收库一致")
    output = Path(os.environ["RESEARCH_ACCEPTANCE_OUTPUT_DIR"])
    load_dotenv(BACKEND / ".env", override=False)
    os.environ.update({key: MODEL for key in (
        "OPENAI_MODEL", "LLM_MODEL_ARCHITECT", "LLM_MODEL_SCOUT", "LLM_MODEL_DATA_ANALYST",
        "LLM_MODEL_WRITER", "LLM_MODEL_CRITIC", "LLM_MODEL_WIZARD", "LLM_MODEL_SUMMARY",
        "RESEARCH_EVIDENCE_MODEL", "SESSION_TASK_MODEL", "LLM_FALLBACK_MODEL")})
    os.environ.update(
        JWT_SECRET_KEY=token_hex(32), LANGFUSE_ENABLED="0", SHORT_TERM_MEMORY_ENABLED="false",
        REDIS_HOST="127.0.0.1", REDIS_PORT="1", WEB_READER_CACHE_DIR=str(output / "网页读取缓存"),
    )
    if args.限定网站:
        os.environ["RESEARCH_ALLOWED_DOMAINS"] = ",".join(args.限定网站)
    from core.database import engine
    from service.deep_research_v2.checkpointer import checkpoint_database_url
    orm = validate_sqlalchemy_target(engine.url, source="步骤4验收 ORM")
    checkpoint_url = checkpoint_database_url()
    checkpoint = validate_database_target(checkpoint_url, source="步骤4验收检查点")
    orm_identity = (orm.host, orm.port, orm.username, orm.password or "", orm.database)
    target_identity = (target.host, target.port, target.username, target.password or "", name)
    if orm_identity != target_identity or checkpoint.get("dbname") != name:
        cli.error("ORM、检查点和迁移目标必须一致")
    asyncio.run(real_run(args, output, checkpoint_url))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
