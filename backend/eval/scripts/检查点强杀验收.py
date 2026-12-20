"""隔离 PostgreSQL 中的检查点强杀验收。默认使用确定性模型、搜索和网页替身。"""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter, defaultdict
from contextlib import ExitStack, aclosing
from contextvars import ContextVar
from dataclasses import dataclass, replace
from datetime import datetime
from functools import wraps
from hashlib import sha256
import json
import logging
import os
from pathlib import Path
import re
import signal
from statistics import median
import subprocess
import sys
from time import monotonic, sleep
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import quote
from uuid import UUID, uuid4

BACKEND = Path(__file__).resolve().parents[2]
ROOT = BACKEND.parent
sys.path[:0] = [str(BACKEND / "app"), str(BACKEND)]

CASES = (*[f"K{i}" for i in range(1, 11)], "K6m")
NODES = ("plan", "research", "analyze", "write", "review", "re_research", "revise", "edit", "supplement")
ROLES = ("architect", "scout", "data_analyst", "writer", "critic", "wizard")
QUESTION = "梳理中国工商业储能行业近三年的需求与商业模式，比较峰谷套利和需求响应，并说明主要风险及公开数据的局限。"
FAKE = "验收替身"
MANUAL = "验收人工确认工具"
CHAPTER_SYSTEM = "你是顶级的行业研究分析师"
TERMINAL = {"completed", "failed", "cancelled"}
CHILD = "检查点验收子进程"
_EXPORT_SECRETS = ()


class AcceptanceError(RuntimeError):
    """工具自身产生的、可安全写入结果文件的错误。"""


def require(condition, message):
    if not condition:
        raise AcceptanceError(message)


def error_summary(exc):
    value = {"类型": type(exc).__name__}
    if isinstance(exc, AcceptanceError):
        value["说明"] = str(exc)
    return value


def write_json(directory, name, value):
    target = directory / name
    temp = directory / f"{name}.暂存"

    def redact(item):
        if isinstance(item, dict):
            return {key: redact(field) for key, field in item.items()}
        if isinstance(item, (list, tuple)):
            return [redact(field) for field in item]
        if isinstance(item, str):
            item = re.sub(r"(postgres(?:ql)?(?:\+\w+)?://[^\s:/]+:)[^\s@]+@", r"\1[已隐藏]@", item)
            for secret in _EXPORT_SECRETS:
                if len(secret) > 3 or item == secret:
                    item = item.replace(secret, "[已隐藏]")
        return item

    data = json.dumps(redact(value), ensure_ascii=False, indent=2, default=str)
    temp.write_text(data + "\n", encoding="utf-8")
    temp.replace(target)


def append_trace(directory, row):
    # 每次用一条追加写记录请求，子进程被 SIGKILL 时 Python 无待刷新的日志缓存。
    data = (json.dumps({"时刻": monotonic(), **row}, ensure_ascii=False) + "\n").encode()
    fd = os.open(directory / "请求与注入轨迹.jsonl", os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    try:
        if os.write(fd, data) != len(data):
            raise AcceptanceError("轨迹文件出现短写")
    finally:
        os.close(fd)


def read_trace(directory):
    path = directory / "请求与注入轨迹.jsonl"
    return [json.loads(row) for row in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


@dataclass(frozen=True)
class Point:
    code: str
    stage: str
    occurrence: int


class Injection:
    def __init__(self, point, trace, kill=None):
        self.point = point
        self.trace = trace
        self.kill = kill if kill is not None else self.kill_self
        self.count = 0
        self.seen = set()
        self.fired = False

    @staticmethod
    def kill_self():
        os.kill(os.getpid(), signal.SIGKILL)

    def select(self, code, stage, identity):
        if self.fired or self.point is None or (code, stage) != (self.point.code, self.point.stage):
            return False
        if identity in self.seen:
            return False
        self.seen.add(identity)
        self.count += 1
        return self.count == self.point.occurrence

    def fire(self, code, stage, **details):
        self.fired = True
        self.trace({"类型": "强杀", "注入点": code, "阶段": stage, "次数": self.count, **details})
        self.kill()

    def reach(self, code, stage, *, identity, **details):
        if self.select(code, stage, identity):
            self.fire(code, stage, **details)


def mode_settings(mode):
    if mode == "真实":
        return {"LLM_MODEL_WRITER": "gpt-6.2-sol", "RESEARCH_GPT_REASONING_WRITER": "xhigh"}
    tokenizer = BACKEND / ".cache/qwen-tokenizer"
    return {
        **{f"LLM_MODEL_{role.upper()}": FAKE for role in (*ROLES, "summary")},
        "OPENAI_MODEL": FAKE, "RESEARCH_EVIDENCE_MODEL": FAKE, "SESSION_TASK_MODEL": FAKE,
        "LLM_FALLBACK_MODEL": FAKE,
        "RESEARCH_SEARCH_PROVIDER": "bocha", "RESEARCH_ALLOWED_DOMAINS": "",
        "RESEARCH_MAX_TOTAL_SEARCHES": "0", "HF_HUB_OFFLINE": "1",
        **({"QWEN_TOKENIZER_MODEL": str(tokenizer)} if tokenizer.is_dir() else {}),
        "SEMANTIC_CONTEXT_ENABLED": "false",
        "DEEPSEEK_API_KEY": "acceptance-stub", "DEEPSEEK_BASE_URL": "https://example.invalid/v1",
        "BOCHA_API_KEY": "acceptance-stub",
    }


def model_names():
    from config.llm_config import get_config, get_summary_model
    from service.llm_client import default_fallback_model
    roles = get_config().agents
    return {**{name: getattr(roles, name).model for name in ROLES},
            "summary": get_summary_model(),
            "evidence": os.getenv("RESEARCH_EVIDENCE_MODEL", "qwen3.7-plus"),
            "session_task": os.getenv("SESSION_TASK_MODEL", os.getenv("OPENAI_MODEL", "qwen3-max")),
            "fallback": default_fallback_model()}


def guarded_target(url, *, admin=False):
    from eval.runtime.数据库护栏 import validate_sqlalchemy_target
    target = validate_sqlalchemy_target(url, source="检查点强杀验收")
    name = target.database or ""
    require(target.get_backend_name() == "postgresql"
            and (name == "postgres" if admin else re.fullmatch(r"industry_assistant_评测_[0-9]{14}", name)),
            "仅允许 postgres 管理库和本轮创建的评测库")
    return target


def database_url(values, name):
    from sqlalchemy import URL
    require(all(values.get(key) for key in ("POSTGRES_HOST", "POSTGRES_USER", "POSTGRES_PASSWORD")),
            "backend/.env 需要明确提供 PostgreSQL 主机、账号和密码")
    return URL.create("postgresql", username=values["POSTGRES_USER"], password=values["POSTGRES_PASSWORD"],
                      host=values["POSTGRES_HOST"], port=int(values.get("POSTGRES_PORT") or 5432), database=name)


def configure_child_database(target):
    guarded_target(target)
    os.environ.update(POSTGRES_DB=target.database, POSTGRES_HOST=target.host, POSTGRES_PORT=str(target.port),
                      POSTGRES_USER=target.username, POSTGRES_PASSWORD=target.password,
                      RESEARCH_CHECKPOINT_DATABASE_URL=target.render_as_string(hide_password=False))


def bind_database(target):
    from sqlalchemy import create_engine
    # 业务模块导入时按环境构造默认 URL。先为模块构造时的用户和密码转义，
    # 再让所有业务 Session 绑定到经过护栏的 URL。检查点连接仍从原始环境取值。
    with patch.dict(os.environ, {"POSTGRES_USER": quote(target.username, safe=""),
                                 "POSTGRES_PASSWORD": quote(target.password, safe="")}):
        from core import database
    database.engine.dispose()
    database.engine = create_engine(guarded_target(target), pool_pre_ping=True)
    database.SessionLocal.configure(bind=database.engine)
    return database.engine


def stage_at_key(key):
    return key.split(":", 1)[0] if key else None


def install_wrappers(stack, injection, trace, *, substitute=False, manual_point=None):
    """只在验收子进程替换函数引用，调用仍由生产图、历史和工具执行器发起。"""
    from langgraph.config import get_config
    from openai.resources.chat.completions import AsyncCompletions
    from pydantic import BaseModel
    from service import tool_runtime
    from service.agent_history import PostgresAgentHistory
    from service.deep_research_v2 import graph, 调用回放 as replay
    from service.deep_research_v2.agents import base
    from service.deep_research_v2.checkpoint_events import EVENTS_CHANNEL
    from service.deep_research_v2.checkpointer import LeaseFencedPostgresSaver
    from service.research_events import ResearchEventRecorder

    model_call = ContextVar("验收模型调用", default=None)
    tool_call = ContextVar("验收工具调用", default=None)
    last_lookup = ContextVar("验收最近查询", default=None)
    manual_count = 0
    active_stage = {}
    notice_times = {}

    def mark(code, call):
        injection.reach(code, stage_at_key(call["阶段步"]), identity=call["调用ID"], **{"调用": call})

    def wrap_record(original, prefix):
        @wraps(original)
        async def record(agent, kind, payload, call_id, **kwargs):
            key = replay.current_stage_key()
            if key and kind in {f"{prefix}_input", f"{prefix}_output"}:
                call = {"调用ID": str(call_id), "阶段步": key}
                if prefix == "tool":
                    call.update(tool_call.get() or {})
                if kind.endswith("_input"):
                    mark("K1" if prefix == "llm" else "K5", call)
                    trace({"类型": "写入输入前", **call})
                else:
                    mark("K3" if prefix == "llm" else "K7", call)
                result = await original(agent, kind, payload, call_id, **kwargs)
                if kind.endswith("_output"):
                    mark("K4" if prefix == "llm" else "K8", call)
                return result
            return await original(agent, kind, payload, call_id, **kwargs)
        return record

    stack.enter_context(patch.object(base, "record_agent_message", wrap_record(base.record_agent_message, "llm")))
    stack.enter_context(patch.object(tool_runtime, "record_agent_message",
                                     wrap_record(tool_runtime.record_agent_message, "tool")))

    original_impl = base.BaseAgent._call_llm_impl

    @wraps(original_impl)
    async def llm_impl(agent, system_prompt, user_prompt, *args, **kwargs):
        key = replay.current_stage_key()
        token = model_call.set({"调用ID": kwargs.get("history_call_id"), "阶段步": key, "智能体": agent.name,
                                "章节写作": system_prompt.startswith(CHAPTER_SYSTEM),
                                "常规模型调用": kwargs.get("_from_call_llm", False),
                                "系统提示": system_prompt, "用户提示": user_prompt})
        try:
            return await original_impl(agent, system_prompt, user_prompt, *args, **kwargs)
        finally:
            model_call.reset(token)

    stack.enter_context(patch.object(base.BaseAgent, "_call_llm_impl", llm_impl))
    original_completion = base.BaseAgent._request_completion

    @wraps(original_completion)
    async def completion(agent, kwargs, on_delta=None):
        call = model_call.get()
        if not call or not call["调用ID"]:
            return await original_completion(agent, kwargs, on_delta)

        chapter_prefix = ""

        async def delta(fragment):
            nonlocal chapter_prefix
            if on_delta is not None:
                await on_delta(fragment)
            if fragment and call["常规模型调用"]:
                mark("K2", call_identity(call))
                if (injection.point and injection.point.code == "真实写作" and
                        call["章节写作"] and kwargs["model"].startswith("gpt-")):
                    chapter_prefix += fragment
                    if re.search(r'"content"\s*:\s*"(?:[^"\\]|\\.)+$', chapter_prefix):
                        mark("真实写作", call_identity(call) | {"模型": kwargs["model"]})

        return await original_completion(agent, kwargs, delta)

    def call_identity(call):
        return {key: value for key, value in call.items() if key not in {"系统提示", "用户提示"}}

    stack.enter_context(patch.object(base.BaseAgent, "_request_completion", completion))
    original_create = AsyncCompletions.create

    @wraps(original_create)
    async def create(resource, **kwargs):
        call = model_call.get()
        if call and call["阶段步"]:
            trace({"类型": "请求", "种类": "llm", **call_identity(call), "模型": kwargs["model"]})
        elif call:
            trace({"类型": "未归属模型请求", "模型": kwargs["model"]})
        if substitute:
            require(call is not None, "替身遇到未经研究模型入口的请求")
            return fake_stream(fake_answer(call["系统提示"], call["用户提示"]))
        return await original_create(resource, **kwargs)

    stack.enter_context(patch.object(AsyncCompletions, "create", create))
    original_next = replay.next_call_id

    def next_call_id(kind, name):
        identifier = original_next(kind, name)
        if kind == "tool" and tool_call.get() is not None:
            tool_call.get()["调用ID"] = identifier
        return identifier

    stack.enter_context(patch.object(replay, "next_call_id", next_call_id))
    original_execute = tool_runtime.ToolRuntime.execute

    class ManualArguments(BaseModel):
        pass

    @wraps(original_execute)
    async def execute(runtime, definition, raw_args, context=None):
        nonlocal manual_count
        stage_key = replay.current_stage_key()
        if stage_key is None:
            return await original_execute(runtime, definition, raw_args, context)
        if manual_point and stage_at_key(stage_key) == manual_point.stage:
            manual_count += 1
            if manual_count == manual_point.occurrence:
                async def manual_handler(args, ctx):
                    await asyncio.sleep(0)
                    return {"状态": "待人工核对"}
                definition = tool_runtime.ToolDefinition(MANUAL, MANUAL, ManualArguments, manual_handler,
                                                        replay_policy="manual")
                raw_args = {}
        original_handler = definition.handler
        call = {"阶段步": stage_key, "工具": definition.name, "策略": definition.effective_replay_policy()}

        async def handler(args, ctx):
            trace({"类型": "请求", "种类": "tool", **call})

            async def invoke():
                result = original_handler(args, ctx)
                if hasattr(result, "__await__"):
                    return await result
                return result

            code = "K6m" if definition.name == MANUAL else "K6"
            stage = stage_at_key(stage_key)
            if not injection.select(code, stage, call["调用ID"]):
                return await invoke()
            child = asyncio.create_task(invoke())
            try:
                # 工具协程先开始执行。它挂起等结果时，验收包装才能把这一点记作执行中。
                await asyncio.sleep(0)
                require(not child.done(), "选中的工具同步返回，无法在其执行中注入")
                injection.fire(code, stage, **{"调用": call})
                return await child
            finally:
                if not child.done():
                    child.cancel()
                    await asyncio.gather(child, return_exceptions=True)

        token = tool_call.set(call)
        try:
            return await original_execute(runtime, replace(definition, handler=handler), raw_args, context)
        except tool_runtime.ToolRuntimeError as exc:
            if exc.code == tool_runtime.ToolErrorCode.RESULT_UNKNOWN.value:
                trace({"类型": "人工确认", **call, "错误码": exc.code})
            raise
        finally:
            tool_call.reset(token)

    stack.enter_context(patch.object(tool_runtime.ToolRuntime, "execute", execute))

    original_find = PostgresAgentHistory.find_call

    @wraps(original_find)
    async def find(store, scope, agent, call_id):
        started = monotonic()
        try:
            result = await original_find(store, scope, agent, call_id)
            last_lookup.set(str(call_id))
            return result
        finally:
            trace({"类型": "find_call", "调用ID": str(call_id), "阶段步": replay.current_stage_key(),
                   "毫秒": (monotonic() - started) * 1000})

    stack.enter_context(patch.object(PostgresAgentHistory, "find_call", find))
    original_hit = replay.record_hit

    @wraps(original_hit)
    def hit(kind):
        original_hit(kind)
        trace({"类型": "命中", "种类": kind, "阶段步": replay.current_stage_key(), "调用ID": last_lookup.get()})

    stack.enter_context(patch.object(replay, "record_hit", hit))
    stack.enter_context(patch.object(base, "record_hit", hit))

    original_make_node = graph.make_node

    @wraps(original_make_node)
    def make_node(action, phase, node_name, **kwargs):
        node = original_make_node(action, phase, node_name, **kwargs)

        @wraps(node)
        async def observed(state):
            key = f"{node_name}:{get_config()['metadata']['langgraph_step']}"
            active_stage["key"] = key
            trace({"类型": "阶段开始", "阶段步": key})
            result = await node(state)
            injection.reach("K9", node_name, identity=key, **{"阶段步": key})
            return result
        return observed

    stack.enter_context(patch.object(graph, "make_node", make_node))
    original_put = LeaseFencedPostgresSaver.aput

    @wraps(original_put)
    async def put(saver, config, checkpoint, metadata, new_versions):
        result = await original_put(saver, config, checkpoint, metadata, new_versions)
        if EVENTS_CHANNEL in new_versions:
            for intent in checkpoint["channel_values"].get(EVENTS_CHANNEL, []):
                event = intent["event"]
                if event["item_type"] == "stage" and event["type"] == "item_completed":
                    node = event["payload"]["node"]
                    injection.reach("K10", node, identity=checkpoint["id"],
                                    **{"阶段步": active_stage.get("key"), "检查点ID": checkpoint["id"],
                                       "阶段对象ID": event["item_id"]})
        return result

    stack.enter_context(patch.object(LeaseFencedPostgresSaver, "aput", put))
    original_record = ResearchEventRecorder.record

    @wraps(original_record)
    def record_event(recorder, *args, **kwargs):
        event = original_record(recorder, *args, **kwargs)
        if event is None:
            return event
        if is_notice(event.to_wire()):
            if event.intent_id not in notice_times:
                notice_times[event.intent_id] = True
                trace({"类型": "提示提交", "序号": event.seq, "阶段步": active_stage.get("key")})
        key = active_stage.get("key")
        if event.item_type == "evidence" and event.event_type == "content_completed" and not event.payload.get("duplicate"):
            injection.reach("真实搜索", stage_at_key(key), identity=event.seq,
                            **{"阶段步": key, "证据序号": event.seq, "证据对象ID": event.item_id})
        return event

    stack.enter_context(patch.object(ResearchEventRecorder, "record", record_event))


def fake_answer(system, prompt):
    from service.deep_research_v2.outline_evidence import BEGIN, END, SYSTEM
    from service.deep_research_v2.review_contract import DIMENSIONS

    if "行业研究规划师" in system:
        return {"research_contract": {}, "outline": [
            {"id": f"sec_{i}", "title": title, "description": f"根据公开资料分析{title}",
             "search_queries": [f"{title}行业资料", f"{title}公开报告"]}
            for i, title in enumerate(("需求与规模", "峰谷套利", "需求响应", "风险与数据局限"), 1)
        ]}
    if system == SYSTEM:
        data = json.loads(prompt)
        return {"facts": [{"content": row["text"], "sentence_ids": [row["id"]],
                           "related_sections": [section["id"] for section in data["outline"]]}
                          for row in data["sentences"][:1]]}
    if system.startswith(CHAPTER_SYSTEM):
        evidence = json.loads(prompt.split(BEGIN, 1)[1].split(END, 1)[0])
        source = evidence["facts"][0]
        # 输出可通过 Writer 来源校验的 Markdown 引用，由 Writer 生成最终参考书目。
        url = source["source_url"]
        text = "示例资料按项目逐项披露运行条件。各地结算制度和统计范围不同，比较收益时应同时核对电价、负荷和设备利用率。"
        return {"content": f"{text * 6}[示例公开资料]({url})", "claims": []}
    if "报告主编" in system:
        return {"executive_summary": "报告根据示例资料比较储能应用条件。",
                "conclusions": [{"text": "各项目收益取决于统计边界和当地规则。"}],
                "outlook": "继续核对公开资料的统计口径。", "claims": []}
    if "报告质量审核专家" in system:
        return {"issues": [], "strength_points": ["结构完整"],
                "overall_assessment": {"summary": "确定性验收审核", "dimension_scores": dict.fromkeys(DIMENSIONS, 84)}}
    if "数据分析师" in system:
        return {"data_points": []}
    if "知识图谱专家" in system:
        return {"nodes": [], "edges": []}
    raise AcceptanceError("模型替身收到未定义的提示词类型")


def fake_stream(answer):
    raw = json.dumps(answer, ensure_ascii=False)
    usage = SimpleNamespace(prompt_tokens=40, completion_tokens=len(raw), total_tokens=40 + len(raw))

    class Stream:
        async def __aiter__(self):
            for offset in range(0, len(raw), 32):
                delta = SimpleNamespace(content=raw[offset:offset + 32], refusal=None)
                yield SimpleNamespace(choices=[SimpleNamespace(delta=delta, finish_reason=None)], usage=None)
            delta = SimpleNamespace(content=None, refusal=None)
            yield SimpleNamespace(choices=[SimpleNamespace(delta=delta, finish_reason="stop")], usage=usage)

        async def close(self):
            pass

    return Stream()


def install_substitutes(stack):
    import aiohttp
    import httpx
    from service.agent_history import content_hash
    from service.deep_research_v2.agents.scout import DeepScout, WebReadResult
    from service.web_reader_service import QUALITY_VERSION

    async def no_http(*args, **kwargs):
        raise AcceptanceError("替身模式拦截了一次意外的外部 HTTP 请求")

    def no_sync_http(*args, **kwargs):
        raise AcceptanceError("替身模式拦截了一次意外的同步 HTTP 请求")

    async def search(agent, args, context):
        await asyncio.sleep(0)
        digest = sha256(args.query.encode()).hexdigest()[:12]
        return [{"url": f"https://example.invalid/{digest}", "title": args.query,
                 "snippet": f"{args.query}的公开示例资料。"}]

    async def read(agent, args, context):
        await asyncio.sleep(0)
        rows = []
        for item in args.items[:args.limit]:
            content = f"{item['title']}显示，示例储能站在峰段放电，谷段充电。"
            rows.append(WebReadResult(url=item["url"], final_url=item["url"], title=item["title"],
                                      content=content, fetch_status="success", extractor=FAKE,
                                      body_quality={"quality_version": QUALITY_VERSION,
                                                    "content_sha256": content_hash(content),
                                                    "status": "passed"}).to_dict())
        return rows

    stack.enter_context(patch.object(DeepScout, "_run_web_search_tool", search))
    stack.enter_context(patch.object(DeepScout, "_run_web_read_tool", read))
    stack.enter_context(patch.object(httpx.AsyncClient, "send", no_http))
    stack.enter_context(patch.object(httpx.Client, "send", no_sync_http))
    stack.enter_context(patch.object(aiohttp.ClientSession, "_request", no_http))


async def run_child(directory, mode, point, manual_point, task_id):
    from service.deep_research_v2.checkpointer import checkpointer_lifespan
    from service.research_control import ResearchCancellationToken
    from service.任务执行上下文 import TaskExecution, database_work
    from service.任务执行器 import TaskExecutor, claim_next_task

    def trace(row):
        append_trace(directory, {"进程": os.getpid(), **row})
        if row["类型"] in {"强杀", "领取", "执行返回", "人工确认"}:
            print(json.dumps(row, ensure_ascii=False), flush=True)

    app = SimpleNamespace(state=SimpleNamespace())
    with ExitStack() as stack:
        injection = Injection(point, trace)
        install_wrappers(stack, injection, trace, substitute=mode == "替身", manual_point=manual_point)
        if mode == "替身":
            install_substitutes(stack)
        async with checkpointer_lifespan(app) as saver:
            claimed = await database_work(claim_next_task, "research", f"验收-{os.getpid()}", max_interruptions=3)
            require(claimed is not None and claimed.id == task_id, "生产领取入口未返回本轮提交的任务")
            trace({"类型": "领取", "执行次数": claimed.attempt, "租约编号": claimed.lease.fencing_token})
            execution = TaskExecution(claimed.lease, claimed.attempt,
                                      token=ResearchCancellationToken(claimed.id, claimed.session_id))
            await TaskExecutor(saver).run_claimed_task(claimed, execution)
            trace({"类型": "执行返回", "执行次数": claimed.attempt})


async def submit_research(question, mode):
    from core.database import SessionLocal
    from models import ChatSession, User
    from service.任务提交服务 import submit_task

    user_id, session_id = uuid4(), uuid4()
    with SessionLocal.begin() as db:
        db.add(User(id=user_id, username=str(user_id), email=f"{user_id}@example.invalid",
                    hashed_password="acceptance-fixture"))
        db.flush()
        db.add(ChatSession(id=session_id, user_id=user_id))
    payload = {"query": question}
    with ExitStack() as stack:
        if mode == "替身":
            def context(**kwargs):
                query = kwargs["current_query"]
                return {"original_query": query, "resolved_query": query, "conversation_context": []}
            stack.enter_context(patch("service.research_context_service.get_research_context_service",
                                      return_value=SimpleNamespace(build=context)))
            install_substitutes(stack)
            payload["citation_verification"] = {"scout_facts": False, "report_claims": False}
            payload["critic_enabled"] = True
        task = await submit_task(str(user_id), str(session_id), str(uuid4()), "research", payload)
    require(task["kind"] == "task" and task["created"], "提交未创建新的研究任务，可能进入了会话澄清分支")
    return {"user_id": str(user_id), "session_id": str(session_id), "task_id": task["task_id"]}


def ledger(task_id):
    from core.database import SessionLocal
    from models import TaskEvent
    from service.research_events import replay_events
    from sqlalchemy import select

    with SessionLocal() as db:
        rows = db.scalars(select(TaskEvent).where(TaskEvent.task_id == UUID(task_id)).order_by(TaskEvent.seq))
        return list(replay_events(rows))


def db_snapshot(task_id):
    from core.database import SessionLocal
    from core.time_utils import db_now
    from models import AgentMessage, ChatMessage, Task
    from sqlalchemy import func, select

    with SessionLocal() as db:
        task = db.get(Task, UUID(task_id))
        state = {key: getattr(task, key) for key in ("status", "attempt", "fencing_token", "error_code",
                                                     "lease_until", "finished_at", "next_event_seq", "interrupted_count",
                                                     "final_checkpoint_id")}
        state["已到期"] = task.lease_until is not None and task.lease_until <= db.scalar(select(db_now()))
        state["已交付回答数"] = db.scalar(select(func.count(ChatMessage.id)).where(
            ChatMessage.task_id == task.id, ChatMessage.role == "assistant"))
        rows = db.execute(select(AgentMessage.call_id, AgentMessage.kind, AgentMessage.node,
                                 AgentMessage.invocation_id, AgentMessage.payload).where(
            AgentMessage.task_id == task.id,
            AgentMessage.kind.in_(("llm_input", "llm_output", "tool_input", "tool_output", "llm_usage"))
        ).order_by(AgentMessage.created_at, AgentMessage.seq))
        history = []
        for call_id, kind, node, invocation_id, payload in rows:
            row = {"调用ID": str(call_id), "记录": kind, "阶段": node, "执行ID": str(invocation_id)}
            if kind.startswith("tool"):
                row["工具"] = payload.get("tool_name")
            if kind == "llm_usage":
                row.update(模型=payload.get("model"), 用量=payload.get("usage") or {})
            history.append(row)
    return state, history


async def final_research(task_id, checkpoint_id):
    from service.deep_research_v2.checkpointer import checkpointer_lifespan

    require(bool(checkpoint_id), "已完成任务缺少交付时的检查点编号")
    app = SimpleNamespace(state=SimpleNamespace())
    config = {"configurable": {"thread_id": task_id, "checkpoint_id": checkpoint_id, "checkpoint_ns": ""}}
    async with checkpointer_lifespan(app) as saver:
        saved = await saver.aget_tuple(config)
    require(saved is not None, "已交付报告对应的检查点无法读回")
    return saved.checkpoint["channel_values"]["research"]


async def sse_rows(task, *, cursor=None, limit=None):
    from core.database import SessionLocal
    from router.任务路由 import stream
    from starlette.requests import Request

    async def receive():
        await asyncio.Event().wait()

    headers = [(b"last-event-id", str(cursor).encode())] if cursor is not None else []
    request = Request({"type": "http", "headers": headers}, receive)
    with SessionLocal() as session:
        response = await stream(task["session_id"], task["task_id"], request, after_seq="0",
                                user=SimpleNamespace(id=task["user_id"]), db=session)
        rows = []
        async with aclosing(response.body_iterator) as frames:
            async for chunk in frames:
                frames_by_key = dict(line.split(": ", 1) for line in chunk.splitlines() if ": " in line)
                if "id" in frames_by_key:
                    event = json.loads(frames_by_key["data"])
                    require(int(frames_by_key["id"]) == event["seq"], "SSE 帧编号与 JSON 事件序号不一致")
                    rows.append(event)
                    if limit is not None and len(rows) == limit:
                        break
    return rows


def request_metrics(crashes, trace):
    requests = [row for row in trace if row["类型"] == "请求"]
    reissued = Counter()
    uncertain = []
    completed = set()
    for index, crash in enumerate(crashes):
        history = crash["历史"]
        outputs = {(row["调用ID"], row["执行ID"]) for row in history if row["记录"].endswith("_output")}
        completed.update(call_id for call_id, _ in outputs)
        end = crashes[index + 1]["时刻"] if index + 1 < len(crashes) else float("inf")
        following = [row for row in trace if crash["时刻"] < row["时刻"] < end]
        counts = Counter(row["调用ID"] for row in following if row["类型"] == "请求")
        reissued.update({key: count for key, count in counts.items() if key in completed})
        manual_ids = {row["调用ID"] for row in following
                      if row["类型"] == "人工确认" and row["错误码"] == "result_unknown"}
        # 同一旧输入如果在第二次强杀前已经按规则重调，下一段只计尚无结果的新输入。
        previous = {(row["调用ID"], row["执行ID"]) for row in crashes[index - 1]["历史"]} if index else set()
        for row in history:
            key = row["调用ID"], row["执行ID"]
            if not row["记录"].endswith("_input") or key in outputs or key in previous:
                continue
            call_id = row["调用ID"]
            policy = crash["工具策略"].get(call_id, "rerun")
            passed = counts[call_id] > 0 if policy == "rerun" else call_id in manual_ids and counts[call_id] == 0
            uncertain.append({"调用ID": call_id, "执行ID": row["执行ID"], "策略": policy,
                              "重发次数": counts[call_id], "已转人工": call_id in manual_ids, "通过": passed})
    untracked = sum(not row.get("调用ID") for row in requests)
    return {"请求次数": len(requests), "无法关联调用次数": untracked,
            "请求次数按调用": dict(Counter(row.get("调用ID") or "未知" for row in requests)),
            "重复请求次数": reissued.total(), "重复请求按调用": dict(reissued),
            "不确定调用": uncertain, "不确定调用数量": len(uncertain),
            "不确定处理比例": sum(row["通过"] for row in uncertain) / len(uncertain) if uncertain else None}


def sequence_metrics(events, last_seq):
    seqs = [event["seq"] for event in events]
    duplicates = sorted(value for value, count in Counter(seqs).items() if count > 1)
    duplicate_intents = sorted(key for key, count in Counter(event["intent_id"] for event in events).items()
                               if count > 1)
    contiguous = seqs == list(range(1, last_seq + 1))
    return {"事件数": len(events), "任务记录末序号": last_seq, "序号连续": contiguous,
            "重复序号": duplicates, "重复意图编号": duplicate_intents,
            "通过": bool(events) and contiguous and not duplicate_intents}


def is_notice(event):
    return (event["item_type"] == "notice" and event["event_type"] == "item_completed"
            and str(event["payload"].get("message", "")).startswith("从断点继续"))


FRONTEND_REPLAY = """
import { readFileSync } from 'node:fs'
import { importResearchModule } from './tests/研究测试装配.mjs'
const { emptyResearch, applyTaskEvent } = await importResearchModule('研究过程状态.ts')
const events = JSON.parse(readFileSync(0, 'utf8'))
const state = events.reduce(applyTaskEvent, emptyResearch(process.argv[1]))
const items = Object.values(state.items)
const notices = items.filter(item => item.kind === 'notice' && item.payload.message?.startsWith('从断点继续'))
console.log(JSON.stringify({
  status: state.status, lastSeq: state.lastSeq, taskAttempt: state.taskAttempt,
  running: items.filter(item => item.status === 'running').map(({id, kind}) => ({id, kind})),
  notices: notices.map(item => ({
    id: item.id, seq: item.firstSeq, parent: item.parent, attempt: item.taskAttempt,
    parentKind: state.items[item.parent]?.kind,
  })),
  sections: state.sections.map(item => item.section_id),
  references: state.references?.length ?? 0,
  hasReport: Boolean(state.finalReport?.trim()),
}))
"""


def frontend_replay(events, task_id):
    result = subprocess.run(["node", "--input-type=module", "-e", FRONTEND_REPLAY, task_id],
                            cwd=ROOT / "frontend", input=json.dumps(events, ensure_ascii=False),
                            capture_output=True, text=True, timeout=30, check=False)
    require(result.returncode == 0, "前端重放失败，请确认 Node 与 frontend/node_modules/esbuild 可用")
    return json.loads(result.stdout)


def frontend_metrics(replay, events, expected_status, task_attempt):
    notices = [event for event in events if is_notice(event)]
    by_id = {event["item_id"]: event for event in events if event["item_type"] == "stage"
             and event["event_type"] == "item_started"}
    expected = [
        {"id": event["item_id"], "seq": event["seq"], "parent": event["parent_item_id"],
         "attempt": event["payload"].get("task_attempt"), "parentKind": "stage"}
        for event in notices
    ]
    location_ok = replay["notices"] == expected and all(
        row["parent"] in by_id and by_id[row["parent"]]["seq"] < row["seq"] for row in expected)
    terminal = [event for event in events if event["event_type"] in {"task_completed", "task_failed"}]
    terminal_ok = (len(terminal) == 1 and terminal[0] == events[-1]
                   and terminal[0]["event_type"] == ("task_completed" if expected_status == "completed" else "task_failed"))
    return {"状态": replay["status"], "进行中对象": replay["running"], "提示数": len(expected),
            "提示挂载正确": location_ok, "通过": terminal_ok and location_ok and not replay["running"]
            and replay["status"] == expected_status and replay["lastSeq"] == events[-1]["seq"]
            and replay["taskAttempt"] == task_attempt}


def notice_metrics(events, crashes, trace, processes):
    from service.research_events import node_item_id

    notices = [row for row in events if is_notice(row)]
    stages = {row["item_id"]: row["payload"].get("logical_id") for row in events if row["item_type"] == "stage"}
    results = []
    for crash, recovery in zip(crashes, processes[1:]):
        marker = crash["注入"]
        key = marker.get("阶段步") or marker.get("调用", {}).get("阶段步")
        attempt = recovery["轮次"]
        kind = marker["注入点"]
        local = [row for row in trace if row["进程"] == recovery["进程"] and row.get("阶段步") == key]
        counts = Counter()
        for row in local:
            if row["类型"] in {"写入输入前", "请求"}:
                break
            if row["类型"] == "命中":
                counts[row["种类"]] += 1
        expected = int(bool(counts)) if kind not in {"K10", "K6m"} else 0
        matched = [row for row in notices if row["payload"].get("task_attempt") == attempt]
        retry = next((row["seq"] for row in events if row["item_type"] == "task"
                      and row["event_type"] == "retrying" and row["attempt"] == attempt), None)
        first_live = next((row["时刻"] for row in local if row["类型"] in {"写入输入前", "请求"}), None)
        timings = {row["序号"]: row["时刻"] for row in local if row["类型"] == "提示提交"}
        logical_stage = node_item_id(events[0]["task_id"], key) if events and key else None
        closes = [row["seq"] for row in events if row["event_type"] == "item_completed" and row["item_type"] == "stage"
                  and row["payload"].get("logical_id") == logical_stage and row["payload"].get("task_attempt") == attempt]
        valid = all(
            retry is not None and retry < row["seq"]
            and logical_stage is not None and stages.get(row["parent_item_id"]) == logical_stage
            and all(row["seq"] < end for end in closes)
            and (first_live is None or timings.get(row["seq"], float("inf")) <= first_live)
            and row["payload"].get("reused_llm_calls") == counts["llm"]
            and row["payload"].get("reused_tool_calls") == counts["tool"]
            for row in matched
        )
        results.append({"接管执行次数": attempt, "阶段": marker["阶段"], "期望提示数": expected,
                        "提示序号": [row["seq"] for row in matched], "首次实时请求前的回放次数": dict(counts),
                        "通过": retry is not None and len(matched) == expected and valid})
    return {"每次接管": results, "通过": all(row["通过"] for row in results)
            and sum(len(row["提示序号"]) for row in results) == len(notices)}


def structure_metrics(research, delivery, control, mode, *, absolute=False):
    drafts = research.get("draft_sections") or {}
    sections = [row["id"] for row in research.get("outline") or [] if (drafts.get(row["id"]) or "").strip()]
    references = len(research.get("references") or [])
    final_report = research.get("final_report") or ""
    result = {"章节数": len(sections), "章节ID": sections, "引用数": references}
    valid = (bool(final_report.strip()) and final_report == delivery.get("final_report")
             and references == len(delivery.get("references") or [])
             and bool(sections) and len(set(sections)) == len(sections))
    if absolute:
        from service.deep_research_v2.delivery import build_ui_references

        valid = valid and references >= 1 and build_ui_references(research) == delivery.get("references")
    elif control is not None:
        if mode == "替身":
            valid = valid and result == {key: control[key] for key in result}
        else:
            for key in ("章节数", "引用数"):
                low, high = sorted((result[key], control[key]))
                valid = valid and high <= 2 * low
    result["通过"] = valid
    return result


def run_process(args, directory, task, point, manual_point, processes):
    number = len(processes) + 1
    env = {**os.environ, CHILD: json.dumps({
        "目录": str(directory), "模型": args.模型, "任务": task["task_id"],
        "注入": vars(point) if point else None, "人工": vars(manual_point) if manual_point else None,
    }, ensure_ascii=False)}
    started = monotonic()
    with (directory / f"子进程第{number}次.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve())],
                                   cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        record = {"轮次": number, "进程": process.pid, "启动时刻": started}
        processes.append(record)
        try:
            process.wait(timeout=args.超时)
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            record.update(退出码=process.returncode, 运行秒数=monotonic() - started)
    return record


def wait_for_expiry(task_id):
    from core.database import SessionLocal
    from core.time_utils import db_now
    from models import Task
    from sqlalchemy import select

    start = monotonic()
    while monotonic() - start < 75:
        with SessionLocal() as db:
            status, lease_until, expired = db.execute(select(
                Task.status, Task.lease_until, Task.lease_until <= db_now()).where(Task.id == UUID(task_id))).one()
        require(status == "running" and lease_until is not None, "强杀后任务没有待自然过期的租约")
        if expired:
            return monotonic() - start
        sleep(0.25)
    raise AcceptanceError("强杀后租约未在 75 秒内自然过期")


def boundary_valid(crash, prefix, trace, processes):
    marker = crash["注入"]
    code = marker["注入点"]
    key = marker.get("阶段步") or marker.get("调用", {}).get("阶段步")
    after = [row for row in trace if row["进程"] == processes[crash["接管前轮次"]]["进程"]]
    restarted = any(row["类型"] == "阶段开始" and row.get("阶段步") == key for row in after)
    if code == "K10":
        return not restarted and any(
            event["item_id"] == marker["阶段对象ID"] and event["event_type"] == "item_completed"
            and event["payload"].get("persistence", {}).get("checkpoint_id") == marker["检查点ID"]
            for event in prefix)
    if code == "K9":
        stored = {row["调用ID"] for row in crash["历史"] if row["记录"].endswith("_output")}
        before = {row["调用ID"] for row in trace if row["进程"] == marker["进程"] and row["类型"] == "请求"
                  and row["阶段步"] == key and row["时刻"] < marker["时刻"]}
        reused = {row["调用ID"] for row in after if row["类型"] == "命中" and row.get("阶段步") == key}
        committed = any(event["item_type"] == "stage" and event["event_type"] == "item_completed"
                        and event["payload"].get("node") == marker["阶段"]
                        and event["payload"].get("task_attempt") == crash["接管前轮次"]
                        for event in prefix)
        return restarted and not committed and (stored & before) <= reused
    if code == "真实搜索":
        return restarted and any(event["seq"] == marker["证据序号"] and event["item_id"] == marker["证据对象ID"]
                                 and event["item_type"] == "evidence" and event["event_type"] == "content_completed"
                                 for event in prefix)
    call_id = marker["调用"]["调用ID"]
    kinds = {row["记录"] for row in crash["历史"] if row["调用ID"] == call_id}
    model = code in {"K1", "K2", "K3", "K4", "真实写作"}
    prefix = "llm" if model else "tool"
    before_input = code in {"K1", "K5"}
    after_output = code in {"K4", "K8"}
    sent = any(row["类型"] == "请求" and row["进程"] == marker["进程"] and row.get("调用ID") == call_id
               and row["时刻"] < marker["时刻"] for row in trace)
    after_types = {row["类型"] for row in after if row.get("调用ID") == call_id}
    expected_action = "人工确认" if code == "K6m" else ("命中" if after_output else "请求")
    return (restarted and (f"{prefix}_input" in kinds) != before_input
            and (f"{prefix}_output" in kinds) == after_output and sent != before_input
            and expected_action in after_types)


def stage_usage(history, trace):
    stages = {stage_at_key(row.get("阶段步")) for row in trace if row["类型"] == "阶段开始"}
    usage_keys = ("prompt_tokens", "completion_tokens", "total_tokens")
    result = {stage: {"用量记录数": 0, **dict.fromkeys(usage_keys, 0)} for stage in sorted(stages)}
    for row in history:
        if row["记录"] != "llm_usage":
            continue
        stage = result.setdefault(row["阶段"], {"用量记录数": 0, **dict.fromkeys(usage_keys, 0)})
        stage["用量记录数"] += 1
        for key in usage_keys:
            stage[key] += row["用量"].get(key) or 0
    return result


def timings(processes, trace, *, terminal):
    values = [row["毫秒"] for row in trace if row["类型"] == "find_call"]
    recoveries = []
    final = next((row["时刻"] for row in trace
                  if terminal and processes and row["进程"] == processes[-1]["进程"] and row["类型"] == "执行返回"), None)
    for process in processes[1:]:
        rows = [row for row in trace if row["进程"] == process["进程"]]
        start = process["启动时刻"]
        first = next((row["时刻"] - start for row in rows if row["类型"] == "请求"), None)
        finish = next((row["时刻"] - start for row in rows if row["类型"] == "执行返回"), None)
        recoveries.append({"执行次数": process["轮次"], "首次实时调用秒": first, "本进程返回秒": finish,
                           "到任务结束秒": final - start if final is not None else None})
    total = recoveries[-1]["到任务结束秒"] if recoveries else None
    return {"接管": recoveries, "最后一次接管到任务结束秒": total,
            "find_call": {"样本数": len(values), "中位数毫秒": median(values) if values else None,
                          "最大毫秒": max(values) if values else None}}


def run_scenario(args, directory, result, points, manual_point):
    task = result["任务"] = asyncio.run(submit_research(args.问题, args.模型))
    task_id = task["task_id"]
    for number, point in enumerate([*points, None], 1):
        process = run_process(args, directory, task, point, manual_point, result["进程"])
        trace = read_trace(directory)
        claims = [row for row in trace if row["进程"] == process["进程"] and row["类型"] == "领取"]
        require(len(claims) == 1 and claims[0]["执行次数"] == number,
                "实际领取次数与强杀接管序列不一致")
        process["租约编号"] = claims[0]["租约编号"]
        if point is None:
            require(process["退出码"] == 0, "最后的执行器子进程异常退出")
            return

        matches = [row for row in trace if row["进程"] == process["进程"] and row["类型"] == "强杀"]
        require(process["退出码"] == -signal.SIGKILL and len(matches) == 1,
                "子进程没有在所选位置自行 SIGKILL，请核对阶段及次数")
        state, history = db_snapshot(task_id)
        events = ledger(task_id)
        policies = {row["调用ID"]: row["策略"] for row in trace
                    if row["类型"] in {"请求", "写入输入前"} and "策略" in row}
        crash = {"注入": matches[0], "时刻": matches[0]["时刻"], "接管前轮次": number,
                 "任务": state, "历史": history, "工具策略": policies, "末序号": state["next_event_seq"],
                 "SSE前缀一致": False}
        result["强杀"].append(crash)
        write_json(directory, f"第{number}次强杀账本.json", events)
        subscriptions = asyncio.run(asyncio.wait_for(sse_rows(task, limit=len(events)), 20)) if events else []
        crash["SSE前缀一致"] = subscriptions == events
        write_json(directory, f"第{number}次强杀状态.json", crash)
        require(state["status"] == "running" and state["fencing_token"] == process["租约编号"],
                "强杀后的数据库任务未保留本次运行的租约")
        crash["等待自然过期秒"] = wait_for_expiry(task_id)


def finish_scenario(args, directory, result, control, planned_count):
    task = result.get("任务")
    if task is None:
        return
    task_id = task["task_id"]
    state, history = db_snapshot(task_id)
    events = ledger(task_id)
    write_json(directory, "账本事件.json", events)
    write_json(directory, "调用历史索引.json", history)
    trace = read_trace(directory)
    crashes, processes = result["强杀"], result["进程"]
    seq = sequence_metrics(events, state["next_event_seq"])
    result.update(最终任务=state, 请求=request_metrics(crashes, trace), 序号=seq, 阶段Token=stage_usage(history, trace),
                  耗时=timings(processes, trace, terminal=state["status"] in TERMINAL))
    requested_models = defaultdict(set)
    for row in trace:
        if row["类型"] == "请求" and row["种类"] == "llm":
            requested_models[row["智能体"]].add(row["模型"])
    result["实际请求模型"] = {agent: sorted(models) for agent, models in requested_models.items()}
    expected_status = "failed" if result["场景"] == "K6m" else "completed"
    if state["status"] in TERMINAL:
        sse = []
        for cursor in [0, *(crash["末序号"] for crash in crashes)]:
            rows = asyncio.run(asyncio.wait_for(sse_rows(task, cursor=cursor), 30))
            write_json(directory, f"SSE续读-{cursor}.json", rows)
            sse.append({"Last-Event-ID": cursor, "事件数": len(rows),
                        "通过": rows == [row for row in events if row["seq"] > cursor]})
        result["SSE"] = sse
    replay = frontend_replay(events, task_id)
    write_json(directory, "前端重放.json", replay)
    result["前端"] = frontend_metrics(replay, events, expected_status, state["attempt"])
    result["续跑提示"] = notice_metrics(events, crashes, trace, processes)
    result["注入边界"] = [
        boundary_valid(crash, [row for row in events if row["seq"] <= crash["末序号"]], trace, processes)
        for crash in crashes if crash["接管前轮次"] < len(processes)
    ]
    absolute = args.模型 == "真实" and not args.对照
    if expected_status == "completed":
        if state["status"] == "completed":
            research = asyncio.run(asyncio.wait_for(final_research(task_id, state["final_checkpoint_id"]), 40))
            delivery = next((row["payload"] for row in events if row["event_type"] == "task_completed"), {})
            result["报告结构"] = structure_metrics(research, delivery, control, args.模型, absolute=absolute)
        else:
            result["报告结构"] = {"通过": False, "说明": "任务未交付报告"}
        if absolute:
            result["报告结构"]["口径"] = "未跑对照，按绝对口径检查"
    result["检查"] = {
        "强杀与接管次数": len(crashes) == planned_count and len(processes) == state["attempt"] == planned_count + 1
        and state["interrupted_count"] == planned_count
        and [process.get("租约编号") for process in processes] == list(range(1, planned_count + 2)),
        "注入边界": len(result["注入边界"]) == planned_count and all(result["注入边界"]),
        "任务终态": state["status"] == expected_status and state["lease_until"] is None
        and state["已交付回答数"] == int(expected_status == "completed")
        and (expected_status != "failed" or state["error_code"] == "result_unknown"),
        "调用回放": result["请求"]["无法关联调用次数"] == result["请求"]["重复请求次数"] == 0
        and result["请求"]["不确定处理比例"] in (None, 1.0),
        "事件与订阅": seq["通过"] and bool(result.get("SSE")) and all(row["通过"] for row in result["SSE"])
        and all(crash["SSE前缀一致"] for crash in crashes),
        "前端": result["前端"]["通过"] and result["续跑提示"]["通过"],
        "报告结构": (result["场景"] == "K6m" or
                   result["报告结构"]["通过"] and (absolute or result["场景"] == "不中断对照" or control is not None)),
        "查询耗时": result["耗时"]["find_call"]["样本数"] > 0,
    }
    if "错误" not in result and all(result["检查"].values()):
        result["状态"] = "通过"


def case_points(args, code):
    if code == "真实端到端":
        return [Point("真实搜索", "research", args.证据次数), Point("真实写作", "write", args.写作次数)], None
    if code == "不中断对照":
        return [], None
    is_tool = code in {"K5", "K6", "K7", "K8", "K6m"}
    stage = args.阶段 or ("research" if is_tool else "write")
    occurrence = args.次数 or (1 if code in {"K9", "K10"} else 2)
    if code == "K6m":
        return [Point(code, stage, 1)], Point(code, stage, occurrence)
    return [Point(code, stage, occurrence)], None


def case_run(args, directory, result, control):
    points, manual = case_points(args, result["场景"])
    result["注入计划"] = [vars(point) for point in points]
    if manual:
        result["人工工具位置"] = vars(manual)
    result.update(状态="失败", 强杀=[], 进程=[])
    try:
        run_scenario(args, directory, result, points, manual)
    except BaseException as exc:
        result["错误"] = error_summary(exc)
        if not isinstance(exc, Exception):
            result["状态"] = "中断"
            raise
    finally:
        try:
            finish_scenario(args, directory, result, control, len(points))
        except Exception as exc:
            result["导出错误"] = error_summary(exc)
        finally:
            write_json(directory, "结果.json", result)
    return result


def setup_environment(mode):
    from dotenv import dotenv_values

    global _EXPORT_SECRETS
    values = {key: value for key, value in dotenv_values(BACKEND / ".env", interpolate=False).items()
              if value is not None}
    secrets = {value for key, value in values.items()
               if value and any(part in key for part in ("PASSWORD", "SECRET", "API_KEY", "ACCESS_TOKEN"))}
    _EXPORT_SECRETS = sorted(secrets | {quote(secret, safe="") for secret in secrets}, key=len, reverse=True)
    # libpq 的服务别名、hostaddr 等环境参数可能覆盖连接目标，验收只使用显式构造的 URL。
    for key in set(os.environ) | values.keys():
        if key.startswith("PG"):
            os.environ.pop(key, None)
            values.pop(key, None)
    admin = guarded_target(database_url(values, "postgres"), admin=True)
    os.environ.update(values)
    os.environ.update(mode_settings(mode))
    os.environ.update(LANGFUSE_ENABLED="0", EVAL_TRACE_ENABLED="0", PYTHONUNBUFFERED="1",
                      TASK_STREAM_BATCH_SIZE="17")
    os.environ.pop("DATABASE_URL", None)
    os.environ.pop("RESEARCH_CHECKPOINT_DATABASE_URL", None)
    # 迁移显式接收新库 URL。模块导入期间构造的业务连接默认也不能指向正式库。
    os.environ.update(POSTGRES_DB="postgres", POSTGRES_USER=quote(admin.username, safe=""),
                      POSTGRES_PASSWORD=quote(admin.password, safe=""))
    return admin


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--模型", choices=("替身", "真实"), default="替身")
    ap.add_argument("--场景", nargs="+", choices=CASES, default=None)
    ap.add_argument("--阶段", choices=NODES)
    ap.add_argument("--次数", type=positive)
    ap.add_argument("--真实端到端", action="store_true")
    ap.add_argument("--对照", action="store_true", help="真实模式额外执行一场不中断对照，替身模式默认执行")
    ap.add_argument("--证据次数", type=positive, default=2)
    ap.add_argument("--写作次数", type=positive, default=2)
    ap.add_argument("--问题", default=QUESTION)
    ap.add_argument("--超时", type=positive, default=3600, help="每个执行进程的最长等待秒数")
    return ap


def positive(value):
    limit = int(value)
    if limit < 1:
        raise argparse.ArgumentTypeError("必须为正整数")
    return limit


def quiet_child_logging():
    # 生产日志可含 SDK 异常和原始 URL。只保留固定日志类别和异常类型，
    # 业务原因仍可从生产任务终态事件和验收轨迹排查。
    class SafeFormatter(logging.Formatter):
        def format(self, record):
            error = f" {record.exc_info[0].__name__}" if record.exc_info else ""
            return f"{record.levelname} {record.name}{error}"
    handler = logging.StreamHandler()
    handler.setFormatter(SafeFormatter())
    logging.basicConfig(handlers=[handler], level=logging.WARNING, force=True)


def child_main(payload):
    quiet_child_logging()
    directory = Path(payload["目录"])
    os.environ.update(RESEARCH_SNAPSHOT_DIR=str(directory / "研究原文档案"),
                      WEB_READER_CACHE_DIR=str(directory / "网页缓存"))
    try:
        target = guarded_target(database_url(os.environ, os.environ["POSTGRES_DB"]))
        configure_child_database(target)
        engine = bind_database(target)
        try:
            point = Point(**payload["注入"]) if payload["注入"] else None
            manual = Point(**payload["人工"]) if payload["人工"] else None
            asyncio.run(run_child(directory, payload["模型"], point, manual, payload["任务"]))
        finally:
            engine.dispose()
    except BaseException as exc:
        print(json.dumps(error_summary(exc), ensure_ascii=False), file=sys.stderr)
        return 1
    return 0


def main():
    if CHILD in os.environ:
        return child_main(json.loads(os.environ[CHILD]))
    ap = parser()
    args = ap.parse_args()
    if args.真实端到端 and (args.模型 != "真实" or args.场景 or args.阶段 or args.次数):
        ap.error("--真实端到端 需要 --模型 真实，注入位置由 --证据次数 和 --写作次数 指定")

    stamp = datetime.now()
    output = BACKEND / "eval/data" / f"检查点强杀验收-{stamp:%Y%m%d-%H%M%S}-{uuid4().hex[:6]}"
    output.mkdir(mode=0o700)
    print(f"结果目录 {output}", flush=True)
    codes = ["真实端到端"] if args.真实端到端 else list(dict.fromkeys(args.场景 or CASES))
    if args.模型 == "替身" or args.对照:
        codes.insert(0, "不中断对照")
    results = {code: {"场景": code, "模型模式": args.模型, "状态": "尚未执行"} for code in codes}
    summary = {"日期": stamp.isoformat(), "模型模式": args.模型, "问题": args.问题, "状态": "失败",
               "场景": results, "数据库": {"清理": "创建尚未完成"}}
    for code, result in results.items():
        directory = output / code
        directory.mkdir()
        write_json(directory, "结果.json", result)
        write_json(directory, "账本事件.json", [])
        write_json(directory, "前端重放.json", {"状态": "尚未执行"})

    target, engine = None, None
    try:
        from eval.runtime.评测数据库 import create_evaluation_database, export_and_drop_evaluation_database

        admin = setup_environment(args.模型)
        models = summary["实际模型"] = model_names()
        print(json.dumps({"各智能体模型": models,
                          "写作推理强度": os.getenv("RESEARCH_GPT_REASONING_WRITER") if args.模型 == "真实" else None},
                         ensure_ascii=False), flush=True)
        summary["写作推理强度"] = os.getenv("RESEARCH_GPT_REASONING_WRITER") if args.模型 == "真实" else None
        target = create_evaluation_database(admin)
        guarded_target(target)
        summary["数据库"] = {"名称": target.database, "清理": "待导出"}
        configure_child_database(target)
        engine = bind_database(target)
        control = None
        for code, result in results.items():
            print(f"执行 {code}", flush=True)
            result["实际模型"] = models
            case_run(args, output / code, result, control)
            if code == "不中断对照" and result["状态"] == "通过":
                control = result["报告结构"]
        summary["状态"] = "通过" if all(result["状态"] == "通过" for result in results.values()) else "失败"
    except BaseException as exc:
        summary["错误"] = error_summary(exc)
        summary["状态"] = "中断" if isinstance(exc, KeyboardInterrupt) else "失败"
        print(json.dumps(summary["错误"], ensure_ascii=False), file=sys.stderr)
    finally:
        if engine is not None:
            engine.dispose()
        if target is not None:
            def export(url):
                guarded_target(url)
                write_json(output, "汇总.json", summary)
                require(not any("导出错误" in result for result in results.values()), "存在未完整导出的场景")
            try:
                export_and_drop_evaluation_database(admin, target.database, export)
                summary["数据库"]["清理"] = "已导出并删除"
            except BaseException as exc:
                summary["数据库"].update(清理="已保留", 错误=error_summary(exc))
                summary["状态"] = "失败"
        write_json(output, "汇总.json", summary)
    return 0 if summary["状态"] == "通过" else 1


if __name__ == "__main__":
    def interrupt(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    sys.exit(main())
