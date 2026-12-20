"""用测试账号维持 HTTPS 订阅，记录连接数、序号与客户端时间。"""

import argparse
import asyncio
from datetime import datetime, timezone
from getpass import getpass
import json
from pathlib import Path
import ssl
import time
from urllib.parse import urlsplit
from uuid import UUID

import httpx


def subscription(value):
    try:
        session, task, after = value.split("/")
        if not after.isdecimal():
            raise ValueError
        return str(UUID(session)), str(UUID(task)), int(after)
    except ValueError:
        raise argparse.ArgumentTypeError("使用 会话UUID/任务UUID/最新序号") from None


async def measure(origin, routes, total, seconds, cookie, tls):
    connections, events = [], []
    active = set()
    peak = 0
    start = time.monotonic()

    def now():
        return datetime.now(timezone.utc).isoformat()

    async with httpx.AsyncClient(
        base_url=origin, verify=tls, cookies={"auth_session": cookie}, trust_env=False,
        limits=httpx.Limits(max_connections=total, max_keepalive_connections=total),
        timeout=httpx.Timeout(15.0, read=None),
    ) as client:
        async def read(index, route):
            nonlocal peak
            session, task, after = route
            record = {"connection": index, "session": session, "task": task, "after_seq": after}
            connections.append(record)
            try:
                async with client.stream("GET", f"/api/sessions/{session}/tasks/{task}/stream",
                                         params={"after_seq": after}) as response:
                    record.update(status=response.status_code, protocol=response.http_version)
                    if (response.status_code != 200
                            or not response.headers.get("content-type", "").startswith("text/event-stream")):
                        record["outcome"] = "意外响应"
                        return
                    record.update(opened_at=now(), upstream=response.headers.get("X-Step6-Upstream"))
                    active.add(index)
                    peak = max(peak, len(active))
                    payload, event_name = [], ""
                    async for line in response.aiter_lines():
                        if line.startswith("data:"):
                            payload.append(line[5:].lstrip(" "))
                        elif line.startswith("event:"):
                            event_name = line[6:].strip()
                        elif not line:
                            if event_name == "heartbeat":
                                events.append({"connection": index, "kind": "heartbeat", "received_at": now()})
                            elif payload:
                                body = json.loads("\n".join(payload))
                                events.append({"connection": index, "task": task, "seq": body["seq"],
                                               "kind": body["event_type"], "received_at": now()})
                            payload, event_name = [], ""
                    record["outcome"] = "上游结束"
            except (httpx.HTTPError, ValueError, KeyError) as exc:
                record["outcome"] = type(exc).__name__
            except asyncio.CancelledError:
                record["outcome"] = "采样结束"
                raise
            finally:
                record["closed_at"] = now()
                active.discard(index)

        tasks = [asyncio.create_task(read(index, routes[index % len(routes)])) for index in range(total)]
        _, pending = await asyncio.wait(tasks, timeout=seconds)
        active_at_end = len(active)
        for task in pending:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    return {"requested": total, "peak_active": peak, "active_at_end": active_at_end,
            "duration_seconds": time.monotonic() - start, "connections": connections, "events": events}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--站点", default="https://localhost:8443")
    parser.add_argument("--证书颁发机构", type=Path, required=True)
    parser.add_argument("--订阅", action="append", type=subscription, required=True)
    parser.add_argument("--连接数", type=int, choices=(50, 200), required=True)
    parser.add_argument("--秒数", type=int, default=60)
    parser.add_argument("--输出", type=Path, required=True)
    args = parser.parse_args()
    origin = urlsplit(args.站点)
    if (origin.scheme != "https" or not origin.hostname or origin.username is not None
            or origin.path not in ("", "/") or origin.query or origin.fragment):
        parser.error("站点必须为 HTTPS 源，格式为 https://主机[:端口]")
    if args.秒数 < 1 or args.输出.exists():
        parser.error("采样时长应为正整数，并使用新的输出文件")
    tls = ssl.create_default_context(cafile=str(args.证书颁发机构))
    cookie = getpass("请输入测试账号 auth_session 的值（不会回显）：")
    if not cookie or any(ch in cookie for ch in "\r\n; "):
        parser.error("请输入单个 Cookie 值")
    result = asyncio.run(measure(args.站点, args.订阅, args.连接数, args.秒数, cookie, tls))
    with args.输出.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(f"请求连接数 {args.连接数}，峰值 {result['peak_active']}，时间窗结束时 {result['active_at_end']}")
    return 0 if result["peak_active"] == args.连接数 else 1


if __name__ == "__main__":
    raise SystemExit(main())
