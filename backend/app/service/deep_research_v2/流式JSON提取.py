"""扫描模型累计的 JSON 前缀，返回本轮新增的显示文字和数组边界。"""

from dataclasses import dataclass, replace
import json
import re

Path = tuple[str | int, ...]
# 路径模式中的 None 匹配任意数组下标，例如 ("facts", None, "content")。
PathPattern = tuple[str | int | None, ...]
_ROOT = re.compile(r'\{(?=\s*(?:"|\}|$))|\[(?=\s*(?:[\[{"\]tfn0-9-]|$))')
_STRING_STOP = re.compile(r'["\\\x00-\x1f]')
_SCALAR_STOP = re.compile(r'[\s,\]}]')


@dataclass(frozen=True)
class TextDelta:
    path: Path
    text: str


@dataclass(frozen=True)
class ElementStarted:
    path: Path


@dataclass(frozen=True)
class ElementClosed:
    path: Path
    value: object
    error: str | None = None


class JsonScanError(ValueError):
    """保留遇到语法错误前已经解析出的文字和闭合元素。"""

    def __init__(self, message, events):
        super().__init__(message)
        self.events = events


@dataclass(frozen=True)
class _Container:
    path: Path
    opening: str
    start: int
    phase: str
    key: str = ""
    index: int = 0
    watched_element: bool = False


@dataclass(frozen=True)
class _Token:
    start: int
    kind: str
    path: Path
    watched_element: bool = False


@dataclass(frozen=True)
class JsonCursor:
    position: int = 0
    containers: tuple[_Container, ...] = ()
    token: _Token | None = None
    done: bool = False


def _matches(path, patterns):
    return any(
        len(path) == len(pattern)
        and all(expected == actual or (expected is None and isinstance(actual, int))
                for actual, expected in zip(path, pattern))
        for pattern in patterns
    )


def _escape_end(text, start):
    """完整转义才输出。UTF-16 高代理项跨片段时等待后半个转义。"""
    if start + 1 == len(text):
        return None
    if text[start + 1] != "u":
        return start + 2
    end = start + 6
    if end > len(text):
        return None
    codepoint = int(text[start + 2:end], 16)
    if 0xD800 <= codepoint <= 0xDBFF:
        tail = text[end:end + 6]
        if not tail or tail == "\\" or (tail.startswith("\\u") and len(tail) < 6):
            return None
        if tail.startswith("\\u") and 0xDC00 <= int(tail[2:], 16) <= 0xDFFF:
            return end + 6
    return end


def extract_json_delta(
    text: str,
    cursor: JsonCursor = JsonCursor(),
    *,
    text_paths: tuple[PathPattern, ...] = (),
    array_paths: tuple[PathPattern, ...] = (),
    value_paths: tuple[PathPattern, ...] = (),
) -> tuple[JsonCursor, list[TextDelta | ElementStarted | ElementClosed]]:
    """调用方保留累计原文，并将上轮返回的游标传回。每次重试使用新游标。

    仅扫描新字符及上轮未写完的转义。目标数组的元素闭合时，解析该元素原文。
    """
    if cursor.done:
        return cursor, []
    position = cursor.position
    containers = list(cursor.containers)
    token = cursor.token
    events = []
    fragments = []

    def flush_text(path):
        if fragments:
            events.append(TextDelta(path, "".join(fragments)))
            fragments.clear()

    def close_element(path, start, end, watched):
        if watched:
            try:
                value = json.loads(text[start:end])
            except ValueError as exc:
                events.append(ElementClosed(path, None, str(exc)))
            else:
                events.append(ElementClosed(path, value))

    def push_container(path, start, watched=False):
        opening = text[start]
        phase = "key" if opening == "{" else "value"
        containers.append(_Container(path, opening, start, phase, watched_element=watched))

    if not containers:
        match = _ROOT.search(text, position)
        if match is None:
            return JsonCursor(position=len(text)), []
        position = match.start()
        # 等到可区分真正开头与附文中的括号，再固定根位置。
        if not text[position + 1:].strip():
            return JsonCursor(position=position), []
        push_container((), position)
        position += 1

    try:
        while position < len(text) and containers:
            frame = containers[-1]
            if token is not None:
                if token.kind == "scalar":
                    boundary = _SCALAR_STOP.search(text, position)
                    if boundary is None:
                        position = len(text)
                        break
                    position = boundary.start()
                    close_element(token.path, token.start, position, token.watched_element)
                    token = None
                    continue

                watch_text = token.kind == "string" and _matches(token.path, text_paths)
                special = _STRING_STOP.search(text, position)
                end = special.start() if special else len(text)
                if end > position and watch_text:
                    fragments.append(text[position:end])
                position = end
                if special is None:
                    break
                char = text[position]
                if char == "\\":
                    escape_end = _escape_end(text, position)
                    if escape_end is None:
                        break
                    decoded = json.loads('"' + text[position:escape_end] + '"')
                    if watch_text:
                        fragments.append(decoded)
                    position = escape_end
                    continue
                if char != '"':
                    raise ValueError("JSON 字符串包含未转义的控制字符")
                position += 1
                flush_text(token.path)
                if token.kind == "key":
                    key = json.loads(text[token.start:position])
                    containers[-1] = replace(frame, key=key, phase="colon")
                else:
                    close_element(token.path, token.start, position, token.watched_element)
                token = None
                continue

            char = text[position]
            if char.isspace():
                position += 1
                continue
            closing = "}" if frame.opening == "{" else "]"
            if char == closing and frame.phase in {
                "separator", "key" if frame.opening == "{" else "value",
            }:
                position += 1
                containers.pop()
                close_element(frame.path, frame.start, position, frame.watched_element)
                continue
            if frame.phase == "key" and char == '"':
                token = _Token(position, "key", frame.path)
            elif frame.phase == "colon" and char == ":":
                containers[-1] = replace(frame, phase="value")
            elif frame.phase == "separator" and char == ",":
                phase = "key" if frame.opening == "{" else "value"
                containers[-1] = replace(frame, phase=phase)
            elif frame.phase == "value":
                if char not in '{["tfn-0123456789':
                    raise ValueError(f"JSON 值的起始字符无效，位置 {position}")
                in_array = frame.opening == "["
                path = (*frame.path, frame.index if in_array else frame.key)
                watched = in_array and _matches(frame.path, array_paths)
                if watched:
                    events.append(ElementStarted(path))
                containers[-1] = replace(frame, phase="separator", index=frame.index + int(in_array))
                if char in "{[":
                    push_container(path, position, watched)
                else:
                    kind = "string" if char == '"' else "scalar"
                    token = _Token(position, kind, path, watched or _matches(path, value_paths))
            else:
                raise ValueError(f"JSON 结构字符无效，位置 {position}")
            position += 1

        if token is not None:
            flush_text(token.path)
    except ValueError as exc:
        if token is not None:
            flush_text(token.path)
        raise JsonScanError(str(exc), events) from exc
    return JsonCursor(position, tuple(containers), token, done=not containers), events
