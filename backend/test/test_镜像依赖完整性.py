"""只解析镜像源码和依赖清单，检查时不执行应用代码。"""

import ast
from collections import defaultdict
import sys

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from eval.scripts.生成镜像依赖约束 import BACKEND, TARGET


# 同一个 Python 命名空间可由多个发行包提供，优先匹配较长的模块路径。
MODULE_PACKAGES = {
    "bs4": "beautifulsoup4",
    "dotenv": "python-dotenv",
    "jose": "python-jose",
    "langgraph.checkpoint": "langgraph-checkpoint",
    "langgraph.checkpoint.postgres": "langgraph-checkpoint-postgres",
    "llama_index.core": "llama-index-core",
    "llama_index.postprocessor.dashscope_rerank": "llama-index-postprocessor-dashscope-rerank",
}
OPTIONAL_PACKAGES = {
    "crawl4ai": ("requirements-crawl4ai.txt", "动态网页可由独立 sidecar 渲染，步骤 6 关闭此路径"),
    "langfuse": ("requirements-Langfuse埋点.txt", "INSTALL_LANGFUSE=1 时安装，步骤 6 关闭追踪"),
}


def imported_modules(tree, path):
    """遍历所有语法节点，包含函数体及 try/except 中的导入。"""
    nodes = list(ast.walk(tree))
    dynamic_calls = {"__import__", "builtins.__import__", "importlib.import_module"}
    for node in nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name, node.lineno
                if alias.name == "importlib" and alias.asname:
                    dynamic_calls.add(f"{alias.asname}.import_module")
                if alias.name == "builtins" and alias.asname:
                    dynamic_calls.add(f"{alias.asname}.__import__")
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            yield node.module, node.lineno
            for alias in node.names:
                if f"{node.module}.{alias.name}" in dynamic_calls:
                    dynamic_calls.add(alias.asname or alias.name)

    for node in nodes:
        if isinstance(node, ast.Call) and isinstance(node.func, (ast.Name, ast.Attribute)):
            if ast.unparse(node.func) not in dynamic_calls:
                continue
            module = node.args[0] if node.args else next(
                (arg.value for arg in node.keywords if arg.arg == "name"), None
            )
            assert isinstance(module, ast.Constant) and isinstance(module.value, str), (
                f"{path}:{node.lineno} 动态导入的模块名必须能静态核对，请使用字面量"
            )
            if not module.value.startswith("."):
                yield module.value, node.lineno


def package_for_module(module):
    parts = module.split(".")
    for end in range(len(parts), 0, -1):
        package = MODULE_PACKAGES.get(".".join(parts[:end]))
        if package:
            return package
    return canonicalize_name(parts[0])


def scan_image_imports():
    # 与 app/Dockerfile 的 Python 源码 COPY 对应。
    app = BACKEND / "app"
    sources = sorted([
        *app.rglob("*.py"),
        *(BACKEND / "eval/runtime").rglob("*.py"),
        BACKEND / "eval/__init__.py",
    ])
    # Dockerfile 把 /srv/backend 和 /srv/backend/app 都放入 PYTHONPATH。
    local_modules = {"app", "eval"} | {
        child.stem for child in app.iterdir() if child.is_dir() or child.suffix == ".py"
    }
    imports = defaultdict(lambda: defaultdict(list))
    for source in sources:
        path = source.relative_to(BACKEND.parent).as_posix()
        tree = ast.parse(source.read_bytes(), filename=path)
        for module, line in imported_modules(tree, path):
            top = module.split(".", 1)[0]
            if top not in local_modules and top not in sys.stdlib_module_names:
                imports[package_for_module(module)][module].append(f"{path}:{line}")
    return sources, imports


def read_requirements(filename):
    entries = (BACKEND / filename).read_text(encoding="utf-8").splitlines()
    requirements = [Requirement(line.partition("#")[0].strip()) for line in entries
                    if line.partition("#")[0].strip()]
    return {canonicalize_name(req.name): req for req in requirements
            if req.marker is None or req.marker.evaluate(TARGET)}


def test_镜像导入已声明且主依赖都有版本约束():
    _, imports = scan_image_imports()
    declared = read_requirements("requirements.txt")
    constraints = read_requirements("镜像依赖约束.txt")
    unresolved = []
    for package, modules in sorted(imports.items()):
        if package in declared:
            continue
        if package in OPTIONAL_PACKAGES:
            filename, reason = OPTIONAL_PACKAGES[package]
            if package in read_requirements(filename):
                continue
            unresolved.append(f"{package} 缺少可选声明 {filename}（{reason}）")
        else:
            for module, locations in sorted(modules.items()):
                unresolved.append(f"{locations[0]} 导入 {module}，请声明 {package}")
    assert not unresolved, "镜像导入缺少依赖声明\n" + "\n".join(unresolved)

    unpinned = []
    for package, req in sorted(declared.items()):
        constraint = constraints.get(package)
        specs = list(constraint.specifier) if constraint is not None else []
        if (len(specs) != 1 or specs[0].operator != "==" or "*" in specs[0].version
                or not req.specifier.contains(specs[0].version, prereleases=True)):
            unpinned.append(str(req))
    assert not unpinned, "请重新生成镜像依赖约束\n" + "\n".join(unpinned)


def test_扫描延迟可选和动态导入():
    source = """\
import importlib as loader
from importlib import import_module as load

def read():
    try:
        import trafilatura
    except ImportError:
        from bs4 import BeautifulSoup
    loader.import_module("lxml.html")
    load(name="PyPDF2")
    __import__("jsonschema")
    load(".internal", package="service")
"""
    imports = set(imported_modules(ast.parse(source), "样例.py"))
    assert imports == {
        ("importlib", 1), ("importlib", 2), ("trafilatura", 6), ("bs4", 8),
        ("lxml.html", 9), ("PyPDF2", 10), ("jsonschema", 11),
    }
