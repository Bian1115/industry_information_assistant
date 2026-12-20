"""从后端虚拟环境读取安装元数据，输出 Linux CPU 镜像使用的约束。"""

from collections import deque
from importlib.metadata import distributions
from pathlib import Path
import sys

from packaging.markers import default_environment
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name


BACKEND = Path(__file__).resolve().parents[2]
TARGET = dict(
    default_environment(), os_name="posix", sys_platform="linux", platform_system="Linux",
    platform_machine="aarch64", platform_release="", platform_version="",
    implementation_name="cpython", platform_python_implementation="CPython",
    implementation_version="3.11.7", python_full_version="3.11.7", python_version="3.11",
)
# 镜像保留 Milvus 2.3 的 SDK；其 grpcio 上限及 pkg_resources 也要求使用参考环境版本。
PY311_REFERENCE = {"pymilvus", "grpcio", "setuptools"}
# PyPI 的 torch 元数据还声明了 Linux GPU 依赖，镜像取自独立的 CPU 索引。
TORCH_GPU_PACKAGES = {"cuda-toolkit", "cuda-bindings", "triton"}


def by_name(packages):
    return {canonicalize_name(pkg.metadata["Name"]): pkg for pkg in packages}


def supports_target(package):
    python = SpecifierSet(package.metadata.get("Requires-Python", ""))
    return TARGET["python_full_version"] in python


def main():
    local = by_name(distributions())
    reference_path = BACKEND / ".venv-eval-py311/lib/python3.11/site-packages"
    reference = by_name(distributions(path=[str(reference_path)]))
    roots = (BACKEND / "requirements.txt").read_text(encoding="utf-8").splitlines()
    requirements = [Requirement(line) for line in roots if line.strip() and not line.lstrip().startswith("#")]
    pending = deque(req for req in requirements if not req.marker or req.marker.evaluate(dict(TARGET, extra="")))
    checked = set()
    pins = {}
    reference_pins = set()

    while pending:
        requirement = pending.popleft()
        name = canonicalize_name(requirement.name)
        package = local.get(name)
        if name in PY311_REFERENCE or package is None or not supports_target(package):
            package = reference.get(name)
            reference_pins.add(name)
        if package is None:
            raise SystemExit(f"缺少 {name} 的安装元数据，请先补齐后再生成")
        version = package.version
        if name == "torch":
            version = version.split("+", 1)[0] + "+cpu"
        if version not in requirement.specifier:
            raise SystemExit(f"{requirement} 与候选版本 {version} 冲突")
        if not supports_target(package):
            raise SystemExit(f"{name}=={version} 不支持 Python 3.11.7，请核对参考版本")
        pins[name] = version

        for extra in {"", *requirement.extras}:
            if (name, extra) in checked:
                continue
            checked.add((name, extra))
            for entry in package.requires or []:
                dependency = Requirement(entry)
                if dependency.marker and not dependency.marker.evaluate(dict(TARGET, extra=extra)):
                    continue
                dependency_name = canonicalize_name(dependency.name)
                if name == "torch" and (dependency_name in TORCH_GPU_PACKAGES or dependency_name.startswith("nvidia-")):
                    continue
                pending.append(dependency)

    print("# 由 backend/eval/scripts/生成镜像依赖约束.py 生成。目标为 Linux CPU / CPython 3.11.7。")
    print("# 基于 backend/.venv，Python 3.11 例外和额外传递依赖见生成日志及部署说明。")
    for name, version in sorted(pins.items()):
        print(f"{name}=={version}")
        if name in reference_pins:
            print(f"{name}=={version}：Python 3.11 参考环境", file=sys.stderr)
        elif name == "torch":
            print(f"{name}=={version}：后端 .venv 的版本号，使用 CPU wheel", file=sys.stderr)
    print(f"共 {len(pins)} 个运行依赖。", file=sys.stderr)


if __name__ == "__main__":
    main()
