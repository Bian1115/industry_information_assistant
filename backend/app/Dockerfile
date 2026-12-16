FROM python:3.11.7-slim

WORKDIR /srv/backend/app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/srv/backend:/srv/backend/app \
    QWEN_TOKENIZER_MODEL=/opt/qwen-tokenizer

COPY requirements.txt requirements-Langfuse埋点.txt 镜像依赖约束.txt /srv/backend/
# 先从 PyTorch 索引安装 CPU wheel，再由 PyPI 解析其余运行依赖。
RUN pip install --no-cache-dir --no-deps --index-url https://download.pytorch.org/whl/cpu \
        -c /srv/backend/镜像依赖约束.txt 'torch>=2.6,<3' \
    && pip install --no-cache-dir -c /srv/backend/镜像依赖约束.txt -r /srv/backend/requirements.txt

# 构建时验证静态 HTML 和文本 PDF 所需的模块能在镜像内导入。
RUN python -c "import trafilatura; from lxml.html.clean import Cleaner; from bs4 import BeautifulSoup; from PyPDF2 import PdfReader"

ARG INSTALL_LANGFUSE=0
RUN if [ "$INSTALL_LANGFUSE" = 1 ]; then \
        pip install --no-cache-dir -c /srv/backend/镜像依赖约束.txt -r /srv/backend/requirements-Langfuse埋点.txt; \
    fi

COPY app/ /srv/backend/app/
COPY eval/__init__.py /srv/backend/eval/__init__.py
COPY eval/runtime/ /srv/backend/eval/runtime/

# 构建时下载 tokenizer 并从本地文件自检，应用启动时再预热。
RUN python scripts/download_qwen_tokenizer.py --output "$QWEN_TOKENIZER_MODEL" \
    && python -c "from transformers import AutoTokenizer; import os; AutoTokenizer.from_pretrained(os.environ['QWEN_TOKENIZER_MODEL'], use_fast=True, local_files_only=True)"

EXPOSE 8000
CMD ["python", "scripts/容器启动.py"]
