"""Cookie 的 PostgreSQL 开关必须在创建引擎前拒绝不安全的目标。"""

from pathlib import Path
import sys
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import Cookie鉴权验收应用 as acceptance
from eval.runtime.数据库护栏 import 验收库前缀


@pytest.mark.parametrize(('database_url', 'message'), [
    ('postgresql://localhost/industry_assistant_新', '禁止连接正式库'),
    ('postgresql://localhost/industry_assistant_重建开发', 验收库前缀),
    (f'postgresql://localhost/{验收库前缀}abc?dbname=other', 验收库前缀),
    (f'sqlite:///{验收库前缀}abc', 验收库前缀),
], ids=['正式库', '其他库', '查询参数覆盖库名', '非PostgreSQL'])
def test_postgres_mode_rejects_invalid_target_before_engine(monkeypatch, database_url, message):
    monkeypatch.setenv('COOKIE_ACCEPTANCE_PG', '1')
    monkeypatch.setenv('DATABASE_URL', database_url)
    create_engine = Mock(side_effect=AssertionError('不安全的数据库 URL 不得创建引擎'))
    monkeypatch.setattr(acceptance, 'create_engine', create_engine)

    with pytest.raises(ValueError, match=message):
        acceptance.create_acceptance_app()

    create_engine.assert_not_called()
