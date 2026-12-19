"""为按任务和调用编号读取智能体历史增加索引。"""

from alembic import op

revision = "20261218_0002"
down_revision = "20261204_0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_index("ix_agent_messages_task_call_kind", "agent_messages", ["task_id", "call_id", "kind"])


def downgrade() -> None:
    op.drop_index("ix_agent_messages_task_call_kind", table_name="agent_messages")
