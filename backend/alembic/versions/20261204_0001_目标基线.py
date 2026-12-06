"""目标基线：21 张应用表及 LangGraph 管理的 4 张表。

这是冻结的结构快照，不从当前 ORM 动态建表。只用于新空库。
LangGraph setup 使用自动提交连接，框架 DDL 不属于应用表迁移事务；
若 setup 失败，修复后重跑 upgrade，它会按 checkpoint_migrations 继续。
"""
import asyncio

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from core.checkpoint_schema import prepare_checkpoint_schema

revision = "20261204_0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    if op.get_context().as_sql:
        raise RuntimeError("基线包含 LangGraph setup，请连接新空库执行；不支持离线 SQL 部署")
    op.create_table('bidding_info',
    sa.Column('id', sa.UUID(), nullable=False),
    sa.Column('industry_id', sa.String(length=50), nullable=True, comment='行业ID'),
    sa.Column('bid_id', sa.String(length=100), nullable=True, comment='招投标项目ID'),
    sa.Column('title', sa.String(length=500), nullable=False, comment='项目标题'),
    sa.Column('notice_type', sa.String(length=50), nullable=True, comment='公告类型：招标/中标/采购等'),
    sa.Column('province', sa.String(length=50), nullable=True, comment='省份'),
    sa.Column('city', sa.String(length=50), nullable=True, comment='城市'),
    sa.Column('content', sa.Text(), nullable=True, comment='详细内容'),
    sa.Column('publish_time', sa.DateTime(timezone=True), nullable=True, comment='发布时间'),
    sa.Column('source', sa.String(length=200), server_default='81api', nullable=True, comment='数据来源'),
    sa.Column('collected_at', sa.DateTime(timezone=True), server_default=sa.text('clock_timestamp()'), nullable=True, comment='采集时间'),
    sa.Column('is_read', sa.Boolean(), server_default=sa.text('false'), nullable=True, comment='是否已读'),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('clock_timestamp()'), nullable=True),
    sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('clock_timestamp()'), nullable=True),
    sa.PrimaryKeyConstraint('id')
    )
    op.create_index(op.f('ix_bidding_info_bid_id'), 'bidding_info', ['bid_id'], unique=True)
    op.create_index(op.f('ix_bidding_info_industry_id'), 'bidding_info', ['industry_id'], unique=False)
    op.create_index(op.f('ix_bidding_info_notice_type'), 'bidding_info', ['notice_type'], unique=False)
    op.create_index(op.f('ix_bidding_info_province'), 'bidding_info', ['province'], unique=False)
    op.create_index(op.f('ix_bidding_info_publish_time'), 'bidding_info', ['publish_time'], unique=False)
    op.create_table('company_data',
    sa.Column('id', sa.UUID(), nullable=False),
    sa.Column('company_name', sa.String(length=200), nullable=False, comment='企业名称'),
    sa.Column('stock_code', sa.String(length=20), nullable=True, comment='股票代码'),
    sa.Column('industry', sa.String(length=100), nullable=True, comment='所属行业'),
    sa.Column('sub_industry', sa.String(length=100), nullable=True, comment='细分行业'),
    sa.Column('revenue', sa.Float(), nullable=True, comment='营收(亿元)'),
    sa.Column('net_profit', sa.Float(), nullable=True, comment='净利润(亿元)'),
    sa.Column('gross_margin', sa.Float(), nullable=True, comment='毛利率(%)'),
    sa.Column('market_cap', sa.Float(), nullable=True, comment='市值(亿元)'),
    sa.Column('employees', sa.Integer(), nullable=True, comment='员工数'),
    sa.Column('market_share', sa.Float(), nullable=True, comment='市场份额(%)'),
    sa.Column('year', sa.Integer(), nullable=True, comment='年份'),
    sa.Column('quarter', sa.Integer(), nullable=True, comment='季度'),
    sa.Column('data_source', sa.String(length=200), nullable=True, comment='数据来源'),
    sa.Column('extra_data', postgresql.JSONB(astext_type=sa.Text()), nullable=True, comment='扩展数据'),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('clock_timestamp()'), nullable=True),
    sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('clock_timestamp()'), nullable=True),
    sa.PrimaryKeyConstraint('id')
    )
    op.create_index(op.f('ix_company_data_company_name'), 'company_data', ['company_name'], unique=False)
    op.create_index(op.f('ix_company_data_industry'), 'company_data', ['industry'], unique=False)
    op.create_index(op.f('ix_company_data_year'), 'company_data', ['year'], unique=False)
    op.create_table('industry_news',
    sa.Column('id', sa.UUID(), nullable=False),
    sa.Column('industry_id', sa.String(length=50), nullable=True, comment='行业ID'),
    sa.Column('title', sa.String(length=500), nullable=False, comment='资讯标题'),
    sa.Column('content', sa.Text(), nullable=True, comment='资讯内容/摘要'),
    sa.Column('source', sa.String(length=200), nullable=True, comment='来源'),
    sa.Column('source_url', sa.Text(), nullable=True, comment='来源链接'),
    sa.Column('category', sa.String(length=50), server_default='新闻', nullable=True, comment='分类：政策/纪要/研报/新闻'),
    sa.Column('department', sa.String(length=200), nullable=True, comment='发布部门/机构'),
    sa.Column('publish_time', sa.DateTime(timezone=True), nullable=True, comment='发布时间'),
    sa.Column('collected_at', sa.DateTime(timezone=True), server_default=sa.text('clock_timestamp()'), nullable=True, comment='采集时间'),
    sa.Column('keywords', sa.String(length=500), nullable=True, comment='关键词'),
    sa.Column('is_read', sa.Boolean(), server_default=sa.text('false'), nullable=True, comment='是否已读'),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('clock_timestamp()'), nullable=True),
    sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('clock_timestamp()'), nullable=True),
    sa.PrimaryKeyConstraint('id')
    )
    op.create_index(op.f('ix_industry_news_category'), 'industry_news', ['category'], unique=False)
    op.create_index(op.f('ix_industry_news_industry_id'), 'industry_news', ['industry_id'], unique=False)
    op.create_index(op.f('ix_industry_news_publish_time'), 'industry_news', ['publish_time'], unique=False)
    op.create_table('industry_stats',
    sa.Column('id', sa.UUID(), nullable=False),
    sa.Column('industry_name', sa.String(length=100), nullable=False, comment='行业名称'),
    sa.Column('metric_name', sa.String(length=100), nullable=False, comment='指标名称'),
    sa.Column('metric_value', sa.Float(), nullable=False, comment='指标值'),
    sa.Column('unit', sa.String(length=50), nullable=True, comment='单位'),
    sa.Column('year', sa.Integer(), nullable=True, comment='年份'),
    sa.Column('quarter', sa.Integer(), nullable=True, comment='季度(1-4)'),
    sa.Column('month', sa.Integer(), nullable=True, comment='月份(1-12)'),
    sa.Column('region', sa.String(length=50), server_default='全国', nullable=True, comment='地区'),
    sa.Column('source', sa.String(length=200), nullable=True, comment='数据来源'),
    sa.Column('source_url', sa.Text(), nullable=True, comment='来源链接'),
    sa.Column('notes', sa.Text(), nullable=True, comment='备注说明'),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('clock_timestamp()'), nullable=True),
    sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('clock_timestamp()'), nullable=True),
    sa.PrimaryKeyConstraint('id')
    )
    op.create_index(op.f('ix_industry_stats_industry_name'), 'industry_stats', ['industry_name'], unique=False)
    op.create_index(op.f('ix_industry_stats_metric_name'), 'industry_stats', ['metric_name'], unique=False)
    op.create_index(op.f('ix_industry_stats_year'), 'industry_stats', ['year'], unique=False)
    op.create_table('news_collection_tasks',
    sa.Column('id', sa.UUID(), nullable=False),
    sa.Column('task_type', sa.String(length=50), nullable=False, comment='任务类型：news/bidding'),
    sa.Column('status', sa.String(length=20), nullable=True, comment='状态：pending/running/completed/failed'),
    sa.Column('total_collected', sa.Integer(), server_default='0', nullable=True, comment='采集数量'),
    sa.Column('error_message', sa.Text(), nullable=True, comment='错误信息'),
    sa.Column('started_at', sa.DateTime(timezone=True), nullable=True, comment='开始时间'),
    sa.Column('completed_at', sa.DateTime(timezone=True), nullable=True, comment='完成时间'),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('clock_timestamp()'), nullable=True),
    sa.CheckConstraint("status IN ('pending', 'running', 'completed', 'failed')", name='ck_news_collection_tasks_status'),
    sa.PrimaryKeyConstraint('id')
    )
    op.create_table('policy_data',
    sa.Column('id', sa.UUID(), nullable=False),
    sa.Column('policy_name', sa.String(length=500), nullable=False, comment='政策名称'),
    sa.Column('policy_number', sa.String(length=100), nullable=True, comment='政策文号'),
    sa.Column('department', sa.String(length=200), nullable=False, comment='发布部门'),
    sa.Column('level', sa.String(length=50), server_default='国家级', nullable=True, comment='政策级别(国家级/省级/市级)'),
    sa.Column('publish_date', sa.Date(), nullable=True, comment='发布日期'),
    sa.Column('effective_date', sa.Date(), nullable=True, comment='生效日期'),
    sa.Column('expiry_date', sa.Date(), nullable=True, comment='失效日期'),
    sa.Column('category', sa.String(length=100), nullable=True, comment='政策类别'),
    sa.Column('industry', sa.String(length=100), nullable=True, comment='相关行业'),
    sa.Column('summary', sa.Text(), nullable=True, comment='政策摘要'),
    sa.Column('key_points', postgresql.JSONB(astext_type=sa.Text()), nullable=True, comment='关键要点'),
    sa.Column('full_text_url', sa.Text(), nullable=True, comment='全文链接'),
    sa.Column('impact_level', sa.String(length=20), nullable=True, comment='影响程度(重大/一般/轻微)'),
    sa.Column('affected_entities', postgresql.JSONB(astext_type=sa.Text()), nullable=True, comment='受影响主体'),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('clock_timestamp()'), nullable=True),
    sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('clock_timestamp()'), nullable=True),
    sa.PrimaryKeyConstraint('id')
    )
    op.create_index(op.f('ix_policy_data_category'), 'policy_data', ['category'], unique=False)
    op.create_index(op.f('ix_policy_data_department'), 'policy_data', ['department'], unique=False)
    op.create_index(op.f('ix_policy_data_industry'), 'policy_data', ['industry'], unique=False)
    op.create_index(op.f('ix_policy_data_publish_date'), 'policy_data', ['publish_date'], unique=False)
    op.create_table('session_purges',
    sa.Column('session_id', sa.UUID(), nullable=False),
    sa.Column('user_id', sa.UUID(), nullable=False),
    sa.Column('task_ids', postgresql.ARRAY(sa.UUID()), nullable=False),
    sa.Column('status', sa.String(length=16), nullable=False),
    sa.Column('attempts', sa.Integer(), server_default='0', nullable=False),
    sa.Column('last_error', sa.Text(), nullable=True),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('clock_timestamp()'), nullable=False),
    sa.Column('completed_at', sa.DateTime(timezone=True), nullable=True),
    sa.CheckConstraint("status IN ('pending', 'done', 'failed')", name='ck_session_purges_status'),
    sa.CheckConstraint('attempts >= 0', name='ck_session_purges_attempts'),
    sa.PrimaryKeyConstraint('session_id')
    )
    op.create_table('users',
    sa.Column('id', sa.UUID(), nullable=False),
    sa.Column('username', sa.String(length=50), nullable=False),
    sa.Column('email', sa.String(length=100), nullable=False),
    sa.Column('hashed_password', sa.String(length=255), nullable=False),
    sa.Column('token_version', sa.Integer(), server_default='0', nullable=False),
    sa.Column('is_active', sa.Boolean(), server_default=sa.text('true'), nullable=True),
    sa.Column('is_superuser', sa.Boolean(), server_default=sa.text('false'), nullable=True),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('clock_timestamp()'), nullable=True),
    sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('clock_timestamp()'), nullable=True),
    sa.PrimaryKeyConstraint('id')
    )
    op.create_index(op.f('ix_users_email'), 'users', ['email'], unique=True)
    op.create_index(op.f('ix_users_username'), 'users', ['username'], unique=True)
    op.create_table('chat_sessions',
    sa.Column('id', sa.UUID(), nullable=False),
    sa.Column('user_id', sa.UUID(), nullable=True),
    sa.Column('title', sa.String(length=255), server_default='新对话', nullable=True),
    sa.Column('session_type', sa.String(length=50), server_default='chat', nullable=True),
    sa.Column('expires_at', sa.DateTime(timezone=True), nullable=False),
    sa.Column('semantic_context_summary', postgresql.JSONB(astext_type=sa.Text()), nullable=True),
    sa.Column('semantic_context_version', sa.Integer(), server_default='0', nullable=False),
    sa.Column('semantic_context_last_message_id', sa.UUID(), nullable=True),
    sa.Column('semantic_context_model', sa.String(length=64), nullable=True),
    sa.Column('semantic_context_status', sa.String(length=20), server_default='empty', nullable=False),
    sa.Column('semantic_context_last_error', sa.Text(), nullable=True),
    sa.Column('semantic_context_updated_at', sa.DateTime(timezone=True), nullable=True),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('clock_timestamp()'), nullable=True),
    sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('clock_timestamp()'), nullable=True),
    sa.CheckConstraint("semantic_context_status IN ('empty', 'ready', 'retry', 'failed')", name='ck_chat_sessions_summary_status'),
    sa.ForeignKeyConstraint(['user_id'], ['users.id'], ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id')
    )
    op.create_index(op.f('ix_chat_sessions_expires_at'), 'chat_sessions', ['expires_at'], unique=False)
    op.create_table('knowledge_bases',
    sa.Column('id', sa.UUID(), nullable=False),
    sa.Column('user_id', sa.UUID(), nullable=True),
    sa.Column('name', sa.String(length=255), nullable=False),
    sa.Column('description', sa.Text(), nullable=True),
    sa.Column('document_count', sa.Integer(), server_default='0', nullable=True),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('clock_timestamp()'), nullable=True),
    sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('clock_timestamp()'), nullable=True),
    sa.ForeignKeyConstraint(['user_id'], ['users.id'], ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id')
    )
    op.create_table('documents',
    sa.Column('id', sa.UUID(), nullable=False),
    sa.Column('knowledge_base_id', sa.UUID(), nullable=True),
    sa.Column('user_id', sa.UUID(), nullable=True),
    sa.Column('filename', sa.String(length=255), nullable=False),
    sa.Column('file_type', sa.String(length=50), nullable=True),
    sa.Column('file_size', sa.BigInteger(), nullable=True),
    sa.Column('file_path', sa.String(length=500), nullable=True),
    sa.Column('status', sa.String(length=50), nullable=True),
    sa.Column('chunk_count', sa.Integer(), server_default='0', nullable=True),
    sa.Column('error_message', sa.Text(), nullable=True),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('clock_timestamp()'), nullable=True),
    sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('clock_timestamp()'), nullable=True),
    sa.CheckConstraint("status IN ('pending', 'processing', 'completed', 'failed')", name='ck_documents_status'),
    sa.ForeignKeyConstraint(['knowledge_base_id'], ['knowledge_bases.id'], ondelete='CASCADE'),
    sa.ForeignKeyConstraint(['user_id'], ['users.id'], ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id')
    )
    op.create_table('session_summary_jobs',
    sa.Column('id', sa.UUID(), nullable=False),
    sa.Column('operation_type', sa.String(length=20), nullable=False),
    sa.Column('user_id', sa.UUID(), nullable=False),
    sa.Column('session_id', sa.UUID(), nullable=False),
    sa.Column('payload', postgresql.JSONB(astext_type=sa.Text()), nullable=False),
    sa.Column('idempotency_key', sa.String(length=255), nullable=False),
    sa.Column('status', sa.String(length=20), nullable=False),
    sa.Column('attempts', sa.Integer(), server_default='0', nullable=False),
    sa.Column('next_attempt_at', sa.DateTime(timezone=True), server_default=sa.text('clock_timestamp()'), nullable=False),
    sa.Column('locked_at', sa.DateTime(timezone=True), nullable=True),
    sa.Column('last_error', sa.Text(), nullable=True),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('clock_timestamp()'), nullable=False),
    sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('clock_timestamp()'), nullable=False),
    sa.CheckConstraint("operation_type = 'semantic_context'", name='ck_session_summary_jobs_operation'),
    sa.CheckConstraint("status IN ('pending', 'running', 'retry', 'succeeded', 'dead')", name='ck_session_summary_jobs_status'),
    sa.ForeignKeyConstraint(['session_id'], ['chat_sessions.id'], ondelete='CASCADE'),
    sa.ForeignKeyConstraint(['user_id'], ['users.id'], ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id'),
    sa.UniqueConstraint('idempotency_key', name='uq_session_summary_jobs_idempotency_key')
    )
    op.create_index('ix_session_summary_jobs_status_next_attempt', 'session_summary_jobs', ['status', 'next_attempt_at'], unique=False)
    op.create_index('uq_session_summary_jobs_active_semantic_context_session', 'session_summary_jobs', ['session_id'], unique=True, postgresql_where=sa.text("operation_type = 'semantic_context' AND status IN ('pending', 'running', 'retry')"))
    op.create_table('tasks',
    sa.Column('id', sa.UUID(), nullable=False),
    sa.Column('session_id', sa.UUID(), nullable=False),
    sa.Column('user_id', sa.UUID(), nullable=False),
    sa.Column('task_type', sa.String(length=16), nullable=False),
    sa.Column('turn_id', sa.UUID(), nullable=False),
    sa.Column('status', sa.String(length=16), nullable=False),
    sa.Column('next_event_seq', sa.Integer(), server_default='0', nullable=False),
    sa.Column('owner_id', sa.String(length=64), nullable=True),
    sa.Column('lease_until', sa.DateTime(timezone=True), nullable=True),
    sa.Column('fencing_token', sa.Integer(), server_default='0', nullable=False),
    sa.Column('cancel_requested_at', sa.DateTime(timezone=True), nullable=True),
    sa.Column('error_code', sa.String(length=64), nullable=True),
    sa.Column('error_message', sa.Text(), nullable=True),
    sa.Column('graph_version', sa.String(length=32), nullable=True),
    sa.Column('final_checkpoint_id', sa.String(length=64), nullable=True),
    sa.Column('delivered_event_id', sa.UUID(), nullable=True),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('clock_timestamp()'), nullable=False),
    sa.Column('started_at', sa.DateTime(timezone=True), nullable=True),
    sa.Column('finished_at', sa.DateTime(timezone=True), nullable=True),
    sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('clock_timestamp()'), nullable=False),
    sa.CheckConstraint("status IN ('queued', 'running', 'completed', 'failed', 'cancelled')", name='ck_tasks_status'),
    sa.CheckConstraint("task_type IN ('chat', 'research')", name='ck_tasks_type'),
    sa.CheckConstraint('fencing_token >= 0', name='ck_tasks_fencing_token'),
    sa.CheckConstraint('next_event_seq >= 0', name='ck_tasks_event_seq'),
    sa.ForeignKeyConstraint(['session_id'], ['chat_sessions.id'], ondelete='CASCADE'),
    sa.ForeignKeyConstraint(['user_id'], ['users.id'], ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id'),
    sa.UniqueConstraint('session_id', 'turn_id', name='uq_tasks_session_turn')
    )
    op.create_index('ix_tasks_status_lease', 'tasks', ['status', 'lease_until'], unique=False)
    op.create_index('ix_tasks_user_status', 'tasks', ['user_id', 'status'], unique=False)
    op.create_table('agent_contexts',
    sa.Column('id', sa.UUID(), nullable=False),
    sa.Column('task_id', sa.UUID(), nullable=False),
    sa.Column('agent_name', sa.String(length=64), nullable=False),
    sa.Column('context_key', sa.String(length=128), server_default='main', nullable=False),
    sa.Column('next_seq', sa.BigInteger(), server_default='0', nullable=False),
    sa.Column('summary', sa.Text(), server_default='', nullable=False),
    sa.Column('summary_version', sa.Integer(), server_default='0', nullable=False),
    sa.Column('covered_seq', sa.BigInteger(), server_default='0', nullable=False),
    sa.Column('summary_metadata', postgresql.JSONB(astext_type=sa.Text()), server_default='{}', nullable=False),
    sa.Column('offloaded_source_ids', postgresql.JSONB(astext_type=sa.Text()), server_default='[]', nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('clock_timestamp()'), nullable=False),
    sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('clock_timestamp()'), nullable=False),
    sa.ForeignKeyConstraint(['task_id'], ['tasks.id'], ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id'),
    sa.UniqueConstraint('task_id', 'agent_name', 'context_key', name='uq_agent_context_task')
    )
    op.create_table('agent_runs',
    sa.Column('id', sa.UUID(), nullable=False),
    sa.Column('task_id', sa.UUID(), nullable=False),
    sa.Column('agent_name', sa.String(length=64), nullable=False, comment='Agent 名称'),
    sa.Column('model', sa.String(length=64), nullable=True, comment='使用的模型'),
    sa.Column('phase', sa.String(length=32), nullable=True, comment='所处阶段 planning/researching/...'),
    sa.Column('iteration', sa.Integer(), server_default='0', nullable=True, comment='第几轮迭代'),
    sa.Column('temperature', sa.Float(), nullable=True, comment='温度参数'),
    sa.Column('json_mode', sa.Boolean(), nullable=True, comment='是否强制 JSON 输出'),
    sa.Column('prompt_tokens', sa.Integer(), nullable=True, comment='输入 token'),
    sa.Column('completion_tokens', sa.Integer(), nullable=True, comment='输出 token'),
    sa.Column('total_tokens', sa.Integer(), nullable=True, comment='总 token'),
    sa.Column('duration_ms', sa.Integer(), nullable=True, comment='耗时（毫秒）'),
    sa.Column('success', sa.Boolean(), server_default=sa.text('true'), nullable=True, comment='调用是否成功'),
    sa.Column('error_type', sa.String(length=128), nullable=True, comment='异常类名'),
    sa.Column('error_message', sa.Text(), nullable=True, comment='异常信息'),
    sa.Column('parse_ok', sa.Boolean(), nullable=True, comment='JSON 是否解析成功'),
    sa.Column('parse_strategy', sa.String(length=32), nullable=True, comment='命中哪层兜底: direct/code_block/braces/literal_eval/failed'),
    sa.Column('input_preview', sa.Text(), nullable=True, comment='输入截断快照'),
    sa.Column('output_preview', sa.Text(), nullable=True, comment='输出截断快照'),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('clock_timestamp()'), nullable=True),
    sa.ForeignKeyConstraint(['task_id'], ['tasks.id'], ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id')
    )
    op.create_index(op.f('ix_agent_runs_agent_name'), 'agent_runs', ['agent_name'], unique=False)
    op.create_index('ix_agent_runs_agent_success', 'agent_runs', ['agent_name', 'success'], unique=False)
    op.create_index(op.f('ix_agent_runs_created_at'), 'agent_runs', ['created_at'], unique=False)
    op.create_index(op.f('ix_agent_runs_success'), 'agent_runs', ['success'], unique=False)
    op.create_index('ix_agent_runs_task_created', 'agent_runs', ['task_id', 'created_at'], unique=False)
    op.create_index(op.f('ix_agent_runs_task_id'), 'agent_runs', ['task_id'], unique=False)
    op.create_table('chat_messages',
    sa.Column('id', sa.UUID(), nullable=False),
    sa.Column('session_id', sa.UUID(), nullable=True),
    sa.Column('turn_id', sa.UUID(), nullable=False),
    sa.Column('task_id', sa.UUID(), nullable=True),
    sa.Column('role', sa.String(length=20), nullable=False),
    sa.Column('content', sa.Text(), nullable=False),
    sa.Column('thinking', sa.Text(), nullable=True),
    sa.Column('references_data', postgresql.JSONB(astext_type=sa.Text()), nullable=True),
    sa.Column('image_results', postgresql.JSONB(astext_type=sa.Text()), nullable=True),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('clock_timestamp()'), nullable=True),
    sa.ForeignKeyConstraint(['session_id'], ['chat_sessions.id'], ondelete='CASCADE'),
    sa.ForeignKeyConstraint(['task_id'], ['tasks.id'], ondelete='SET NULL'),
    sa.PrimaryKeyConstraint('id'),
    sa.UniqueConstraint('session_id', 'turn_id', 'role', name='uq_chat_messages_session_turn_role')
    )
    op.create_index('ix_chat_messages_session_created', 'chat_messages', ['session_id', 'created_at'], unique=False)
    op.create_index('ix_chat_messages_task_id', 'chat_messages', ['task_id'], unique=False)
    op.create_table('research_budgets',
    sa.Column('task_id', sa.UUID(), nullable=False),
    sa.Column('policy', postgresql.JSONB(astext_type=sa.Text()), nullable=False),
    sa.Column('baseline', postgresql.JSONB(astext_type=sa.Text()), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('clock_timestamp()'), nullable=False),
    sa.ForeignKeyConstraint(['task_id'], ['tasks.id'], ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('task_id')
    )
    op.create_table('task_events',
    sa.Column('task_id', sa.UUID(), nullable=False),
    sa.Column('seq', sa.Integer(), nullable=False),
    sa.Column('event_type', sa.String(length=64), nullable=False),
    sa.Column('item_id', sa.String(length=128), nullable=True),
    sa.Column('parent_item_id', sa.String(length=128), nullable=True),
    sa.Column('item_type', sa.String(length=64), nullable=True),
    sa.Column('attempt', sa.Integer(), server_default='1', nullable=False),
    sa.Column('payload', postgresql.JSONB(astext_type=sa.Text()), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('clock_timestamp()'), nullable=False),
    sa.CheckConstraint('attempt >= 1', name='ck_task_events_attempt'),
    sa.CheckConstraint('seq >= 1', name='ck_task_events_seq'),
    sa.ForeignKeyConstraint(['task_id'], ['tasks.id'], ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('task_id', 'seq')
    )
    op.create_table('agent_messages',
    sa.Column('id', sa.UUID(), nullable=False),
    sa.Column('context_id', sa.UUID(), nullable=False),
    sa.Column('task_id', sa.UUID(), nullable=False),
    sa.Column('seq', sa.BigInteger(), nullable=False),
    sa.Column('kind', sa.String(length=32), nullable=False),
    sa.Column('call_id', sa.UUID(), nullable=False),
    sa.Column('invocation_id', sa.UUID(), nullable=False),
    sa.Column('node', sa.String(length=64), nullable=False),
    sa.Column('payload', postgresql.JSONB(astext_type=sa.Text()), nullable=False),
    sa.Column('content_hash', sa.String(length=64), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('clock_timestamp()'), nullable=False),
    sa.ForeignKeyConstraint(['context_id'], ['agent_contexts.id'], ondelete='CASCADE'),
    sa.ForeignKeyConstraint(['task_id'], ['tasks.id'], ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id'),
    sa.UniqueConstraint('context_id', 'seq', name='uq_agent_message_seq')
    )
    op.create_index(op.f('ix_agent_messages_task_id'), 'agent_messages', ['task_id'], unique=False)
    op.create_table('research_budget_attempts',
    sa.Column('attempt_id', sa.String(length=36), nullable=False),
    sa.Column('task_id', sa.UUID(), nullable=False),
    sa.Column('owner_id', sa.String(length=64), nullable=False),
    sa.Column('fencing_token', sa.Integer(), nullable=False),
    sa.Column('node', sa.String(length=32), nullable=False),
    sa.Column('phase', sa.String(length=32), nullable=False),
    sa.Column('agent', sa.String(length=64), nullable=False),
    sa.Column('started_at', sa.DateTime(timezone=True), nullable=False),
    sa.Column('lease_until', sa.DateTime(timezone=True), nullable=False),
    sa.Column('elapsed_seconds', sa.Float(), server_default='0', nullable=False),
    sa.Column('status', sa.String(length=16), nullable=False),
    sa.Column('fallback_tokens', sa.Integer(), server_default='0', nullable=False),
    sa.Column('fallback_calls', sa.Integer(), server_default='0', nullable=False),
    sa.CheckConstraint("status IN ('active', 'completed', 'failed', 'cancelled', 'abandoned')", name='ck_research_budget_attempts_status'),
    sa.ForeignKeyConstraint(['task_id'], ['research_budgets.task_id'], ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('attempt_id')
    )
    op.create_index('ix_research_budget_attempts_task', 'research_budget_attempts', ['task_id'], unique=False)
    op.create_table('research_budget_calls',
    sa.Column('call_id', sa.String(length=36), nullable=False),
    sa.Column('attempt_id', sa.String(length=36), nullable=False),
    sa.Column('model', sa.String(length=128), nullable=False),
    sa.Column('reserved_tokens', sa.Integer(), nullable=False),
    sa.Column('actual_tokens', sa.Integer(), nullable=True),
    sa.Column('status', sa.String(length=16), nullable=False),
    sa.CheckConstraint("status IN ('pending', 'completed', 'unknown')", name='ck_research_budget_calls_status'),
    sa.ForeignKeyConstraint(['attempt_id'], ['research_budget_attempts.attempt_id'], ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('call_id')
    )
    op.create_index('ix_research_budget_calls_attempt', 'research_budget_calls', ['attempt_id'], unique=False)

    # 明确传递 Alembic 的目标库，避免框架从环境变量误连其他库。
    url = op.get_bind().engine.url.set(drivername="postgresql")
    asyncio.run(prepare_checkpoint_schema(url.render_as_string(hide_password=False)))


def downgrade() -> None:
    # 本基线拥有新库中的框架表；先删除框架写入、分块和检查点，再删版本表。
    for table in ("checkpoint_writes", "checkpoint_blobs", "checkpoints", "checkpoint_migrations"):
        op.drop_table(table)
    op.drop_table('research_budget_calls')
    op.drop_table('research_budget_attempts')
    op.drop_table('agent_messages')
    op.drop_table('task_events')
    op.drop_table('research_budgets')
    op.drop_table('chat_messages')
    op.drop_table('agent_runs')
    op.drop_table('agent_contexts')
    op.drop_table('tasks')
    op.drop_table('session_summary_jobs')
    op.drop_table('documents')
    op.drop_table('knowledge_bases')
    op.drop_table('chat_sessions')
    op.drop_table('users')
    op.drop_table('session_purges')
    op.drop_table('policy_data')
    op.drop_table('news_collection_tasks')
    op.drop_table('industry_stats')
    op.drop_table('industry_news')
    op.drop_table('company_data')
    op.drop_table('bidding_info')
