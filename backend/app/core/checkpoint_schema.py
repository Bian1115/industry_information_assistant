"""只负责 LangGraph 建表，迁移不必导入研究服务及其模型调用代码。"""
import logging

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver


async def prepare_checkpoint_schema(database_url: str) -> None:
    """部署者把迁移目标库传给 saver；saver 用独立的自动提交连接创建框架表。"""
    async with AsyncPostgresSaver.from_conn_string(database_url) as saver:
        await saver.setup()
    logging.getLogger(__name__).info("LangGraph 检查点表结构已就绪")
