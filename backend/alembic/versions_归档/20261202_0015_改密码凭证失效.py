"""用户凭证版本支持改密码后拒绝此前签发的所有登录凭证。"""

from alembic import op
import sqlalchemy as sa

revision = "20261202_0015"
down_revision = "20261014_0014"
branch_labels = None
depends_on = None


def upgrade():
    # 0002 在空库中直接创建当前 ORM 表；该路径已经包含此列。
    columns = {column["name"] for column in sa.inspect(op.get_bind()).get_columns("users")}
    if "token_version" not in columns:
        op.add_column("users", sa.Column("token_version", sa.Integer(), nullable=False, server_default="0"))


def downgrade():
    op.drop_column("users", "token_version")
