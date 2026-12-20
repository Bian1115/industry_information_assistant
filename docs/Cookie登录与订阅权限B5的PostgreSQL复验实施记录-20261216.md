# Cookie 登录与订阅权限 B5 的 PostgreSQL 复验实施记录

评估日期为 2026-12-16。评估对象为步骤 1 的补充验收项 B5，覆盖 `backend/test/test_Cookie登录与订阅权限.py` 的 30 个现有用例和新增的离线数据库护栏测试。SQLite 两轮都使用项目虚拟环境和 `pytest -q -p no:cacheprovider`，清除 `COOKIE_ACCEPTANCE_PG`、`DATABASE_URL`、`STAGE3_POSTGRES`。修改前从仓库根运行，修改后从 `backend/` 运行，以验证复验命令将使用的工作目录。本轮没有连接 PostgreSQL 或调用真实模型。

## 实施改动

- 验收应用仅在 `COOKIE_ACCEPTANCE_PG=1` 时读取 `DATABASE_URL`。应用先调用仓库的 `validate_sqlalchemy_target`，再要求数据库类型为 PostgreSQL、库名以 `流式步骤4验收_` 开头，而且 URL 查询参数不能把实际库名改成另一库。通过校验后，应用才创建 SQLAlchemy 引擎，由引擎为后续操作提供数据库连接。默认仍创建独立的内存 SQLite 库，沿用原有建表及类型映射。 [Cookie 鉴权验收应用](../backend/test/Cookie鉴权验收应用.py)
- PostgreSQL 模式使用 Alembic 预先建好的表。每次 pytest 夹具创建应用时，应用先对 ORM 中验收直接写入的 `users`、`chat_sessions`、`tasks` 发出 `TRUNCATE ... RESTART IDENTITY CASCADE`，由数据库清空这些表及引用它们的业务表。应用再依次插入原有的 2 个用户、3 个会话和 2 个任务。清空与种子插入共用同一次事务提交。按现有迁移与检查点表定义，`alembic_version` 和 LangGraph 检查点表没有指向这些种子表的外键，不在清空范围内。应用创建失败时释放引擎，HTTP 测试结束后由测试的清理代码释放引擎。复验沿用原有 30 个用例和断言。 [Cookie 测试](../backend/test/test_Cookie登录与订阅权限.py)
- pytest 在 Cookie 开关开启时，仅放行与 `DATABASE_URL` 的库名、主机、端口和账号一致的前缀验收库，因此复验命令只需 Cookie 开关。新增离线用例使用引擎创建函数替身，核对不合规目标在引擎创建前即被拒绝。 [pytest 数据库护栏](../backend/conftest.py) · [新增离线用例](../backend/test/test_Cookie验收数据库护栏.py)

## 已测量

| 运行 | 通过 | 失败 | 警告 | 耗时 | 原始输出 |
| --- | ---: | ---: | ---: | ---: | --- |
| SQLite 修改前 | 30 | 0 | 29 | 13.03 秒 | [pytest 日志](../backend/eval/data/Cookie权限PG复验实施-20261216-01/SQLite基线.txt) · [JUnit XML](../backend/eval/data/Cookie权限PG复验实施-20261216-01/SQLite基线.xml) |
| SQLite 修改后 | 30 | 0 | 29 | 13.17 秒 | [pytest 日志](../backend/eval/data/Cookie权限PG复验实施-20261216-01/SQLite改后.txt) · [JUnit XML](../backend/eval/data/Cookie权限PG复验实施-20261216-01/SQLite改后.xml) |
| 新增离线护栏 | 4 | 0 | 6 | 1.98 秒 | [pytest 日志](../backend/eval/data/Cookie权限PG复验实施-20261216-01/离线护栏.txt) · [JUnit XML](../backend/eval/data/Cookie权限PG复验实施-20261216-01/离线护栏.xml) |
| 现有临时库护栏回归 | 23 | 0 | 4 | 2.17 秒 | [pytest 日志](../backend/eval/data/Cookie权限PG复验实施-20261216-01/既有临时库护栏.txt) · [JUnit XML](../backend/eval/data/Cookie权限PG复验实施-20261216-01/既有临时库护栏.xml) |

SQLite 的 30 个用例逐项相同。登录、注册、身份验证与退出共 11 项通过，会话列表与访问控制 1 项通过，订阅归属与异常数据 9 项通过，跨源写入和 CORS 策略 9 项通过。两轮均无失败用例，弃用警告数量相同。 [SQLite 逐项对比](../backend/eval/data/Cookie权限PG复验实施-20261216-01/SQLite逐项对比.json)

离线拒绝样例包括正式库 `industry_assistant_新`、非验收库 `industry_assistant_重建开发`、表面带验收前缀但通过 `?dbname=other` 指向其他库的 URL，以及带验收前缀的 SQLite URL。四种输入均在创建引擎前抛出预期错误。现有临时库护栏回归覆盖了建连前拒绝正式库和临时库脚本的清理分支。 [新增护栏日志](../backend/eval/data/Cookie权限PG复验实施-20261216-01/离线护栏.txt) · [既有护栏日志](../backend/eval/data/Cookie权限PG复验实施-20261216-01/既有临时库护栏.txt)

另用替身检查 PostgreSQL 分支。pytest 把指定临时库的建连请求交给驱动替身，并在调用驱动前拦截不同端口的目标。数据库会话替身记录了清空、插入固定种子和提交的顺序。模拟清空失败时，应用跳过种子插入并释放引擎。 [PostgreSQL 路径替身日志](../backend/eval/data/Cookie权限PG复验实施-20261216-01/PostgreSQL路径替身检查.txt)

## 间接推断与尚未评估

根据现有迁移，数据库提供这三个种子表所需的 UUID、JSONB、默认值和外键。按这些定义，验收应用可以直接使用迁移后的表。替身能验证应用发送的语句和顺序，真实 PostgreSQL 执行清空的效果、固定种子能否反复插入，以及 30 个 HTTP 用例能否全部通过，均待临时库复验。当前结论是 SQLite 回归和离线护栏通过。

## Claude 临时库复验命令

在仓库根执行下方命令，由本机环境提供 `STAGE2_POSTGRES_ADMIN_URL`，指向有临时库创建和删除权限的 `postgres` 管理库。临时库脚本把 Alembic 迁移子进程的工作目录设为 `backend/`。`--` 之后的验收子进程继承调用目录，因此示例在子进程内显式切到 `backend/`，再使用相对于该目录的 `.venv/bin/python` 和 `test/...`。脚本负责把本轮 `DATABASE_URL` 和 `POSTGRES_*` 注入子进程。 [验收临时库脚本](../backend/eval/scripts/验收临时库.py)

```bash
backend/.venv/bin/python backend/eval/scripts/验收临时库.py \
  --输出目录 backend/eval/data/Cookie权限PG临时库复验 -- \
  sh -c 'cd backend && exec env COOKIE_ACCEPTANCE_PG=1 .venv/bin/python -m pytest -q -p no:cacheprovider test/test_Cookie登录与订阅权限.py'
```

复验时保留 pytest 原始输出，并与本记录的 30 个 SQLite 用例逐项对照。如果 PostgreSQL 复验出现数据库差异，先记录失败用例、错误和原因，再决定是否调整断言。
