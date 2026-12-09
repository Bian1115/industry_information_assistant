"""只供隔离测试使用：按外键顺序创建用户、会话、任务和本轮提问。"""
from uuid import UUID, uuid4
from models import User, ChatSession, ChatMessage, Task


def seed_task(db, *, task_id=None, session_id=None, user_id=None, turn_id=None,
              owner_id=None, fencing_token=0, lease_until=None, status="queued"):
    uid, sid, tid, turn = [UUID(str(x)) if x else uuid4() for x in (user_id, session_id, task_id, turn_id)]
    if db.get(User, uid) is None:
        db.add(User(id=uid, username=str(uid), email=f"{uid}@example.invalid", hashed_password="test"))
        db.flush()
    if db.get(ChatSession, sid) is None:
        db.add(ChatSession(id=sid, user_id=uid))
        db.flush()
    task = Task(id=tid, session_id=sid, user_id=uid, turn_id=turn, task_type="research", status=status,
                input_payload={"query":"固定研究问题", "research_context":{}}, attempt=1 if fencing_token else 0,
                owner_id=owner_id, fencing_token=fencing_token, lease_until=lease_until)
    db.add(task)
    db.flush()
    db.add(ChatMessage(session_id=sid, turn_id=turn, task_id=tid, role="user", content="固定研究问题"))
    db.flush()
    return task
