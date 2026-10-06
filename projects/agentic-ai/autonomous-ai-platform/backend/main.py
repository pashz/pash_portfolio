"""
Autonomous AI Platform - FastAPI Backend
Zahid Pasha, 2025
"""
import os
import json
import logging
from datetime import datetime
from typing import List, Dict, Optional, Any
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Depends, WebSocket, WebSocketDisconnect, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sqlalchemy import create_engine, Column, String, Integer, DateTime, JSON, Float, Boolean, Text
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Session
import redis.asyncio as redis
from jose import jwt, JWTError
from passlib.context import CryptContext
import asyncio
from enum import Enum

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Database setup
SQLALCHEMY_DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://user:pass@localhost/agent_platform")
engine = create_engine(SQLALCHEMY_DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

# Redis setup
redis_client = redis.Redis(host=os.getenv("REDIS_HOST", "localhost"), port=6379, decode_responses=True)

# Auth
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
SECRET_KEY = os.getenv("SECRET_KEY", "dev-secret-key")
ALGORITHM = "HS256"


class AgentStatus(str, Enum):
    IDLE = "idle"
    RUNNING = "running"
    PAUSED = "paused"
    ERROR = "error"
    COMPLETED = "completed"


class AgentModel(Base):
    __tablename__ = "agents"

    id = Column(String, primary_key=True)
    name = Column(String, nullable=False)
    description = Column(Text)
    agent_type = Column(String, nullable=False)  # crewai, autogen, langgraph, custom
    config = Column(JSON, default=dict)
    status = Column(String, default=AgentStatus.IDLE)
    created_by = Column(String, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    cost_usd = Column(Float, default=0.0)
    total_tasks = Column(Integer, default=0)
    success_rate = Column(Float, default=0.0)
    last_run_at = Column(DateTime, nullable=True)
    metadata = Column(JSON, default=dict)


class TaskModel(Base):
    __tablename__ = "tasks"

    id = Column(String, primary_key=True)
    agent_id = Column(String, nullable=False)
    name = Column(String, nullable=False)
    description = Column(Text)
    status = Column(String, default="pending")
    input_data = Column(JSON, default=dict)
    output_data = Column(JSON, nullable=True)
    cost_usd = Column(Float, default=0.0)
    tokens_used = Column(Integer, default=0)
    execution_time_ms = Column(Integer, default=0)
    created_at = Column(DateTime, default=datetime.utcnow)
    started_at = Column(DateTime, nullable=True)
    completed_at = Column(DateTime, nullable=True)
    error_message = Column(Text, nullable=True)
    requires_approval = Column(Boolean, default=False)
    approved = Column(Boolean, nullable=True)
    approved_by = Column(String, nullable=True)


class ExecutionLog(Base):
    __tablename__ = "execution_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    task_id = Column(String, nullable=False)
    agent_id = Column(String, nullable=False)
    level = Column(String, nullable=False)  # INFO, WARNING, ERROR, DEBUG
    message = Column(Text, nullable=False)
    timestamp = Column(DateTime, default=datetime.utcnow)
    metadata = Column(JSON, default=dict)


# Create tables
Base.metadata.create_all(bind=engine)


# Pydantic models
class AgentCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=100)
    description: Optional[str] = None
    agent_type: str = Field(..., pattern="^(crewai|autogen|langgraph|custom)$")
    config: Dict[str, Any] = Field(default_factory=dict)


class AgentResponse(BaseModel):
    id: str
    name: str
    description: Optional[str]
    agent_type: str
    status: str
    created_at: datetime
    cost_usd: float
    total_tasks: int
    success_rate: float


class TaskCreate(BaseModel):
    name: str
    description: Optional[str] = None
    input_data: Dict[str, Any] = Field(default_factory=dict)
    requires_approval: bool = False


class TaskResponse(BaseModel):
    id: str
    agent_id: str
    name: str
    status: str
    cost_usd: float
    tokens_used: int
    execution_time_ms: int
    created_at: datetime
    requires_approval: bool
    approved: Optional[bool]


class CostBudget(BaseModel):
    daily_limit: float = 100.0
    monthly_limit: float = 1000.0
    alert_threshold: float = 0.8


# Dependency
async def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


async def get_current_user(websocket: WebSocket = None) -> str:
    """Simplified auth - in production, validate JWT from headers/cookies."""
    return "user_123"  # Placeholder


# WebSocket manager for real-time updates
class ConnectionManager:
    def __init__(self):
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        self.active_connections.remove(websocket)

    async def broadcast(self, message: dict):
        disconnected = []
        for connection in self.active_connections:
            try:
                await connection.send_json(message)
            except Exception:
                disconnected.append(connection)
        for conn in disconnected:
            self.active_connections.remove(conn)

manager = ConnectionManager()


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting Autonomous AI Platform...")
    # Initialize any background services
    yield
    logger.info("Shutting down...")
    await redis_client.close()

app = FastAPI(
    title="Autonomous AI Platform",
    description="Production-grade platform for deploying and managing AI agents",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "https://agent-platform.zahidpasha.dev"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ===== Agent Management Endpoints =====

@app.post("/api/v1/agents", response_model=AgentResponse)
async def create_agent(agent: AgentCreate, db: Session = Depends(get_db)):
    import uuid
    agent_id = f"agent_{uuid.uuid4().hex[:8]}"

    db_agent = AgentModel(
        id=agent_id,
        name=agent.name,
        description=agent.description,
        agent_type=agent.agent_type,
        config=agent.config,
        created_by="user_123",
        status=AgentStatus.IDLE
    )
    db.add(db_agent)
    db.commit()
    db.refresh(db_agent)

    # Cache in Redis
    await redis_client.hset(f"agent:{agent_id}", mapping={
        "name": agent.name,
        "type": agent.agent_type,
        "status": AgentStatus.IDLE,
        "config": json.dumps(agent.config)
    })

    logger.info(f"Agent created: {agent_id} ({agent.name})")
    return AgentResponse(
        id=db_agent.id,
        name=db_agent.name,
        description=db_agent.description,
        agent_type=db_agent.agent_type,
        status=db_agent.status,
        created_at=db_agent.created_at,
        cost_usd=db_agent.cost_usd,
        total_tasks=db_agent.total_tasks,
        success_rate=db_agent.success_rate
    )


@app.get("/api/v1/agents", response_model=List[AgentResponse])
async def list_agents(skip: int = 0, limit: int = 100, db: Session = Depends(get_db)):
    agents = db.query(AgentModel).offset(skip).limit(limit).all()
    return [
        AgentResponse(
            id=a.id, name=a.name, description=a.description,
            agent_type=a.agent_type, status=a.status,
            created_at=a.created_at, cost_usd=a.cost_usd,
            total_tasks=a.total_tasks, success_rate=a.success_rate
        ) for a in agents
    ]


@app.get("/api/v1/agents/{agent_id}", response_model=AgentResponse)
async def get_agent(agent_id: str, db: Session = Depends(get_db)):
    agent = db.query(AgentModel).filter(AgentModel.id == agent_id).first()
    if not agent:
        raise HTTPException(status_code=404, detail="Agent not found")
    return AgentResponse(
        id=agent.id, name=agent.name, description=agent.description,
        agent_type=agent.agent_type, status=agent.status,
        created_at=agent.created_at, cost_usd=agent.cost_usd,
        total_tasks=agent.total_tasks, success_rate=agent.success_rate
    )


@app.delete("/api/v1/agents/{agent_id}")
async def delete_agent(agent_id: str, db: Session = Depends(get_db)):
    agent = db.query(AgentModel).filter(AgentModel.id == agent_id).first()
    if not agent:
        raise HTTPException(status_code=404, detail="Agent not found")

    # Check for running tasks
    running_tasks = db.query(TaskModel).filter(
        TaskModel.agent_id == agent_id,
        TaskModel.status.in_(["pending", "running"])
    ).count()

    if running_tasks > 0:
        raise HTTPException(status_code=400, detail="Cannot delete agent with running tasks")

    db.delete(agent)
    db.commit()
    await redis_client.delete(f"agent:{agent_id}")

    return {"message": f"Agent {agent_id} deleted"}


# ===== Task Execution Endpoints =====

@app.post("/api/v1/agents/{agent_id}/tasks", response_model=TaskResponse)
async def create_task(agent_id: str, task: TaskCreate, background_tasks: BackgroundTasks, db: Session = Depends(get_db)):
    agent = db.query(AgentModel).filter(AgentModel.id == agent_id).first()
    if not agent:
        raise HTTPException(status_code=404, detail="Agent not found")

    import uuid
    task_id = f"task_{uuid.uuid4().hex[:8]}"

    db_task = TaskModel(
        id=task_id,
        agent_id=agent_id,
        name=task.name,
        description=task.description,
        input_data=task.input_data,
        requires_approval=task.requires_approval,
        status="pending"
    )
    db.add(db_task)
    db.commit()

    # Check budget before execution
    daily_cost = db.query(TaskModel).filter(
        TaskModel.agent_id == agent_id,
        TaskModel.created_at >= datetime.utcnow().replace(hour=0, minute=0, second=0)
    ).with_entities(TaskModel.cost_usd).all()
    daily_total = sum(c[0] for c in daily_cost)

    if daily_total > 100.0:  # Daily budget limit
        db_task.status = "blocked"
        db_task.error_message = "Daily budget limit exceeded"
        db.commit()
        raise HTTPException(status_code=429, detail="Daily budget limit exceeded")

    if task.requires_approval:
        db_task.status = "awaiting_approval"
        db.commit()
        # Notify via WebSocket
        await manager.broadcast({
            "type": "approval_required",
            "task_id": task_id,
            "agent_id": agent_id,
            "task_name": task.name,
            "timestamp": datetime.utcnow().isoformat()
        })
        return TaskResponse(
            id=db_task.id, agent_id=db_task.agent_id, name=db_task.name,
            status=db_task.status, cost_usd=db_task.cost_usd,
            tokens_used=db_task.tokens_used, execution_time_ms=db_task.execution_time_ms,
            created_at=db_task.created_at, requires_approval=db_task.requires_approval,
            approved=db_task.approved
        )

    # Execute in background
    background_tasks.add_task(execute_task, task_id, agent_id)

    return TaskResponse(
        id=db_task.id, agent_id=db_task.agent_id, name=db_task.name,
        status=db_task.status, cost_usd=db_task.cost_usd,
        tokens_used=db_task.tokens_used, execution_time_ms=db_task.execution_time_ms,
        created_at=db_task.created_at, requires_approval=db_task.requires_approval,
        approved=db_task.approved
    )


async def execute_task(task_id: str, agent_id: str):
    """Background task execution with monitoring and cost tracking."""
    db = SessionLocal()
    try:
        task = db.query(TaskModel).filter(TaskModel.id == task_id).first()
        agent = db.query(AgentModel).filter(AgentModel.id == agent_id).first()

        if not task or not agent:
            logger.error(f"Task or agent not found: {task_id}, {agent_id}")
            return

        task.status = "running"
        task.started_at = datetime.utcnow()
        agent.status = AgentStatus.RUNNING
        db.commit()

        # Broadcast status update
        await manager.broadcast({
            "type": "task_started",
            "task_id": task_id,
            "agent_id": agent_id,
            "timestamp": datetime.utcnow().isoformat()
        })

        # Simulate agent execution (in production, this would invoke CrewAI/AutoGen/LangGraph)
        start_time = datetime.utcnow().timestamp()

        # Placeholder execution logic
        await asyncio.sleep(2)  # Simulate work

        # Simulate cost and token usage
        cost = 0.05  # Simulated cost in USD
        tokens = 1500  # Simulated token usage

        execution_time = int((datetime.utcnow().timestamp() - start_time) * 1000)

        task.status = "completed"
        task.output_data = {"result": "Task executed successfully", "summary": "Generated output"}
        task.cost_usd = cost
        task.tokens_used = tokens
        task.execution_time_ms = execution_time
        task.completed_at = datetime.utcnow()

        agent.status = AgentStatus.IDLE
        agent.cost_usd += cost
        agent.total_tasks += 1
        agent.last_run_at = datetime.utcnow()

        # Update success rate
        completed = db.query(TaskModel).filter(
            TaskModel.agent_id == agent_id,
            TaskModel.status == "completed"
        ).count()
        total = db.query(TaskModel).filter(TaskModel.agent_id == agent_id).count()
        agent.success_rate = completed / total if total > 0 else 0.0

        db.commit()

        await manager.broadcast({
            "type": "task_completed",
            "task_id": task_id,
            "agent_id": agent_id,
            "cost_usd": cost,
            "tokens_used": tokens,
            "execution_time_ms": execution_time,
            "timestamp": datetime.utcnow().isoformat()
        })

        logger.info(f"Task {task_id} completed in {execution_time}ms, cost: ${cost:.4f}")

    except Exception as e:
        logger.error(f"Task execution failed: {e}")
        task.status = "error"
        task.error_message = str(e)
        agent.status = AgentStatus.ERROR
        db.commit()

        await manager.broadcast({
            "type": "task_failed",
            "task_id": task_id,
            "agent_id": agent_id,
            "error": str(e),
            "timestamp": datetime.utcnow().isoformat()
        })
    finally:
        db.close()


@app.post("/api/v1/tasks/{task_id}/approve")
async def approve_task(task_id: str, db: Session = Depends(get_db)):
    task = db.query(TaskModel).filter(TaskModel.id == task_id).first()
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")
    if not task.requires_approval:
        raise HTTPException(status_code=400, detail="Task does not require approval")
    if task.approved is not None:
        raise HTTPException(status_code=400, detail="Task already reviewed")

    task.approved = True
    task.approved_by = "user_123"
    task.status = "pending"  # Ready for execution
    db.commit()

    # Trigger execution
    asyncio.create_task(execute_task(task_id, task.agent_id))

    return {"message": "Task approved and queued for execution"}


@app.post("/api/v1/tasks/{task_id}/reject")
async def reject_task(task_id: str, reason: Optional[str] = None, db: Session = Depends(get_db)):
    task = db.query(TaskModel).filter(TaskModel.id == task_id).first()
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")
    if not task.requires_approval:
        raise HTTPException(status_code=400, detail="Task does not require approval")

    task.approved = False
    task.approved_by = "user_123"
    task.status = "rejected"
    task.error_message = reason or "Rejected by user"
    db.commit()

    return {"message": "Task rejected"}


@app.get("/api/v1/tasks", response_model=List[TaskResponse])
async def list_tasks(agent_id: Optional[str] = None, status: Optional[str] = None,
                     skip: int = 0, limit: int = 100, db: Session = Depends(get_db)):
    query = db.query(TaskModel)
    if agent_id:
        query = query.filter(TaskModel.agent_id == agent_id)
    if status:
        query = query.filter(TaskModel.status == status)

    tasks = query.offset(skip).limit(limit).all()
    return [
        TaskResponse(
            id=t.id, agent_id=t.agent_id, name=t.name,
            status=t.status, cost_usd=t.cost_usd,
            tokens_used=t.tokens_used, execution_time_ms=t.execution_time_ms,
            created_at=t.created_at, requires_approval=t.requires_approval,
            approved=t.approved
        ) for t in tasks
    ]


# ===== Analytics & Monitoring =====

@app.get("/api/v1/analytics/dashboard")
async def get_dashboard(db: Session = Depends(get_db)):
    """Get platform-wide analytics dashboard data."""
    total_agents = db.query(AgentModel).count()
    total_tasks = db.query(TaskModel).count()
    completed_tasks = db.query(TaskModel).filter(TaskModel.status == "completed").count()
    failed_tasks = db.query(TaskModel).filter(TaskModel.status == "error").count()
    total_cost = db.query(TaskModel).with_entities(TaskModel.cost_usd).all()
    total_cost_usd = sum(c[0] for c in total_cost)

    # Daily cost trend (last 7 days)
    from sqlalchemy import func
    daily_costs = db.query(
        func.date(TaskModel.created_at).label("date"),
        func.sum(TaskModel.cost_usd).label("cost")
    ).filter(
        TaskModel.created_at >= datetime.utcnow() - timedelta(days=7)
    ).group_by(func.date(TaskModel.created_at)).all()

    return {
        "overview": {
            "total_agents": total_agents,
            "total_tasks": total_tasks,
            "success_rate": completed_tasks / total_tasks if total_tasks > 0 else 0,
            "failure_rate": failed_tasks / total_tasks if total_tasks > 0 else 0,
            "total_cost_usd": round(total_cost_usd, 2)
        },
        "daily_costs": [
            {"date": str(d.date), "cost": round(d.cost, 2)} for d in daily_costs
        ],
        "agent_status_distribution": {
            status: db.query(AgentModel).filter(AgentModel.status == status).count()
            for status in ["idle", "running", "paused", "error", "completed"]
        }
    }


# ===== WebSocket for Real-Time Updates =====

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await manager.connect(websocket)
    try:
        while True:
            data = await websocket.receive_text()
            # Echo back or process commands
            await websocket.send_json({"type": "ack", "data": data})
    except WebSocketDisconnect:
        manager.disconnect(websocket)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10
