"""FastAPI REST Layer + AgentCore Handler — Executive AI Assistant"""
import time, uuid, json, logging
from datetime import datetime
from fastapi import FastAPI
from pydantic import BaseModel
from typing import Optional
from agents.orchestrator_agent import orchestrate_executive

logging.basicConfig(level=logging.INFO)
app = FastAPI(title="Executive AI Assistant", version="1.0.0")

class ExecutiveRequest(BaseModel):
    executive_id: str
    raw_request: str
    channel: str = "slack"   # slack|email|voice|web
    context: Optional[dict] = {}

@app.post("/executive/request")
async def handle_request(req: ExecutiveRequest):
    request_id = f"EXEC-{uuid.uuid4().hex[:8].upper()}"
    payload = req.dict()
    payload["request_id"] = request_id
    payload["received_at"] = datetime.utcnow().isoformat()
    start = time.time()
    result = orchestrate_executive(payload)
    return {"request_id": request_id, "status": "processed",
            "processing_time_ms": round((time.time()-start)*1000), "result": result}

@app.get("/health")
async def health():
    return {"status": "healthy", "service": "executive-ai-assistant"}

def handler(event: dict, context) -> dict:
    try:
        result = orchestrate_executive(event.get("request", event))
        return {"statusCode": 200, "body": json.dumps(result)}
    except Exception as e:
        return {"statusCode": 500, "body": json.dumps({"error": str(e)})}
