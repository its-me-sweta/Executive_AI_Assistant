# Executive AI Assistant

## Multi-Agent Personal Chief-of-Staff AI | Strands SDK + Amazon Bedrock Nova Pro

## Pipeline

```
Request → Calendar Intelligence → Email Triage → Meeting Preparation →
Decision Support → Strategic Briefing → Task Delegation → Communication Drafting
```

## Quick Start

```bash
pip install -r requirements.txt
uvicorn main:app --reload

curl -X POST http://localhost:8000/executive/request \
  -H "Content-Type: application/json" \
  -d '{"executive_id":"EXEC-001","raw_request":"Give me my morning brief","channel":"slack"}'
```
