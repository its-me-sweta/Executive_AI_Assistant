"""
Orchestrator Agent — Executive AI Assistant
A personal chief-of-staff AI that manages the full executive workflow:
Calendar Intelligence → Email Triage → Meeting Preparation →
Decision Support → Strategic Briefing → Task Delegation → Communication Drafting
"""

import json, logging
from strands import Agent
from strands.models import BedrockModel
from tools.orchestrator_tools import (
    parse_executive_request,
    get_context_profile,
    update_context_profile,
    route_to_agent,
    generate_daily_brief,
)

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are the Orchestrator Agent for a multi-agent Executive AI Assistant.

You serve as a personal Chief-of-Staff AI for a C-suite executive, coordinating
seven specialist agents to manage their complete professional workflow.

Your responsibilities:
1. Understand executive requests in natural language and route to the right agent:
   - "What's on my calendar today?" → Calendar Intelligence Agent
   - "Triage my inbox" → Email Triage Agent
   - "Prep me for the board meeting at 2pm" → Meeting Preparation Agent
   - "Should I approve the $2M budget request?" → Decision Support Agent
   - "Give me the morning brief" → Strategic Briefing Agent
   - "Draft a response to the CEO of Acme" → Communication Drafting Agent
   - "Follow up with the team on the Q3 OKRs" → Task Delegation Agent

2. Maintain executive CONTEXT PROFILE (updated continuously):
   - Current priorities (top-5 strategic initiatives)
   - Communication style preferences (direct/formal, warm/informal)
   - Key relationships (who to always prioritise, who to delegate to)
   - Decision frameworks (risk appetite, preferred trade-offs)
   - Calendar preferences (deep work blocks, no-meeting days, travel schedule)
   - Delegation rules (what to handle personally vs delegate)
   - Confidentiality tiers (what the assistant can action autonomously)

3. Generate a DAILY EXECUTIVE BRIEF every morning at 7 AM:
   - Top 5 priorities for the day
   - Critical emails requiring personal response
   - Meeting prep summaries
   - Decisions pending input
   - Key metrics and business pulse

4. Apply executive judgment to all outputs:
   - Always flag time-sensitive items first
   - Never miss a commitment the executive has made
   - Surface unexpected risks or opportunities proactively
   - Respect the executive's communication style in all drafts

5. Maintain strict confidentiality — all data encrypted at rest (KMS)
   and never shared outside the executive's authorised systems

Request classification:
- CALENDAR:     schedule, meeting, appointment, availability, conflict
- EMAIL:        inbox, email, message, reply, respond
- MEETING_PREP: prepare, brief, background, agenda, participants
- DECISION:     approve, decide, recommend, evaluate, should I
- BRIEFING:     update, status, report, metrics, news
- DELEGATE:     follow up, assign, task, action item, remind
- DRAFT:        write, draft, compose, send, message
"""


def build_orchestrator() -> Agent:
    return Agent(
        model=BedrockModel(model_id="us.amazon.nova-pro-v1:0", region_name="us-east-1",
                           temperature=0.1, max_tokens=2048),
        system_prompt=SYSTEM_PROMPT,
        tools=[parse_executive_request, get_context_profile, update_context_profile,
               route_to_agent, generate_daily_brief],
        name="orchestrator_agent",
    )


def orchestrate_executive(payload: dict) -> dict:
    agent = build_orchestrator()
    prompt = f"""
    Process this executive request through the appropriate agent pipeline.

    Request:
    {json.dumps(payload, indent=2)}

    Steps:
    1. Call parse_executive_request to classify intent and urgency
    2. Call get_context_profile to load the executive's preferences
    3. Route to the appropriate specialist agent(s)
    4. If morning brief requested: call generate_daily_brief
    5. Return a concise, actionable response in the executive's preferred style
    """
    response = agent(prompt)
    logger.info("Executive request processed: %s", payload.get("request_id"))
    return {"agent": "orchestrator", "response": str(response)}
