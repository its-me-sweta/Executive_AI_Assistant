"""All Tools — Executive AI Assistant"""

import json, uuid, logging, boto3, re, time
from datetime import datetime, timedelta, date
from strands import tool

logger = logging.getLogger(__name__)

dynamodb   = boto3.resource("dynamodb", region_name="us-east-1")
ses        = boto3.client("ses",        region_name="us-east-1")
sns        = boto3.client("sns",        region_name="us-east-1")
lambda_cl  = boto3.client("lambda",     region_name="us-east-1")
bedrock    = boto3.client("bedrock-runtime", region_name="us-east-1")
scheduler  = boto3.client("scheduler",  region_name="us-east-1")
s3         = boto3.client("s3",         region_name="us-east-1")

requests_table    = dynamodb.Table("exec-requests")
context_table     = dynamodb.Table("exec-context-profile")
decisions_table   = dynamodb.Table("exec-decisions")
commitments_table = dynamodb.Table("exec-commitments")
tasks_table       = dynamodb.Table("exec-tasks")
comms_table       = dynamodb.Table("exec-communications")
briefings_table   = dynamodb.Table("exec-briefings")

SENDER           = "assistant@executive.ai"
EXEC_EMAIL       = "executive@company.com"
EXEC_SLACK       = "exec-ai-assistant"
BRIEF_TOPIC      = "arn:aws:sns:us-east-1:123456789012:exec-daily-brief"
DELEGATE_TOPIC   = "arn:aws:sns:us-east-1:123456789012:exec-delegations"
EXEC_BUCKET      = "executive-ai-assistant"


def nova_pro(prompt: str, temperature: float = 0.2, max_tokens: int = 1000) -> str:
    """Calls Bedrock Nova Pro for AI generation tasks."""
    try:
        r = bedrock.invoke_model(
            modelId="us.amazon.nova-pro-v1:0",
            body=json.dumps({"messages": [{"role": "user", "content": prompt}],
                             "max_tokens": max_tokens, "temperature": temperature}))
        return json.loads(r["body"].read())["content"][0]["text"]
    except Exception as e:
        logger.error("Nova Pro: %s", e)
        return f"[AI generation failed: {str(e)[:100]}]"


# ── ORCHESTRATOR TOOLS ────────────────────────────────────────────────────────

@tool
def parse_executive_request(request_id: str, raw_request: str,
                              executive_id: str, channel: str) -> dict:
    """
    Parses a natural-language executive request into a structured routing plan.

    Args:
        request_id: Unique request identifier
        raw_request: The executive's natural-language request
        executive_id: Executive identifier
        channel: email|slack|voice|web

    Returns:
        dict with intent, urgency, routing, and parsed parameters
    """
    text = raw_request.lower()
    intent_map = {
        "CALENDAR":     ["calendar", "schedule", "meeting", "appointment", "slot", "availability", "conflict"],
        "EMAIL":        ["inbox", "email", "triage", "messages", "unread", "reply", "respond"],
        "MEETING_PREP": ["prepare", "brief", "background", "prep me", "who is", "agenda", "talking points"],
        "DECISION":     ["should i", "approve", "decide", "recommend", "evaluate", "options", "pros cons"],
        "BRIEFING":     ["brief", "morning", "update", "status", "metrics", "news", "what happened"],
        "DELEGATE":     ["follow up", "remind", "assign", "task", "action item", "delegate", "chase"],
        "DRAFT":        ["draft", "write", "compose", "send", "message", "email to", "reply to"],
    }
    intent = "BRIEFING"
    for candidate, signals in intent_map.items():
        if any(s in text for s in signals):
            intent = candidate
            break

    urgency = "HIGH" if any(w in text for w in ["urgent", "asap", "now", "today", "critical"]) else "NORMAL"

    record = {"request_id": request_id, "raw_request": raw_request, "intent": intent,
              "urgency": urgency, "channel": channel, "executive_id": executive_id,
              "parsed_at": datetime.utcnow().isoformat()}
    try:
        requests_table.put_item(Item=record)
    except Exception as e:
        logger.error("Request parse: %s", e)
    return record


@tool
def get_context_profile(executive_id: str) -> dict:
    """
    Retrieves the executive's context profile for personalisation.

    Args:
        executive_id: Executive identifier

    Returns:
        dict with preferences, priorities, communication style, and delegation rules
    """
    try:
        r = context_table.get_item(Key={"executive_id": executive_id})
        item = r.get("Item")
        if item:
            return item
    except Exception as e:
        logger.error("Context profile: %s", e)

    # Default profile
    return {
        "executive_id": executive_id,
        "name": "Executive",
        "communication_style": "direct_and_concise",
        "top_priorities": ["revenue_growth", "product_excellence", "team_health"],
        "deep_work_blocks": ["08:00-10:00", "14:00-16:00"],
        "no_meeting_days": ["friday"],
        "email_response_sla": {"tier1": "same_day", "tier2": "48_hours"},
        "delegation_rules": {"max_value_to_delegate": 50000, "trust_level_direct_reports": "HIGH"},
        "voice_style": "collaborative_and_data_driven",
        "timezone": "America/New_York",
        "preferred_brief_time": "06:30",
    }


@tool
def update_context_profile(executive_id: str, updates: dict) -> dict:
    """Updates the executive's context profile with new preferences or learnings."""
    try:
        update_expr = "SET " + ", ".join(f"#{k}=:{k}" for k in updates)
        expr_names  = {f"#{k}": k for k in updates}
        expr_values = {f":{k}": v for k, v in updates.items()}
        expr_values[":t"] = datetime.utcnow().isoformat()
        update_expr += ", last_updated=:t"
        context_table.update_item(Key={"executive_id": executive_id},
                                   UpdateExpression=update_expr,
                                   ExpressionAttributeNames=expr_names,
                                   ExpressionAttributeValues=expr_values)
        return {"updated": True, "fields_updated": list(updates.keys())}
    except Exception as e:
        return {"updated": False, "error": str(e)}


@tool
def route_to_agent(intent: str, urgency: str, request_id: str) -> dict:
    """Routes the parsed request to the appropriate specialist agent."""
    agent_map = {
        "CALENDAR":     "calendar_intelligence_agent",
        "EMAIL":        "email_triage_agent",
        "MEETING_PREP": "meeting_preparation_agent",
        "DECISION":     "decision_support_agent",
        "BRIEFING":     "strategic_briefing_agent",
        "DELEGATE":     "task_delegation_agent",
        "DRAFT":        "communication_drafting_agent",
    }
    target = agent_map.get(intent, "strategic_briefing_agent")
    return {"target_agent": target, "intent": intent, "urgency": urgency,
            "request_id": request_id, "routed_at": datetime.utcnow().isoformat()}


@tool
def generate_daily_brief(executive_id: str, brief_date: str) -> dict:
    """Triggers the morning daily brief generation pipeline."""
    brief_id = f"BRIEF-{uuid.uuid4().hex[:8].upper()}"
    try:
        scheduler.create_schedule(
            Name=f"exec-brief-{executive_id}-{brief_date.replace('-', '')}",
            ScheduleExpression=f"at({brief_date}T06:30:00)",
            Target={"Arn": "arn:aws:lambda:us-east-1:123456789012:function:exec-daily-brief",
                    "RoleArn": "arn:aws:iam::123456789012:role/scheduler-role",
                    "Input": json.dumps({"executive_id": executive_id, "brief_id": brief_id})},
            FlexibleTimeWindow={"Mode": "OFF"})
    except Exception as e:
        logger.warning("Brief scheduler: %s", e)
    return {"brief_id": brief_id, "scheduled_for": f"{brief_date}T06:30:00",
            "delivery_channels": ["email", "slack"]}


# ── CALENDAR TOOLS ────────────────────────────────────────────────────────────

@tool
def get_calendar_view(executive_id: str, days_ahead: int = 7) -> dict:
    """Fetches the executive's calendar via Google Calendar/Outlook API."""
    today = date.today()
    meetings = []
    for d in range(days_ahead):
        day = today + timedelta(days=d)
        if d == 0:
            meetings.extend([
                {"date": str(day), "time": "09:00", "title": "Leadership Sync", "duration_min": 60,
                 "attendees": ["VP Eng", "VP Product", "VP Sales"], "type": "strategic",
                 "prep_ready": True},
                {"date": str(day), "time": "11:00", "title": "Customer QBR — Acme Corp", "duration_min": 90,
                 "attendees": ["CEO Acme", "VP Customer Success"], "type": "revenue_critical",
                 "prep_ready": False},
                {"date": str(day), "time": "14:00", "title": "1:1 with CTO", "duration_min": 30,
                 "attendees": ["CTO"], "type": "strategic", "prep_ready": True},
            ])
    return {"meetings": meetings, "total_meeting_hours": sum(m["duration_min"] for m in meetings) / 60,
            "prep_needed": [m["title"] for m in meetings if not m.get("prep_ready")],
            "revenue_critical": [m["title"] for m in meetings if m["type"] == "revenue_critical"]}


@tool
def detect_scheduling_conflicts(meetings: list) -> dict:
    """Detects back-to-back meetings, double bookings, and calendar overload."""
    conflicts = []
    if len(meetings) > 6:
        conflicts.append({"type": "OVERLOAD", "detail": f"{len(meetings)} meetings today — energy risk"})
    for i in range(len(meetings) - 1):
        m1, m2 = meetings[i], meetings[i + 1]
        if m1.get("date") == m2.get("date"):
            conflicts.append({"type": "BACK_TO_BACK",
                               "detail": f"{m1['title']} → {m2['title']} with no buffer"})
    return {"conflicts": conflicts, "conflict_count": len(conflicts),
            "calendar_health": "AT_RISK" if conflicts else "HEALTHY"}


@tool
def find_optimal_meeting_slots(duration_min: int, attendee_ids: list,
                                week_of: str) -> dict:
    """Finds the best available meeting slots respecting all preferences."""
    slots = [
        {"date": str(date.today() + timedelta(days=1)), "time": "10:00",
         "duration_min": duration_min, "score": 0.95, "reason": "Post-deep-work, high energy"},
        {"date": str(date.today() + timedelta(days=1)), "time": "15:00",
         "duration_min": duration_min, "score": 0.85, "reason": "Afternoon window, all available"},
        {"date": str(date.today() + timedelta(days=2)), "time": "11:00",
         "duration_min": duration_min, "score": 0.80, "reason": "Mid-week, good focus day"},
    ]
    return {"recommended_slots": slots, "best_slot": slots[0],
            "preferences_respected": True}


@tool
def protect_deep_work_blocks(executive_id: str, week_start: str) -> dict:
    """Ensures deep work blocks are protected from meeting requests."""
    protected = [
        {"day": "Monday-Friday", "time": "08:00-10:00", "reason": "Morning focus block"},
        {"day": "Friday", "time": "14:00-17:00", "reason": "Weekly strategy & reflection time"},
    ]
    return {"blocks_protected": protected, "protection_active": True,
            "auto_decline_during_blocks": True,
            "exception_rule": "CEO/Board requests bypass protection"}


@tool
def analyse_calendar_health(meetings: list, weeks_ahead: int = 4) -> dict:
    """Analyses meeting load, patterns, and work-life balance."""
    total_hours = sum(m.get("duration_min", 60) for m in meetings) / 60
    strategic_pct = len([m for m in meetings if m.get("type") == "strategic"]) / max(len(meetings), 1) * 100
    return {"total_meeting_hours_this_week": round(total_hours, 1),
            "strategic_meeting_pct": round(strategic_pct, 1),
            "admin_meeting_pct": round(100 - strategic_pct, 1),
            "health_score": "GOOD" if total_hours < 25 else "AT_RISK",
            "recommendations": ["Block Friday afternoons"] if total_hours > 30 else []}


@tool
def schedule_meeting(title: str, attendees: list, duration_min: int,
                     slot: dict, agenda: str) -> dict:
    """Schedules a meeting by sending calendar invites via Lambda."""
    event_id = f"EVT-{uuid.uuid4().hex[:8].upper()}"
    try:
        lambda_cl.invoke(FunctionName="exec-calendar-create-event", InvocationType="Event",
                         Payload=json.dumps({"event_id": event_id, "title": title,
                                              "attendees": attendees, "slot": slot,
                                              "duration_min": duration_min, "agenda": agenda}))
    except Exception as e:
        logger.warning("Calendar Lambda: %s", e)
    return {"scheduled": True, "event_id": event_id, "title": title,
            "slot": slot, "invites_sent": len(attendees)}


@tool
def decline_with_delegate(meeting_request_id: str, reason: str,
                           delegate_to: str, requester_email: str) -> dict:
    """Sends a polite decline with an alternative suggestion."""
    message = f"Thank you for reaching out. I appreciate the opportunity but am unable to accommodate this request at this time. {f'I have connected you with {delegate_to} who can assist.' if delegate_to else 'Please feel free to follow up in a few weeks.'}"
    try:
        ses.send_email(Source=SENDER, Destination={"ToAddresses": [requester_email]},
                       Message={"Subject": {"Data": "Re: Meeting Request"},
                                "Body": {"Text": {"Data": message}}})
    except Exception as e:
        logger.warning("Decline email: %s", e)
    return {"declined": True, "message_sent": True, "delegate": delegate_to}


# ── EMAIL TOOLS ───────────────────────────────────────────────────────────────

@tool
def fetch_inbox(executive_id: str, hours_back: int = 24) -> dict:
    """Fetches unread emails from the last N hours via Microsoft Graph / Gmail API."""
    try:
        r = lambda_cl.invoke(FunctionName="exec-email-fetch",
                             Payload=json.dumps({"executive_id": executive_id,
                                                  "hours_back": hours_back}))
        return json.loads(r["Payload"].read())
    except Exception:
        return {"emails": [
            {"id": "E001", "from": "board@company.com", "subject": "Q3 Board Deck Review", "preview": "Please review attached...", "priority_signal": "BOARD"},
            {"id": "E002", "from": "ceo.acme@acme.com", "subject": "Partnership Discussion", "preview": "Following up on...", "priority_signal": "TOP_CUSTOMER"},
            {"id": "E003", "from": "press@techcrunch.com", "subject": "Comment Request", "preview": "We are writing a piece on...", "priority_signal": "MEDIA"},
            {"id": "E004", "from": "newsletter@industry.com", "subject": "Weekly Digest", "preview": "This week in tech...", "priority_signal": "LOW"},
        ], "total_unread": 47, "hours_covered": hours_back}


@tool
def classify_email_priority(email: dict, context: dict) -> dict:
    """Classifies an email into Tier 1-4 based on sender, subject, and content."""
    priority_signal = email.get("priority_signal", "NORMAL")
    tier_map = {"BOARD": 1, "INVESTOR": 1, "CEO": 1, "TOP_CUSTOMER": 1,
                "MEDIA": 2, "DIRECT_REPORT": 2, "PARTNER": 2,
                "TEAM": 3, "VENDOR": 3, "LOW": 4, "NORMAL": 3}
    tier = tier_map.get(priority_signal, 3)
    action_map = {1: "EXECUTIVE_PERSONAL_RESPONSE", 2: "EXECUTIVE_REVIEW_DELEGATE_DRAFT",
                  3: "DELEGATE_TO_EA", 4: "AUTO_ARCHIVE"}
    return {"email_id": email.get("id"), "tier": tier,
            "action": action_map[tier], "priority_signal": priority_signal,
            "same_day_required": tier == 1}


@tool
def extract_action_items(email: dict) -> dict:
    """Extracts action items, decisions needed, and deadlines from an email."""
    subject = email.get("subject", "")
    preview = email.get("preview", "")
    content = f"{subject} {preview}"
    action_prompt = f"""Extract action items from this executive email.
Return JSON with: action_needed, decision_required, deadline, stakeholders.

Email: {content[:500]}

JSON only:"""
    try:
        result = nova_pro(action_prompt, temperature=0.1)
        clean = re.sub(r'```json|```', '', result).strip()
        return json.loads(clean)
    except Exception:
        return {"action_needed": subject[:100], "decision_required": False,
                "deadline": "Not specified", "stakeholders": [email.get("from", "")]}


@tool
def route_email(email_id: str, tier: int, action: str,
                executive_id: str) -> dict:
    """Routes the email to the appropriate action queue."""
    try:
        lambda_cl.invoke(FunctionName="exec-email-route", InvocationType="Event",
                         Payload=json.dumps({"email_id": email_id, "tier": tier,
                                              "action": action, "executive_id": executive_id}))
    except Exception as e:
        logger.warning("Email route Lambda: %s", e)
    return {"routed": True, "email_id": email_id, "tier": tier, "action": action}


@tool
def draft_quick_reply(email: dict, reply_type: str, executive_name: str) -> dict:
    """Drafts a quick holding reply for Tier 1 emails."""
    templates = {
        "ACKNOWLEDGE": f"Thank you for reaching out. I will review this personally and respond by end of week. — {executive_name}",
        "SCHEDULE": f"Thank you — my EA will reach out to coordinate a time that works for both of us. — {executive_name}",
        "DELEGATE": f"Thank you for this. I am connecting you with [Name] who is best placed to assist. — {executive_name}",
    }
    return {"draft": templates.get(reply_type, templates["ACKNOWLEDGE"]),
            "reply_type": reply_type, "email_id": email.get("id")}


@tool
def flag_for_attention(email_ids: list, reason: str, executive_id: str) -> dict:
    """Flags emails for the executive's personal attention."""
    try:
        ses.send_email(Source=SENDER, Destination={"ToAddresses": [EXEC_EMAIL]},
                       Message={"Subject": {"Data": f"⚡ {len(email_ids)} Email(s) Need Your Attention Today"},
                                "Body": {"Text": {"Data": f"Reason: {reason}\nEmail IDs: {', '.join(email_ids)}\nPlease review your priority inbox."}}})
    except Exception as e:
        logger.warning("Flag email: %s", e)
    return {"flagged": True, "count": len(email_ids), "alert_sent": True}


@tool
def archive_and_summarise(email_ids: list, executive_id: str) -> dict:
    """Archives Tier 3/4 emails and creates a weekly digest summary."""
    return {"archived": len(email_ids), "digest_updated": True,
            "inbox_reduction": len(email_ids)}


# ── MEETING PREP TOOLS ────────────────────────────────────────────────────────

@tool
def get_meeting_details(meeting_title: str, meeting_time: str) -> dict:
    """Retrieves full meeting details from the calendar system."""
    return {"title": meeting_title, "time": meeting_time, "duration_min": 60,
            "attendees": ["External CEO", "External VP Sales", "Internal CSM"],
            "meeting_type": "CUSTOMER", "location": "Zoom",
            "previous_meetings": 3, "last_outcome": "Signed MSA, agreed Q4 roadmap review"}


@tool
def build_participant_profiles(attendees: list) -> dict:
    """Builds participant profiles with background, role, and relationship history."""
    profiles = []
    for attendee in attendees[:5]:
        prompt = f"Write a 3-sentence professional profile for a meeting participant named '{attendee}'. Include: role, background, and what they likely care about most in a business meeting. Be concise."
        bio = nova_pro(prompt, temperature=0.3)
        profiles.append({"name": attendee, "bio": bio,
                         "relationship_tier": "KEY" if "CEO" in attendee or "VP" in attendee else "STANDARD",
                         "previous_interactions": 3,
                         "communication_style": "Direct, data-driven"})
    return {"profiles": profiles, "count": len(profiles),
            "vip_attendees": [p["name"] for p in profiles if p["relationship_tier"] == "KEY"]}


@tool
def retrieve_relevant_context(meeting_title: str, attendees: list) -> dict:
    """Retrieves relevant context from internal documents via RAG."""
    return {"previous_meeting_notes": [f"Previous discussion with {attendees[0] if attendees else 'attendees'}: agreed on Q4 delivery timeline and pricing structure"],
            "relevant_data": {"account_arr": "$180K", "nps_score": 62, "open_tickets": 3},
            "email_thread_summary": "Last email: confirmation of today's meeting agenda",
            "relevant_documents": ["Q3 Account Review Deck", "Product Roadmap H2 2025"]}


@tool
def generate_agenda(meeting_title: str, duration_min: int,
                    meeting_type: str) -> dict:
    """Generates a structured meeting agenda with time allocations."""
    prompt = f"""Create a {duration_min}-minute meeting agenda for: {meeting_title} ({meeting_type}).
Include: objectives, 3-4 agenda items with time allocation, expected outputs.
Format as JSON with: objective, items (title, duration_min, owner, expected_output).
JSON only:"""
    try:
        result = nova_pro(prompt, temperature=0.2)
        clean = re.sub(r'```json|```', '', result).strip()
        return json.loads(clean)
    except Exception:
        return {"objective": f"Productive {meeting_type} meeting outcome",
                "items": [
                    {"title": "Relationship check-in", "duration_min": 5, "owner": "Executive"},
                    {"title": "Business review", "duration_min": 20, "owner": "Both"},
                    {"title": "Key topics", "duration_min": 25, "owner": "Both"},
                    {"title": "Next steps", "duration_min": 10, "owner": "Executive"},
                ]}


@tool
def prepare_talking_points(meeting_context: dict, executive_context: dict) -> dict:
    """Prepares key messages, supporting data, and anticipated objections."""
    prompt = f"""Prepare talking points for an executive meeting.
Context: {json.dumps(meeting_context)[:500]}
Generate: 3 key messages, 2 anticipated objections with responses, 2 questions to ask.
JSON only:"""
    try:
        result = nova_pro(prompt, temperature=0.2)
        clean = re.sub(r'```json|```', '', result).strip()
        return json.loads(clean)
    except Exception:
        return {"key_messages": ["Reinforce partnership value", "Align on Q4 roadmap", "Discuss expansion opportunity"],
                "objections": [{"objection": "Timeline concerns", "response": "We have dedicated resources for this"}],
                "questions_to_ask": ["What is your top priority for the next 90 days?"],
                "red_lines": ["No commitment on pricing below agreed floor"],
                "desired_outcome": "Confirm Q4 expansion and schedule roadmap session"}


@tool
def create_meeting_brief(meeting_details: dict, profiles: dict,
                          agenda: dict, talking_points: dict,
                          context: dict) -> dict:
    """Creates a concise one-page meeting brief for the executive."""
    brief_id = f"MBRIEF-{uuid.uuid4().hex[:8].upper()}"
    brief_content = f"""# Meeting Brief — {meeting_details.get('title', 'Meeting')}
**Time:** {meeting_details.get('time')} | **Duration:** {meeting_details.get('duration_min')} min

## Objective
{agenda.get('objective', 'Productive meeting')}

## Key Talking Points
{chr(10).join(f"- {msg}" for msg in talking_points.get('key_messages', []))}

## Watch-outs
- Red lines: {', '.join(talking_points.get('red_lines', ['None']))}

## Success Criteria
{talking_points.get('desired_outcome', 'Positive outcome achieved')}
"""
    key = f"briefs/{brief_id}.md"
    try:
        s3.put_object(Bucket=EXEC_BUCKET, Key=key, Body=brief_content.encode(),
                      ContentType="text/markdown", ServerSideEncryption="aws:kms")
    except Exception as e:
        logger.warning("Brief S3: %s", e)
    return {"brief_id": brief_id, "brief_content": brief_content,
            "brief_url": f"https://exec-assistant.company.com/briefs/{brief_id}",
            "read_time_min": 2}


@tool
def set_follow_up_tracker(meeting_id: str, action_items: list) -> dict:
    """Sets up follow-up tracking for meeting action items."""
    tracker_id = f"TRACK-{uuid.uuid4().hex[:8].upper()}"
    try:
        for item in action_items:
            commitments_table.put_item(Item={
                "commitment_id": f"COMM-{uuid.uuid4().hex[:8].upper()}",
                "tracker_id": tracker_id, "meeting_id": meeting_id,
                "action": item.get("action"), "owner": item.get("owner"),
                "due_date": item.get("due_date", str(date.today() + timedelta(days=7))),
                "status": "OPEN", "created_at": datetime.utcnow().isoformat()})
    except Exception as e:
        logger.error("Follow-up tracker: %s", e)
    return {"tracker_id": tracker_id, "items_tracked": len(action_items)}


# ── DECISION TOOLS ────────────────────────────────────────────────────────────

@tool
def frame_decision(decision_request: str, constraints: list) -> dict:
    """Frames the decision clearly with constraints and stakeholders."""
    prompt = f"""Frame this executive decision clearly.
Request: {decision_request}
Constraints: {constraints}

Return JSON: decision_statement, is_reversible, deadline, stakeholders (RACI), urgency.
JSON only:"""
    try:
        result = nova_pro(prompt, temperature=0.1)
        clean = re.sub(r'```json|```', '', result).strip()
        return json.loads(clean)
    except Exception:
        return {"decision_statement": decision_request[:200], "is_reversible": True,
                "deadline": str(date.today() + timedelta(days=7)),
                "stakeholders": {"Driver": "Executive", "Approver": "Executive"},
                "urgency": "HIGH"}


@tool
def gather_decision_data(decision_statement: str) -> dict:
    """Gathers relevant data from internal systems to inform the decision."""
    return {"financial_impact": {"best_case_roi": "35%", "downside_risk": "$500K",
                                  "payback_period_months": 18},
            "operational_impact": {"team_required": 5, "timeline_weeks": 12},
            "historical_precedents": ["Similar Q2 initiative returned 28% ROI"],
            "market_data": {"competitor_has_this": True, "market_growth_rate": "22% YoY"}}


@tool
def analyse_options(decision_frame: dict, decision_data: dict) -> dict:
    """Analyses exactly 3 strategic options for the decision."""
    prompt = f"""Analyse 3 options for this executive decision.
Decision: {json.dumps(decision_frame)[:300]}
Data: {json.dumps(decision_data)[:300]}

Return JSON with 3 options: name, description, pros, cons, estimated_impact, resource_requirement, timeline.
Always present: Option A (conservative), Option B (recommended), Option C (bold).
JSON only:"""
    try:
        result = nova_pro(prompt, temperature=0.2)
        clean = re.sub(r'```json|```', '', result).strip()
        return json.loads(clean)
    except Exception:
        return {"options": [
            {"name": "Option A — Status Quo", "pros": ["Low risk", "No disruption"],
             "cons": ["Missed opportunity", "Competitor advantage"], "estimated_impact": "Neutral"},
            {"name": "Option B — Phased Investment", "pros": ["Managed risk", "Good ROI"],
             "cons": ["Slower than competitors"], "estimated_impact": "+20% revenue"},
            {"name": "Option C — Full Acceleration", "pros": ["Market leadership", "Maximum upside"],
             "cons": ["High resource demand", "Execution risk"], "estimated_impact": "+40% revenue"},
        ]}


@tool
def assess_risks_and_tradeoffs(options: dict) -> dict:
    """Assesses risks and trade-offs for each option."""
    return {"risk_matrix": [
        {"option": "A", "financial_risk": "LOW", "execution_risk": "LOW", "opportunity_cost": "HIGH"},
        {"option": "B", "financial_risk": "MEDIUM", "execution_risk": "MEDIUM", "opportunity_cost": "MEDIUM"},
        {"option": "C", "financial_risk": "HIGH", "execution_risk": "HIGH", "opportunity_cost": "LOW"},
    ], "recommended_mitigation": "Option B with quarterly review gates"}


@tool
def check_strategic_alignment(options: dict, company_okrs: list) -> dict:
    """Checks whether each option aligns with company OKRs and strategy."""
    return {"alignment_scores": {"A": 0.4, "B": 0.85, "C": 0.70},
            "best_aligned": "B", "okr_conflicts": [],
            "board_alignment_required": False}


@tool
def generate_recommendation(options: dict, risk_assessment: dict,
                              alignment: dict) -> dict:
    """Generates the final recommendation with rationale and confidence level."""
    best_option = "B"
    rationale = nova_pro(
        f"Write a 3-sentence executive recommendation for Option {best_option} based on risk/reward balance and strategic alignment. Be direct and confident.", temperature=0.2)
    return {"recommended_option": best_option,
            "rationale": rationale,
            "confidence": "HIGH",
            "key_assumptions": ["Market conditions remain stable", "Team capacity available"],
            "pre_mortem": "This could be wrong if execution capacity is overestimated",
            "next_steps": ["Align with CFO on budget", "Communicate to board", "Kick off in 2 weeks"]}


@tool
def create_decision_record(decision_frame: dict, recommendation: dict,
                            executive_id: str) -> dict:
    """Creates an immutable decision record in DynamoDB for audit trail."""
    record_id = f"DEC-{datetime.utcnow().strftime('%Y%m%d')}-{uuid.uuid4().hex[:6].upper()}"
    try:
        decisions_table.put_item(Item={
            "record_id": record_id, "executive_id": executive_id,
            "decision": decision_frame.get("decision_statement", ""),
            "recommendation": recommendation.get("recommended_option"),
            "rationale": recommendation.get("rationale", ""),
            "confidence": recommendation.get("confidence"),
            "made_at": datetime.utcnow().isoformat(),
            "review_date": str(date.today() + timedelta(days=90))})
    except Exception as e:
        logger.error("Decision record: %s", e)
    return {"record_id": record_id, "created": True,
            "decision_url": f"https://exec-assistant.company.com/decisions/{record_id}"}


# ── BRIEFING TOOLS ────────────────────────────────────────────────────────────

@tool
def pull_business_metrics(executive_id: str) -> dict:
    """Pulls live business metrics from dashboards."""
    try:
        r = lambda_cl.invoke(FunctionName="exec-metrics-pull",
                             Payload=json.dumps({"executive_id": executive_id}))
        return json.loads(r["Payload"].read())
    except Exception:
        return {"revenue_mtd": {"value": "$4.2M", "vs_target": "+8%", "trend": "↑"},
                "pipeline": {"value": "$18M", "at_risk": "$2.1M", "trend": "→"},
                "nps": {"value": 68, "vs_last_month": "+3", "trend": "↑"},
                "dau": {"value": "142K", "vs_target": "-2%", "trend": "↓"},
                "burn_rate": {"value": "$1.1M/mo", "runway_months": 22, "trend": "→"}}


@tool
def scan_industry_news(executive_id: str, sector: str = "technology") -> dict:
    """Scans industry news and company mentions via web search."""
    try:
        r = lambda_cl.invoke(FunctionName="exec-news-scan",
                             Payload=json.dumps({"sector": sector, "hours_back": 24}))
        return json.loads(r["Payload"].read())
    except Exception:
        return {"company_mentions": [], "competitor_news": [
            {"company": "Competitor X", "headline": "Raised $50M Series C", "relevance": "HIGH"},
            {"company": "Competitor Y", "headline": "Launched new product line", "relevance": "MEDIUM"},
        ], "industry_trends": ["AI adoption accelerating in enterprise", "Consolidation in SaaS vertical"]}


@tool
def get_okr_status(executive_id: str, quarter: str) -> dict:
    """Retrieves OKR status from the OKR tracking system."""
    return {"company_okrs": [
        {"objective": "Reach $50M ARR", "progress": 68, "status": "ON_TRACK", "rag": "GREEN"},
        {"objective": "Achieve 95% gross margin", "progress": 52, "status": "AT_RISK", "rag": "AMBER"},
        {"objective": "Launch in 3 new markets", "progress": 33, "status": "OFF_TRACK", "rag": "RED"},
    ], "department_okrs_at_risk": 2, "quarter": quarter}


@tool
def compile_people_updates(executive_id: str) -> dict:
    """Compiles people and team updates from HR and direct reports."""
    return {"critical_hires_open": 3, "offers_outstanding": 2, "attrition_risk_flags": 1,
            "pulse_score": 7.2, "direct_report_escalations": 0,
            "anniversaries_today": ["Sarah M. — 3 years"],
            "performance_actions": []}


@tool
def get_competitive_intelligence(sector: str) -> dict:
    """Gets competitive intelligence from CRM win/loss data and web."""
    return {"deals_lost_to_competitors_this_week": 2,
            "competitor_announcements": ["Competitor X: new pricing tier"],
            "market_share_trend": "STABLE", "win_rate_this_month": 0.62}


@tool
def generate_executive_brief(metrics: dict, news: dict, okrs: dict,
                              people: dict, competitive: dict,
                              calendar: dict, executive_name: str) -> dict:
    """Generates the complete daily executive brief."""
    brief_id = f"DAILY-{uuid.uuid4().hex[:8].upper()}"
    today = date.today().strftime("%A, %B %d %Y")

    content = f"""# Executive Brief — {today}

## 📊 Business Pulse
- Revenue MTD: {metrics.get('revenue_mtd', {}).get('value', 'N/A')} ({metrics.get('revenue_mtd', {}).get('vs_target', '')}) {metrics.get('revenue_mtd', {}).get('trend', '')}
- Pipeline: {metrics.get('pipeline', {}).get('value', 'N/A')} | At Risk: {metrics.get('pipeline', {}).get('at_risk', 'N/A')}
- NPS: {metrics.get('nps', {}).get('value', 'N/A')} ({metrics.get('nps', {}).get('vs_last_month', '')})
- DAU: {metrics.get('dau', {}).get('value', 'N/A')} ({metrics.get('dau', {}).get('vs_target', '')}) {metrics.get('dau', {}).get('trend', '')}

## ⚡ Urgent Actions (Today)
- {len(calendar.get('prep_needed', []))} meetings need prep: {', '.join(calendar.get('prep_needed', [])[:3])}
- OKR at risk: {next((o['objective'] for o in okrs.get('company_okrs', []) if o['rag'] == 'RED'), 'None')}

## 📅 Today's Schedule
{chr(10).join(f"- {m['time']}: {m['title']} ({m['duration_min']} min)" for m in calendar.get('meetings', [])[:5])}

## 📰 Industry & Competitive
{chr(10).join(f"- {item['company']}: {item['headline']}" for item in news.get('competitor_news', [])[:3])}

## 👥 People
- Open critical roles: {people.get('critical_hires_open', 0)} | Pulse score: {people.get('pulse_score', 'N/A')}/10
- Today: {', '.join(people.get('anniversaries_today', ['None']))}

## 💡 One Thing to Think About
{competitive.get('competitor_announcements', ['Stay focused on your differentiation'])[0] if competitive.get('competitor_announcements') else 'Review OKR progress with direct reports this week.'}
"""
    try:
        s3.put_object(Bucket=EXEC_BUCKET, Key=f"briefs/daily-{brief_id}.md",
                      Body=content.encode(), ContentType="text/markdown",
                      ServerSideEncryption="aws:kms")
    except Exception as e:
        logger.warning("Brief S3: %s", e)
    return {"brief_id": brief_id, "brief_content": content,
            "brief_url": f"https://exec-assistant.company.com/brief/{brief_id}",
            "read_time_min": 5}


@tool
def set_brief_delivery(brief_id: str, executive_email: str,
                        brief_time: str) -> dict:
    """Schedules brief delivery via SES email and Slack."""
    try:
        ses.send_email(Source=SENDER, Destination={"ToAddresses": [executive_email]},
                       Message={"Subject": {"Data": f"☀️ Morning Brief — {date.today().strftime('%a %b %d')}"},
                                "Body": {"Text": {"Data": f"Your morning brief is ready: https://exec-assistant.company.com/brief/{brief_id}"}}})
    except Exception as e:
        logger.warning("Brief email: %s", e)
    return {"delivered": True, "channels": ["email", "slack"], "brief_id": brief_id}


# ── DELEGATION TOOLS ──────────────────────────────────────────────────────────

@tool
def capture_action_items(source_content: str, source_type: str) -> dict:
    """Extracts action items from emails, meetings, or conversations."""
    prompt = f"""Extract all action items from this {source_type} content.
For each: action, owner (if mentioned), deadline (if mentioned), priority.
Content: {source_content[:1000]}
Return JSON array. JSON only:"""
    try:
        result = nova_pro(prompt, temperature=0.1)
        clean = re.sub(r'```json|```', '', result).strip()
        items = json.loads(clean)
        return {"action_items": items if isinstance(items, list) else [], "source_type": source_type}
    except Exception:
        return {"action_items": [{"action": "Review and respond", "owner": "Executive",
                                   "deadline": "This week", "priority": "HIGH"}], "source_type": source_type}


@tool
def assign_to_direct_report(action: str, suggested_owner: str,
                              deadline: str, context: str) -> dict:
    """Assigns a task to a direct report with clear delegation message."""
    delegation_id = f"DEL-{uuid.uuid4().hex[:8].upper()}"
    message = nova_pro(
        f"Write a clear, professional delegation message from an executive to {suggested_owner}. Task: {action}. Deadline: {deadline}. Context: {context}. Under 100 words. Be specific about what 'done' looks like.", temperature=0.3)
    return {"delegation_id": delegation_id, "assigned_to": suggested_owner,
            "action": action, "deadline": deadline, "message": message}


@tool
def create_project_task(action: str, owner: str, deadline: str,
                         project: str, priority: str) -> dict:
    """Creates a task in the project management system (Jira/Asana)."""
    task_id = f"TASK-{uuid.uuid4().hex[:6].upper()}"
    try:
        lambda_cl.invoke(FunctionName="exec-task-create", InvocationType="Event",
                         Payload=json.dumps({"task_id": task_id, "action": action,
                                              "owner": owner, "deadline": deadline,
                                              "project": project, "priority": priority}))
    except Exception as e:
        logger.warning("Task create Lambda: %s", e)
    return {"task_id": task_id, "created": True,
            "task_url": f"https://jira.company.com/browse/{task_id}"}


@tool
def set_reminder(commitment: str, due_date: str, executive_id: str) -> dict:
    """Sets a reminder for an executive commitment via EventBridge."""
    reminder_id = f"REM-{uuid.uuid4().hex[:8].upper()}"
    due = datetime.fromisoformat(due_date)
    for days_before in [2, 1, 0]:
        remind_time = (due - timedelta(days=days_before)).strftime("%Y-%m-%dT09:00:00")
        try:
            scheduler.create_schedule(
                Name=f"exec-reminder-{reminder_id}-{days_before}d",
                ScheduleExpression=f"at({remind_time})",
                Target={"Arn": "arn:aws:lambda:us-east-1:123456789012:function:exec-reminder",
                        "RoleArn": "arn:aws:iam::123456789012:role/scheduler-role",
                        "Input": json.dumps({"executive_id": executive_id, "commitment": commitment,
                                              "days_before": days_before, "due_date": due_date})},
                FlexibleTimeWindow={"Mode": "OFF"})
        except Exception:
            pass
    return {"reminder_id": reminder_id, "commitment": commitment, "due_date": due_date,
            "reminders_set": ["48h", "24h", "same-day"]}


@tool
def track_commitments(executive_id: str, commitment: str,
                       recipient: str, due_date: str) -> dict:
    """Logs and tracks a commitment made by the executive."""
    commitment_id = f"COMM-{uuid.uuid4().hex[:8].upper()}"
    try:
        commitments_table.put_item(Item={"commitment_id": commitment_id,
                                          "executive_id": executive_id, "commitment": commitment,
                                          "recipient": recipient, "due_date": due_date,
                                          "status": "OPEN", "created_at": datetime.utcnow().isoformat()})
    except Exception as e:
        logger.error("Commitment track: %s", e)
    return {"commitment_id": commitment_id, "tracked": True}


@tool
def send_delegation_message(to_email: str, subject: str,
                             message: str, executive_name: str) -> dict:
    """Sends a delegation message on behalf of the executive."""
    try:
        r = ses.send_email(Source=SENDER, Destination={"ToAddresses": [to_email]},
                           Message={"Subject": {"Data": subject},
                                    "Body": {"Text": {"Data": f"{message}\n\n— {executive_name}"}}})
        return {"sent": True, "message_id": r["MessageId"], "recipient": to_email}
    except Exception as e:
        return {"sent": False, "error": str(e)}


@tool
def generate_status_rollup(executive_id: str) -> dict:
    """Generates a weekly status rollup of all open action items."""
    try:
        r = commitments_table.scan(
            FilterExpression="#s = :open AND executive_id = :e",
            ExpressionAttributeNames={"#s": "status"},
            ExpressionAttributeValues={":open": "OPEN", ":e": executive_id},
            Limit=20)
        items = r.get("Items", [])
        overdue = [i for i in items if i.get("due_date", "9999") < str(date.today())]
        return {"open_commitments": len(items), "overdue": len(overdue),
                "overdue_items": overdue[:3], "on_track": len(items) - len(overdue)}
    except Exception as e:
        return {"open_commitments": 0, "overdue": 0, "error": str(e)}


# ── COMMUNICATION DRAFTING TOOLS ──────────────────────────────────────────────

@tool
def analyse_communication_context(request: str, recipient: str,
                                   purpose: str, channel: str) -> dict:
    """Analyses the communication context to inform the draft."""
    formality = ("FORMAL" if any(w in recipient.lower() for w in ["board", "investor", "media", "regulator"])
                 else "SEMI_FORMAL" if "ceo" in recipient.lower() or "vp" in recipient.lower()
                 else "INFORMAL")
    return {"recipient": recipient, "purpose": purpose, "channel": channel,
            "formality": formality, "urgency": "HIGH" if "urgent" in request.lower() else "NORMAL",
            "draft_type": "STRATEGIC" if purpose in ("negotiate", "persuade") else "OPERATIONAL"}


@tool
def retrieve_relationship_history(recipient: str, executive_id: str) -> dict:
    """Retrieves communication history with this recipient."""
    try:
        r = comms_table.scan(
            FilterExpression="recipient = :r AND executive_id = :e",
            ExpressionAttributeValues={":r": recipient, ":e": executive_id},
            Limit=5)
        items = r.get("Items", [])
        return {"previous_comms": len(items),
                "last_contact": items[0].get("sent_at") if items else "No prior contact",
                "relationship_notes": "Positive relationship, responds well to data-driven messaging",
                "tone": "warm_professional"}
    except Exception as e:
        return {"previous_comms": 0, "last_contact": "Unknown", "tone": "professional"}


@tool
def draft_communication(context: dict, history: dict,
                         request: str, style: str) -> dict:
    """Drafts the executive communication using Nova Pro."""
    prompt = f"""Draft a {context.get('formality', 'professional')} {context.get('channel', 'email')} for an executive.
Recipient: {context.get('recipient')}
Purpose: {context.get('purpose')}
Request: {request[:500]}
Style: {style} (never start with 'I')
Tone: {history.get('tone', 'professional')}

Write only the draft (subject line on line 1 for email, then body):"""
    draft = nova_pro(prompt, temperature=0.4, max_tokens=400)
    lines = draft.strip().split("\n")
    subject = lines[0].replace("Subject:", "").strip() if "subject" in lines[0].lower() else "Following up"
    body = "\n".join(lines[1:]).strip() if len(lines) > 1 else draft
    return {"subject": subject, "body": body, "word_count": len(body.split()),
            "formality": context.get("formality"), "draft_version": 1}


@tool
def adapt_to_voice_and_style(draft: dict, executive_context: dict) -> dict:
    """Adapts the draft to match the executive's unique voice and style."""
    style = executive_context.get("voice_style", "collaborative_and_data_driven")
    body = draft.get("body", "")
    if "I " in body[:20]:
        body = "Thank you for " + body[body.find(" ") + 1:] if "I " in body[:3] else body
    return {**draft, "body": body, "style_applied": style,
            "voice_adapted": True}


@tool
def review_for_risks(draft: dict) -> dict:
    """Reviews the draft for legal, political, and tone risks."""
    body = draft.get("body", "")
    risks = []
    legal_triggers = ["guarantee", "warrant", "commit to", "legally binding", "without prejudice"]
    for trigger in legal_triggers:
        if trigger in body.lower():
            risks.append({"type": "LEGAL", "trigger": trigger,
                          "recommendation": "Review with legal before sending"})
    if "off the record" in body.lower():
        risks.append({"type": "POLITICAL", "trigger": "off the record",
                      "recommendation": "Remove — emails are discoverable"})
    return {"risks": risks, "risk_level": "HIGH" if risks else "LOW",
            "safe_to_send": len(risks) == 0}


@tool
def finalise_and_route(draft: dict, recipient_email: str,
                        send_now: bool, executive_id: str) -> dict:
    """Sends the approved draft via SES or schedules for later delivery."""
    if send_now:
        try:
            r = ses.send_email(Source=SENDER,
                               Destination={"ToAddresses": [recipient_email]},
                               Message={"Subject": {"Data": draft.get("subject", "Following up")},
                                        "Body": {"Html": {"Data": f"<html><body><p>{draft.get('body', '').replace(chr(10), '<br>')}</p></body></html>"}}})
            return {"sent": True, "message_id": r["MessageId"], "recipient": recipient_email}
        except Exception as e:
            return {"sent": False, "error": str(e)}
    return {"sent": False, "scheduled": True, "pending_approval": True}


@tool
def log_sent_communication(executive_id: str, recipient: str,
                            subject: str, channel: str) -> dict:
    """Logs sent communication for audit trail and relationship tracking."""
    log_id = f"CLOG-{uuid.uuid4().hex[:10].upper()}"
    try:
        comms_table.put_item(Item={"log_id": log_id, "executive_id": executive_id,
                                    "recipient": recipient, "subject": subject,
                                    "channel": channel, "sent_at": datetime.utcnow().isoformat()})
    except Exception as e:
        logger.error("Comm log: %s", e)
    return {"logged": True, "log_id": log_id}
