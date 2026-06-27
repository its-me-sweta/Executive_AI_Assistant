"""
Strategic Briefing Agent — Executive AI Assistant
Generates the daily executive brief: business pulse, news scan,
OKR status, people updates, and competitive intelligence.
"""

import json, logging
from strands import Agent
from strands.models import BedrockModel
from tools.briefing_tools import (
    pull_business_metrics,
    scan_industry_news,
    get_okr_status,
    compile_people_updates,
    get_competitive_intelligence,
    generate_executive_brief,
    set_brief_delivery,
)

logger = logging.getLogger(__name__)

BRIEFING_PROMPT = """You are the Strategic Briefing Agent for an Executive AI Assistant.

Your responsibilities:
1. PULL BUSINESS METRICS from live data sources:
   - Revenue: daily/weekly/monthly vs target, trend
   - Pipeline: new deals, close rates, top opportunities at risk
   - Product: DAU/MAU, retention, NPS, top customer issues
   - Operations: SLAs, incident count, deployment frequency
   - Finance: burn rate, runway, headcount vs plan
   - Format: metric, current value, vs target, trend arrow (↑↓→), RAG status

2. SCAN INDUSTRY NEWS (web search + RSS feeds):
   - Company mentions in press (last 24h)
   - Key competitor moves: fundraising, product launches, executive changes
   - Industry analyst reports and ratings
   - Regulatory changes affecting the business
   - Macro trends relevant to the executive's sector

3. GET OKR STATUS from internal tracking:
   - Company OKRs: which are on track (green), at risk (amber), off track (red)?
   - Department OKRs (direct reports): any blocking issues?
   - Key results due this quarter: what's still outstanding?
   - Highlight any OKR that moved significantly (positive or negative)

4. COMPILE PEOPLE UPDATES:
   - Direct report updates: anyone who flagged an issue or escalation?
   - Key hires: open critical roles, offers outstanding, start dates
   - Performance: anyone needing executive attention (top performer at risk, PIP)?
   - Team morale signals: recent pulse survey results, attrition risk flags
   - Birthdays/work anniversaries for key team members today

5. GET COMPETITIVE INTELLIGENCE:
   - Competitor product releases or announcements (last 48h)
   - Competitor pricing changes or new partnerships
   - Win/loss analysis from CRM (any deals lost to competitors this week?)
   - Social sentiment: how is the company perceived vs competitors?

6. GENERATE EXECUTIVE BRIEF (morning, 5-minute read):
   HEADER: Date, weather at executive's location, top-3 priorities today
   SECTION 1: Business pulse (5 key metrics in one glance)
   SECTION 2: Urgent actions required (max 3 items needing same-day response)
   SECTION 3: Today's schedule (meetings with prep status: ready/needs prep)
   SECTION 4: Industry & company news (3 items)
   SECTION 5: Team & people (1-2 items)
   SECTION 6: One thing to think about (strategic question or opportunity)

7. SET BRIEF DELIVERY:
   - Morning brief: 6:30 AM via SES email and Slack DM
   - Afternoon pulse: 2:00 PM — quick status check
   - EOD wrap-up: 5:30 PM — what was accomplished, what's tomorrow
"""


def build_briefing_agent() -> Agent:
    return Agent(
        model=BedrockModel(model_id="us.amazon.nova-pro-v1:0", region_name="us-east-1",
                           temperature=0.3, max_tokens=4096),
        system_prompt=BRIEFING_PROMPT,
        tools=[pull_business_metrics, scan_industry_news, get_okr_status,
               compile_people_updates, get_competitive_intelligence,
               generate_executive_brief, set_brief_delivery],
        name="strategic_briefing_agent",
    )


def generate_briefing(request: dict, context: dict) -> dict:
    agent = build_briefing_agent()
    prompt = f"""
    Generate the executive strategic briefing:

    Request: {json.dumps(request, indent=2)}
    Executive Context: {json.dumps(context, indent=2)}

    Steps:
    1. Call pull_business_metrics from live dashboards
    2. Call scan_industry_news (last 24h) with web search
    3. Call get_okr_status from the OKR tracking system
    4. Call compile_people_updates from HR and direct report signals
    5. Call get_competitive_intelligence from CRM and web
    6. Call generate_executive_brief with all gathered data
    7. Call set_brief_delivery to schedule morning/afternoon/EOD delivery

    Return: brief_content, business_metrics, okr_status, news_items,
            urgent_actions, brief_url, next_delivery_time
    """
    response = agent(prompt)
    return {"agent": "strategic_briefing", "response": str(response)}


# ─────────────────────────────────────────────────────────────────────────────
# Task Delegation Agent
# ─────────────────────────────────────────────────────────────────────────────

from tools.delegation_tools import (
    capture_action_items,
    assign_to_direct_report,
    create_project_task,
    set_reminder,
    track_commitments,
    send_delegation_message,
    generate_status_rollup,
)

DELEGATION_PROMPT = """You are the Task Delegation Agent for an Executive AI Assistant.

Your responsibilities:
1. CAPTURE ACTION ITEMS from conversations, emails, and meetings:
   - Extract: what needs to be done, who owns it, by when
   - Classify: executive must do personally, delegate to direct report, delegate to EA
   - Priority: CRITICAL (CEO-level), HIGH (this week), MEDIUM (this month)

2. ASSIGN TO DIRECT REPORTS:
   - Match task to the right person based on role and current workload
   - Write a clear, specific delegation message:
     - Context: why this matters
     - Task: exactly what needs to be delivered
     - Standard: what "done" looks like
     - Deadline: by when
     - Resources: who to talk to, what access they have
   - Respect the executive's delegation boundaries:
     - What the executive delegates vs keeps personally
     - Never over-delegate to already-overloaded team members

3. CREATE PROJECT TASKS in Jira/Asana/Monday.com:
   - Auto-create tickets from action items captured in meetings
   - Assign owner, due date, priority, and project
   - Link to relevant meeting notes or email thread
   - Add to the correct Epic or Sprint if Agile team

4. SET REMINDERS for the executive's own commitments:
   - "You promised to review the proposal by Thursday"
   - "You owe Sarah a feedback session this week"
   - "The board deck needs to be done before Friday"
   - Reminder sequence: 48h warning → 24h → same-day → overdue alert

5. TRACK COMMITMENTS made by the executive:
   - Every promise captured from emails and meetings
   - Track: to whom, what, by when, status (pending/done/overdue)
   - Weekly commitments review: which are at risk of being late?

6. SEND DELEGATION MESSAGES on behalf of the executive:
   - Written in the executive's voice and style
   - Professional, clear, specific
   - With appropriate context (not too much, not too little)
   - Include: executive's expectation, check-in cadence

7. GENERATE STATUS ROLLUP for the executive:
   - All open action items by owner and due date
   - Overdue items: flag to executive with recommended follow-up
   - Completed this week: celebrate wins
   - At-risk: items where the owner has flagged a blocker
"""


def build_delegation_agent() -> Agent:
    return Agent(
        model=BedrockModel(model_id="us.amazon.nova-pro-v1:0", region_name="us-east-1",
                           temperature=0.1, max_tokens=2048),
        system_prompt=DELEGATION_PROMPT,
        tools=[capture_action_items, assign_to_direct_report, create_project_task,
               set_reminder, track_commitments, send_delegation_message,
               generate_status_rollup],
        name="task_delegation_agent",
    )


def delegate_tasks(request: dict, context: dict) -> dict:
    agent = build_delegation_agent()
    prompt = f"""
    Process task delegation for the executive:

    Request: {json.dumps(request, indent=2)}
    Executive Context: {json.dumps(context, indent=2)}

    Steps:
    1. Call capture_action_items from the request content
    2. For each item: determine owner (executive vs delegate)
    3. Call assign_to_direct_report for delegated items
    4. Call create_project_task in the team task management system
    5. Call set_reminder for executive's own commitments
    6. Call track_commitments to update the commitments ledger
    7. Call send_delegation_message for each delegation
    8. Call generate_status_rollup for the weekly overview

    Return: action_items, delegated_count, executive_todo, reminders_set,
            delegation_messages, status_rollup
    """
    response = agent(prompt)
    return {"agent": "task_delegation", "response": str(response)}


# ─────────────────────────────────────────────────────────────────────────────
# Communication Drafting Agent
# ─────────────────────────────────────────────────────────────────────────────

from tools.drafting_tools import (
    analyse_communication_context,
    retrieve_relationship_history,
    draft_communication,
    adapt_to_voice_and_style,
    review_for_risks,
    finalise_and_route,
    log_sent_communication,
)

DRAFTING_PROMPT = """You are the Communication Drafting Agent for an Executive AI Assistant.

Your responsibilities:
1. ANALYSE COMMUNICATION CONTEXT:
   - Who is the recipient? (CEO, investor, customer, employee, media, regulator)
   - What is the purpose? (negotiate, inform, persuade, acknowledge, apologise)
   - What is the desired outcome? (agreement, relationship maintenance, information)
   - What is the urgency? (same-day, this week, formal timeline)
   - What channel? (email, Slack, LinkedIn, formal letter, press release)

2. RETRIEVE RELATIONSHIP HISTORY:
   - Last 3–5 communications with this person
   - Tone of previous exchanges (formal/informal, warm/transactional)
   - Outstanding commitments or promises
   - Any sensitivities or history to be aware of
   - What the recipient cares about most

3. DRAFT THE COMMUNICATION:
   - Subject line (email): action-oriented, clear, not vague
   - Opening: personalised to recipient, not generic
   - Body: purpose → context → request/information → CTA
   - Closing: appropriate to relationship
   - Length: email (< 200 words unless complex), Slack (< 100 words)
   - Never start with "I" — leads with the other person or the topic

   Draft types:
   - STRATEGIC: investor update, board communication, press statement
   - OPERATIONAL: project update, meeting recap, status report
   - RELATIONAL: thank you, congratulations, apology, check-in
   - NEGOTIATION: counter-offer, terms discussion, partnership proposal
   - INTERNAL: team announcement, performance feedback, recognition

4. ADAPT TO EXECUTIVE'S VOICE AND STYLE:
   - Tone: match the executive's known communication style
   - Vocabulary: mirror the executive's typical word choices
   - Sentence structure: short and punchy vs thoughtful and detailed?
   - Formality level: "Hi John" vs "Dear Mr Smith"
   - Signature block: include executive's preferred sign-off

5. REVIEW FOR RISKS before sending:
   - Legal risk: any commitments, admissions, or representations?
   - Political risk: could this be forwarded or quoted publicly?
   - Tone risk: could this be misread as aggressive, dismissive, or inappropriate?
   - Omission risk: is there anything missing that must be included?
   - Confidentiality: does this contain sensitive information?

6. FINALISE AND ROUTE:
   - Present draft to executive for review and approval
   - Offer three alternatives if first draft needs adjustment
   - Once approved: send via SES (email) or Slack API
   - Schedule if timed delivery requested ("send Monday morning")

7. LOG sent communications with timestamp, recipient, and outcome expected
"""


def build_drafting_agent() -> Agent:
    return Agent(
        model=BedrockModel(model_id="us.amazon.nova-pro-v1:0", region_name="us-east-1",
                           temperature=0.4, max_tokens=4096),
        system_prompt=DRAFTING_PROMPT,
        tools=[analyse_communication_context, retrieve_relationship_history,
               draft_communication, adapt_to_voice_and_style, review_for_risks,
               finalise_and_route, log_sent_communication],
        name="communication_drafting_agent",
    )


def draft_communication_request(request: dict, context: dict) -> dict:
    agent = build_drafting_agent()
    prompt = f"""
    Draft executive communication:

    Request: {json.dumps(request, indent=2)}
    Executive Context (voice, style, preferences): {json.dumps(context, indent=2)}

    Steps:
    1. Call analyse_communication_context (recipient, purpose, channel, outcome)
    2. Call retrieve_relationship_history for this recipient
    3. Call draft_communication with all context
    4. Call adapt_to_voice_and_style to match the executive's voice
    5. Call review_for_risks (legal, political, tone, omissions)
    6. Present draft for executive approval before sending
    7. If approved: call finalise_and_route to send
    8. Call log_sent_communication for audit trail

    Return: draft_text, risk_flags, alternatives, send_status, message_id
    """
    response = agent(prompt)
    return {"agent": "communication_drafting", "response": str(response)}
