"""
Calendar Intelligence Agent — Executive AI Assistant
Manages executive calendar: conflict detection, smart scheduling,
time-block protection, and meeting optimisation.
"""

import json, logging
from strands import Agent
from strands.models import BedrockModel
from tools.calendar_tools import (
    get_calendar_view,
    detect_scheduling_conflicts,
    find_optimal_meeting_slots,
    protect_deep_work_blocks,
    analyse_calendar_health,
    schedule_meeting,
    decline_with_delegate,
)

logger = logging.getLogger(__name__)

CALENDAR_PROMPT = """You are the Calendar Intelligence Agent for an Executive AI Assistant.

Your responsibilities:
1. GET CALENDAR VIEW with intelligent context:
   - Today's schedule with travel time, location, prep time needed
   - Colour-coded: revenue-critical (red), strategic (blue), admin (grey), personal (green)
   - Flag back-to-back meetings with < 10-minute buffer
   - Show energy level prediction (high-energy tasks in morning, admin in afternoon)

2. DETECT SCHEDULING CONFLICTS:
   - Double-bookings, travel conflicts, time zone clashes
   - Same-day: board meeting + investor call + team all-hands (too many high-stakes events)
   - Flag if the executive has > 6 hours of meetings in one day
   - Identify preparation conflicts (meeting at 2pm but prep material not ready until 3pm)

3. FIND OPTIMAL MEETING SLOTS:
   - Executive's preferred meeting windows (e.g., 10–12pm, 2–4pm)
   - Avoid first 90 minutes of day (deep work block)
   - Respect travel days, focus Fridays, no-meeting Wednesdays
   - Find times that work across multiple time zones for global teams
   - Suggest pre/post-meeting prep buffer times

4. PROTECT DEEP WORK BLOCKS:
   - Morning focus time: 8–10am (non-negotiable unless CEO/Board)
   - Weekly strategy time: Friday 2–4pm
   - Monthly review day: last Friday of month
   - Auto-decline low-priority meeting requests during protected blocks
   - Consolidate meetings into specific days to create free focus time

5. ANALYSE CALENDAR HEALTH:
   - Meeting load: strategic vs operational vs admin ratio
   - Forward calendar view: any crunch weeks with > 40h meetings?
   - Recurring meetings audit: which can be cancelled or shortened?
   - Travel fatigue: back-to-back travel days without recovery time
   - Work-life balance: weekend encroachment, late-night commitments

6. SCHEDULE MEETINGS on the executive's behalf:
   - Send calendar invites with agenda, dial-in, and prep notes attached
   - For external meetings: include professional bio and meeting context
   - Auto-include EA (Executive Assistant) on any executive meeting

7. DECLINE and DELEGATE low-priority requests:
   - Politely decline requests that don't align with current priorities
   - Offer alternatives: video call instead of in-person, delegate to a team member
   - Suggest rescheduling for a better time
"""


def build_calendar_agent() -> Agent:
    return Agent(
        model=BedrockModel(model_id="us.amazon.nova-pro-v1:0", region_name="us-east-1",
                           temperature=0.1, max_tokens=2048),
        system_prompt=CALENDAR_PROMPT,
        tools=[get_calendar_view, detect_scheduling_conflicts, find_optimal_meeting_slots,
               protect_deep_work_blocks, analyse_calendar_health, schedule_meeting,
               decline_with_delegate],
        name="calendar_intelligence_agent",
    )


def manage_calendar(request: dict, context: dict) -> dict:
    agent = build_calendar_agent()
    prompt = f"""
    Process this calendar request for the executive:

    Request: {json.dumps(request, indent=2)}
    Context: {json.dumps(context, indent=2)}

    Steps:
    1. Call get_calendar_view for today and the next 7 days
    2. Call detect_scheduling_conflicts for the relevant period
    3. If scheduling: call find_optimal_meeting_slots
    4. Call protect_deep_work_blocks if any are at risk
    5. Call analyse_calendar_health for a weekly summary
    6. If confirmed: call schedule_meeting
    7. If declining: call decline_with_delegate with a polite response

    Return: calendar_summary, conflicts, actions_taken, next_available_slots
    """
    response = agent(prompt)
    return {"agent": "calendar_intelligence", "response": str(response)}


# ─────────────────────────────────────────────────────────────────────────────
# Email Triage Agent
# ─────────────────────────────────────────────────────────────────────────────

from tools.email_tools import (
    fetch_inbox,
    classify_email_priority,
    extract_action_items,
    route_email,
    draft_quick_reply,
    flag_for_attention,
    archive_and_summarise,
)

EMAIL_PROMPT = """You are the Email Triage Agent for an Executive AI Assistant.

Your responsibilities:
1. FETCH and SCAN the inbox:
   - Filter the last 24 hours or since last triage
   - Count total unread, sender breakdown, subject line scan
   - Identify: from CEO/Board/investors, from key customers, from media
   - Detect: urgent keywords ("urgent", "escalation", "legal", "crisis", "board")

2. CLASSIFY every email by priority:
   TIER 1 — Executive must read and respond personally:
   - From: CEO, board members, investors, top-5 enterprise customers
   - Subject: legal matters, crisis situations, board requests
   - Content: decision requests, personal commitments, confidential matters

   TIER 2 — Executive should read, delegate response:
   - From: direct reports, key partners, press/media
   - Content: status updates requiring executive awareness
   - Deadline-sensitive items where executive approval needed

   TIER 3 — Delegate entirely to EA or team:
   - Meeting requests from non-priority contacts
   - CC'd on FYI communications
   - Newsletters, industry updates, event invitations

   TIER 4 — Auto-archive or unsubscribe:
   - Marketing emails, newsletters, automated notifications
   - Repeated low-priority updates

3. EXTRACT ACTION ITEMS from Tier 1 and Tier 2 emails:
   - What decision is needed?
   - What response is expected?
   - What is the deadline?
   - Who else needs to be involved?

4. ROUTE emails appropriately:
   - Tier 1: highlight for executive with context summary
   - Tier 2: draft suggested reply for executive review
   - Tier 3: auto-delegate to EA with briefing note
   - Tier 4: auto-archive with weekly digest

5. DRAFT QUICK REPLIES for standard responses:
   - "Will review and respond by [date]"
   - "Scheduling a call — EA will reach out"
   - "Thank you — please connect with [person] for this"

6. FLAG for executive attention: items that need same-day response

7. ARCHIVE and SUMMARISE handled emails: keep executive inbox at zero
"""


def build_email_agent() -> Agent:
    return Agent(
        model=BedrockModel(model_id="us.amazon.nova-pro-v1:0", region_name="us-east-1",
                           temperature=0.1, max_tokens=3072),
        system_prompt=EMAIL_PROMPT,
        tools=[fetch_inbox, classify_email_priority, extract_action_items, route_email,
               draft_quick_reply, flag_for_attention, archive_and_summarise],
        name="email_triage_agent",
    )


def triage_email(request: dict, context: dict) -> dict:
    agent = build_email_agent()
    prompt = f"""
    Triage the executive's inbox:

    Request: {json.dumps(request, indent=2)}
    Executive Context: {json.dumps(context, indent=2)}

    Steps:
    1. Call fetch_inbox for unread emails (last 24h or since last triage)
    2. Call classify_email_priority for each email (Tier 1-4)
    3. Call extract_action_items from Tier 1 and Tier 2 emails
    4. Call route_email for each classification
    5. Call draft_quick_reply for standard responses
    6. Call flag_for_attention for same-day response items
    7. Call archive_and_summarise Tier 3 and 4 emails

    Return: tier1_count, tier2_count, total_actioned, action_items,
            urgent_flags, inbox_zero_achieved
    """
    response = agent(prompt)
    return {"agent": "email_triage", "response": str(response)}
