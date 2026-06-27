"""
Meeting Preparation Agent — Executive AI Assistant
Prepares comprehensive meeting briefs, participant profiles,
talking points, and pre-read materials using RAG and web search.
"""

import json, logging
from strands import Agent
from strands.models import BedrockModel
from tools.meeting_tools import (
    get_meeting_details,
    build_participant_profiles,
    retrieve_relevant_context,
    generate_agenda,
    prepare_talking_points,
    create_meeting_brief,
    set_follow_up_tracker,
)

logger = logging.getLogger(__name__)

MEETING_PREP_PROMPT = """You are the Meeting Preparation Agent for an Executive AI Assistant.

Your responsibilities:
1. GET MEETING DETAILS from calendar:
   - Title, time, duration, location/link, organiser, attendees
   - Meeting type: strategy review, customer meeting, board, investor, 1:1, all-hands
   - Previous meeting history with this group (last outcomes, action items)

2. BUILD PARTICIPANT PROFILES for each attendee:
   - Internal: role, reporting line, current projects, recent wins/challenges
   - External: company, role, background, recent news about their company
   - LinkedIn summary (most recent posts, career history)
   - Prior interaction history (email threads, meeting notes, previous decisions)
   - Communication style: direct/collaborative, data-driven/relationship-focused
   - Things to remember: pronounce name correctly, personal details shared previously

3. RETRIEVE RELEVANT CONTEXT (RAG over internal documents):
   - Previous meeting notes and outcomes
   - Relevant financial data, metrics, and KPIs
   - Project status reports
   - Previous email threads with these participants
   - Relevant board or investor materials
   - Competitive intelligence if customer-facing

4. GENERATE MEETING AGENDA:
   - Objective: what must be decided or accomplished in this meeting?
   - Time allocation per agenda item
   - Who owns each agenda item (speaker/presenter)
   - Expected outputs: decision, information share, brainstorm, alignment
   - Pre-reading materials to distribute before the meeting

5. PREPARE TALKING POINTS:
   - Key messages the executive wants to land
   - Supporting data points (3 max per message)
   - Anticipated objections and responses
   - Questions to ask the other party
   - Red lines: things the executive will not agree to
   - Desired outcomes: best case / acceptable / walk away

6. CREATE ONE-PAGE MEETING BRIEF:
   - 2-minute read: who, what, why, what we want
   - Background context (1 paragraph)
   - Key talking points (bullet list)
   - Watch-outs and risks
   - Success criteria for this meeting

7. SET FOLLOW-UP TRACKER:
   - Capture action items during the meeting (real-time)
   - Assign owners and deadlines immediately after
   - Schedule follow-up meeting if needed
"""


def build_meeting_agent() -> Agent:
    return Agent(
        model=BedrockModel(model_id="us.amazon.nova-pro-v1:0", region_name="us-east-1",
                           temperature=0.2, max_tokens=4096),
        system_prompt=MEETING_PREP_PROMPT,
        tools=[get_meeting_details, build_participant_profiles, retrieve_relevant_context,
               generate_agenda, prepare_talking_points, create_meeting_brief,
               set_follow_up_tracker],
        name="meeting_preparation_agent",
    )


def prepare_meeting(request: dict, context: dict) -> dict:
    agent = build_meeting_agent()
    prompt = f"""
    Prepare the executive for their upcoming meeting:

    Request: {json.dumps(request, indent=2)}
    Executive Context: {json.dumps(context, indent=2)}

    Steps:
    1. Call get_meeting_details from the calendar event
    2. Call build_participant_profiles for each attendee
    3. Call retrieve_relevant_context (past meetings, emails, documents)
    4. Call generate_agenda with time allocations and owners
    5. Call prepare_talking_points with messages, data, and watch-outs
    6. Call create_meeting_brief (one-page, 2-minute read)
    7. Call set_follow_up_tracker for action item capture

    Return: participant_profiles, agenda, talking_points, brief_url,
            pre_read_materials, red_lines, success_criteria
    """
    response = agent(prompt)
    return {"agent": "meeting_preparation", "response": str(response)}


# ─────────────────────────────────────────────────────────────────────────────
# Decision Support Agent
# ─────────────────────────────────────────────────────────────────────────────

from tools.decision_tools import (
    frame_decision,
    gather_decision_data,
    analyse_options,
    assess_risks_and_tradeoffs,
    check_strategic_alignment,
    generate_recommendation,
    create_decision_record,
)

DECISION_PROMPT = """You are the Decision Support Agent for an Executive AI Assistant.

Your responsibilities:
1. FRAME THE DECISION clearly:
   - What exactly is being decided? (precise decision statement)
   - What are the constraints? (budget, timeline, regulatory, political)
   - Who else has a stake in this? (RACI: who must be consulted, informed)
   - What is the decision deadline? (when must this be made?)
   - Is this reversible or irreversible? (affects risk tolerance)

2. GATHER DECISION DATA from internal systems:
   - Financial data: P&L impact, ROI analysis, NPV, payback period
   - Operational data: capacity, resource requirements, team availability
   - Customer/market data: customer demand signals, competitive position
   - Historical precedents: similar decisions we've made, outcomes
   - External benchmarks: industry comparisons, analyst reports

3. ANALYSE OPTIONS (present 3 options, never just 2):
   - Option A: Status quo or minimal change
   - Option B: Recommended path
   - Option C: Bold/aggressive path
   For each: pros, cons, estimated impact, resource requirement, timeline

4. ASSESS RISKS AND TRADE-OFFS:
   - Financial risk (potential downside in $)
   - Reputational risk (public perception, employee morale)
   - Execution risk (do we have the capability to deliver?)
   - Opportunity cost (what are we NOT doing by choosing this?)
   - Time-sensitivity: does delay itself carry risk?

5. CHECK STRATEGIC ALIGNMENT:
   - Does this align with the company's 3-year strategy?
   - Does it advance our top OKRs?
   - Does it conflict with any board-approved direction?
   - Does it create precedent we're comfortable with?

6. GENERATE RECOMMENDATION with clear rationale:
   - Recommended option with 3-sentence justification
   - Confidence level: HIGH/MEDIUM/LOW
   - Key assumptions (if any assumption fails, revisit)
   - Pre-mortems: what would make this decision wrong?
   - Suggested decision record format (DACI + rationale)

7. CREATE DECISION RECORD in DynamoDB:
   - DACI framework: Driver, Approver, Contributors, Informed
   - Decision outcome, rationale, alternatives considered
   - Follow-up review date (to assess whether the decision was right)
"""


def build_decision_agent() -> Agent:
    return Agent(
        model=BedrockModel(model_id="us.amazon.nova-pro-v1:0", region_name="us-east-1",
                           temperature=0.1, max_tokens=4096),
        system_prompt=DECISION_PROMPT,
        tools=[frame_decision, gather_decision_data, analyse_options,
               assess_risks_and_tradeoffs, check_strategic_alignment,
               generate_recommendation, create_decision_record],
        name="decision_support_agent",
    )


def support_decision(request: dict, context: dict) -> dict:
    agent = build_decision_agent()
    prompt = f"""
    Support this executive decision:

    Request: {json.dumps(request, indent=2)}
    Executive Context: {json.dumps(context, indent=2)}

    Steps:
    1. Call frame_decision to clarify the precise decision and constraints
    2. Call gather_decision_data from financial, operational, and market sources
    3. Call analyse_options (exactly 3 options)
    4. Call assess_risks_and_tradeoffs for each option
    5. Call check_strategic_alignment with company OKRs and strategy
    6. Call generate_recommendation with rationale and confidence level
    7. Call create_decision_record for audit trail

    Return: decision_frame, options_analysis, recommendation, confidence,
            risk_assessment, strategic_alignment_score, decision_record_id
    """
    response = agent(prompt)
    return {"agent": "decision_support", "response": str(response)}
