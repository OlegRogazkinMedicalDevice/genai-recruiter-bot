"""Scheduling Advisor - a LangChain tool-calling agent over the interview calendar.

The brief asks for three things that all meet in this module: an **Agent**, a
**Tool**, and the **Memory** that agent reasons over. The LLM never invents a
time. It decides when to look at the calendar and which day to ask about; the
lookup is a LangChain tool, the rows come from SQLite, and only after the tool
has answered does the model write the SMS.

    AgentExecutor
      └─ create_tool_calling_agent(llm, [lookup_interview_slots], prompt)
           └─ prompt: system · chat_history (the Memory) · input · scratchpad

`return_intermediate_steps=True` is not decoration: the evidence handed back to
the Main Agent, and checked by app.modules.guardrails before the SMS is sent,
is the tool's own output. Rebuilding it afterwards would let the evidence and
the message disagree, which is the bug that made the consultation panel show
Thursday while the SMS offered Friday.

Date handling lives in the tool, not in the model. The brief describes
inferring "next Friday" from the time the conversation took place; the model
passes the candidate's own words through and db.resolve_relative_date does the
arithmetic, so a model that is poor at calendars cannot produce a wrong date.

Version note: AgentExecutor and create_tool_calling_agent exist in the
langchain 0.3 line and were removed in 1.x in favour of create_agent.
requirements.txt pins the whole langchain family to <1 for that reason - an
unpinned `>=0.3.0` resolves to 1.x today and this module would not import.
"""

import datetime
from typing import List, Optional, Tuple

from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

from . import config, db


@tool
def lookup_interview_slots(after: str, requested: str = "", limit: int = 3) -> str:
    """Return interview slots that are free in the company calendar.

    after:     ISO timestamp of the conversation's start; only later slots count.
    requested: the candidate's own words for a day, if they named one -
               "next Friday", "Monday", "tomorrow". Leave empty if they did not.
    limit:     how many slots to return, soonest first.
    """
    on_date = ""
    prefix = ""

    if requested:
        resolved = db.resolve_relative_date(requested, after)
        if resolved:
            if db.day_is_closed(resolved):
                weekday = datetime.date.fromisoformat(resolved).strftime("%A")
                prefix = (f"The office does not interview on {weekday}s. "
                          f"Nearest alternatives: ")
            else:
                on_date = resolved

    slots = db.find_available_slots(after, on_date=on_date or None, limit=limit)
    if not slots and on_date:                   # the requested day is full
        slots = db.find_available_slots(after, limit=limit)
        prefix = f"Nothing is free on {on_date}. Nearest alternatives: "

    if not slots:
        return "No slots are free in the calendar."
    return prefix + db.describe_slots(slots)


TOOLS = [lookup_interview_slots]

_TOOL_RULES = (
    "\n\nYou have one tool: lookup_interview_slots. Call it before offering any "
    "time - you do not know the calendar otherwise. Pass the conversation's "
    "start timestamp as `after`, and if the candidate named a day in their own "
    "words (\"next Friday\", \"Monday at 3\"), pass those words as `requested`. "
    "Offer only times the tool returned, exactly as it returned them."
)

AGENT_PROMPT = ChatPromptTemplate.from_messages([
    ("system", config.SCHEDULING_ADVISOR_SYSTEM_PROMPT + _TOOL_RULES),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
    MessagesPlaceholder("agent_scratchpad"),
])


def build_llm(model: Optional[str] = None) -> ChatOpenAI:
    return ChatOpenAI(model=model or config.CHAT_MODEL,
                      temperature=config.TEMPERATURE,
                      api_key=config.OPENAI_API_KEY)


def build_agent(llm: Optional[ChatOpenAI] = None,
                max_iterations: int = 3) -> AgentExecutor:
    """The Scheduling Advisor as a LangChain agent with one tool."""
    agent = create_tool_calling_agent(llm or build_llm(), TOOLS, AGENT_PROMPT)
    return AgentExecutor(agent=agent, tools=TOOLS,
                         return_intermediate_steps=True,
                         max_iterations=max_iterations,
                         handle_parsing_errors=True,
                         verbose=False)


def to_messages(turns: List[dict], limit: int = 8) -> list:
    """Conversation turns -> the agent's chat_history.

    The recruiter is the assistant and the candidate is the human, the same
    mapping main_agent and app.modules.memory use, so a turn means the same
    thing everywhere.
    """
    return [AIMessage(content=turn["text"]) if turn["speaker"] == "recruiter"
            else HumanMessage(content=turn["text"])
            for turn in turns[-limit:]]


STOPPED = "stopped due to"          # AgentExecutor's own iteration-limit text


def run_agent(turns: List[dict], conversation_start: str,
              llm: Optional[ChatOpenAI] = None) -> Tuple[str, List[str]]:
    """Run the agent. Returns (sms, evidence) with evidence from the tool itself."""
    executor = build_agent(llm)
    result = executor.invoke({
        "chat_history": to_messages(turns),
        "input": (f"The conversation started at {conversation_start}. "
                  f"Write the recruiter's next SMS."),
    })

    evidence = [str(observation)
                for _, observation in result.get("intermediate_steps", [])]
    sms = (result.get("output") or "").strip()

    if not sms or STOPPED in sms:
        # The agent ran out of iterations. Everything it learned is in
        # `evidence`; write the message from that rather than returning the
        # executor's internal notice to the candidate.
        sms = _write_from_evidence(turns, evidence, llm)

    return sms, evidence


def _write_from_evidence(turns: List[dict], evidence: List[str],
                         llm: Optional[ChatOpenAI] = None) -> str:
    llm = llm or build_llm()
    history = "\n".join(f"{t['speaker']}: {t['text']}" for t in turns[-6:])
    slots = "; ".join(evidence) if evidence else "no slots were returned"
    response = llm.invoke([
        SystemMessage(content=config.SCHEDULING_ADVISOR_SYSTEM_PROMPT),
        HumanMessage(content=(f"Conversation so far:\n{history}\n\n"
                              f"Free slots: {slots}\n\n"
                              f"Write the recruiter's next SMS.")),
    ])
    return response.content.strip()


def propose(turns: List[dict], conversation_start: str,
            requested_phrase: str = "", llm: Optional[ChatOpenAI] = None) -> str:
    """Write the recruiter's scheduling SMS.

    requested_phrase stays in the signature because the eval notebook calls
    propose() with it; the agent now reads the requested day out of the
    conversation itself, so it is no longer passed down.
    """
    sms, _ = run_agent(turns, conversation_start, llm)
    return sms


# --- consultation ---------------------------------------------------------

_SHOULD_SCHEDULE_PROMPT = (
    "You advise a recruiter's assistant. Decide whether this is the moment to "
    "put interview times in front of the candidate.\n"
    "Answer with exactly one word:\n"
    "  yes  - offer slots, or react to the times the candidate just named\n"
    "  no   - it is too early, or the candidate is asking about something else\n"
    "No punctuation, no explanation."
)


def should_schedule(turns: List[dict], llm: Optional[ChatOpenAI] = None) -> bool:
    """The advisor's own decision: Sched, or Don't Sched.

    Deliberately not the agent: this is a one-word classification with no tool
    to call, and running an AgentExecutor for it would pay for a scratchpad
    nobody reads.
    """
    llm = llm or ChatOpenAI(model=config.CHAT_MODEL,
                            temperature=config.TEMPERATURE,
                            api_key=config.OPENAI_API_KEY,
                            max_tokens=5)
    history = "\n".join(f"{t['speaker']}: {t['text']}" for t in turns[-6:])
    response = llm.invoke([SystemMessage(content=_SHOULD_SCHEDULE_PROMPT),
                           HumanMessage(content=f"Conversation:\n{history}")])
    return response.content.strip().lower().startswith("y")


def consult(turns: List[dict], conversation_start: str,
            requested_phrase: str = "", llm: Optional[ChatOpenAI] = None) -> dict:
    """Advise the Main Agent. The agent and its tool run only on the Sched branch."""
    if not should_schedule(turns, llm):
        return {"advisor": "scheduling", "decision": "dont_schedule",
                "draft": "", "evidence": []}

    sms, evidence = run_agent(turns, conversation_start, llm)
    return {"advisor": "scheduling", "decision": "schedule",
            "draft": sms,
            "evidence": "; ".join(evidence) if evidence else []}
