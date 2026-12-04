"""Streamlit front end — the SMS conversation, in a browser.

Run locally:   streamlit run streamlit_app/streamlit_main.py
Deployed:      Streamlit Community Cloud, with OPENAI_API_KEY in Secrets.

The key is read from st.secrets in the cloud and from .env locally; .env is
never committed, and the cloud never sees it.
"""

import os
import sys
from pathlib import Path

# Streamlit Community Cloud ships an old system sqlite3, and chromadb requires
# >= 3.35. pysqlite3-binary provides a newer one; this swap must happen before
# anything imports chromadb. Harmless locally, where pysqlite3 is absent.
try:
    __import__("pysqlite3")
    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except ImportError:
    pass

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Secrets must reach the modules before they read config.
for name in ("OPENAI_API_KEY", "CHAT_MODEL", "EMBEDDING_MODEL",
             "MAIN_AGENT_PROMPT_VERSION", "FINETUNED_EXIT_MODEL"):
    try:
        if name in st.secrets:
            os.environ[name] = str(st.secrets[name])
    except Exception:                      # no secrets file locally - fine
        pass

from app.main import RecruiterBot          # noqa: E402
from app.modules import config             # noqa: E402

st.set_page_config(page_title="Python Developer — SMS screening",
                   page_icon="💬", layout="centered")

ACTION_BADGE = {"continue": "🟦 continue", "schedule": "🟩 schedule", "end": "🟥 end"}

ADVISOR_NAME = {"info": "Info Advisor", "scheduling": "Scheduling Advisor",
                "exit": "Exit Advisor", "guardrail": "Guardrail",
                "stub": "advisor"}

# The Guardrail is not an advisor, but it reports in the same shape and belongs
# in the same trail: when it blocks a turn, that is what decided the message the
# candidate sees, and hiding it would make the panel a half-truth.
DECISION_NAME = {
    "info_needed": "information needed → vector retrieval",
    "info_not_needed": "information not needed → back to the Main Agent",
    "schedule": "schedule → the agent calls the calendar tool",
    "dont_schedule": "do not schedule → back to the Main Agent",
    "end_conversation": "end the conversation → fine-tuned model",
    "dont_end": "do not end → back to the Main Agent",
    # on the way in - the message never reaches an advisor's prompt
    "prompt_injection": "blocked on the way in → the message addressed the system",
    "moderation_flagged": "blocked on the way in → flagged by moderation",
    "empty_message": "blocked on the way in → nothing was said",
    "too_long": "blocked on the way in → far longer than an SMS",
    # on the way out - checked against what the advisor actually returned
    "invented_slot": "blocked on the way out → a time the calendar never returned",
    "prompt_leak": "blocked on the way out → the reply quoted its instructions",
    "empty_reply": "blocked on the way out → nothing was written",
    "too_long_for_sms": "trimmed on the way out → longer than an SMS",
    "passed": "passed",
}


def show_consultations(consultations):
    """The advisors the Main Agent consulted before writing this message."""
    if not consultations:
        return
    with st.expander(f"Main Agent consulted "
                     f"{len(consultations)} advisor(s)", expanded=False):
        for consultation in consultations:
            advisor = ADVISOR_NAME.get(consultation["advisor"],
                                       consultation["advisor"])
            decision = DECISION_NAME.get(consultation["decision"],
                                         consultation["decision"])
            st.markdown(f"**{advisor}** — {decision}")
            evidence = consultation.get("evidence")
            if evidence:
                st.caption(evidence if isinstance(evidence, str)
                           else " · ".join(str(item)[:200] for item in evidence))

# --- sidebar -------------------------------------------------------------
with st.sidebar:
    st.header("Settings")
    st.caption("The calendar covers 2024 only, so the conversation starts there. "
               "Relative dates such as “next Friday” are resolved from this moment, "
               "not from today.")
    start = st.text_input("Conversation start (UTC)", "2024-04-03T15:12:00Z")
    st.divider()
    st.write("**Model**", config.CHAT_MODEL)
    st.write("**Exit advisor**",
             config.FINETUNED_EXIT_MODEL or f"{config.CHAT_MODEL} (not fine-tuned)")
    st.write("**Position**", config.POSITION)
    if st.button("Restart conversation", use_container_width=True):
        st.session_state.clear()
        st.rerun()

if not config.OPENAI_API_KEY:
    st.error("OPENAI_API_KEY is not set. Locally: copy .env.example to .env. "
             "On Streamlit Cloud: Settings → Secrets.")
    st.stop()

# --- state ---------------------------------------------------------------
if "bot" not in st.session_state:
    st.session_state.bot = RecruiterBot(conversation_start=start)
    st.session_state.messages = []
    opening = st.session_state.bot.opening()
    st.session_state.messages.append(("assistant", opening["text"],
                                      opening["action"], []))

st.title("Python Developer — SMS screening")
st.caption("The Main Agent consults the Info, Scheduling or Exit advisor, then "
           "writes the message itself. Open a consultation to see what was asked.")

# A tab left open across a redeploy still holds the previous shape of these
# tuples, so unpack defensively rather than greeting the visitor with a
# ValueError.
st.session_state.messages = [tuple(m) + ([],) * (4 - len(m))
                             for m in st.session_state.messages]

for role, text, action, consultations in st.session_state.messages:
    with st.chat_message(role):
        st.write(text)
        if action:
            st.caption(ACTION_BADGE.get(action, action))
        show_consultations(consultations)

# Closed only when the Exit Advisor actually closed it. Going by the badge
# would end the chat whenever the Main Agent said `end` and the Exit Advisor
# declined - exactly the turn where the Scheduling Advisor rescued it.
finished = any(consultation.get("decision") == "end_conversation"
               for _, _, _, consultations in st.session_state.messages[1:]
               for consultation in (consultations or []))

if finished:
    st.info("This conversation has ended. Use **Restart conversation** in the sidebar.")
else:
    candidate_text = st.chat_input("Reply as the candidate…")
    if candidate_text:
        st.session_state.messages.append(("user", candidate_text, None, []))
        with st.chat_message("user"):
            st.write(candidate_text)
        with st.chat_message("assistant"):
            with st.spinner("…"):
                reply = st.session_state.bot.respond(candidate_text)
            st.write(reply["text"])
            st.caption(ACTION_BADGE.get(reply["action"], reply["action"]))
            show_consultations(reply.get("consultations", []))
        st.session_state.messages.append(("assistant", reply["text"],
                                          reply["action"],
                                          reply.get("consultations", [])))
        st.rerun()
