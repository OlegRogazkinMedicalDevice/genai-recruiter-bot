"""Conversation memory - LangChain's chat history, as the single source of truth.

The project brief lists "LangChain - Agents, Memories, Tool". This is the
Memories part. Before it, the conversation lived in a plain Python list on
RecruiterBot and every advisor received a slice of it; it worked, but the
history was ours rather than LangChain's, which meant nothing downstream could
be handed to a LangChain runnable without converting first.

InMemoryChatMessageHistory is the store, and it is what feeds the Scheduling
Advisor's agent as `chat_history`. requirements.txt pins the langchain family
to the 0.3 line, where this class is current; 1.x deprecates it along the way
to 2.0. Swapping the store later touches this file only, because nothing
outside it knows what the history is made of.

Two views of the same messages:

    .messages   LangChain HumanMessage / AIMessage, for anything LangChain
    .turns      [{"speaker", "text", "action"}], the shape the advisors,
                tests/test_main.py and the eval notebook already read

Keeping .turns means this module slots in without touching four other files.
The Main Agent's label for each recruiter turn rides along in the message's
additional_kwargs, because it belongs to the message, not to a parallel list
that can drift out of step with it.
"""

from typing import List, Optional

from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

CANDIDATE = "candidate"
RECRUITER = "recruiter"


class ConversationMemory:
    """The conversation, held by LangChain, readable in the project's own shape."""

    def __init__(self, turns: Optional[List[dict]] = None):
        self.history = InMemoryChatMessageHistory()
        for turn in turns or []:
            if turn.get("speaker") == RECRUITER:
                self.add_recruiter(turn["text"], turn.get("action"))
            else:
                self.add_candidate(turn["text"])

    # -- writing ----------------------------------------------------------
    def add_candidate(self, text: str) -> None:
        self.history.add_message(HumanMessage(content=text))

    def add_recruiter(self, text: str, action: Optional[str] = None) -> None:
        self.history.add_message(
            AIMessage(content=text, additional_kwargs={"action": action}))

    # -- reading ----------------------------------------------------------
    @property
    def messages(self) -> List[BaseMessage]:
        """The raw LangChain messages - what a runnable or an agent wants."""
        return list(self.history.messages)

    @property
    def turns(self) -> List[dict]:
        """The dict shape the rest of the project reads.

        The recruiter is the AI and the candidate is the human, which is the
        same mapping main_agent.turns_to_messages uses when it builds the
        prompt - so a turn that goes in here comes back out unchanged.
        """
        out = []
        for message in self.history.messages:
            if isinstance(message, AIMessage):
                out.append({"speaker": RECRUITER,
                            "text": message.content,
                            "action": message.additional_kwargs.get("action")})
            else:
                out.append({"speaker": CANDIDATE, "text": message.content})
        return out

    def clear(self) -> None:
        self.history.clear()

    def __len__(self) -> int:
        return len(self.history.messages)
