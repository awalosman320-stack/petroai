"""AI Assistant page: chat with the petroleum engineering mentor."""

from __future__ import annotations

import logging

import streamlit as st

from components.disclaimers import safety_notice
from components.layout import page_header
from page_registry import get_module
from petroai.ai.client import ChatMessage, ClaudeClient
from petroai.ai.errors import AssistantError, InvalidInputError, MissingAPIKeyError
from petroai.config.settings import get_settings
from petroai.services.assistant_service import MAX_QUESTION_CHARS, AssistantService

logger = logging.getLogger("petroai.app.assistant")

EXAMPLES = (
    "Explain the radial diffusivity equation and its assumptions.",
    "What drilling signals can indicate a possible kick, and why is each one ambiguous?",
    "How does Darcy's law change for radial flow into a well?",
)

page_header(get_module("assistant"))
settings = get_settings()


@st.cache_resource(show_spinner=False)
def _get_service(model: str) -> AssistantService:
    # model is part of the cache key so a settings change creates a new client
    return AssistantService(ClaudeClient(get_settings()))


try:
    service = _get_service(settings.claude_model)
except MissingAPIKeyError as exc:
    st.error(exc.user_message, icon=":material/key_off:")
    st.stop()

history: list[ChatMessage] = st.session_state.setdefault("chat_history", [])

with st.sidebar:
    if st.button("Clear conversation", icon=":material/delete:", width="stretch"):
        st.session_state["chat_history"] = []
        st.rerun()
    st.caption(f"Model: {settings.claude_model}")

if not history:
    st.markdown("Ask a petroleum engineering question. For example:")
    for example in EXAMPLES:
        st.markdown(f"- {example}")

for message in history:
    with st.chat_message(message.role):
        st.markdown(message.content)

question = st.chat_input("Ask a petroleum engineering question", max_chars=MAX_QUESTION_CHARS)

if question:
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            answer = st.write_stream(service.stream_answer(history, question))
        except InvalidInputError as exc:
            st.warning(exc.detail or exc.user_message)
        except AssistantError as exc:
            st.error(exc.user_message, icon=":material/error:")
        else:
            text = answer if isinstance(answer, str) else "".join(map(str, answer))
            history.append(ChatMessage("user", question.strip()))
            history.append(ChatMessage("assistant", text))

st.divider()
safety_notice(compact=True)
