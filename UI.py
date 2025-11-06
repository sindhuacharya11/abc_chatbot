import os
import json
import streamlit as st
from typing import List, Dict

from abc_chat import ABCChatbot, DEFAULT_SYSTEM_TEXT  # your package

# ---------- Helpers ----------
def init_state():
    if "bot" not in st.session_state:
        st.session_state.bot = None
    if "messages" not in st.session_state:
        st.session_state.messages: List[Dict[str, str]] = []  # [{"role": "user"/"assistant"/"system", "content": "..."}]
    if "system_text" not in st.session_state:
        st.session_state.system_text = DEFAULT_SYSTEM_TEXT

def make_bot(api_key: str, model: str, temperature: float, system_text: str) -> ABCChatbot:
    # Prefer env var; fallback to provided key (don’t persist user-provided key anywhere permanent)
    if api_key:
        os.environ["GOOGLE_API_KEY"] = api_key
    elif not os.getenv("GOOGLE_API_KEY"):
        raise RuntimeError("No Google API key provided. Set in sidebar or as env GOOGLE_API_KEY.")

    # Create with current system prompt
    return ABCChatbot(
        api_key="AIzaSyC7mvv7UlvBitUAsXf6_wDJ6aVhHFQGJ6M",
        model=model,
        temperature=temperature,
        system_text=system_text
    )

def render_history():
    # Show system prompt at the top (collapsed)
    with st.expander("System prompt", expanded=False):
        st.code(st.session_state.system_text, language="markdown")

    # Render chat history
    for m in st.session_state.messages:
        with st.chat_message(m["role"] if m["role"] in ("user", "assistant") else "assistant"):
            st.markdown(m["content"])

def reset_chat(new_system_text: str | None = None):
    st.session_state.messages = []
    if st.session_state.bot:
        st.session_state.bot.reset(new_system_text if new_system_text is not None else st.session_state.system_text)

def export_chat():
    data = {
        "system": st.session_state.system_text,
        "messages": st.session_state.messages
    }
    return json.dumps(data, ensure_ascii=False, indent=2)

# ---------- App ----------
st.set_page_config(page_title="ABC Electronics Chat", page_icon="⚡", layout="centered")
st.title("⚡ ABC Electronics — Chatbot")

init_state()

# ----- Sidebar controls -----
with st.sidebar:
    st.subheader("Configuration")

    api_key_input = st.text_input("Google API Key", type="password", help="Will be used for this session only.")
    model = st.selectbox("Model", ["gemini-2.5-pro", "gemini-1.5-pro", "gemini-1.5-flash"], index=0)
    temperature = st.slider("Temperature", 0.0, 1.0, 0.2, 0.1)

    st.markdown("**System Prompt**")
    system_text = st.text_area(
        "Edit system prompt",
        value=st.session_state.system_text,
        height=160,
        label_visibility="collapsed"
    )

    colA, colB = st.columns(2)
    with colA:
        if st.button("Apply settings", use_container_width=True):
            # If prompt changed, save & reset bot history with new system prompt
            system_changed = system_text.strip() != st.session_state.system_text.strip()
            st.session_state.system_text = system_text.strip()

            # Recreate bot with new settings
            try:
                st.session_state.bot = make_bot(
                    api_key=api_key_input.strip(),
                    model=model,
                    temperature=temperature,
                    system_text=st.session_state.system_text
                )
                if system_changed:
                    reset_chat(st.session_state.system_text)
                st.success("Settings applied.")
            except Exception as e:
                st.error(f"Failed to apply settings: {e}")

    with colB:
        if st.button("Reset conversation", type="secondary", use_container_width=True):
            reset_chat(st.session_state.system_text)
            st.toast("Conversation cleared.", icon="🧹")

    st.divider()
    st.download_button(
        "Download chat (.json)",
        data=export_chat(),
        file_name="abc_chat_history.json",
        mime="application/json",
        use_container_width=True
    )
    st.caption("Tip: Save your API key in your OS env var `GOOGLE_API_KEY` for convenience.")

# Ensure a bot exists if user hasn’t pressed “Apply settings” yet but has an env key
if st.session_state.bot is None:
    try:
        st.session_state.bot = make_bot(
            api_key=api_key_input.strip(),  # empty is okay if env var exists
            model=model,
            temperature=temperature,
            system_text=st.session_state.system_text
        )
    except Exception as e:
        st.warning("Configure your API key in the sidebar to start chatting.")

# ----- Main chat area -----
render_history()

user_input = st.chat_input("Type your question…")
if user_input and st.session_state.bot:
    # Show user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Assistant streaming response
    with st.chat_message("assistant"):
        placeholder = st.empty()
        chunks = []
        try:
            for piece in st.session_state.bot.stream(user_input):
                chunks.append(piece)
                # Live update
                placeholder.markdown("".join(chunks))
        except Exception as e:
            placeholder.error(f"Error: {e}")
        else:
            full_text = "".join(chunks).strip()
            if not full_text:
                full_text = "_(no content returned)_"
            # Save to UI transcript
            st.session_state.messages.append({"role": "assistant", "content": full_text})

elif user_input and not st.session_state.bot:
    st.error("No model configured. Add your API key in the sidebar and click **Apply settings**.")
