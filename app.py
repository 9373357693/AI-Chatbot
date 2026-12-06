
import streamlit as st
import os
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
    AIMessage
)

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="My AI Chatbot",
    page_icon="🤖",
    layout="centered"
)

# App title
st.title("🤖 My AI Chatbot")
st.caption("Powered by Google Gemini")

# Get API key from Streamlit Secrets or .env
try:
    api_key = st.secrets.get(
        "GOOGLE_API_KEY",
        os.getenv("GOOGLE_API_KEY")
    )
except Exception:
    api_key = os.getenv("GOOGLE_API_KEY")

# Check API key
if not api_key:
    st.error("Please add GOOGLE_API_KEY in Streamlit Secrets.")
    st.stop()

# Initialize Gemini model
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=api_key,
    temperature=0.7
)

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Clear chat button
if st.button("🗑️ Clear Chat"):
    st.session_state.messages = []
    st.rerun()

# Display previous chat messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat input
user_input = st.chat_input("Ask me anything...")

if user_input:

    # Save user message
    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })

    # Display user message
    with st.chat_message("user"):
        st.markdown(user_input)

    # Prepare conversation history
    history = [
        SystemMessage(
            content="You are a helpful AI assistant. "
                    "Give clear, accurate and easy-to-understand answers."
        )
    ]

    for msg in st.session_state.messages:
        if msg["role"] == "user":
            history.append(
                HumanMessage(content=msg["content"])
            )
        else:
            history.append(
                AIMessage(content=msg["content"])
            )

    # Generate AI response
    with st.chat_message("assistant"):
        with st.spinner("Thinking... 🤔"):

            try:
                response = llm.invoke(history)

                # Extract readable text from Gemini response
                content = response.content

                if isinstance(content, str):
                    answer = content

                elif isinstance(content, list):
                    text_parts = []

                    for block in content:
                        if isinstance(block, dict):
                            if block.get("type") == "text":
                                text_parts.append(
                                    block.get("text", "")
                                )

                        elif hasattr(block, "text"):
                            text_parts.append(block.text)

                    answer = "\n".join(text_parts)

                else:
                    answer = str(content)

                # Display clean response
                st.markdown(answer)

                # Save assistant response
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })

            except Exception as e:
                st.error(f"Error: {e}")
