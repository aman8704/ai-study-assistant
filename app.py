"""AI Study Assistant: a small LLM application built with Streamlit, using Groq or Hugging Face."""

import os

import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from huggingface_hub import InferenceClient

load_dotenv()  # reads the API keys from a .env file, if there is one

MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]
# Both services offer the same models and the same chat interface.
PROVIDERS = {
    "Groq": {"client": Groq, "env": "GROQ_API_KEY", "keys_url": "https://console.groq.com/keys"},
    "Hugging Face": {
        "client": InferenceClient,
        "env": "HF_TOKEN",
        "keys_url": "https://huggingface.co/settings/tokens",
    },
}
LANGUAGES = ["Hindi", "English", "Spanish", "French", "German", "Japanese"]

# Each mode is the same model with a different instruction (the "system prompt").
# "memory" says whether earlier messages are sent along with the new one.
MODES = {
    "Chat": {
        "prompt": "You are a helpful, friendly assistant. Answer clearly and honestly.",
        "memory": True,
    },
    "Explain Simply": {
        "prompt": "Explain the user's topic to a complete beginner. Use simple words, "
        "short sentences and one everyday example.",
        "memory": True,
    },
    "Summarize": {
        "prompt": "Summarize the user's text in a few short bullet points. "
        "Do not add information that is not in the text.",
        "memory": False,
    },
    "Translate": {
        "prompt": "Translate the user's text into {language}. Reply with the translation only.",
        "memory": False,
    },
}


def build_messages(system_prompt, history, user_text, memory):
    """Create the list of messages that is sent to the model."""
    past = history if memory else []
    return [
        {"role": "system", "content": system_prompt},
        *past,
        {"role": "user", "content": user_text},
    ]


def stream_reply(client, model, messages, temperature):
    """Yield the model's answer piece by piece as it is generated."""
    stream = client.chat.completions.create(
        model=model, messages=messages, temperature=temperature, stream=True
    )
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content


def explain_error(error, provider):
    """Turn an error from either service into a message a user can act on."""
    response = getattr(error, "response", None)
    status = getattr(response, "status_code", None)
    if status == 401:
        return f"{provider} rejected the API key. Check it and try again."
    if status == 402:
        return (
            f"Your {provider} account has no credits left. Add credits at "
            "https://huggingface.co/settings/billing or switch the provider to Groq."
        )
    if status == 429:
        return "Rate limit reached. Wait a minute and try again."
    return f"{provider} request failed: {error}"


st.set_page_config(page_title="AI Study Assistant", page_icon="📚")
st.title("📚 AI Study Assistant")

with st.sidebar:
    st.header("Settings")
    # Start on the provider whose key is already saved.
    names = list(PROVIDERS)
    saved = [i for i, name in enumerate(names) if os.getenv(PROVIDERS[name]["env"])]
    provider = st.selectbox("Provider", names, index=saved[0] if saved else 0)
    settings = PROVIDERS[provider]
    api_key = os.getenv(settings["env"]) or st.text_input(f"{provider} API key", type="password")
    mode = st.selectbox("Mode", list(MODES))
    model = st.selectbox("Model", MODELS)
    temperature = st.slider("Creativity (temperature)", 0.0, 1.5, 0.5, 0.1)
    system_prompt = MODES[mode]["prompt"]
    if mode == "Translate":
        system_prompt = system_prompt.format(language=st.selectbox("Translate into", LANGUAGES))
    clear = st.button("Clear this conversation")

# Streamlit reruns the whole script on every click, so history lives in session_state.
if "histories" not in st.session_state:
    st.session_state.histories = {name: [] for name in MODES}
if clear:
    st.session_state.histories[mode] = []
history = st.session_state.histories[mode]

if not api_key:
    st.info(f"Add your {provider} API key in the sidebar to start. Get one at {settings['keys_url']}")
    st.stop()

for message in history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if user_text := st.chat_input("Type your question or paste your text..."):
    with st.chat_message("user"):
        st.markdown(user_text)

    messages = build_messages(system_prompt, history, user_text, MODES[mode]["memory"])

    with st.chat_message("assistant"):
        try:
            client = settings["client"](api_key=api_key)
            reply = st.write_stream(stream_reply(client, model, messages, temperature))
        except Exception as error:  # each service has its own error classes
            st.error(explain_error(error, provider))
        else:
            # Save the exchange only when it succeeded.
            history.append({"role": "user", "content": user_text})
            history.append({"role": "assistant", "content": reply})
