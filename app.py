"""Streamlit interface:  streamlit run app.py   (Ollama must be running, with llama3.2 pulled)"""
import streamlit as st

from counsellor import config
from counsellor.pipeline import handle

st.set_page_config(page_title="AI Mental Health Counsellor", page_icon="🧠")
EMOJI = {"sadness": "😢", "joy": "😊", "love": "❤️", "anger": "😠", "fear": "😨", "surprise": "😲"}

with st.sidebar:
    st.header("Need help right now?")
    st.markdown("- **US:** call or text **988**\n- Text **HOME** to **741741**\n"
                "- **Emergency:** call **911**\n- **Elsewhere:** findahelpline.com")
    st.header("About")
    st.caption("A self-help tool, not a therapist or a crisis service. Every message is first checked "
               "for signs of crisis; if any are found, the app shows crisis resources instead of a reply. "
               f"Everything runs on this computer (emotion model + {config.LLM_MODEL} via Ollama).")
    details = st.toggle("Show technical details", value=False)

st.title("🧠 AI Mental Health Counsellor")
st.caption("Share how you're feeling. This is a supportive self-help tool, not professional care.")

st.session_state.setdefault("history", [])


def show(result: dict) -> None:
    if result["crisis"]:
        st.error(result["reply"])
    else:
        emo = result["emotion"]
        st.caption(f"{EMOJI.get(emo['emotion'], '')} Emotion model's guess: **{emo['emotion']}** "
                   f"({emo['confidence']:.0%}) · the reply is based on what you wrote")
        st.markdown(result["reply"])
    if details:
        st.caption(f"Safety check: pattern={result['risk']['pattern']}, LLM={result['risk']['llm']} · "
                   + " · ".join(f"{k.removesuffix('_s')} {v:.1f}s" for k, v in result["timings"].items()))


for item in st.session_state.history:
    with st.chat_message("user"):
        st.markdown(item["text"])
    with st.chat_message("assistant"):
        show(item["result"])

if text := st.chat_input("How are you feeling today?"):
    with st.chat_message("user"):
        st.markdown(text)
    with st.chat_message("assistant"):
        with st.spinner("Reading your message..."):
            result = handle(text)
        show(result)
    st.session_state.history.append({"text": text, "result": result})