"""Streamlit front end for the LangServe API in app.py (start app.py first)."""
import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")


def call_api(path, topic):
    response = requests.post(
        f"{API_URL}/{path}/invoke", json={"input": {"topic": topic}}, timeout=120
    )
    response.raise_for_status()
    return response.json()["output"]


def get_openai_response(topic):
    return call_api("essay", topic)["content"]  # chat models return a message


def get_ollama_response(topic):
    return call_api("poem", topic)  # plain LLMs return a string


st.title("LangChain Demo With OpenAI And Llama 2")
essay_topic = st.text_input("Write an essay on")
poem_topic = st.text_input("Write a poem on")

try:
    if essay_topic:
        st.write(get_openai_response(essay_topic))
    if poem_topic:
        st.write(get_ollama_response(poem_topic))
except requests.RequestException as error:
    st.error(f"Could not get an answer from {API_URL}. Is app.py running? ({error})")
