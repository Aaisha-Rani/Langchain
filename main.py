"""Ask OpenAI a question from a small Streamlit page."""
import os

import streamlit as st
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

st.title("LangChain Demo With OpenAI API")

if not os.getenv("OPENAI_API_KEY"):
    st.error("OPENAI_API_KEY is not set. Add it to a .env file or your environment.")
    st.stop()

input_text = st.text_input("Search the topic you want")

llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-6-luna"))

if input_text:
    st.write(llm.invoke(input_text).content)
