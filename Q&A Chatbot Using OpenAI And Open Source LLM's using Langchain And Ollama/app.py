"""Q&A chatbot that uses an OpenAI model."""
import os

import streamlit as st
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

load_dotenv()

# LangSmith tracing is optional: it is only switched on when a key is present
if os.getenv("LANGCHAIN_API_KEY"):
    os.environ["LANGCHAIN_TRACING_V2"] = "true"

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful assistant. Please respond to the user queries"),
        ("user", "Question: {question}"),
    ]
)

st.title("LangChain Demo With OpenAI API")

if not os.getenv("OPENAI_API_KEY"):
    st.error("OPENAI_API_KEY is not set. Add it to a .env file or your environment.")
    st.stop()

input_text = st.text_input("Search the topic you want")

llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-6-luna"))
chain = prompt | llm | StrOutputParser()

if input_text:
    st.write(chain.invoke({"question": input_text}))
