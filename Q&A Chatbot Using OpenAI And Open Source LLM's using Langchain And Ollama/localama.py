"""Q&A chatbot that runs Llama 2 on your own machine through Ollama."""
import os

import streamlit as st
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import OllamaLLM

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

st.title("LangChain Demo With Llama 2")
input_text = st.text_input("Search the topic you want")

llm = OllamaLLM(model=os.getenv("OLLAMA_MODEL", "llama2"))
chain = prompt | llm | StrOutputParser()

if input_text:
    st.write(chain.invoke({"question": input_text}))
