"""Chain three prompts: who is this person -> when were they born -> what happened then."""
import os

import streamlit as st
from dotenv import load_dotenv
from langchain.chains import LLMChain, SequentialChain
from langchain.memory import ConversationBufferMemory
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI

load_dotenv()

st.title("Celebrity Search Results")

if not os.getenv("OPENAI_API_KEY"):
    st.error("OPENAI_API_KEY is not set. Add it to a .env file or your environment.")
    st.stop()

input_text = st.text_input("Search the celebrity you want")

llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-6-luna"))

# Memory: one buffer per step
person_memory = ConversationBufferMemory(input_key="name", memory_key="chat_history")
dob_memory = ConversationBufferMemory(input_key="person", memory_key="chat_history")
descr_memory = ConversationBufferMemory(input_key="dob", memory_key="description_history")

# Step 1: who is this person?
first_input_prompt = PromptTemplate(
    input_variables=["name"],
    template="Tell me about celebrity {name}",
)
chain = LLMChain(
    llm=llm, prompt=first_input_prompt, verbose=True, output_key="person", memory=person_memory
)

# Step 2: when were they born?
second_input_prompt = PromptTemplate(
    input_variables=["person"],
    template="When was this person born? Answer with the date only.\n\n{person}",
)
chain2 = LLMChain(
    llm=llm, prompt=second_input_prompt, verbose=True, output_key="dob", memory=dob_memory
)

# Step 3: what else happened around that date?
third_input_prompt = PromptTemplate(
    input_variables=["dob"],
    template="Mention 5 major events that happened around {dob} in the world",
)
chain3 = LLMChain(
    llm=llm, prompt=third_input_prompt, verbose=True, output_key="description", memory=descr_memory
)

parent_chain = SequentialChain(
    chains=[chain, chain2, chain3],
    input_variables=["name"],
    output_variables=["person", "dob", "description"],
    verbose=True,
)

if input_text:
    result = parent_chain.invoke({"name": input_text})

    st.subheader(result["name"])
    st.write(result["person"])
    st.write("**Born:**", result["dob"])

    with st.expander("Major Events"):
        st.info(result["description"])

    with st.expander("Conversation memory"):
        st.text(person_memory.buffer)
