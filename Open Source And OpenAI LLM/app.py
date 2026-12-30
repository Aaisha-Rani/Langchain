"""LangServe API: OpenAI writes the essay, a local Llama 2 (Ollama) writes the poem."""
import os

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import OllamaLLM
from langchain_openai import ChatOpenAI
from langserve import add_routes

load_dotenv()

if not os.getenv("OPENAI_API_KEY"):
    raise SystemExit("OPENAI_API_KEY is not set. Add it to a .env file or your environment.")

app = FastAPI(
    title="LangChain Server",
    version="1.0",
    description="A simple API server",
)

model = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-6-luna"))
llm = OllamaLLM(model=os.getenv("OLLAMA_MODEL", "llama2"))

prompt1 = ChatPromptTemplate.from_template("Write me an essay about {topic} with 100 words")
prompt2 = ChatPromptTemplate.from_template(
    "Write me a poem about {topic} for a 5 year old child with 100 words"
)

add_routes(app, model, path="/openai")
add_routes(app, prompt1 | model, path="/essay")
add_routes(app, prompt2 | llm, path="/poem")

if __name__ == "__main__":
    uvicorn.run(app, host="localhost", port=8000)
