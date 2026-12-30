# LangChain Projects

Small LLM apps built with LangChain: OpenAI chatbots, a local Llama 2 chatbot through Ollama, a LangServe API with its own front end, and an agent that searches several data sources.

## What's inside

| Project | File | What it does |
|---|---|---|
| Simple prompt app | `main.py` | Sends one question to OpenAI and shows the answer in Streamlit |
| Celebrity search | `example2.py` | Chains three prompts with `SequentialChain`: who the person is, when they were born, and what happened around that date |
| Q&A chatbot (OpenAI) | `Q&A Chatbot .../app.py` | Prompt, model and output parser joined in one chain, with optional LangSmith tracing |
| Q&A chatbot (Llama 2) | `Q&A Chatbot .../localama.py` | The same chatbot running on your own machine through Ollama |
| LangServe API | `Open Source And OpenAI LLM/app.py` | FastAPI server with `/openai`, `/essay` (OpenAI) and `/poem` (Llama 2) routes |
| API client | `Open Source And OpenAI LLM/client.py` | Streamlit page that calls the API |
| Advanced RAG agent | `Advanced RAG .../*.ipynb` | Agent that picks between Wikipedia, arXiv and a FAISS index of the LangSmith docs |

## How the RAG agent works

```mermaid
flowchart LR
    Q[Question] --> A[OpenAI tools agent]
    A --> W[Wikipedia]
    A --> X[arXiv]
    A --> F[FAISS index of LangSmith docs]
    W --> A
    X --> A
    F --> A
    A --> R[Answer]
```

## Run it

```bash
git clone https://github.com/Aaisha-Rani/Langchain.git
cd Langchain
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Copy `env.example` to a new file called `.env` and add your own OpenAI key.

```bash
streamlit run main.py
streamlit run example2.py
```

For the chatbots:

```bash
cd "Q&A Chatbot Using OpenAI And Open Source LLM's using Langchain And Ollama"
streamlit run app.py           # OpenAI
ollama pull llama2             # once, for the local model
streamlit run localama.py      # Llama 2
```

For the API, use two terminals inside `Open Source And OpenAI LLM`:

```bash
python app.py                  # terminal 1, http://localhost:8000/docs
streamlit run client.py        # terminal 2
```

## Settings

| Variable | Needed for | Default |
|---|---|---|
| `OPENAI_API_KEY` | Everything except `localama.py` | none |
| `OPENAI_MODEL` | Choosing the OpenAI model | `gpt-6-luna` |
| `OLLAMA_MODEL` | Choosing the local model | `llama2` |
| `LANGCHAIN_API_KEY` | LangSmith tracing (optional) | off |

## Good to know

- These are learning projects. There is no login, rate limiting or conversation history.
- `example2.py` uses `LLMChain` and `SequentialChain`, which LangChain has replaced with newer APIs, so the requirements stay on LangChain 0.3.
- The first version used `gpt-3.5-turbo`, which OpenAI has shut down. If the default model is retired too, change `OPENAI_MODEL`.
