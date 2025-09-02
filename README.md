# LangChain Agent — Extended Starter

A sminimal repo that demonstrates a **LangChain AI agent** with multiple tools, conversational memory, retrieval, and simple planning.

The agent can:

- **Lookup structured facts** from a local YAML knowledge base (`data/countries.yaml`).
-  **Calculate** expressions safely with a custom calculator tool.
- **Read local text files** (`data/docs/*.txt`) via a file-reader tool.
- **Search documents semantically** using embeddings + FAISS (`search_docs`).
- **Make short plans** before solving tasks with a `make_plan` tool.
- **Remember context** in-session using `ConversationBufferMemory`.

This lets you experiment with **tool-using agents** that can mix reasoning, retrieval, arithmetic, and memory.

---

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate   


pip install -r requirements.txt


set up openai api key in .env

# Run once-off:
python src/agent.py "What’s the combined population of Spain and Portugal?"

# start in interactive mode (no args):
python src/agent.py
```

---

## Repo layout

```
langchain-agent-starter/
├── data/
│   ├── countries.yaml          # tiny YAML knowledge base
│   └── docs/                   # sample text docs for retrieval + file reading
│       ├── intro.txt
│       └── demo.txt
├── src/
│   └── agent.py                # all tools + agent logic
├── .env.example                # sample env file (put OPENAI_API_KEY here)
├── requirements.txt            # deps (LangChain + FAISS + dotenv + PyYAML)
└── README.md
```

---

## Tools available

- **lookup_country(name)** → `{capital, population_millions}` for a country.
- **calc(expression)** → evaluate math safely (e.g., `12 * (7 + 3)`).
- **read_text(filename)** → read a file from `data/docs/`.
- **search_docs(query)** → semantic retrieval over `data/docs/` (OpenAI embeddings + FAISS).
- **make_plan(goal)** → produce a 2–5 step plan before acting.

---

## Example prompts

- “What’s the combined population of Spain and Portugal? Show your steps.”
- “List the capital of Portugal, then add 123 + 456 and multiply by 3.”
- “Make a quick plan to calculate the Iberian population, then execute it.”
- “Read `intro.txt` and summarize it.”
- “Search the docs for mentions of Lisbon and quote the relevant passages.”

---

## Notes

- Memory is session-only (resets when you restart the script).
- The retrieval index is rebuilt on startup from any `.txt` in `data/docs/`.
- The calculator is deliberately constrained for safety (no variables, just numbers + operators).
