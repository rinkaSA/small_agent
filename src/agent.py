import os
import sys
import ast
import operator as op
from typing import Optional, Dict, Any, List

from dotenv import load_dotenv
load_dotenv()

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain.tools import tool
from langchain.agents import AgentExecutor, create_react_agent
from langchain_core.prompts import PromptTemplate
from langchain.memory import ConversationBufferMemory
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

import yaml
import glob

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_PATH = os.path.join(BASE_DIR, "data", "countries.yaml")
DOCS_PATH = os.path.join(BASE_DIR, "data", "docs")

# tool 1 for country look up
with open(DATA_PATH, "r", encoding="utf-8") as f:
    _COUNTRIES = yaml.safe_load(f)

@tool
def lookup_country(name: str) -> str:
    """Look up basic info for a country by exact name (e.g., 'Spain').
    Returns JSON with keys: capital, population_millions.
    """
    name = name.strip()
    if name in _COUNTRIES:
        info = _COUNTRIES[name]
        return str({"name": name, **info})
    # best-effort case-insensitive lookup
    for k, v in _COUNTRIES.items():
        if k.lower() == name.lower():
            return str({"name": k, **v})
    return f"Not found: {name}. Try one of: {', '.join(_COUNTRIES.keys())}"


# tool 2 calculator
# Supports +, -, *, /, **, and parentheses.
_ALLOWED_NODES = {
    ast.Expression, ast.BinOp, ast.UnaryOp, ast.Pow, ast.Mult, ast.Div, ast.Add, ast.Sub,
    ast.USub, ast.UAdd, ast.Load, ast.Constant, ast.Mod, ast.FloorDiv
}
_OPERATORS = {
    ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv,
    ast.Pow: op.pow, ast.Mod: op.mod, ast.FloorDiv: op.floordiv,
    ast.UAdd: lambda x: x, ast.USub: lambda x: -x
}

def _eval_node(node):
    if type(node) not in _ALLOWED_NODES:
        raise ValueError(f"Unsupported expression: {type(node).__name__}")
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError("Only numbers are allowed.")
    if isinstance(node, ast.UnaryOp):
        return _OPERATORS[type(node.op)](_eval_node(node.operand))
    if isinstance(node, ast.BinOp):
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        return _OPERATORS[type(node.op)](left, right)
    raise ValueError("Invalid expression")

@tool
def calc(expression: str) -> str:
    """Safely evaluate a basic math expression, e.g. '12 * (7 + 3) / 5'."""
    try:
        tree = ast.parse(expression, mode="eval")
        result = _eval_node(tree)
        return str(result)
    except Exception as e:
        return f"Calc error: {e}"


# tool 3 for reading text files
@tool
def read_text(filename: str) -> str:
    """Read a small .txt file from data/docs/. Provide just the filename, e.g., 'intro.txt'."""
    safe_name = os.path.basename(filename)
    path = os.path.join(DOCS_PATH, safe_name)
    if not os.path.exists(path):
        files = ", ".join(sorted(os.path.basename(p) for p in glob.glob(os.path.join(DOCS_PATH, "*.txt"))))
        return f"File not found. Available: {files}"
    try:
        with open(path, "r", encoding="utf-8") as f:
            content = f.read()
        if len(content) > 3000:
            return content[:3000] + "... [truncated]"
        return content
    except Exception as e:
        return f"read_text error: {e}"


# tool 4 retrieval docs wit FAISS
# Build (or rebuild) a tiny index at startup.
def _build_vectorstore():
    txts = []
    for p in glob.glob(os.path.join(DOCS_PATH, "*.txt")):
        with open(p, "r", encoding="utf-8") as f:
            txts.append((os.path.basename(p), f.read()))
    if not txts:
        return None
    splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=80)
    documents = []
    for fname, text in txts:
        for chunk in splitter.split_text(text):
            documents.append({"page_content": chunk, "metadata": {"source": fname}})
    embeddings = OpenAIEmbeddings()  # uses OPENAI_API_KEY
    # Convert dicts to LangChain Documents on the fly
    from langchain_core.documents import Document
    lc_docs = [Document(page_content=d["page_content"], metadata=d["metadata"]) for d in documents]
    return FAISS.from_documents(lc_docs, embeddings)

_VECTORSTORE = _build_vectorstore()

@tool
def search_docs(query: str) -> str:
    """Semantic search over data/docs/ using embeddings. Returns top snippets with sources."""
    if _VECTORSTORE is None:
        return "No docs indexed."
    try:
        hits = _VECTORSTORE.similarity_search(query, k=4)
        parts = []
        for i, doc in enumerate(hits, 1):
            parts.append(f"[{i}] ({doc.metadata.get('source')}) {doc.page_content.strip()}")
        return "\\n\\n".join(parts) if parts else "No relevant passages."
    except Exception as e:
        return f"search_docs error: {e}"


# tool 5 simple planning helper
PLAN_PROMPT = PromptTemplate.from_template(
    "You are a concise planner. Break the user's goal into 2-5 numbered steps.\\nGoal: {goal}"
)
def _make_planner_llm():
    model_name = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
    return ChatOpenAI(model=model_name, temperature=0)

@tool
def make_plan(goal: str) -> str:
    """Create a short numbered plan (2-5 steps) before solving the task."""
    llm = _make_planner_llm()
    plan = llm.invoke(PLAN_PROMPT.format(goal=goal))
    return plan.content.strip()


# make a ReAct agent with these tools + memory 
TOOLS = [lookup_country, calc, read_text, search_docs, make_plan]

REACT_PROMPT = PromptTemplate.from_template(
    """You are a helpful assistant that decides when to use tools.
You can look up simple country facts, read local files, search a small doc index, and calculate.
Think step by step, and show tool use in ReAct style.

Available tools:
- lookup_country(name): basic facts (capital, population_millions) for a given country.
- calc(expression): evaluate arithmetic like 2 + 3 * 4 or (12 * (7 + 3)) / 5.
- read_text(filename): read text files from data/docs/.
- search_docs(query): semantic search over data/docs/ (FAISS + OpenAI embeddings).
- make_plan(goal): produce a short plan (2–5 steps) before acting.

Conversation so far:
{chat_history}

Question: {input}
{agent_scratchpad}
"""
)

def make_agent(model: Optional[str] = None):
    model_name = model or os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
    llm = ChatOpenAI(model=model_name, temperature=0)
    agent = create_react_agent(llm=llm, tools=TOOLS, prompt=REACT_PROMPT)
    memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
    return AgentExecutor(agent=agent, tools=TOOLS, memory=memory, verbose=True)

def main():
    agent = make_agent()
    user_input = " ".join(sys.argv[1:]).strip()
    if not user_input:
        print("Interactive mode. Type a question (Ctrl+C to exit).")
        print("Examples:")
        print("  Make a quick plan to calculate the combined population of Spain and Portugal, then do it.")
        print("  Read intro.txt and summarize it.")
        print("  Search the docs for anything about Lisbon, then report the lines you found.")
        try:
            while True:
                q = input("\nYou> ").strip()
                if not q:
                    continue
                result = agent.invoke({"input": q})
                print("\nAgent>", result["output"])
        except KeyboardInterrupt:
            print("\nGoodbye!")
    else:
        result = agent.invoke({"input": user_input})
        print(result["output"])

if __name__ == "__main__":
    main()
