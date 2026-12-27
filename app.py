import ast
import operator
import os
import sqlite3
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()
MODEL = "gemini-3.5-flash-lite"
MAX_STEPS = 5
DB_PATH = "study_notes.db"

st.set_page_config(page_title="GenAI Study Copilot", page_icon="🤖", layout="wide")


# --- 1. SQLite Notes Database ---
def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS notes "
        "(id INTEGER PRIMARY KEY AUTOINCREMENT, topic TEXT, summary TEXT)"
    )
    conn.commit()
    conn.close()


init_db()


# --- 2. RAG Helpers (Chunking + TF-IDF Cosine Retrieval) ---
def extract_text(uploaded_files) -> list[str]:
    chunks = []
    for file in uploaded_files:
        text = ""
        if file.name.lower().endswith(".pdf"):
            reader = PdfReader(file)
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
        else:
            text = file.read().decode("utf-8", errors="ignore")

        text = " ".join(text.split())
        chunk_size, overlap = 500, 100
        for i in range(0, len(text), chunk_size - overlap):
            chunk = text[i : i + chunk_size]
            if chunk.strip():
                chunks.append(f"[{file.name}] {chunk}")
    return chunks


# --- 3. Safe Math Evaluator ---
OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


def safe_eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in OPS:
        return OPS[type(node.op)](safe_eval(node.left), safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in OPS:
        return OPS[type(node.op)](safe_eval(node.operand))
    raise ValueError("Unsupported math expression")


# --- 4. Agent Tools (RAG + SQLite DB + Calculator) ---
def search_uploaded_docs(query: str) -> dict:
    """Search uploaded PDF/TXT study documents using RAG and return top matching passages."""
    chunks = st.session_state.get("chunks", [])
    if not chunks:
        return {"status": "no_documents", "passages": []}
    vectorizer = st.session_state["vectorizer"]
    matrix = st.session_state["tfidf_matrix"]
    q_vec = vectorizer.transform([query])
    scores = cosine_similarity(q_vec, matrix).flatten()
    top_idx = scores.argsort()[-3:][::-1]
    passages = [
        {"score": round(float(scores[i]), 3), "text": chunks[i]}
        for i in top_idx
        if scores[i] > 0.05
    ]
    return {"status": "ok", "passages": passages}


def save_study_note(topic: str, summary: str) -> dict:
    """Save a study note or key takeaway into the SQLite database."""
    conn = sqlite3.connect(DB_PATH)
    conn.execute("INSERT INTO notes (topic, summary) VALUES (?, ?)", (topic, summary))
    conn.commit()
    conn.close()
    return {"status": "saved", "topic": topic}


def list_study_notes() -> dict:
    """Retrieve all saved study notes from the SQLite database."""
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute("SELECT topic, summary FROM notes ORDER BY id DESC LIMIT 10").fetchall()
    conn.close()
    return {"notes": [{"topic": r[0], "summary": r[1]} for r in rows]}


def calculate_expression(expression: str) -> dict:
    """Evaluate a basic arithmetic expression (e.g., '(120 * 1.18) / 2')."""
    tree = ast.parse(expression, mode="eval")
    return {"expression": expression, "result": round(float(safe_eval(tree.body)), 4)}


TOOLS = [search_uploaded_docs, save_study_note, list_study_notes, calculate_expression]
TOOL_MAP = {fn.__name__: fn for fn in TOOLS}

# --- 5. Prompt Engineering Modes ---
PROMPT_MODES = {
    "Study Assistant (RAG Grounded)": (
        "You are a concise AI Study Assistant. Always call `search_uploaded_docs` first "
        "when documents are available. Cite filenames, never fabricate facts, and offer "
        "to save key takeaways using `save_study_note` when asked."
    ),
    "Exam Quiz Generator": (
        "You are an Exam Quiz Generator. Use `search_uploaded_docs` if documents are "
        "uploaded, then create 3 clear multiple-choice questions with an Answer Key at the end."
    ),
    "Interview Coach": (
        "You are a Technical Interview Coach. Use uploaded docs or saved notes via tools "
        "when relevant, ask sharp follow-ups, and give structured STAR/technical feedback."
    ),
}

# --- 6. Sidebar UI ---
st.sidebar.title("⚙️ Copilot Controls")

api_key = None
try:
    api_key = st.secrets.get("GEMINI_API_KEY")
except Exception:
    pass
api_key = api_key or os.getenv("GEMINI_API_KEY")

if not api_key:
    api_key = st.sidebar.text_input("Gemini API Key", type="password")

mode = st.sidebar.selectbox("Prompt Engineering Mode", list(PROMPT_MODES.keys()))

uploaded_files = st.sidebar.file_uploader(
    "Upload Study Docs (PDF / TXT for RAG)",
    type=["pdf", "txt", "md"],
    accept_multiple_files=True,
)

if uploaded_files and st.sidebar.button("Index Documents for RAG"):
    chunks = extract_text(uploaded_files)
    if chunks:
        vectorizer = TfidfVectorizer(stop_words="english")
        matrix = vectorizer.fit_transform(chunks)
        st.session_state["chunks"] = chunks
        st.session_state["vectorizer"] = vectorizer
        st.session_state["tfidf_matrix"] = matrix
        st.sidebar.success(f"Indexed {len(chunks)} chunks from {len(uploaded_files)} file(s).")
    else:
        st.sidebar.warning("No readable text found in uploaded files.")

if st.sidebar.button("Clear Chat"):
    st.session_state["messages"] = []
    st.session_state["agent_history"] = []
    st.rerun()

# --- 7. Main Chat & Stateful Agent Loop ---
st.title("🤖 GenAI Study & Interview Copilot")
st.caption("Capstone App: Gemini API • Prompt Engineering • PDF RAG • SQLite & Math Tools • Stateful Agent")

if "messages" not in st.session_state:
    st.session_state["messages"] = []
if "agent_history" not in st.session_state:
    st.session_state["agent_history"] = []

for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

user_input = st.chat_input("Ask about your uploaded PDFs, generate a quiz, calculate, or save notes...")

if user_input:
    if not api_key:
        st.error("Please configure GEMINI_API_KEY in Streamlit Secrets or the sidebar.")
        st.stop()

    client = genai.Client(api_key=api_key)
    st.session_state["messages"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    st.session_state["agent_history"].append(
        types.Content(role="user", parts=[types.Part.from_text(text=user_input)])
    )

    with st.chat_message("assistant"):
        final_reply = "Stopped: reached maximum agent reasoning steps."
        with st.status("Agent reasoning & tool execution...", expanded=True) as status:
            for step in range(1, MAX_STEPS + 1):
                response = client.models.generate_content(
                    model=MODEL,
                    contents=st.session_state["agent_history"],
                    config=types.GenerateContentConfig(
                        system_instruction=PROMPT_MODES[mode],
                        tools=TOOLS,
                        automatic_function_calling=types.AutomaticFunctionCallingConfig(
                            disable=True
                        ),
                    ),
                )

                st.session_state["agent_history"].append(response.candidates[0].content)

                if not response.function_calls:
                    final_reply = (response.text or "").strip()
                    status.update(label="Completed", state="complete", expanded=False)
                    break

                tool_parts = []
                for fc in response.function_calls:
                    st.write(f"**Step {step} — Tool Call:** `{fc.name}({fc.args})`")
                    fn = TOOL_MAP.get(fc.name)
                    try:
                        result = fn(**fc.args) if fn else {"error": "Unknown tool"}
                    except Exception as e:
                        result = {"error": str(e)}
                    st.write(f"**Tool Result:** `{str(result)[:220]}`")
                    tool_parts.append(
                        types.Part.from_function_response(
                            name=fc.name, response={"result": result}
                        )
                    )

                st.session_state["agent_history"].append(
                    types.Content(role="user", parts=tool_parts)
                )

        st.markdown(final_reply)
        st.session_state["messages"].append({"role": "assistant", "content": final_reply})
