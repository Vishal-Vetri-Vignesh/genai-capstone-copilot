# GenAI Study & Interview Copilot (Module 6 Capstone)

An end-to-end Generative AI web application integrating **Gemini LLM API**, **Prompt Engineering**, **Retrieval-Augmented Generation (RAG)**, **External/DB Tools**, and a **Stateful Agent Loop**, deployed live on Streamlit Community Cloud.

## Live Demo
- **Live Website**: <https://genai-capstone-copilot-smssvmwagu2ix9jmvmpzt5.streamlit.app/>

## Architecture Diagram

```mermaid
flowchart LR
    U["User (Streamlit UI)"] --> P["Prompt Mode Selector"]
    U --> D["PDF/TXT Upload"]
    D --> C["Chunker + TF-IDF Index"]
    P --> A["Stateful AI Agent (gemini-3.5-flash-lite)"]
    A -->|"Tool 1: RAG"| C
    A -->|"Tool 2: Notes"| DB["SQLite Database"]
    A -->|"Tool 3: Math"| M["Safe AST Calculator"]
    C --> A
    DB --> A
    M --> A
    A --> R["Grounded Response + Tool Trace"]
