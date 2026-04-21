# HR Policy Assistant (Agentic AI System)

## Project Title
**HR Policy Assistant – A Multi-Agentic RAG System for Corporate Compliance**

## Overview
This project is a sophisticated Agentic AI system designed to answer HR-related queries with high precision and faithfulness. Built using **LangGraph** and **ChromaDB**, the assistant uses a multi-node workflow to retrieve information from official HR policy documents, manage conversation memory, and perform self-evaluation on its responses.

## Tech Stack
- **Framework:** LangGraph / LangChain
- **LLM:** Groq (Llama 3.3 70B)
- **Vector DB:** ChromaDB
- **Embeddings:** HuggingFace (all-MiniLM-L6-v2)
- **UI:** Streamlit
- **Evaluation:** RAGAS-style Faithfulness Checks

## Key Features
1. **Agentic Workflow:** 8-node system including memory, routing, retrieval, tools, and evaluation.
2. **Precision RAG:** Answers are strictly grounded in 10 curated HR policy documents.
3. **Self-Correction:** Automatically retries response generation if the faithfulness score falls below 0.7.
4. **Memory Persistence:** Remembers user names and conversation context using `MemorySaver`.
5. **Tool Integration:** Integrated Date/Time tool for context-aware responses.
6. **Professional UI:** Interactive chat interface with source tracking and multi-turn support.

## Project Structure
- `part1_knowledge_base.py`: ChromaDB initialization with 10 HR documents.
- `part2_and_3_state_and_nodes.py`: Definition of `CapstoneState` and the 8 workflow nodes.
- `part4_and_5_graph_and_tests.py`: LangGraph construction and 10 comprehensive test cases.
- `part6_ragas_evaluation.py`: LLM-based evaluation of Faithfulness, Relevancy, and Precision.
- `capstone_streamlit.py`: Streamlit-based web application.
- `agent.py`: Production-ready agent class for easy deployment.

## How to Run

1. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Setup Environment:**
   Create a `.env` file and add your Groq API Key:
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   ```

3. **Initialize Knowledge Base:**
   ```bash
   python part1_knowledge_base.py
   ```

4. **Launch Application:**
   ```bash
   streamlit run capstone_streamlit.py
   ```

## Answer Rules
- The assistant follows a **STRICT** grounding rule: "Answer ONLY from retrieved context."
- If the answer is not found: "I don't have that information. Please contact HR."

---
*Created for Final Capstone Submission – 2026*
