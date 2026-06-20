# AI Data Science Agent (LangGraph + LLM System)

An interactive end-to-end data science agent that can understand user requests, process datasets, generate and execute code, and respond with analytical insights through a conversational interface.

The system is built using LangGraph for orchestration and integrates multiple local LLMs via Ollama to handle planning, code generation, execution, and review.

---

## Overview

This project implements a multi-agent system that can:

- Accept natural language data science requests
- Load and process datasets dynamically
- Generate analysis or modeling code
- Execute and debug code automatically
- Produce structured insights and explanations
- Support interactive chat-based workflows

The system is designed to behave like an autonomous data scientist capable of iterative reasoning and refinement.

---

## Architecture

The workflow is structured as a directed graph:

User Request  
↓  
Planner Agent (understands task and builds strategy)  
↓  
Coder Agent (generates executable code)  
↓  
Executor (runs code and captures output/errors)  
↓  
Reviewer Agent (validates results and decides retry or finish)  
↓  
Final Response (analysis + results)


---

## Key Capabilities

- Interactive conversational interface (chat-based workflow planned)
- Dynamic dataset loading (CSV-based currently)
- Multi-step reasoning using LLM agents
- Automatic code generation and execution
- Error correction loop via self-debugging
- Structured output generation (code + results + interpretation)

---

## Tech Stack

- Python
- LangGraph (agent orchestration)
- Ollama (local LLM runtime)
- Pandas / NumPy (data handling)
- Matplotlib / Seaborn (visualization support)
- Subprocess-based code execution sandbox

---

## Project Structure
src/
  main.py              Entry point
  graph.py             LangGraph workflow (agents)
  executor.py          Code execution + auto-debug loop
  llm.py               LLM API wrappers (Ollama)
  state.py             Shared agent state schema
  storage.py           Output persistence layer (planned)
  test_llm.py         LLM sanity tests
  test_executor.py    Executor tests


---

## Planned Features

- Streamlit-based UI
  - Upload dataset
  - Chat with agent
  - View outputs and logs

- Persistent storage layer
  - Save code execution history
  - Store outputs and reports
  - Enable replay of runs

- Notebook export system
  - Convert runs into reproducible notebooks

- Memory system
  - Allow agent to remember previous steps in conversation

---

## How It Works

1. User submits a request in natural language  
2. Planner decomposes the problem into an analytical strategy  
3. Coder generates executable Python (or SQL if needed)  
4. Executor runs the code and captures results/errors  
5. Reviewer evaluates output and decides:
   - approve final result  
   - or send back for correction loop  
6. Final structured response is returned  

---

## Status

This project is under active development. Core agent loop and execution system are functional. UI, memory, and persistence layers are next steps.
