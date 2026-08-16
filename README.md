# AI Data Scientist Agent

An evolving AI Data Scientist system designed to automate and orchestrate the data science workflow from raw data understanding through analysis, modeling, evaluation, and eventually deployment.

The project combines traditional data science tools with LLMs and agentic workflow orchestration. Deterministic operations such as data profiling, statistical analysis, and model training are handled through Python and established ML libraries, while LLMs are used where interpretation, reasoning, and workflow decisions are beneficial.

The system is being built incrementally as a sequence of stages, with each stage producing structured information that can be passed to the next stage.

---

## Project Architecture

The AI Data Scientist is being developed incrementally through a series of stages. Each stage builds on the structured information produced by previous stages while remaining modular and independently testable.

**Data - Understanding - Exploration - Statistics - Features - Modeling - Evaluation - Deployment**

| Stage       | Focus                     | Status         |
| ----------- | ------------------------- | -------------- |
| **Stage 1** | Data Understanding        | In Progress    |
| **Stage 2** | Exploratory Data Analysis | Planned        |
| **Stage 3** | Statistical Analysis      | Planned        |
| **Stage 4** | Feature Engineering       | Planned        |
| **Stage 5** | Model Development         | Planned        |
| **Stage 6** | Model Evaluation          | Planned        |
| **Stage 7** | Deployment / Reporting    | Planned        |

The architecture is intentionally designed to evolve as new capabilities are developed. Stages may eventually contain multiple components, branches, feedback loops, and agent-driven workflows rather than following a strictly linear process.


---

## Stages

### Stage 1 — Data Understanding

The first stage focuses on building a reliable understanding of the dataset before any modeling or deeper analysis begins. The system loads the dataset and its description, performs deterministic Micro EDA, and uses an LLM to interpret the variables and their roles. The resulting information is maintained as structured state so it can serve as a checkpoint for subsequent stages.

**Current status:** In progress

### Stage 2 — Exploratory Data Analysis

This stage will perform deeper exploratory analysis using the understanding established in Stage 1. It will investigate distributions, relationships, missingness, outliers, correlations, and other patterns relevant to the dataset and the data science problem.

**Current status:** Planned

### Stage 3 — Statistical Analysis

This stage will apply statistical methods appropriate to the problem, including statistical inference, hypothesis testing, diagnostics, and model-based statistical analysis where appropriate.

**Current status:** Planned

### Stage 4 — Feature Engineering

This stage will identify and create useful representations of the data based on the findings from previous stages. Feature transformations will be tracked so that the origin and evolution of variables remain understandable throughout the workflow.

**Current status:** Planned

### Stage 5 — Model Development

This stage will train and compare appropriate machine learning models based on the problem type, dataset characteristics, and findings from earlier stages.

**Current status:** Planned

### Stage 6 — Model Evaluation

This stage will evaluate models using metrics and validation strategies appropriate to the problem. The goal is to provide reliable comparisons and identify the model that best satisfies the project's objectives.

**Current status:** Planned

### Stage 7 — Deployment / Reporting

The final stage will focus on communicating results and, where appropriate, preparing models and workflows for deployment.

**Current status:** Planned

---

## Technology

The project currently uses:

* Python
* Pandas
* Scikit-learn
* PyTorch
* LangChain
* LangGraph
* Ollama
* Pytest
* Git / GitHub

Local LLMs are used during development so that the agent can be developed and tested without relying exclusively on external model APIs.

---

## Documentation

Detailed architectural documentation is maintained in the `architecture/` directory.

| Document       | Description                                                                                                                                            |
| -------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `micro_eda.md` | Documents the design and purpose of the Micro EDA component, including the deterministic dataset profiling performed at the beginning of the workflow. |
| `langchain.md` | Documents how LangChain is used within the system for LLM interaction, prompt management, and chain-based processing.                                  |
| `langgraph.md` | Documents how LangGraph is used to orchestrate the workflow and maintain structured state between components.                                          |

New documentation will be added to this table as additional stages and components are developed.


---

## Project Status

This is an actively developing project.

The system is being built incrementally rather than as a single monolithic application. Each stage is implemented, tested, and integrated before moving to the next stage.

The current focus is **Stage 1 — Data Understanding**.
