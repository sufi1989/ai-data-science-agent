# Micro EDA Architecture Documentation

## Overview

This document outlines the architecture and data flow of the current Micro EDA (Exploratory Data Analysis) stage in the data-science workflow. The system processes datasets through a series of deterministic steps, maintaining state information throughout the pipeline.

### LangGraphState Schema

The `LangGraphState` TypedDict holds the state of the dataset at various stages of processing:

- **file_path**: str - The location of the original dataset file.
- **dataset_description**: str - User-provided contextual/domain information about the dataset.
- **original_df**: pandas.DataFrame - Untouched DataFrame loaded from the original dataset.
- **df**: pandas.DataFrame - Working copy of the dataset that future nodes can transform.
- **micro_eda**: dict - Factual deterministic output produced by `src/micro_eda.py`.
- **data_understanding**: dict - Structured interpretation produced by `src/micro_eda_understanding.py`.

## Modules and Responsibilities

### src/state.py

**Responsibility:**
Define the schema for the LangGraph state.

**Inputs:**
- None

**Outputs:**
- A TypedDict defining the structure of the LangGraph state.

**Dependencies:**
- typing

**Interacts with LangGraph State:**
- Defines the structure and fields of the state.

### src/graph.py

**Responsibility:**
Create and manage the execution graph for processing the dataset.

**Inputs:**
- None

**Outputs:**
- A compiled graph that can be invoked to process the dataset.

**Dependencies:**
- langgraph.graph
- src.state.LangGraphState
- src.nodes.micro_eda_node
- src.nodes.micro_eda_understanding_node

**Interacts with LangGraph State:**
- Manages the flow of state between nodes.

### src/run_workflow.py

**Responsibility:**
Initialize and run the workflow by invoking the compiled graph.

**Inputs:**
- file_path: str - Path to the dataset CSV file.
- description_path: str - Path to the dataset description text file.

**Outputs:**
- The final state after processing the dataset.

**Dependencies:**
- pandas
- src.state.LangGraphState
- src.graph.app

### src/micro_eda.py

**Responsibility:**
Generate a Micro-EDA profile for the dataset.

**Inputs:**
- file_path: str - Path to the dataset CSV file.

**Outputs:**
- A dictionary containing:
  - `shape`: Information about the number of rows and columns.
  - `columns`: Metadata for each column, including dtype, unique count, missing values, and origin.

**Dependencies:**
- pandas

### src/micro_eda_understanding.py

**Responsibility:**
Generate a structured interpretation of the dataset using an LLM.

**Inputs:**
- dataset_description: str - User-provided contextual/domain information about the dataset.
- micro_eda: dict - Factual deterministic output produced by `src/micro_eda.py`.

**Outputs:**
- A dictionary containing:
  - `variables`: List of dictionaries, each describing a variable in the dataset.

**Dependencies:**
- json
- ollama

### src/nodes/micro_eda_node.py

**Responsibility:**
Load the dataset and generate Micro-EDA metadata.

**Inputs:**
- state: LangGraphState - The current state of the dataset processing.

**Outputs:**
- A dictionary containing:
  - `original_df`: pandas.DataFrame - Untouched DataFrame loaded from the original dataset.
  - `df`: pandas.DataFrame - Working copy of the dataset that future nodes can transform.
  - `micro_eda`: dict - Factual deterministic output produced by `src/micro_eda.py`.

**Dependencies:**
- src.state.LangGraphState
- src.micro_eda.load_dataset
- src.micro_eda.generate_micro_eda

### src/nodes/micro_eda_understanding_node.py

**Responsibility:**
Generate a structured interpretation of the dataset using an LLM.

**Inputs:**
- state: LangGraphState - The current state of the dataset processing.

**Outputs:**
- A dictionary containing:
  - `data_understanding`: dict - Structured interpretation produced by `src/micro_eda_understanding.py`.

**Dependencies:**
- src.state.LangGraphState
- src.micro_eda_understanding.understand_data

## Data Flow Diagram

1. **file_path** and **dataset_description** - The paths to the dataset file and description text file are provided.
2. **load_dataset(file_path)** - Loads the dataset into a DataFrame (`original_df`).
3. **copy(original_df)** - Creates a working copy of the DataFrame (`df`).
4. **generate_micro_eda(df)** - Generates Micro-EDA metadata for `df`.
5. **micro_eda** - The generated metadata is stored in the state.
6. **understand_data(dataset_description, micro_eda)** - Generates structured interpretation using an LLM.
7. **data_understanding** - The structured interpretation is stored in the state.

## Deterministic vs LLM-based Processing

- **Deterministic Processing:**
  - Modules that perform predictable, rule-based operations without external dependencies.
  - Example: `src/micro_eda.py`

- **LLM-based Processing:**
  - Modules that rely on Large Language Models (LLMs) for interpretation or generation of insights.
  - Example: `src/micro_eda_understanding.py`

## Shared State/Context

The LangGraph state (`src/state.py`) serves as the shared context between modules. It holds all necessary information about the dataset and its processing stages, allowing each module to access and modify the state as needed.

## Conclusion

This architecture ensures a clear separation between deterministic and LLM-based processing, with a well-defined data flow and shared state management. Future enhancements can be made by adding more modules for additional processing steps or integrating LLMs where appropriate.
