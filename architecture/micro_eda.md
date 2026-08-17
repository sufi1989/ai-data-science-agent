# Micro EDA Architecture Documentation

## Overview

This document outlines the architecture and data flow of the current Micro EDA (Exploratory Data Analysis) stage in the data-science workflow. The system processes datasets through two distinct processing types: deterministic metadata generation and LLM-based variable classification, maintaining state information throughout the pipeline via LangGraphState.

### Processing Types

- **Deterministic Micro EDA** - Generates factual column metadata using pandas operations without external dependencies
- **LLM-based Variable Classification** - Interprets variables semantically using ChatOllama model to classify roles, types and provide descriptions

## Modules and Responsibilities

### src/state.py

**Responsibility:** Define the schema for the LangGraph state.

**Inputs:** None

**Outputs:** A TypedDict defining the structure of the LangGraph state with keys: file_path, dataset_description, original_df, df, micro_eda (columns), data_understanding (variables).

**Dependencies:** typing

### src/graph.py

**Responsibility:** Create and manage the execution graph for processing the dataset. Defines node connections from START → micro_eda_node → micro_eda_understanding_node → END.

**Inputs:** None

**Outputs:** A compiled LangGraph app that can be invoked to process datasets.

**Dependencies:** langgraph.graph, src.state.LangGraphState, src.nodes.micro_eda_node, src.nodes.micro_eda_understanding_node

### src/run_workflow.py

**Responsibility:** Initialize and run the workflow by invoking the compiled graph with file_path and description_path inputs.

**Inputs:** 
- file_path: str - Path to the dataset CSV file
- description_path: str - Path to the dataset description text file

**Outputs:** The final state after processing, containing micro_eda (columns) and data_understanding (variables).

**Dependencies:** pandas, src.state.LangGraphState, src.graph.app

### src/micro_eda.py

**Responsibility:** Generate deterministic Micro-EDA profile for the dataset using pandas operations.

**Inputs:** 
- file_path: str - Path to the CSV file
- df: pd.DataFrame (internal function parameter)

**Outputs:** A dictionary containing:
  - `shape`: rows and columns counts as integers
  - `columns`: Dictionary keyed by column name with dtype, unique_count, missing_values, origin fields set to "original"

**Dependencies:** pandas

### src/micro_eda_understanding.py

**Responsibility:** Wrapper module that delegates all LLM-based processing to the Variable Classification chain. Does not directly use json or ollama imports; passes inputs and returns results from underlying classification logic.

**Inputs:** 
- dataset_description: str - User-provided contextual/domain information
- micro_eda: dict - Deterministic output under "columns" key from src/micro_eda.py

**Outputs:** A dictionary containing `variables` list with structured interpretations.

**Dependencies:** json (via imported function), ollama (via langchain_ollama)

### src/chains/micro_eda_understanding/variable_classification.py

**Responsibility:** LLM-based variable classification chain that interprets dataset columns using ChatOllama model. Removes Markdown code fences from response before parsing JSON, then validates structure and returns classified variables.

**Inputs:** 
- dataset_description: str - User-provided contextual/domain information
- micro_eda: dict - Deterministic column metadata passed as JSON string via json.dumps()

**Outputs:** A dictionary containing `variables` list with structured interpretation including name, role, type, subtype, and description fields.

**Dependencies:** langchain_ollama (ChatOllama model="gemma4:12b"), langchain_core.prompts, json

### src/nodes/micro_eda_node.py

**Responsibility:** LangGraph node that loads the dataset and generates Micro-EDA metadata within state management. Updates original_df, df working copy, and micro_eda (columns) in state.

**Inputs:** 
- state: LangGraphState - Current state containing file_path

**Outputs:** State update with original_df, df, and micro_eda dictionary keyed by column name.

**Dependencies:** src.state.LangGraphState, src.micro_eda.load_dataset, src.micro_eda.generate_micro_eda

### src/nodes/micro_eda_understanding_node.py

**Responsibility:** LangGraph node that generates structured interpretation using LLM within state management. Delegates to understand_data which calls the Variable Classification chain. Updates data_understanding in state under "variables" key as list of dictionaries.

**Inputs:** 
- state: LangGraphState - Current state containing dataset_description and micro_eda (columns)

**Outputs:** State update with data_understanding dictionary keyed by variables list. Validates that required fields exist before processing.

**Dependencies:** src.state.LangGraphState, src.micro_eda_understanding.understand_data

## Data Flow Diagram

1. **file_path** and **dataset_description** - Paths provided as inputs to workflow
2. **micro_eda_node** executes:
   - load_dataset(file_path) → original_df DataFrame
   - copy(original_df) → df working copy
   - generate_micro_eda(df) → micro_eda dict with "columns" key (dict keyed by column name, origin="original")
3. State now contains **micro_eda** under "columns" key and **dataset_description** for LLM context
4. **micro_eda_understanding_node** executes:
   - understand_data(dataset_description, micro_eda) → delegates to Variable Classification chain
5. Chain processes inputs via ChatOllama model with prompt template
6. Response is parsed after removing Markdown code fences if present
7. Result stored in state under **data_understanding** key as "variables" list of dictionaries

## Deterministic vs LLM-based Processing

- **Deterministic Micro EDA:**
  - Modules that perform predictable, rule-based operations using pandas for DataFrame metadata extraction
  - Output: micro_eda["columns"] dictionary keyed by column name with origin field set to "original"
  - Example: src/micro_eda.py (load_dataset, generate_micro_eda)

- **LLM-based Variable Classification:**
  - Modules that rely on Large Language Models for semantic interpretation and classification of variables
  - Output: data_understanding["variables"] list with structured fields including name, role, type, subtype, description
  - Example: src/chains/micro_eda_understanding/variable_classification.py using ChatOllama model="gemma4:12b"

## Variable Classification Output Structure

The LLM-based chain produces structured variable information under data_understanding["variables"] with the following fields:

- **name**: str - Variable name matching source columns
- **role**: str - One of: feature, target, identifier, auxiliary
- **type**: str - Either: numerical or categorical
- **subtype**: str - For numerical: continuous/discrete; for categorical: binary/nominal/ordinal
- **description**: str - Brief semantic description from LLM interpretation

## State Management and Representations

The LangGraph state (src/state.py) serves as shared context between modules. It holds all necessary information about the dataset at each processing stage with two separate representations currently maintained:

1. **micro_eda["columns"]** - Deterministic metadata stored as dictionary keyed by column name, includes dtype, unique_count, missing_values, origin="original"
2. **data_understanding["variables"]** - LLM-based interpretations stored as list of dictionaries with semantic fields (name, role, type, subtype, description)

These are currently separate representations that may be merged in future iterations without changing the current implementation.

## Key Architectural Notes

1. **Separate Representations:** Micro EDA stores column metadata under "columns" key as dictionary keyed by column name with origin field; Variable Classification returns structured interpretations under "variables" key as list of dictionaries
2. **LLM Integration Point:** Only LLM integration is ChatOllama model (gemma4:12b) used exclusively within the Variable Classification chain for semantic interpretation via src/chains/micro_eda_understanding/variable_classification.py
3. **State Management:** All processing stages share state through LangGraphState defined in src/state.py, allowing deterministic and LLM-based modules to access necessary context without redundant data passing
4. **Module Dependencies:** 
   - Deterministic: pandas for DataFrame operations
   - LLM-based: langchain_ollama with ChatOllama model (gemma4:12b), PromptTemplate from langchain_core.prompts, json for serialization

## Module Responsibilities Summary

| File | Responsibility | Processing Type |
|------|----------------|-----------------|
| src/micro_eda.py | Generate column metadata via pandas operations under "columns" key as dict keyed by name with origin field | Deterministic |
| src/chains/micro_eda_understanding/variable_classification.py | LLM-based variable interpretation using ChatOllama, returns list of variables with structured fields (name, role, type, subtype, description) | LLM-based |
| src/state.py | Define LangGraphState TypedDict schema for shared context between nodes including columns and variables keys | Infrastructure |

## Conclusion

This architecture ensures a clear separation between deterministic metadata extraction (stored under "columns" key as dict keyed by column name with origin field) and semantic understanding via LLM (stored under "variables" key as list of dictionaries), with well-defined data flow through the state management system. The current implementation maintains separate representations for raw column metadata from Micro EDA and interpreted variables from Variable Classification, which can be unified in future iterations as needed without changing existing functionality.
