# Architecture Documentation

## Overview

This document outlines the architecture and data flow of the current data-science workflow. The system is designed to process datasets through a series of deterministic and LLM-based steps, maintaining state information throughout the pipeline.

### LangGraph State Schema

The `LangGraphState` TypedDict holds the state of the dataset at various stages of processing:

- **file_path**: str - The location of the original dataset file.
- **dataset_description**: str - User-provided contextual/domain information about the dataset.
- **original_df**: Any - Untouched DataFrame loaded from the original dataset.
- **df**: Any - Working copy of the dataset that future nodes can transform.
- **micro_eda**: dict - Factual deterministic output produced by `src/micro_eda.py`.
- **data_understanding**: dict - Structured interpretation produced by `src/micro_eda_understanding.py`.

## Modules and Responsibilities

### src/micro_eda.py

**Responsibility:**
Generate a Micro-EDA (Exploratory Data Analysis) profile for the dataset.

**Inputs:**
- file_path: str - Path to the dataset CSV file.

**Outputs:**
- A dictionary containing:
  - `shape`: Information about the number of rows and columns.
  - `columns`: Metadata for each column, including dtype, unique count, missing values, and origin.

**Dependencies:**
- pandas

**Interacts with LangGraph State:**
- Reads from `file_path` to load the dataset.
- Populates `original_df` and `df` in the state.
- Generates `micro_eda`.

**LLM-based Processing:**
- No

**Corresponding Test File(s):**
- src/Test/test_micro_eda.py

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

**LLM-based Processing:**
- No

**Corresponding Test File(s):**
- src/Test/test_state.py

## Data Flow Diagram

1. **file_path** - The path to the dataset file is provided.
2. **load_dataset(file_path)** - Loads the dataset into a DataFrame (`original_df`).
3. **copy(original_df)** - Creates a working copy of the DataFrame (`df`).
4. **generate_micro_eda(df)** - Generates Micro-EDA metadata for `df`.
5. **micro_eda** - The generated metadata is stored in the state.

## Deterministic vs LLM-based Processing

- **Deterministic Processing:**
  - Modules that perform predictable, rule-based operations without external dependencies.
  - Example: `src/micro_eda.py`

- **LLM-based Processing:**
  - Modules that rely on Large Language Models (LLMs) for interpretation or generation of insights.
  - Planned but not implemented yet.

## Shared State/Context

The LangGraph state (`src/state.py`) serves as the shared context between modules. It holds all necessary information about the dataset and its processing stages, allowing each module to access and modify the state as needed.

## Conclusion

This architecture ensures a clear separation between deterministic and LLM-based processing, with a well-defined data flow and shared state management. Future enhancements can be made by adding more modules for additional processing steps or integrating LLMs where appropriate.
