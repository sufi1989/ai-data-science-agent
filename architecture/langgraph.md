# LangGraph Reference

## 1. StateGraph

**Explanation:**
StateGraph is used to define a workflow whose nodes operate on shared state.

**Current project usage:**
The project uses StateGraph with LangGraphState as its state schema.

**Status:** Currently used.

## 2. State

**Explanation:**
State is the shared data structure passed between graph nodes.

**Current project usage:**
The project uses LangGraphState defined in src/state.py.

**Status:** Currently used.

## 3. Nodes

**Explanation:**
Nodes are Python functions that receive the current state and return state updates.

**Current project usage:**
The current graph contains:
- micro_eda_node
- micro_eda_understanding_node

**Status:** Currently used.

## 4. Edges

**Explanation:**
Edges define the execution path between nodes.

**Current project execution order:**
START → micro_eda_node → micro_eda_understanding_node → END

**Status:** Currently used.

## 5. START and END

**Explanation:**
START represents graph execution beginning.
END represents graph execution completion.

**Current project usage:**
The graph begins at micro_eda_node and ends after micro_eda_understanding_node.

**Status:** Currently used.

## 6. Graph Compilation

**Explanation:**
A StateGraph must be compiled before it can be executed.

**Current project usage:**
src/graph.py creates and compiles the workflow into app.

**Status:** Currently used.

## 7. Graph Invocation

**Explanation:**
The compiled graph can be executed by providing the initial state.

**Current project usage:**
src/run_workflow.py creates the initial state and invokes the compiled graph.

**Status:** Currently used.

## 8. State Updates

**Explanation:**
Nodes return dictionaries containing only the state fields they update. LangGraph merges those updates into the workflow state.

**Current project usage:**
- `micro_eda_node` updates:
  - original_df
  - df
  - micro_eda
- `micro_eda_understanding_node` updates:
  - data_understanding

**Status:** Currently used.

## 9. State Flow

**Explanation the current data flow exactly:**

Initial state  
→ `micro_eda_node`  
→ original_df, df, micro_eda added to state  
→ `micro_eda_understanding_node`  
→ data_understanding added to state  
→ final state

**Status:** Currently used.

## 10. Conditional Edges

**Explanation:**
Conditional edges allow graph execution to branch based on state or node results.

**Current project usage:**
No conditional edges are currently implemented.

**Status:** Not currently used.

## 11. Checkpointing and Persistence

**Explanation:**
Checkpointing allows graph state to be persisted during execution and resumed later.

**Current project usage:**
No checkpointing or persistence is currently implemented.

**Status:** Not currently used.

## 12. Human-in-the-Loop and Interrupts

**Explanation:**
LangGraph can pause execution and wait for human input before continuing.

**Current project usage:**
No human-in-the-loop or interrupt functionality is currently implemented.

**Status:** Not currently used.

## 13. Subgraphs

**Explanation:**
Subgraphs allow a graph to contain another graph as a component.

**Current project usage:**
No subgraphs are currently implemented.

**Status:** Not currently used.

## 14. Streaming

**Explanation:**
LangGraph can stream graph execution events and state updates.

**Current project usage:**
The current workflow uses normal graph invocation and does not implement streaming.

**Status:** Not currently used.

## 15. Retry and Error Handling

**Explanation:**
LangGraph supports mechanisms for retrying failed node execution.

**Current project usage:**
No explicit LangGraph retry configuration is currently implemented.

**Status:** Not currently used.

## 16. LangGraph vs LangChain in This Project

**Document this distinction exactly:**

- **LangGraph:**
  - Controls workflow orchestration.
  - Maintains shared LangGraphState.
  - Controls node execution order.
  - Passes state between nodes.

- **LangChain:**
  - Handles LLM interaction and composition.
  - Handles prompts and chat-model interaction.
  - Is used inside the LLM-processing portion of the workflow.

**The two frameworks have different responsibilities and are not replacements for each other.**

## 17. Current Architecture

**Document exactly:**

START  
↓  
`micro_eda_node`  
↓  
`micro_eda_understanding_node`  
↓  
END  

- **`micro_eda_node`:**
  - Deterministic Python processing.

- **`micro_eda_understanding_node`:**
  - Reads dataset_description and micro_eda from LangGraphState and performs LLM-based variable understanding through the project's LangChain layer.

**Do not document any other current nodes, edges, capabilities, or functionality.**

**Do not describe future architecture as implemented.**

**Keep the document technical and concise.**
