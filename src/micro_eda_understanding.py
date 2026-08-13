# src/micro_eda_understanding.py

# Import JSON so we can:
# 1. Convert Micro-EDA results into JSON for the LLM prompt.
# 2. Convert the LLM's JSON response back into a Python dictionary.
import json

# Import Ollama's Python client.
# The LLM is responsible for interpreting the factual Micro-EDA results
# and user-provided dataset description.
from ollama import chat


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

# Local Ollama model used for Micro-EDA Understanding.
MICRO_EDA_UNDERSTANDING_MODEL = "gemma4:12b"


# ---------------------------------------------------------
# Micro-EDA Understanding
# ---------------------------------------------------------

def understand_data(
    dataset_description: str,
    micro_eda: dict
) -> dict:
    """
    Interprets deterministic Micro-EDA results together with
    user-provided dataset information.

    Python/Pandas provides factual observations.
    The LLM interprets those observations and produces
    structured dataset understanding.

    Args:
        dataset_description (str):
            User-provided description or domain information
            about the dataset.

        micro_eda (dict):
            Deterministic Micro-EDA results.

    Returns:
        dict:
            Structured Micro-EDA Understanding.
    """

    # -----------------------------------------------------
    # Build LLM prompt
    # -----------------------------------------------------

    prompt = f"""
You are a data science data-understanding assistant.

Your job is to understand a dataset using ONLY:

1. The dataset description provided by the user.
2. The factual Micro-EDA results provided below.

Do NOT invent information.

If the meaning or role of a variable cannot be determined
with reasonable confidence, explicitly state that it is unknown.

---

DATASET DESCRIPTION:
{dataset_description}

---

MICRO-EDA RESULTS:
{json.dumps(micro_eda, indent=2)}

---

Your task:

1. Determine the role of each variable:

   - "target"
   - "feature"
   - "identifier"
   - "unknown"

2. Determine the variable type:

   - "numerical"
   - "categorical"
   - "binary"
   - "identifier"
   - "unknown"

3. Determine the origin of each variable:

   - "original"
   - "transformed"

For this Micro-EDA Understanding stage:

- Every variable present in the loaded dataset is an "original" variable.
- Do NOT mark an original dataset variable as "transformed".
- No transformed variables should exist at this stage.

4. Write a short, factual description for each variable.

5. Determine dataset-level understanding:

   - problem_type (choose ONE):
     [
       "binary_classification",
       "multiclass_classification",
       "regression",
       "time_series",
       "clustering",
       "unknown"
     ]

   - target variable (or null if unclear)

   - predictors:
     All feature variables EXCLUDING target and identifiers.

   - categorical variables

   - numerical variables

   - identifier variables

6. Provide a short overall dataset summary.

---

Return ONLY valid JSON in exactly this structure:

{{
    "variables": {{
        "column_name": {{
            "role": "feature",
            "type": "numerical",
            "origin": "original",
            "description": "Short factual description or 'Unknown from given data'."
        }}
    }},
    "dataset_understanding": {{
        "problem_type": "binary_classification",
        "target": null,
        "predictors": [],
        "categorical": [],
        "numerical": [],
        "identifiers": []
    }},
    "summary": "Concise dataset description."
}}

Rules:

- If target is unclear, use null.
- If variable meaning is unclear, use "Unknown from given data".
- If variable role is unclear, use "unknown".
- If variable type is unclear, use "unknown".
- Every variable from the loaded dataset must have origin "original".
- Do NOT invent variables that are not present in the Micro-EDA results.
- Do NOT output variables that are not present in the Micro-EDA results.
- Predictors must exclude the target and identifiers.
- Do NOT output anything except valid JSON.
"""

    # -----------------------------------------------------
    # Call Ollama
    # -----------------------------------------------------

    response = chat(
        model=MICRO_EDA_UNDERSTANDING_MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    # Extract the text returned by the model.
    response_text = response["message"]["content"].strip()

    # -----------------------------------------------------
    # Handle Markdown code fences
    # -----------------------------------------------------

    # Some local models may still wrap JSON in:
    #
    # ```json
    # {...}
    # ```
    #
    # Remove those fences before parsing.

    if response_text.startswith("```"):

        # Remove the opening code fence.
        response_text = response_text.split("\n", 1)[1]

        # Remove the closing code fence.
        if response_text.endswith("```"):
            response_text = response_text[:-3]

        response_text = response_text.strip()

    # -----------------------------------------------------
    # Parse JSON
    # -----------------------------------------------------

    try:

        understanding = json.loads(response_text)

    except json.JSONDecodeError as error:

        raise ValueError(
            "Micro-EDA Understanding LLM returned invalid JSON.\n"
            f"JSON error: {error}\n\n"
            f"Raw response:\n{response_text}"
        )

    # -----------------------------------------------------
    # Basic structural validation
    # -----------------------------------------------------

    required_keys = {
        "variables",
        "dataset_understanding",
        "summary"
    }

    missing_keys = required_keys - understanding.keys()

    if missing_keys:

        raise ValueError(
            "Micro-EDA Understanding output is missing required "
            f"fields: {sorted(missing_keys)}"
        )

    # Return the structured understanding.
    return understanding