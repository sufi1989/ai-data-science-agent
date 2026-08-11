# Import the JSON module so we can convert the LLM's JSON response
# from a string into a Python dictionary.
import json

# Import the existing Ollama helper from our project.
# This is the function that sends a prompt to our local LLM.
from src.llm import call_ollama

# Define which local LLM will perform the data-understanding task.
# Gemma 4 12B is currently one of the models available in your Ollama setup.
DATA_UNDERSTANDING_MODEL = "gemma4:12b"

# Define the main function for the Data Understanding module.
# It receives the dataset description and the Micro-EDA results.
def understand_data(dataset_description, micro_eda):

    # Build the prompt that will be sent to the LLM.
    prompt = f"""
You are a data science data-understanding assistant.

Your job is to understand a dataset using ONLY:

1. The dataset description provided by the user.
2. The factual Micro-EDA results provided below.

Do NOT invent information. If unsure, say so.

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

3. Write a short, factual description for each variable.

4. Determine dataset-level understanding:

   - problem_type (choose ONE):
     ["binary_classification", "multiclass_classification", "regression", "time_series", "clustering", "unknown"]

   - target variable (or null if unclear)

   - predictors:
     All feature variables EXCLUDING target and identifiers

   - categorical variables

   - numerical variables

   - identifier variables

5. Provide a short overall dataset summary.

---

Return ONLY valid JSON in this exact format:

{{
"variables": {{
"column_name": {{
"role": "feature",
"type": "numerical",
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

- If target is unclear → use null
- If meaning is unclear → say "Unknown from given data"
- Do NOT output anything except JSON

If the target variable cannot be determined with reasonable confidence,
use null rather than inventing one.

If a variable's meaning cannot be determined from the provided information,
state that clearly in its description.
"""

    # Send the prompt to the local Ollama model.
    response = call_ollama(DATA_UNDERSTANDING_MODEL, prompt)

    # Remove leading and trailing whitespace from the model response.
    response = response.strip()

    # Check whether the model wrapped its JSON response in a Markdown
    # code block such as ```json ... ```.
    if response.startswith("```"):

        # Remove the first line containing the opening Markdown code fence.
        response = response.split("\n", 1)[1]

        # Remove the closing Markdown code fence if one exists.
        response = response.rsplit("```", 1)[0]

        # Remove any extra whitespace after removing the code fence.
        response = response.strip()

    # Convert the JSON text returned by the LLM into a Python dictionary.
    try:
        understanding = json.loads(response)

    # Catch an error if the LLM did not return valid JSON.
    except json.JSONDecodeError as error:

        # Raise a clearer error explaining what went wrong.
        raise ValueError(
            f"Data Understanding LLM returned invalid JSON: {error}\n"
            f"Raw response:\n{response}"
        )

    # Return the structured Data Understanding result.
    return understanding