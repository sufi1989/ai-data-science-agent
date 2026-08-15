import json
from typing import Dict, Any, Optional
from ollama import chat  # Corrected import
from datetime import datetime

MICRO_EDA_UNDERSTANDING_MODEL = "gemma4:12b"

def understand_data(dataset_description: str, micro_eda: dict) -> dict:
    # Create the prompt for variable classification and description
    prompt = f"""
    <dataset_context>
    {dataset_description}
    </dataset_context>

    <variable_metadata>
    {json.dumps(micro_eda)}
    </variable_metadata>

    For each variable in the dataset, provide the following information:

    * `name`: The name of the variable.
    * `role`: The role of the variable (feature, target, identifier, auxiliary).
    * `type`: The type of the variable (numerical or categorical).
    * `subtype`: The subtype of the variable (for numerical: continuous or discrete; for categorical: binary, nominal, or ordinal).
    * `description`: A brief description of the variable.

    The LLM must return ONLY valid JSON in this form:

    {{
    "variables": [
        {{
            "name": "...",
            "role": "...",
            "type": "...",
            "subtype": "...",
            "description": "..."
        }}
    ]
    }}

    Do NOT generate:
    * data_understanding
    * summary
    * dataset-level explanation
    * problem description
    * feature engineering
    * statistical analysis
    * recommendations
    """
    
    # Make the Ollama chat call explicitly requesting JSON output
    response = chat(
        model=MICRO_EDA_UNDERSTANDING_MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"output_format": "json"}  # Explicitly request JSON output
    )
    
    # Debugging prints
    print(f"Response object type: {type(response)}")
    print(f"Response repr: {repr(response)}")
    if "message" in response and "content" in response["message"]:
        print(f"Response content repr: {repr(response['message']['content'])}")
    if "message" in response and "thinking" in response["message"]:
        print(f"Thinking repr: {repr(response['message']['thinking'])}")
    
    # Check if the response content is empty
    if not response.get("message", {}).get("content"):
        raise ValueError(f"Empty LLM response received. Response metadata: {response}")
    
    try:
        # Parse the JSON response
        result = json.loads(response["message"]["content"])
        
        # Validate the JSON structure
        assert "variables" in result, "Missing 'variables' key in the response."
        assert isinstance(result["variables"], list), "'variables' must be a list."
        for var_info in result["variables"]:
            assert "name" in var_info, f"Missing 'name' key for variable."
            assert "role" in var_info, f"Missing 'role' key for variable."
            assert var_info["role"] in ["feature", "target", "identifier", "auxiliary"], f"'role' for variable must be one of 'feature', 'target', 'identifier', or 'auxiliary'."
            assert "type" in var_info, f"Missing 'type' key for variable."
            assert var_info["type"] in ["numerical", "categorical"], f"'type' for variable must be either 'numerical' or 'categorical'."
            assert "subtype" in var_info, f"Missing 'subtype' key for variable."
            if var_info["type"] == "numerical":
                assert var_info["subtype"] in ["continuous", "discrete"], f"'subtype' for numerical variable must be either 'continuous' or 'discrete'."
            elif var_info["type"] == "categorical":
                assert var_info["subtype"] in ["binary", "nominal", "ordinal"], f"'subtype' for categorical variable must be either 'binary', 'nominal', or 'ordinal'."
            assert "description" in var_info, f"Missing 'description' key for variable."
        
        return result
    except (json.JSONDecodeError, AssertionError) as e:
        raise ValueError(f"Invalid JSON response from LLM: {e}. Response content: {response['message']['content']}")
