import json
from typing import Dict, Any
from ollama import chat  # Corrected import

MICRO_EDA_UNDERSTANDING_MODEL = "gemma4:12b"

def understand_data(dataset_description: str, micro_eda: dict) -> dict:
    # Create the prompt
    prompt = f"""
    Given the dataset description and Micro-EDA metadata below, provide a structured understanding of the data.
    
    Dataset Description:
    {dataset_description}
    
    Micro-EDA Metadata:
    {json.dumps(micro_eda)}
    
    Please respond with a JSON object containing:
    - variables: A dictionary describing each variable in the dataset. Each variable should have:
        - variable_type: An object with:
            - category: Either 'numerical' or 'categorical'.
            - subtype: For numerical, either 'continuous' or 'discrete'. For categorical, either 'nominal' or 'ordinal'.
            - binary: A boolean indicating if the variable is binary.
        - role: The role of the variable (e.g., target, feature, identifier).
        - summary: A brief description of the variable.
    - dataset_understanding: A summary of the dataset's characteristics and insights.
    - summary: A brief summary of the dataset.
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
        assert isinstance(result["variables"], dict), "'variables' must be a dictionary."
        for var_name, var_info in result["variables"].items():
            assert "variable_type" in var_info, f"Missing 'variable_type' key for variable '{var_name}'."
            assert isinstance(var_info["variable_type"], dict), f"'variable_type' for variable '{var_name}' must be a dictionary."
            assert "category" in var_info["variable_type"], f"Missing 'category' key in 'variable_type' for variable '{var_name}'."
            assert var_info["variable_type"]["category"] in ["numerical", "categorical"], f"'category' for variable '{var_name}' must be either 'numerical' or 'categorical'."
            if var_info["variable_type"]["category"] == "numerical":
                assert "subtype" in var_info["variable_type"], f"Missing 'subtype' key in 'variable_type' for numerical variable '{var_name}'."
                assert var_info["variable_type"]["subtype"] in ["continuous", "discrete"], f"'subtype' for numerical variable '{var_name}' must be either 'continuous' or 'discrete'."
            elif var_info["variable_type"]["category"] == "categorical":
                assert "subtype" in var_info["variable_type"], f"Missing 'subtype' key in 'variable_type' for categorical variable '{var_name}'."
                assert var_info["variable_type"]["subtype"] in ["nominal", "ordinal"], f"'subtype' for categorical variable '{var_name}' must be either 'nominal' or 'ordinal'."
            assert "binary" in var_info["variable_type"], f"Missing 'binary' key in 'variable_type' for variable '{var_name}'."
            assert isinstance(var_info["variable_type"]["binary"], bool), f"'binary' for variable '{var_name}' must be a boolean."
            assert "role" in var_info, f"Missing 'role' key for variable '{var_name}'."
            assert isinstance(var_info["role"], str), f"'role' for variable '{var_name}' must be a string."
            assert "summary" in var_info, f"Missing 'summary' key for variable '{var_name}'."
            assert isinstance(var_info["summary"], str), f"'summary' for variable '{var_name}' must be a string."
        assert "dataset_understanding" in result, "Missing 'dataset_understanding' key in the response."
        assert isinstance(result["dataset_understanding"], str), "'dataset_understanding' must be a string."
        assert "summary" in result, "Missing 'summary' key in the response."
        assert isinstance(result["summary"], str), "'summary' must be a string."
        
        return result
    except (json.JSONDecodeError, AssertionError) as e:
        raise ValueError(f"Invalid JSON response from LLM: {e}. Response content: {response['message']['content']}")
