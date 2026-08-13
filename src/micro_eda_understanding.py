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

    VARIABLE CLASSIFICATION EVIDENCE

    When determining `variable_type`, use all available evidence together.

    The LLM should consider four sources of evidence:

    1. `dtype`

       * The actual data type reported by Micro-EDA.
       * Examples: object/string, integer, float.

    2. `unique_count`

       * The number of unique values reported by Micro-EDA.
       * Use this as evidence about the variable's cardinality.
       * Very low cardinality can indicate a categorical variable.
       * Two unique values are strong evidence for a binary variable when the variable's meaning supports a binary interpretation.
       * Do NOT use a fixed rule such as `unique_count < 10 = categorical`.

    3. Dataset description

       * Use the written description provided by the user as semantic evidence.
       * The description may explain what the variable represents, how it was generated, or how it should be interpreted.
       * Semantic meaning is important when dtype and unique_count alone are insufficient.

    4. Variable name

       * The variable name may provide additional semantic evidence.
       * Do not classify a variable based on its name alone.

    CLASSIFICATION PRINCIPLE

    Determine the variable type using:

    dtype + unique_count + variable meaning/description + variable name

    Do not rely on any single signal alone.

    Examples:

    * An integer variable with 10,000 unique values representing a row identifier should have:
      `"type": "numerical"`, `"subtype": "discrete"`
      and its `role` should be `"identifier"`.

    * An integer variable with 2 unique values representing failure/no-failure should have:
      `"type": "categorical"`, `"subtype": "binary"`.

    * An integer variable with hundreds of unique values representing a physical measurement such as tool wear may be:
      `"type": "numerical"`, `"subtype": "discrete"`.

    * A string variable with 3 unique values representing product categories should be:
      `"type": "categorical"`, `"subtype": "nominal"`.

    * A string variable with thousands of unique values representing record identifiers should be classified according to its identifier meaning, with its role set to `"identifier"`.

    VARIABLE TYPE HIERARCHY

    The main variable types are:

    1. `numerical`

       * `continuous`
       * `discrete`

    2. `categorical`

       * `nominal`
       * `ordinal`
       * `binary`

    Binary is a subtype of categorical, NOT a separate main variable type.

    ROLE

    Determine the analytical role independently from variable type.

    Use appropriate roles such as:

    * `identifier`
    * `feature`
    * `target`
    * `auxiliary`
    * `other`

    The role describes how the variable functions in the dataset, whereas `variable_type` describes what kind of variable it is statistically.

    VARIABLE SUMMARY

    For every variable, provide a concise description of what the variable represents based only on the available evidence.

    Do not duplicate Micro-EDA metadata such as dtype, unique_count, missing_values, or origin in the variable summary unless mentioning one of these facts is genuinely necessary for explaining the variable.

    IMPORTANT BOUNDARIES

    The LLM output must NOT contain:

    * dtype
    * unique_count
    * missing_values
    * origin
    * possible values / actual categorical values

    These remain part of the Micro-EDA stage and will be merged later using Python.

    Do not invent information that is not supported by the dataset description or available Micro-EDA metadata.

    OUTPUT SCHEMA

    The LLM must return:

    {{
    "variables": {{
    "<variable_name>": {{
    "variable_type": {{
    "type": "<numerical or categorical>",
    "subtype": "<continuous, discrete, nominal, ordinal, or binary>"
    }},
    "role": "<identifier, feature, target, auxiliary, or other>",
    "summary": "<concise variable description>"
    }}
    }},
    "dataset_understanding": "<concise analytical understanding of the dataset>",
    "summary": "<short overall dataset summary>"
    }}

    DATASET-LEVEL FIELDS

    `dataset_understanding` should explain the important characteristics of the dataset as a whole using the dataset description and Micro-EDA evidence. Do not simply repeat the Micro-EDA output.

    `summary` should be a short overall description of what the dataset represents and why it is analytically relevant.

    OUTPUT FORMAT

    Return ONLY valid JSON.

    Do NOT use Markdown code fences.

    Do NOT add text before or after the JSON.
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
            assert "type" in var_info["variable_type"], f"Missing 'type' key in 'variable_type' for variable '{var_name}'."
            assert var_info["variable_type"]["type"] in ["numerical", "categorical"], f"'type' for variable '{var_name}' must be either 'numerical' or 'categorical'."
            if var_info["variable_type"]["type"] == "numerical":
                assert "subtype" in var_info["variable_type"], f"Missing 'subtype' key in 'variable_type' for numerical variable '{var_name}'."
                assert var_info["variable_type"]["subtype"] in ["continuous", "discrete"], f"'subtype' for numerical variable '{var_name}' must be either 'continuous' or 'discrete'."
            elif var_info["variable_type"]["type"] == "categorical":
                assert "subtype" in var_info["variable_type"], f"Missing 'subtype' key in 'variable_type' for categorical variable '{var_name}'."
                assert var_info["variable_type"]["subtype"] in ["nominal", "ordinal", "binary"], f"'subtype' for categorical variable '{var_name}' must be either 'nominal', 'ordinal', or 'binary'."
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
