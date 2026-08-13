import json
from typing import Dict, Any
from ollama.client import Client  # Assuming Ollama Python client is available

MICRO_EDA_UNDERSTANDING_MODEL = "gemma4:12b"

def understand_data(dataset_description: str, micro_eda: dict) -> dict:
    client = Client()
    
    # Create the prompt
    prompt = f"""
    Given the dataset description and Micro-EDA metadata below, provide a structured understanding of the data.
    
    Dataset Description:
    {dataset_description}
    
    Micro-EDA Metadata:
    {json.dumps(micro_eda)}
    
    Please respond with a JSON object containing:
    - variables: A dictionary describing each variable in the dataset.
    - dataset_understanding: A summary of the dataset's characteristics and insights.
    - summary: A brief summary of the dataset.
    """
    
    # Make the Ollama chat call explicitly requesting JSON output
    response = client.chat(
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
        assert "dataset_understanding" in result, "Missing 'dataset_understanding' key in the response."
        assert isinstance(result["dataset_understanding"], str), "'dataset_understanding' must be a string."
        assert "summary" in result, "Missing 'summary' key in the response."
        assert isinstance(result["summary"], str), "'summary' must be a string."
        
        return result
    except (json.JSONDecodeError, AssertionError) as e:
        raise ValueError(f"Invalid JSON response from LLM: {e}. Response content: {response['message']['content']}")
