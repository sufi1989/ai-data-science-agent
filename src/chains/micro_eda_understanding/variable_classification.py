from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
import json

# Define the prompt template for variable classification
prompt_template = """
<dataset_context>
{dataset_description}
</dataset_context>

<variable_metadata>
{micro_eda}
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

# Create the prompt template object
prompt = PromptTemplate(template=prompt_template, input_variables=["dataset_description", "micro_eda"])

# Initialize the ChatOllama model
chat_llm = ChatOllama(model="gemma4:12b")

# Create the chain using the pipe operator
chain = prompt | chat_llm

def variable_classification(dataset_description: str, micro_eda: dict) -> dict:
    # Convert micro_eda to JSON string
    micro_eda_str = json.dumps(micro_eda)
    
    # Run the chain with the inputs and handle the returned AIMessage
    response = chain.invoke({"dataset_description": dataset_description, "micro_eda": micro_eda_str})
    
    try:
        # LLMs may return valid JSON wrapped in Markdown code fences (e.g., ```json ... ```)
        # We must clean the response content before parsing to extract only the JSON portion.
        content = response.content
        
        # Remove leading/trailing whitespace
        content = content.strip()
        
        # Remove opening and closing markdown code fences if present
        if content.startswith("```json"):
            content = content[7:]  # Skip "```json"
        elif content.startswith("```"):
            content = content[3:]  # Skip "```"
        
        if content.endswith("```"):
            content = content[:-3]  # Remove closing "```"
        
        # Parse the cleaned JSON response
        result = json.loads(content)
        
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
        raise ValueError(f"Invalid JSON response from LLM: {e}. Response content: {response.content}")
