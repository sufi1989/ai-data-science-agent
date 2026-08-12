import unittest
from unittest.mock import patch, MagicMock
import json

# Assuming micro_eda_understanding.py is in the same directory as the test file
from micro_eda_understanding import generate_micro_eda_understanding, validate_json_response

class TestMicroEDAUnderstanding(unittest.TestCase):

    @patch('micro_eda_understanding.call_ollama')
    def test_valid_structured_output(self, mock_call_ollama):
        # Mock a valid JSON response
        mock_response = {
            "origin": "test_origin",
            "schema": {
                "variable1": {"type": "int"},
                "variable2": {"type": "str"}
            }
        }
        mock_call_ollama.return_value = json.dumps(mock_response)

        # Call the function
        result = generate_micro_eda_understanding("test_file_path")

        # Assert that the result matches the expected output
        self.assertEqual(result, mock_response)

    @patch('micro_eda_understanding.call_ollama')
    def test_required_keys(self, mock_call_ollama):
        # Mock a response missing required keys
        mock_response = {
            "schema": {
                "variable1": {"type": "int"},
                "variable2": {"type": "str"}
            }
        }
        mock_call_ollama.return_value = json.dumps(mock_response)

        # Call the function and expect an exception
        with self.assertRaises(KeyError):
            generate_micro_eda_understanding("test_file_path")

    @patch('micro_eda_understanding.call_ollama')
    def test_invalid_json_handling(self, mock_call_ollama):
        # Mock an invalid JSON response
        mock_response = "invalid json"
        mock_call_ollama.return_value = mock_response

        # Call the function and expect an exception
        with self.assertRaises(json.JSONDecodeError):
            generate_micro_eda_understanding("test_file_path")

    @patch('micro_eda_understanding.call_ollama')
    def test_current_variable_schema(self, mock_call_ollama):
        # Mock a response with the current variable schema
        mock_response = {
            "origin": "test_origin",
            "schema": {
                "variable1": {"type": "int"},
                "variable2": {"type": "str"}
            }
        }
        mock_call_ollama.return_value = json.dumps(mock_response)

        # Call the function
        result = generate_micro_eda_understanding("test_file_path")

        # Assert that the schema in the result matches the expected schema
        self.assertEqual(result["schema"], mock_response["schema"])

if __name__ == '__main__':
    unittest.main()
