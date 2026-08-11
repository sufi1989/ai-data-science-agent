# Import required libraries
import pandas as pd  # for data handling
from typing import Dict, Any  # for type hinting (clean structure)


def load_dataset(file_path: str) -> pd.DataFrame:
    """
    Loads a CSV dataset into a pandas DataFrame.

    Args:
        file_path (str): Path to the CSV file

    Returns:
        pd.DataFrame: Loaded dataset
    """

    df = pd.read_csv(file_path)  # read CSV into DataFrame
    return df  # return the loaded DataFrame


def generate_micro_eda(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Generates deterministic micro EDA profile of the dataset.

    Args:
        df (pd.DataFrame): Input dataset

    Returns:
        Dict[str, Any]: Structured micro EDA results
    """

    # Get number of rows and columns
    rows, cols = df.shape  # tuple → (rows, columns)

    # Extract column names
    columns = df.columns.tolist()  # convert Index → list

    # Get data types of each column (convert to string for JSON compatibility)
    dtypes = df.dtypes.astype(str).to_dict()

    # Count unique values per column (NOT listing them, just counts)
    unique_counts = df.nunique().to_dict()

    # Count missing values per column
    missing_values = df.isnull().sum().to_dict()

    # Build structured output dictionary
    profile = {
        "shape": {
            "rows": rows,  # total rows
            "columns": cols  # total columns
        },
        "columns": columns,  # list of column names
        "dtypes": dtypes,  # data types per column
        "unique_counts": unique_counts,  # unique value count per column
        "missing_values": missing_values  # missing values per column
    }

    return profile  # return structured micro EDA


def run_micro_eda(file_path: str) -> Dict[str, Any]:
    """
    End-to-end function:
    Loads dataset → runs micro EDA → returns structured output

    Args:
        file_path (str): Path to CSV file

    Returns:
        Dict[str, Any]: Micro EDA results
    """

    df = load_dataset(file_path)  # load dataset
    profile = generate_micro_eda(df)  # generate micro EDA

    # Return both dataset and profile (useful later for pipeline)
    return {
        "df": df,  # actual DataFrame (used internally)
        "profile": profile  # structured EDA output
    }