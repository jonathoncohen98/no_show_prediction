import pandas as pd

def load_data(filepath):
    """Load data from an Excel file."""
    return pd.read_excel(filepath)
