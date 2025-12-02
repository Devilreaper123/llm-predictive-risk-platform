from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "data.csv"

# Load once when service starts
DF = pd.read_csv(DATA_PATH).dropna().reset_index(drop=True)


def get_row(index: int):
    if index < 0 or index >= len(DF):
        raise IndexError(f"Index {index} out of range (0 to {len(DF)-1})")
    return DF.iloc[index]
