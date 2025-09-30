import pandas as pd
from pathlib import Path

RAW_DATA_PATH = Path("data/raw/demand_forecasting.xlsx")
PROCESSED_DATA_PATH = Path("data/processed/sales_clean.csv")

def load_raw_data():
    """Load Excel with multiple sheets into pandas DataFrames"""
    xls = pd.ExcelFile(RAW_DATA_PATH)
    train = pd.read_excel(xls, "train")
    test = pd.read_excel(xls, "test")
    store = pd.read_excel(xls, "store")
    
    print("Train shape:", train.shape)
    print("Test shape:", test.shape)
    print("Store shape:", store.shape)
    
    return train, test, store

def basic_clean(train, store):
    store = store.rename(columns={"id": "store"})
    df = train.merge(store, on="store", how="left")
    df["date"] = pd.to_datetime(df["date"])

    # Keep only the sales column from train
    if "sales_x" in df.columns:
        df = df.rename(columns={"sales_x": "sales"})
        df = df.drop(columns=["sales_y"])
    
    df = df.dropna(subset=["sales"])
    df = df[df["sales"] >= 0]
    return df


if __name__ == "__main__":
    train, test, store = load_raw_data()
    df = basic_clean(train, store)
    df.to_csv(PROCESSED_DATA_PATH, index=False)
    print(f"Processed training data saved to {PROCESSED_DATA_PATH}")
