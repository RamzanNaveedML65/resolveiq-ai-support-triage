"""BANKING77 loading and splitting."""
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import DATA_URL, SEED


def load_splits():
    """Return (train, validation, test) data frames with columns text, category."""
    full = pd.read_csv(DATA_URL + "train.csv")
    test = pd.read_csv(DATA_URL + "test.csv")
    train, val = train_test_split(full, test_size=0.1, stratify=full.category, random_state=SEED)
    return train, val, test
