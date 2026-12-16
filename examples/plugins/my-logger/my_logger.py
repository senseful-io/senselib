# my_logger.py
import pandas as pd
from senselib import reader


@reader("my-logger", extensions=[".log"], names={"temperature": ["T1"]}, units={"T1": "degree_C"})
def read_my_logger(path):
    return pd.read_csv(path, sep=";", decimal=",", parse_dates=["Zeit"], index_col="Zeit")
