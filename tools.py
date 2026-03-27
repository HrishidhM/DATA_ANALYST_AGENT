import pandas as pd

def clean_data(df):
    df = df.drop_duplicates()
    df = df.fillna(method='ffill')
    return df

def get_summary(df):
    return df.describe().to_string()

def get_columns(df):
    return ", ".join(df.columns)

def get_missing_values(df):
    return df.isnull().sum().to_string()

def run_python_code(code, df):
    local_vars = {"df": df}
    try:
        exec(code, {}, local_vars)
        return str(local_vars)
    except Exception as e:
        return str(e)