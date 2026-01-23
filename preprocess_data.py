import pandas as pd
import numpy as np

data = pd.read_csv("clean_data.csv")

def process_data(data: pd.DataFrame) -> pd.DataFrame:
    # Replace invalid values with NaN
    data['ProdID'] = data['ProdID'].replace(-2147483648, np.nan)
    data['ID'] = data['ID'].replace(-2147483648, np.nan)

    # Convert ID to numeric and clean
    data['ID'] = pd.to_numeric(data['ID'], errors='coerce')
    data = data.dropna(subset=['ID'])

    # Clean ProdID
    data = data.dropna(subset=['ProdID'])
    
    # Remove rows where ID or ProdID is 0
    data = data[(data['ID'] != 0) & (data['ProdID'] != 0)].copy()

    data['ID'] = data['ID'].astype('int64')
    data['ProdID'] = data['ProdID'].astype('int64')

    # ReviewCount
    data['ReviewCount'] = pd.to_numeric(
        data['ReviewCount'], errors='coerce'
    ).fillna(0).astype('int64')

    # Drop unwanted column if exists
    if 'Unnamed: 0' in data.columns:
        data = data.drop(columns=['Unnamed: 0'])

    # Fill text columns
    for col in ['Category', 'Brand', 'Description', 'Tags']:
        data[col] = data[col].fillna('')

    # To remove "|" from image links
    if 'ImageURL' in data.columns:
        data['ImageURL'] = data['ImageURL'].astype(str).str.split('|').str[0]

    # ✅ FIXED LINE (no assignment with inplace)
    data.reset_index(drop=True, inplace=True)

    return data
