import pandas as pd
import requests
import io
import os

API_KEY = '-LhwKk4yYs-cayYGyonC'
BASE_URL = 'https://data.nasdaq.com/api/v3/datatables/SHARADAR'

def get_sharadar_sample(table, limit=5):
    print(f"\n--- Testing Access: {table} ---")
    params = {
        'api_key': API_KEY,
        'qopts.columns': 'ticker,date,ownername,transactiondate,transactioncode,shares,isprice,value', # specific cols might differ, asking for generic first if generic fails or just no cols for default
    }
    # For initial test, don't restrict columns too much to see what we get, 
    # but SF2/SF3 have specific schemas.
    # SF2 (Insiders): ticker, filingdate, ownername, title, transactiondate, transactioncode, shares, price, value...
    # SF3 (Institutional): ticker, date, investorname, securitytype, units, price, value...
    
    # Just asking for *any* data to test 200 OK and schema
    url = f"{BASE_URL}/{table}.csv?api_key={API_KEY}&qopts.per_page={limit}"
    
    try:
        response = requests.get(url)
        if response.status_code == 200:
            df = pd.read_csv(io.StringIO(response.text))
            print("Success! Columns found:")
            print(df.columns.tolist())
            print("Sample Data:")
            print(df.head(2))
            return df
        else:
            print(f"Failed. Status: {response.status_code}")
            print(response.text)
            return None
    except Exception as e:
        print(f"Error: {e}")
        return None

def inspect_sf1_columns():
    print("\n--- Inspecting SF1 (Fundamentals) Columns ---")
    try:
        # Load just the schema if possible, or a tiny chunk
        # Since it's parquet, we can read the schema without reading the whole file
        import pyarrow.parquet as pq
        schema = pq.read_schema('/workspace/ml_relative_strength/data/sharadar_sf1.parquet')
        print(f"Total SF1 Columns: {len(schema.names)}")
        print("Columns (First 20):", schema.names[:20])
        # Print some interesting fundamental ones that might be there
        interesting_keywords = ['inventory', 'asset', 'turnover', 'buyback', 'dividend', 'capex', 'research']
        found = [c for c in schema.names if any(k in c.lower() for k in interesting_keywords)]
        print(f"Keywords found ({interesting_keywords}):", found[:20])
    except Exception as e:
        print(f"Could not read SF1 parquet: {e}")

if __name__ == "__main__":
    inspect_sf1_columns()
    get_sharadar_sample('SF2', limit=5)
    get_sharadar_sample('SF3', limit=5)
