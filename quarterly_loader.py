import requests
import pandas as pd
import numpy as np
import os
import time
import json

# SHARADAR API CONFIG
API_KEY = '-LhwKk4yYs-cayYGyonC' 
BASE_URL = "https://data.nasdaq.com/api/v3/datatables/SHARADAR"
DATA_DIR = 'ml_relative_strength/data'

def fetch_table_bulk(table_name, output_filename, columns=None):
    """
    Fetches an entire Sharadar table using cursor-based pagination.
    Saves chunks incrementally to CSV to avoid OOM.
    """
    url = f"{BASE_URL}/{table_name}"
    
    # We will save to a temp CSV then convert to parquet at the end, or just keep as CSV.
    # Actually, appending to CSV is safest.
    temp_csv = os.path.join(DATA_DIR, f"{table_name.lower()}_temp.csv")
    final_parquet = os.path.join(DATA_DIR, output_filename)
    
    if os.path.exists(final_parquet):
        print(f"File {final_parquet} already exists. Skipping.")
        return

    print(f"\nStarting Bulk Download: {table_name} -> {temp_csv} (Incremental)")
    
    # Check if we can resume? (Simpler to just overwrite for now)
    if os.path.exists(temp_csv):
        os.remove(temp_csv)
    
    params = {
        'api_key': API_KEY,
        'qopts.per_page': 10000, 
        # 'qopts.expected_format': 'json' 
    }
    if columns:
        params['qopts.columns'] = columns

    cursor_id = None
    page = 0
    total_rows = 0
    
    while True:
        if cursor_id:
            params['qopts.cursor_id'] = cursor_id
            
        try:
            r = requests.get(url, params=params, timeout=60)
            if r.status_code != 200:
                print(f"Error on page {page}: {r.status_code} {r.text}")
                time.sleep(10)
                continue
                
            data_json = r.json()
            datatable = data_json['datatable']
            rows = datatable['data']
            cols = [c['name'] for c in datatable['columns']]
            
            if not rows:
                break
            
            # Save Chunk
            df_chunk = pd.DataFrame(rows, columns=cols)
            
            # Write header only for first chunk
            header = (page == 0)
            df_chunk.to_csv(temp_csv, mode='a', header=header, index=False)
            
            total_rows += len(rows)
            page += 1
            
            print(f"Fetched page {page} | Total Rows: {total_rows} | Saved to disk.")
            
            cursor_id = data_json['meta'].get('next_cursor_id')
            if not cursor_id:
                break
                
            # Be nice to API
            # time.sleep(0.5) 
                
        except Exception as e:
            print(f"Exception on page {page}: {e}")
            time.sleep(10)

    print(f"Download Complete. Total: {total_rows} rows.")
    print(f"Converting {temp_csv} to Parquet {final_parquet}...")
    
    try:
        # Read back in chunks if too large? 
        # For SF1 (600MB) it fits in memory. For SEP (5GB) it might not.
        # But for 'ml_relative_strength' we mostly care about SF1.
        # Let's try converting. If it fails, we at least have the CSV.
        
        # Optimize types
        df = pd.read_csv(temp_csv, low_memory=False)
        for c in df.columns:
            if 'date' in c or 'period' in c:
                df[c] = pd.to_datetime(df[c], errors='coerce')
            else:
                 df[c] = pd.to_numeric(df[c], errors='ignore')

        df.to_parquet(final_parquet)
        print(f"Saved optimized Parquet: {final_parquet}")
        
        # Cleanup temp
        os.remove(temp_csv)
        
    except Exception as e:
        print(f"Could not convert to Parquet (likely OOM): {e}")
        print(f"Leaving data as CSV: {temp_csv}")

def load_sharadar_data():
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)

    # 1. Fetch Fundamentals (SF1) - FULL TABLE (No column restriction)
    print("Fetching Fundamentals (SF1) - Full Table...")
    fetch_table_bulk('SF1', 'sharadar_sf1.parquet')
    
    # 2. Fetch Prices (SEP)
    # Filter columns to minimize size (SEP is huge)
    sep_cols = 'ticker,date,closeadj,close,volume'
    print("\nFetching Prices (SEP)...")
    fetch_table_bulk('SEP', 'sharadar_sep.parquet', columns=sep_cols)
    
    # 3. Tickers
    print("\nFetching Tickers...")
    fetch_table_bulk('TICKERS', 'sharadar_tickers.parquet')

    # 4. Insiders (SF2)
    print("\nFetching Insiders (SF2)...")
    fetch_table_bulk('SF2', 'sharadar_sf2.parquet')

    # 5. Institutional Investors (SF3)
    print("\nFetching Institutional Investors (SF3)...")
    fetch_table_bulk('SF3', 'sharadar_sf3.parquet')

if __name__ == '__main__':
    load_sharadar_data()
