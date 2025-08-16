import pandas as pd
from sqlalchemy import create_engine

def export_car_data(output_path="data/extracted_data.csv"):
    """
    Extracts car data from the MariaDB database 'Cars_ml' from table 'Cars'
    and saves it as a CSV file at the specified output path.
    """
    try:
        # Create the database connection engine
        engine = create_engine("mysql+pymysql://student:Utkarsh%40123@172.17.0.2:3306/Cars_ml")
        
        print("Reading data from MariaDB...")
        # Query all rows from the Cars table
        df = pd.read_sql("SELECT * FROM Cars", con=engine)
        
        print(f"Extracted {len(df)} rows. Saving to {output_path}...")
        # Ensure the output directory exists
        import os
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # Save dataframe to CSV without the index
        df.to_csv(output_path, index=False)
        
        engine.dispose()
        print("Extraction complete!")
    except Exception as e:
        print("Extraction failed:", str(e))

