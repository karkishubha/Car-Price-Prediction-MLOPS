import great_expectations as ge
import pandas as pd

def validate_data(input_path="data/processed_data.csv"):
    """
    Validate the processed data using Great Expectations.
    """
    try:
        df = pd.read_csv(input_path)
        df_ge = ge.from_pandas(df)

        # Example expectations (adjust according to your data)
        df_ge.expect_column_to_exist("selling_price")
        df_ge.expect_column_values_to_not_be_null("selling_price")
        df_ge.expect_column_values_to_be_between("selling_price", min_value=10000, max_value=10000000)

        results = df_ge.validate()

        if results.success:
            print("Data validation passed.")
        else:
            print(" Data validation failed.")
            print(results)
    except Exception as e:
        print("Validation error:", str(e))

