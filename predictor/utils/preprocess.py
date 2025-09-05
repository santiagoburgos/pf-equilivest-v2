import os

import pandas as pd


def extract_columns_and_save(input_folder, output_file, column_name, drop_first_n=25):
    rows = []
    for filename in os.listdir(input_folder):
        if filename.endswith(".csv"):
            file_path = os.path.join(input_folder, filename)
            try:
                df = pd.read_csv(file_path)
                if column_name in df.columns:
                    data = df[column_name].values[drop_first_n:]
                    rows.append(data)
                else:
                    print(f"Column '{column_name}' not found in {filename}.")
            except Exception as e:
                print(f"Error processing {filename}: {e}")

    min_length = min(len(row) for row in rows)
    truncated_rows = [row[:min_length] for row in rows]
    new_df = pd.DataFrame(truncated_rows)
    new_df.to_csv(output_file, index=False, header=False)
    print(f"File created: {output_file}")


input_folder = "./received_data/"
output_file = "./columns/roll.csv"
column_name = "roll"

extract_columns_and_save(input_folder, output_file, column_name)
