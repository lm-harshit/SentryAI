
import zipfile
from pathlib import Path

zip_path = Path("data/raw/data_Q1_2023.zip")
output_folder = Path("data/raw")

with zipfile.ZipFile(zip_path, "r") as archive:

    csv_files = [
        file for file in archive.namelist()
        if file.startswith("data_Q1_2023/")
        and file.endswith(".csv")
    ]

    csv_files.sort()

    print("Total CSV files:", len(csv_files))

    for file in csv_files:
        target = output_folder / file

        # Skip files already extracted
        if target.exists():
            continue

        archive.extract(file, output_folder)
        print("Extracted:", file)

print("\nExtraction completed!")
