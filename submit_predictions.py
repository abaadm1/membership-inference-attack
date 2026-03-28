"""
Optional helper to POST a submission CSV to a grading server (course use).
Set MIA_SUBMIT_URL and MIA_SUBMIT_TOKEN in the environment; do not commit secrets.
"""
import os
import sys

import pandas as pd
import requests


def main() -> None:
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "membership_predictions.csv"
    url = os.environ.get("MIA_SUBMIT_URL")
    token = os.environ.get("MIA_SUBMIT_TOKEN")

    if not url or not token:
        print(
            "[INFO] Set MIA_SUBMIT_URL and MIA_SUBMIT_TOKEN to use this script.\n"
            f"[INFO] Example: python submit_predictions.py {csv_path}"
        )
        sys.exit(0)

    df = pd.read_csv(csv_path)
    print("[INFO] Preview:")
    print(df.head())

    with open(csv_path, "rb") as f:
        response = requests.post(url, files={"file": f}, headers={"token": token}, timeout=120)

    print("[INFO] Response:", response.json())


if __name__ == "__main__":
    main()
