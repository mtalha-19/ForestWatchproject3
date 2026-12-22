
import sqlite3
from pathlib import Path

db_path = Path("mlflow.db").resolve()
db_uri = db_path.as_uri() + "?mode=ro"

print("Database:", db_path)

conn = sqlite3.connect(db_uri, uri=True)

try:
    cursor = conn.cursor()

    print("\nDATABASE TABLES:")
    cursor.execute(
        "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
    )

    tables = [row[0] for row in cursor.fetchall()]

    for table in tables:
        print("-", table)

    if "experiments" in tables:
        print("\nEXPERIMENT RECORDS:")
        cursor.execute("SELECT * FROM experiments")

        columns = [item[0] for item in cursor.description]
        print("Columns:", columns)

        for row in cursor.fetchall():
            print(row)

    if "runs" in tables:
        print("\nRUN COUNTS:")
        cursor.execute("""
            SELECT experiment_id, COUNT(*)
            FROM runs
            GROUP BY experiment_id
        """)

        for row in cursor.fetchall():
            print(row)

finally:
    conn.close()
