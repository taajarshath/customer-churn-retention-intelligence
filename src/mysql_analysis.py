from getpass import getpass

import pandas as pd
from sqlalchemy import MetaData, select, text
from sqlalchemy.exc import SQLAlchemyError

from src.dataset_contract import validate_csv
from src.mysql_storage import (
    APP_USER,
    DATABASE,
    RAW,
    build_table,
    make_engine,
    prepare_records,
)


QUERIES = {
    "Overall Customer Summary": '''
SELECT
    COUNT(*) AS total_customers,
    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) AS churned,
    SUM(CASE WHEN Churn = 'No' THEN 1 ELSE 0 END) AS retained,
    ROUND(
        100.0 * SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)
        / COUNT(*), 2
    ) AS churn_rate_pct
FROM customer_snapshot
''',

    "Churn by Contract": '''
SELECT
    Contract,
    COUNT(*) AS customers,
    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) AS churned,
    ROUND(
        100.0 * SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)
        / COUNT(*), 2
    ) AS churn_rate_pct
FROM customer_snapshot
GROUP BY Contract
ORDER BY churn_rate_pct DESC
''',

    "Churn by Internet Service": '''
SELECT
    InternetService,
    COUNT(*) AS customers,
    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) AS churned,
    ROUND(
        100.0 * SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)
        / COUNT(*), 2
    ) AS churn_rate_pct
FROM customer_snapshot
GROUP BY InternetService
ORDER BY churn_rate_pct DESC
''',

    "Churn by Payment Method": '''
SELECT
    PaymentMethod,
    COUNT(*) AS customers,
    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) AS churned,
    ROUND(
        100.0 * SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)
        / COUNT(*), 2
    ) AS churn_rate_pct
FROM customer_snapshot
GROUP BY PaymentMethod
ORDER BY churn_rate_pct DESC
''',

    "Monthly Charges and Tenure by Churn": '''
SELECT
    Churn,
    COUNT(*) AS customers,
    ROUND(AVG(MonthlyCharges), 2) AS avg_monthly_charges,
    ROUND(AVG(tenure), 2) AS avg_tenure_months
FROM customer_snapshot
GROUP BY Churn
ORDER BY Churn
''',
}


def ensure_snapshot(connection, table, records):
    expected = {
        row["customerID"]: row
        for row in records
    }

    existing = connection.execute(
        select(table)
    ).mappings().all()

    if not existing:
        for start in range(0, len(records), 1000):
            connection.execute(
                table.insert(),
                records[start:start + 1000],
            )

        existing = connection.execute(
            select(table)
        ).mappings().all()

        status = "Dataset inserted into empty table"
    else:
        status = "Existing dataset preserved without reinsertion"

    actual = {
        row["customerID"]: dict(row)
        for row in existing
    }

    if len(existing) != len(expected) or actual != expected:
        raise ValueError(
            "Full-row reconciliation failed. No replacement performed."
        )

    return status, len(actual)


def main():
    frame = validate_csv(RAW)
    records = prepare_records(frame)

    password = getpass("Project database password: ")
    port = int(input("MySQL port [3306]: ").strip() or "3306")

    engine = make_engine(APP_USER, password, port, DATABASE)

    try:
        table = build_table(MetaData(), frame.columns)

        with engine.begin() as connection:
            status, count = ensure_snapshot(
                connection, table, records
            )

            print(f"PASS | {status}")
            print(f"PASS | All {count} records matched")

            second_status, second_count = ensure_snapshot(
                connection, table, records
            )

            if (
                second_count != count
                or second_status !=
                "Existing dataset preserved without reinsertion"
            ):
                raise ValueError("Repeatability check failed")

            print("PASS | Repeated execution prevents duplicate ingestion")

            for name, query in QUERIES.items():
                result = pd.read_sql_query(
                    text(query),
                    connection
                )

                print("")
                print(name.upper())
                print(result.to_string(index=False))

            print("")
            print("PASS | All five business SQL queries executed")
            print("STATUS: MYSQL FINAL INTEGRATION VERIFIED")

    finally:
        engine.dispose()


if __name__ == "__main__":
    try:
        main()
    except SQLAlchemyError as error:
        original = getattr(error, "orig", None)
        args = getattr(original, "args", ())

        if args and isinstance(args[0], int):
            print(f"MySQL error code: {args[0]}")

        raise SystemExit("Database verification failed.") from None
    except ValueError as error:
        raise SystemExit(str(error)) from None
