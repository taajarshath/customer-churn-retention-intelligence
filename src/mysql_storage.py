from decimal import Decimal
from getpass import getpass
from pathlib import Path

import pandas as pd

from sqlalchemy import (
    Column, Integer, MetaData, Numeric, String, Table,
    create_engine, func, select, text
)
from sqlalchemy.engine import URL
from sqlalchemy.exc import SQLAlchemyError

from src.dataset_contract import validate_csv


DATABASE = "churn_retention_intelligence"
TABLE = "customer_snapshot"
APP_USER = "churn_portfolio_app"
HOST = "127.0.0.1"

RAW = Path("data/Telco-Customer-Churn.csv")


def make_engine(username, password, port, database=None):
    url = URL.create(
        "mysql+pymysql",
        username=username,
        password=password,
        host=HOST,
        port=port,
        database=database,
        query={"charset": "utf8mb4"},
    )

    return create_engine(
        url,
        pool_pre_ping=True,
        hide_parameters=True,
        connect_args={"connect_timeout": 10},
    )


def build_table(metadata, columns):
    definitions = []

    for name in columns:
        if name == "customerID":
            definitions.append(
                Column(name, String(32), primary_key=True)
            )
        elif name in {"SeniorCitizen", "tenure"}:
            definitions.append(
                Column(name, Integer, nullable=False)
            )
        elif name in {"MonthlyCharges", "TotalCharges"}:
            definitions.append(
                Column(
                    name,
                    Numeric(12, 2),
                    nullable=(name == "TotalCharges"),
                )
            )
        else:
            definitions.append(
                Column(name, String(64), nullable=False)
            )

    return Table(
        TABLE,
        metadata,
        *definitions,
        mysql_engine="InnoDB",
        mysql_charset="utf8mb4",
    )


def prepare_records(frame):
    records = []

    for record in frame.to_dict(orient="records"):
        for field in ("MonthlyCharges", "TotalCharges"):
            value = record[field]

            if pd.isna(value):
                record[field] = None
            else:
                amount = Decimal(str(value))

                if amount != amount.quantize(Decimal("0.01")):
                    raise ValueError("Unsupported monetary precision")

                record[field] = amount

        records.append(record)

    return records


def main():
    frame = validate_csv(RAW)

    if frame.shape != (7043, 21):
        raise ValueError("Unexpected dataset dimensions")

    records = prepare_records(frame)

    print("PASS | Dataset contract validated")

    admin_user = input("MySQL administrator [root]: ").strip() or "root"
    port = int(input("MySQL port [3306]: ").strip() or "3306")

    admin_password = getpass("MySQL administrator password: ")

    print("Choose a strong password for the project database user.")

    app_password = getpass("New project database password: ")
    confirmation = getpass("Confirm project database password: ")

    if len(app_password) < 12 or app_password != confirmation:
        raise ValueError("Password confirmation or length requirement failed")

    admin = make_engine(admin_user, admin_password, port)
    schema_engine = None
    app_engine = None

    try:
        with admin.connect() as connection:
            server_version = connection.execute(
                text("SELECT VERSION()")
            ).scalar_one()

            print(f"PASS | Connected to MySQL {server_version}")

            existing_db = connection.execute(
                text(
                    "SELECT COUNT(*) FROM information_schema.SCHEMATA "
                    "WHERE SCHEMA_NAME = :name"
                ),
                {"name": DATABASE},
            ).scalar_one()

            existing_user = connection.execute(
                text(
                    "SELECT COUNT(*) FROM mysql.user "
                    "WHERE User = :name AND Host = :host"
                ),
                {"name": APP_USER, "host": HOST},
            ).scalar_one()

            if existing_db or existing_user:
                raise ValueError(
                    "Project database or account already exists. "
                    "No overwrite authorized."
                )

        with admin.begin() as connection:
            connection.execute(text(
                "CREATE DATABASE churn_retention_intelligence "
                "CHARACTER SET utf8mb4"
            ))

        print("PASS | Dedicated database created")

        schema_engine = make_engine(
            admin_user, admin_password, port, DATABASE
        )

        metadata = MetaData()
        table = build_table(metadata, frame.columns)

        metadata.create_all(schema_engine)

        print("PASS | Customer table created")

        with admin.begin() as connection:
            connection.execute(
                text(
                    "CREATE USER 'churn_portfolio_app'@'127.0.0.1' "
                    "IDENTIFIED BY :password"
                ),
                {"password": app_password},
            )

            connection.execute(text(
                "GRANT SELECT, INSERT ON "
                "churn_retention_intelligence.customer_snapshot "
                "TO 'churn_portfolio_app'@'127.0.0.1'"
            ))

        print("PASS | Restricted project database user created")

        app_engine = make_engine(
            APP_USER, app_password, port, DATABASE
        )

        with app_engine.begin() as connection:
            for start in range(0, len(records), 1000):
                connection.execute(
                    table.insert(),
                    records[start:start + 1000],
                )

            row_count = connection.execute(
                select(func.count()).select_from(table)
            ).scalar_one()

            missing = connection.execute(
                select(func.count())
                .select_from(table)
                .where(table.c.TotalCharges.is_(None))
            ).scalar_one()

            unique_ids = connection.execute(
                select(func.count(func.distinct(table.c.customerID)))
            ).scalar_one()

            churn_counts = dict(
                connection.execute(
                    select(table.c.Churn, func.count())
                    .group_by(table.c.Churn)
                ).all()
            )

            total_charges = connection.execute(
                select(func.sum(table.c.TotalCharges))
            ).scalar_one()

            expected_total = sum(
                item["TotalCharges"]
                for item in records
                if item["TotalCharges"] is not None
            )

            if (
                row_count != 7043
                or unique_ids != 7043
                or missing != 11
                or churn_counts != {"Yes": 1869, "No": 5174}
                or total_charges != expected_total
            ):
                raise ValueError("Database reconciliation failed")

        print("PASS | Database ingestion committed")
        print("PASS | Customer and monetary reconciliation")

        print("")
        print("DATABASE SUMMARY")
        print(f"Database: {DATABASE}")
        print(f"Table: {TABLE}")
        print(f"Rows: {row_count}")
        print(f"Unique customers: {unique_ids}")
        print(f"Missing TotalCharges: {missing}")
        print(f"Churn Yes: {churn_counts['Yes']}")
        print(f"Churn No: {churn_counts['No']}")
        print("Credentials saved to files: No")
        print("STATUS: MYSQL INGESTION VERIFIED")

    finally:
        for engine in (app_engine, schema_engine, admin):
            if engine is not None:
                engine.dispose()


if __name__ == "__main__":
    try:
        main()
    except SQLAlchemyError as error:
        original = getattr(error, "orig", None)
        args = getattr(original, "args", ())

        print(f"Database error type: {type(error).__name__}")

        if args and isinstance(args[0], int):
            print(f"MySQL error code: {args[0]}")

        raise SystemExit(
            "Database operation stopped. Review before retrying."
        ) from None
    except ValueError as error:
        raise SystemExit(str(error)) from None
