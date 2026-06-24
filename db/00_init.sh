#!/bin/bash
set -e

# Create users and databases
psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" <<-EOSQL
    CREATE USER airflow WITH PASSWORD 'airflow';
    CREATE DATABASE airflow;
    GRANT ALL PRIVILEGES ON DATABASE airflow TO airflow;

    CREATE USER spx5 WITH PASSWORD 'spx5';
    CREATE DATABASE spx5;
    GRANT ALL PRIVILEGES ON DATABASE spx5 TO spx5;
EOSQL

# PostgreSQL 15+ revokes CREATE on public schema by default — restore it for each db
psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname "airflow" <<-EOSQL
    GRANT ALL ON SCHEMA public TO airflow;
EOSQL

psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname "spx5" <<-EOSQL
    GRANT ALL ON SCHEMA public TO spx5;
EOSQL

echo "Databases and schema grants complete."
