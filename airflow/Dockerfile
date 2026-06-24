FROM apache/airflow:2.9.3-python3.11

USER root
RUN apt-get update && apt-get install -y --no-install-recommends \
        libpq-dev gcc curl && \
    rm -rf /var/lib/apt/lists/*

USER airflow
COPY requirements.txt /requirements-extra.txt
RUN pip install --no-cache-dir -r /requirements-extra.txt
