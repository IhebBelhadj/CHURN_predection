# Slim image suitable for a cron / Airflow / k8s CronJob task.
FROM python:3.11-slim

# LightGBM needs libgomp at runtime.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
COPY config ./config

RUN pip install --no-cache-dir -e ".[lightgbm,postgres]"

# Artifacts persist on a mounted volume in production.
VOLUME ["/app/model_registry"]

ENTRYPOINT ["churn-pipeline"]
CMD ["train"]
