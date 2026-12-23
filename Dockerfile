FROM python:3.10.19-slim AS base

WORKDIR /app

ENV PYTHONPATH=/app \
    PYTHONIOENCODING=utf-8 \
    PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp/matplotlib

# OpenMP runtime, needed by lightgbm
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY ./src/requirements.txt ./src/requirements-core.txt /app/src/

# xgboost pulls in a few hundred MB of NVIDIA libraries that are only used to train on multiple GPUs
RUN pip install --no-cache-dir -r /app/src/requirements.txt \
    && pip uninstall -y nvidia-nccl-cu12

RUN addgroup --system coginets && adduser --system --group coginets


# trains the model; only its target/ directory reaches the final image
FROM base AS trainer

COPY ./src /app/src
COPY ./resources/train.csv /app/resources/train.csv
# /app too, because libraries write into the working directory (catboost creates catboost_info/)
RUN mkdir /app/target && chown coginets:coginets /app /app/target

USER coginets
# one OpenMP thread per fit: the grid search already runs the fits in parallel, and in containers on many-core
# hosts the default of one thread per core can make training many times slower
RUN OMP_NUM_THREADS=1 python -m src.main


FROM base AS final

COPY ./src /app/src
# owned by root, so the server can't modify the pickles it loads
COPY --from=trainer --chown=root:root /app/target /app/target

USER coginets

EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=5)"]

CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8080", "--proxy-headers"]
