FROM python:3.11-slim AS build
ENV PIP_NO_CACHE_DIR=1 CMAKE_BUILD_PARALLEL_LEVEL=2 CMAKE_ARGS="-DGGML_NATIVE=OFF -DGGML_OPENMP=ON"
RUN apt-get update && apt-get install -y --no-install-recommends build-essential cmake ninja-build && rm -rf /var/lib/apt/lists/*
WORKDIR /build
COPY requirements.txt .
RUN python -m pip wheel --wheel-dir=/wheels -r requirements.txt
FROM python:3.11-slim
LABEL org.silvi.project="news-bot"
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false DATA_DIR=/app/data
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 tzdata ca-certificates && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN --mount=type=bind,from=build,source=/wheels,target=/wheels python -m pip install --no-cache-dir --no-index --find-links=/wheels -r requirements.txt
COPY silvi ./silvi
COPY docs ./docs
ENTRYPOINT ["python", "-m", "silvi"]
CMD ["bot"]
