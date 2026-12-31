FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    make \
    python3 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY . /app

RUN make clean && make release PORTABLE=1 && chmod +x /app/eryndov

WORKDIR /app/trainer
CMD ["python3", "pipeline.py", "--engine", "/app/eryndov", "--base-nnue", "/app/eryndov.nnue", "--work-dir", "/app/trainer/work"]
