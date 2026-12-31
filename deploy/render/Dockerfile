# Use a lightweight Ubuntu image
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive

# Install build and runtime dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    make \
    python3 \
    python3-pip \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy the entire Eryndov-v2 repository into the container
COPY . /app/eryndov

# Compile Eryndov-v2 UCI engine (C11, portable build to avoid build-vs-runtime CPU SIGILL on Render)
WORKDIR /app/eryndov
RUN make clean && make release PORTABLE=1 SSE4=1 && chmod +x /app/eryndov/eryndov

# Clone the official Lichess Bot
WORKDIR /app
RUN git clone --depth 1 https://github.com/lichess-bot-devs/lichess-bot.git

# Install Lichess Bot dependencies + Flask for Render keep-alive port binding
WORKDIR /app/lichess-bot
RUN pip3 install --break-system-packages --no-cache-dir -r requirements.txt Flask

# Copy Render setup files into the bot directory
RUN cp /app/eryndov/deploy/render/config.yml /app/lichess-bot/config.yml \
    && cp /app/eryndov/deploy/render/keep_alive.py /app/lichess-bot/keep_alive.py \
    && cp /app/eryndov/deploy/render/start.sh /app/lichess-bot/start.sh \
    && chmod +x /app/lichess-bot/start.sh

CMD ["./start.sh"]
