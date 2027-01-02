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
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy the entire Eryndov-v2 repository into the container
COPY . /app/eryndov

# Download latest NNUE weights from GitHub Releases
ARG NNUE_URL="https://github.com/siddharthjain25/Eryndov-v2/releases/latest/download/eryndov.nnue"
RUN curl -fL --retry 3 -o /app/eryndov/eryndov.nnue "$NNUE_URL"

# Download local Polyglot opening book (eliminates Lichess opening_explorer 429 rate limits)
ARG BOOK_URL="https://github.com/michaeldv/donna_opening_books/raw/master/gm2001.bin"
RUN curl -fL --retry 3 -o /app/eryndov/book.bin "$BOOK_URL"

# Compile Eryndov-v2 UCI engine (matching old Eryndov x64-bmi2: -mavx -mfma -mavx2 -mbmi2)
WORKDIR /app/eryndov
RUN make clean && make release PORTABLE=1 AVX2=1 PEXT=1 && chmod +x /app/eryndov/eryndov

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
