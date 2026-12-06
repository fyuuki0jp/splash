FROM python:3.12-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive
ENV PATH="/root/.local/bin:${PATH}"

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    ca-certificates \
    git \
    ripgrep \
    jq \
    procps \
    && rm -rf /var/lib/apt/lists/*

# Install pytest for task verification & autonomous gates
RUN pip install --no-cache-dir pytest

# Install uv and Unharnessed (downloads linux-arm64 binary + bootstraps Python REPL kernel + built-in skills)
RUN curl -LsSf https://astral.sh/uv/install.sh | sh \
    && curl -fsSL https://unharnessed.dev/install.sh | sh \
    && uv pip install --python /root/.unharnessed/kernel-venv/bin/python \
       /root/.local/share/unharnessed/*/skills/goal \
       /root/.local/share/unharnessed/*/skills/attach-image \
    && unharnessed --version

# Default git identity inside isolated eval containers
RUN git config --global user.name "Eval Agent" \
    && git config --global user.email "eval@example.local" \
    && git config --global init.defaultBranch main

COPY entrypoint.sh /usr/local/bin/uh-eval-entrypoint.sh
RUN chmod +x /usr/local/bin/uh-eval-entrypoint.sh

WORKDIR /workspace
ENTRYPOINT ["/usr/local/bin/uh-eval-entrypoint.sh"]
