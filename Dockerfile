# Built natively on the target (linux/arm64); also builds on amd64.
FROM node:22-bookworm-slim AS web
WORKDIR /src/web
COPY web/package.json web/package-lock.json ./
RUN PLAYWRIGHT_SKIP_BROWSER_DOWNLOAD=1 npm ci --no-audit --no-fund
COPY web/ ./
RUN mkdir -p ../spanglisher/web/dist && npm run build

FROM node:22-bookworm-slim AS codex
ARG CODEX_VERSION=0.179.0
# The npm package carries a static binary per platform; keep that directory, drop Node.
RUN npm install -g --no-audit --no-fund "@openai/codex@${CODEX_VERSION}" \
 && bin="$(find /usr/local/lib/node_modules -type f -path '*/vendor/*-linux-musl/bin/codex' | head -n 1)" \
 && test -n "$bin" \
 && mkdir -p /opt/codex && cp -r "$(dirname "$(dirname "$bin")")/." /opt/codex/ \
 && rm -rf /opt/codex/codex-resources/voice

# Optional: Claude Code, as a second LLM. Left out unless the image is built with WITH_CLAUDE=1.
FROM node:22-bookworm-slim AS claude
ARG WITH_CLAUDE=0
ARG CLAUDE_VERSION=2.1.355
# The npm package brings a native binary per platform; keep that file, drop Node.
RUN mkdir -p /opt/claude/bin \
 && if [ "$WITH_CLAUDE" = 1 ]; then \
      npm install -g --no-audit --no-fund --ignore-scripts "@anthropic-ai/claude-code@${CLAUDE_VERSION}" \
      && bin="$(find /usr/local/lib/node_modules -type f -path "*/claude-code-linux-$(node -p process.arch)/claude" | head -n 1)" \
      && { test -n "$bin" || { echo "Claude Code ${CLAUDE_VERSION}: npm installed no binary for this platform" >&2; exit 1; }; } \
      && install -m 755 "$bin" /opt/claude/bin/claude; \
    fi

FROM python:3.12-slim-bookworm
RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg ca-certificates tzdata \
 && rm -rf /var/lib/apt/lists/*
COPY --from=codex /opt/codex /opt/codex
COPY --from=claude /opt/claude /opt/claude
# ENV, so that `docker exec` gets them too.
ENV PATH="/opt/claude/bin:/opt/codex/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    SPANGLISHER_DATA=/data \
    CODEX_HOME=/data/codex \
    CLAUDE_CONFIG_DIR=/data/claude \
    DISABLE_AUTOUPDATER=1 \
    HOME=/tmp
# A new data volume copies this mode, so that it works for whichever user compose.yaml sets. The app creates
# the folders with logins itself, readable by that user only.
RUN install -d -m 1777 /data
WORKDIR /app
# Dependencies first, so code changes do not reinstall them. No PyTorch anywhere.
RUN pip install --no-cache-dir --only-binary=:all: \
      "spacy>=3.8,<3.9" "fastapi>=0.115" "uvicorn>=0.30" "httpx>=0.27" "lemminflect>=0.2.3" \
      "https://github.com/explosion/spacy-models/releases/download/es_core_news_sm-3.8.0/es_core_news_sm-3.8.0-py3-none-any.whl"
COPY pyproject.toml ./
COPY spanglisher/ spanglisher/
COPY --from=web /src/spanglisher/web/dist/ spanglisher/web/dist/
RUN pip install --no-cache-dir --no-deps .
EXPOSE 8080
HEALTHCHECK --interval=60s --timeout=5s --start-period=20s \
  CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8080/api/health', timeout=4)"]
ENTRYPOINT ["spanglisher"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8080"]
