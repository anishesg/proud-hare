# Agent-session container for proud-hare.
# Base: Amazon Linux 2023 (AWS-native, current security updates).
# Pre-installs the toolchain an OSS bug-fixer agent needs so each Fargate task
# starts with a warm environment.  Layer cache is tuned so iterating on our own
# Python code does NOT invalidate the big language-runtime layers.

FROM public.ecr.aws/amazonlinux/amazonlinux:2023

ENV LANG=C.UTF-8 \
    PIP_ROOT_USER_ACTION=ignore \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    CARGO_HOME=/opt/cargo \
    RUSTUP_HOME=/opt/rustup \
    GOPATH=/opt/go \
    PATH=/opt/cargo/bin:/opt/go/bin:/usr/local/go/bin:/usr/local/node/bin:/root/.local/bin:/usr/local/bin:/usr/sbin:/usr/bin:/bin

# --- swap curl-minimal for full curl (needed for HTTPS fetches) ---------------
RUN dnf swap -y curl-minimal curl

# --- system + python + git ------------------------------------------------
RUN dnf install -y --setopt=install_weak_deps=False \
        git git-lfs gcc gcc-c++ make \
        tar gzip xz unzip which jq \
        python3.12 python3.12-devel python3.12-pip \
        shadow-utils ca-certificates \
    && dnf clean all \
    && ln -sf /usr/bin/python3.12 /usr/local/bin/python3 \
    && ln -sf /usr/bin/python3.12 /usr/local/bin/python \
    && python -m pip install --no-cache-dir --upgrade pip uv

# --- node (direct tarball — avoids NodeSource repo + curl-minimal issues) ----
RUN mkdir -p /usr/local/node \
    && NODE_VERSION=22.15.0 \
    && ARCH=$(uname -m | sed 's/x86_64/x64/;s/aarch64/arm64/') \
    && curl -fsSL "https://nodejs.org/dist/v${NODE_VERSION}/node-v${NODE_VERSION}-linux-${ARCH}.tar.xz" \
       | tar -xJ --strip-components=1 -C /usr/local/node \
    && corepack enable \
    && corepack prepare pnpm@latest --activate

# --- go -------------------------------------------------------------------
RUN GO_VERSION=1.23.4 \
    && curl -fsSL "https://go.dev/dl/go${GO_VERSION}.linux-$(uname -m | sed 's/x86_64/amd64/;s/aarch64/arm64/').tar.gz" \
       | tar -xz -C /usr/local

# --- rust (minimal, needed for some Python/JS native deps) ----------------
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
      | sh -s -- -y --profile minimal --default-toolchain 1.83.0

# --- gh CLI (used by the agent for PR style-matching) ---------------------
RUN dnf install -y --setopt=install_weak_deps=False \
        https://github.com/cli/cli/releases/download/v2.63.2/gh_2.63.2_linux_amd64.rpm \
    || true

# --- github MCP server (Go binary) ----------------------------------------
RUN ARCH=$(uname -m | sed 's/aarch64/arm64/') \
    && curl -fsSL "https://github.com/github/github-mcp-server/releases/latest/download/github-mcp-server_Linux_${ARCH}.tar.gz" \
       | tar -xz -C /usr/local/bin github-mcp-server \
    && chmod +x /usr/local/bin/github-mcp-server

# --- claude code CLI + our bot package ------------------------------------
RUN npm install -g @anthropic-ai/claude-code@latest \
    && python -m pip install --no-cache-dir \
        boto3 pyyaml httpx pygithub tenacity pydantic rich typer \
        "pyjwt[crypto]" \
        pytest pytest-asyncio \
        awscli

# --- non-root user for the session itself ---------------------------------
RUN useradd -m -u 1000 -s /bin/bash agent \
    && mkdir -p /work /opt/cache /opt/go \
    && chown -R agent:agent /work /opt/cache /opt/cargo /opt/go /opt/rustup

# --- our code -------------------------------------------------------------
WORKDIR /app
COPY bot/ ./bot/
COPY config/ ./config/
COPY prompts/ ./prompts/
COPY infra/entrypoint.sh /app/entrypoint.sh
COPY infra/followup_entrypoint.sh /app/followup_entrypoint.sh
RUN chmod +x /app/entrypoint.sh /app/followup_entrypoint.sh && chown -R agent:agent /app

USER agent
ENV HOME=/home/agent \
    PYTHONPATH=/app \
    CLAUDE_CODE_USE_BEDROCK=1

ENTRYPOINT ["/app/entrypoint.sh"]
