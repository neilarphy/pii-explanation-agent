# Сервис: фронт собирается в node, API и статика — один процесс uvicorn.
FROM node:22-alpine AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.9.5 /uv /bin/uv
WORKDIR /app
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --group service --no-install-project
COPY backend ./backend
COPY evaluation ./evaluation
COPY scripts ./scripts
COPY --from=web /web/dist ./frontend/dist
EXPOSE 8100
CMD ["uv", "run", "--no-sync", "uvicorn", "backend.api.app:app", "--host", "0.0.0.0", "--port", "8100"]
