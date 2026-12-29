# One image for every Python service. Alone it runs the whole app in one container (Railway);
# docker-compose.yml gives each service its own command. The web app is built in stage 1.
FROM node:22-alpine AS web
WORKDIR /w
COPY apps/web/package*.json ./
RUN npm ci
COPY apps/web ./
RUN npm run build

FROM python:3.13-slim
WORKDIR /app
COPY pyproject.toml ./
RUN python -c "import tomllib;print('\n'.join(tomllib.load(open('pyproject.toml','rb'))['project']['dependencies']))" > req.txt && pip install --no-cache-dir -r req.txt
# The embedding model is part of the image, so a restart does not download it again.
ENV FASTEMBED_CACHE_PATH=/opt/models
RUN python -c "from fastembed import TextEmbedding; list(TextEmbedding('BAAI/bge-small-en-v1.5').embed(['warm up']))" && chmod -R a+rwX /opt/models
COPY . .
COPY --from=web /w/dist apps/web/dist
RUN useradd -m app && mkdir -p var && chown -R app var
USER app
ENV PYTHONUNBUFFERED=1
CMD ["python", "-m", "scripts.dev", "--public"]
