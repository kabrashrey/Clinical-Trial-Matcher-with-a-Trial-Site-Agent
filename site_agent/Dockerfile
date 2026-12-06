# Trial-site agent (A2A server). Build from the repo root: docker build -f site_agent/Dockerfile .
FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && useradd --uid 10001 --no-create-home siteuser
COPY app ./app
COPY site_agent ./site_agent
USER siteuser
CMD ["sh", "-c", "exec uvicorn site_agent.server:app --host 0.0.0.0 --port ${PORT:-8090}"]
