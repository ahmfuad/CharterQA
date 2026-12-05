FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PORT=7860 PYTHONPATH=/app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*     && useradd -m -u 1000 app
WORKDIR /app
COPY live/requirements.txt live/requirements.txt
RUN pip install --no-cache-dir -r live/requirements.txt
COPY --chown=app . .
USER app
EXPOSE 7860
CMD ["sh", "-c", "exec gunicorn -w 1 --threads 8 -b 0.0.0.0:${PORT} --timeout 180 --graceful-timeout 30 ui.server:app"]
