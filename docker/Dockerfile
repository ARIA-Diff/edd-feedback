# Sandbox image for probe execution: CPython 3.11, no network at run time.
# docker build -t edd-sandbox:py3.11 -f docker/Dockerfile .
FROM python:3.11.9-slim
RUN useradd --create-home --uid 1000 runner
COPY src/edd/_runner.py /opt/edd/_runner.py
ENV PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 TZ=UTC
USER runner
WORKDIR /home/runner
