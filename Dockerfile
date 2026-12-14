FROM python:3.12-slim AS source
WORKDIR /opt/nexus
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY nexus nexus
COPY tests tests
COPY scripts scripts
COPY app.py start.py requirements.txt ./

FROM source AS checks
RUN pip install --no-cache-dir httpx==0.28.1 requests && python -m unittest tests.test_cpu && python -m tests.test_phase6

FROM source AS runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libportaudio2 libgomp1 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128 && pip install --no-cache-dir -r requirements.txt
ENV NEXUS_CONTAINER=1
EXPOSE 8537
CMD ["python","start.py"]
