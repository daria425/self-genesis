# The harness container (ADR-0022): Python, the harness's packages, and the entrypoint.
# harness/ is not in the image: the runner mounts it read-only at /work/harness per run.
# The runner tags the image with a hash of this folder and builds it when that tag is missing
# (frozen/runner/container.py), so editing anything here means a new image on the next eval.
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    LANGFUSE_TRACING_ENABLED=false

COPY requirements.txt /opt/runner/requirements.txt
RUN pip install --no-deps -r /opt/runner/requirements.txt
COPY entrypoint.py /opt/runner/entrypoint.py

WORKDIR /work
USER 65534:65534
ENTRYPOINT ["python", "/opt/runner/entrypoint.py"]
