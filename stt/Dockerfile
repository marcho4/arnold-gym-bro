FROM python:3.12-slim-bookworm
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1
RUN pip install --no-cache-dir onnx-asr==0.10.2 onnxruntime==1.23.2 numpy==1.26.4 \
    fastapi==0.167.0 starlette==1.10.0 uvicorn==0.56.0 python-multipart==0.0.34 && pip check

# Quantized CPU export of GigaAM-v3 E2E CTC. Include only this variant.
WORKDIR /app/model
RUN python - <<'PY'
from urllib.request import urlretrieve

revision = "322c3b29492673eb7d0b434bfa9dfb8653e34d02"
base = f"https://huggingface.co/istupakov/gigaam-v3-onnx/resolve/{revision}"
for name in ("config.json", "v3_e2e_ctc_vocab.txt", "v3_e2e_ctc.int8.onnx", "LICENSE.txt"):
    urlretrieve(f"{base}/{name}", name)
PY
RUN echo '2e3fcb7a7b66030336fd10c2fcfb033bd1dc7e1bf238fe5cfd83b1d0cfc9d28e  v3_e2e_ctc.int8.onnx' | sha256sum -c -
WORKDIR /app
COPY --chown=65534:65534 server.py .
ENV MALLOC_ARENA_MAX=2
USER 65534:65534
CMD ["python", "server.py"]
