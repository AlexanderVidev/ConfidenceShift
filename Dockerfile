FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HOME=/home/app/cache OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
WORKDIR /app
COPY --chown=10001:10001 . .
RUN --mount=type=secret,id=ca,target=/run/secrets/ca.pem \
    if [ -f /run/secrets/ca.pem ]; then export PIP_CERT=/run/secrets/ca.pem; fi \
    && pip install --no-cache-dir --no-compile --extra-index-url https://download.pytorch.org/whl/cpu -c constraints-linux.txt -r requirements-api.txt \
    && useradd -m -u 10001 app && mkdir /home/app/cache && chown app:app /home/app/cache \
    && python -c "import subprocess; subprocess.run(['python','src/container_smoke.py'], user=10001, group=10001, check=True)"
USER app
EXPOSE 8090
CMD ["python","-m","uvicorn","api:app","--app-dir","src","--host","0.0.0.0","--port","8090","--no-access-log"]
