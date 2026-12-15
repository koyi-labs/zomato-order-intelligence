FROM python:3.12-slim

WORKDIR /app

# Requirements are copied first so the dependency layer is cached between code
# changes. The extra index supplies the CPU build of the pinned torch.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    --extra-index-url https://download.pytorch.org/whl/cpu

COPY . .

ENV PYTHONPATH=/app PYTHONUNBUFFERED=1
EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
