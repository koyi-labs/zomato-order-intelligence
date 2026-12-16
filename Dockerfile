FROM python:3.12-slim

WORKDIR /app

# The requirements are copied first, so Docker can reuse the installed packages
# after code changes. The additional index provides the CPU version of torch.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    --extra-index-url https://download.pytorch.org/whl/cpu

COPY . .

ENV PYTHONPATH=/app PYTHONUNBUFFERED=1
EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
