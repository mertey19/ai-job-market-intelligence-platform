FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1
ENV PORT=8501

WORKDIR /app

# Install runtime dependencies first for better caching.
COPY requirements-app.txt .
RUN pip install --upgrade pip && pip install -r requirements-app.txt

# Copy project files.
COPY . .

EXPOSE 8501

CMD ["sh", "-c", "streamlit run app/streamlit_app.py --server.address=0.0.0.0 --server.port=${PORT} --server.headless=true"]
