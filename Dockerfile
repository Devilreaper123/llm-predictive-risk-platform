# Use a small Python image
FROM python:3.11-slim

# Set working directory inside the container
WORKDIR /app

# Install OS-level dependencies (if needed later you can add more)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy dependency file and install Python packages
COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the project into the container
COPY app/ app/
COPY src/ src/
COPY artifacts/ artifacts/
COPY data/ data/

# Expose the port FastAPI/Uvicorn will run on
EXPOSE 8000

# Default command to run the API
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
