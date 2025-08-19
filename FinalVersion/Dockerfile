# Use an official Python image with build tools
FROM python:3.11-slim-bookworm

# Install system-level dependencies required for building scientific Python packages
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    gfortran \
    build-essential \
    libffi-dev \
    libatlas-base-dev \
    liblapack-dev \
    libblas-dev \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Set working directory inside container
WORKDIR /FinalVersion

# Install Python dependencies
COPY requirements.txt .
RUN pip install --upgrade pip setuptools wheel
RUN pip install -r requirements.txt

# Copy your Python scripts and any supporting files
COPY . .

# Set the default command to run your script with arguments passed by Cloud Run Job
ENTRYPOINT ["python", "main.py"]