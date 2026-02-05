# Docker ML Lab - Iris Classification Container
# Base image: Python 3.10 official runtime
FROM python:3.10-slim

# Set metadata
LABEL maintainer="vraj1507"
LABEL description="Docker lab for ML model training"

# Set the working directory inside the container
WORKDIR /app

# Copy the source code into the container
COPY src/ .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Run the training script when container starts
CMD ["python", "main.py"]
