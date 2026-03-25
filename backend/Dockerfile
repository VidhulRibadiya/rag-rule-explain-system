# # FROM python:3.10-slim

# # WORKDIR /app

# # COPY requirements.txt .

# # RUN pip install --upgrade pip
# # RUN pip install numpy==1.26.4
# # RUN pip install --no-cache-dir -r requirements.txt

# # COPY . .

# # CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
# FROM python:3.10-slim

# WORKDIR /app

# COPY requirements.txt .
# RUN pip install --upgrade pip && \
#     pip install --no-cache-dir -r requirements.txt

# COPY . .

# ENV PYTHONPATH=/app

# CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]






# Use an official Python runtime as a parent image
FROM python:3.10-slim

# Set the working directory in the container
WORKDIR /app

# Copy the requirements file into the container
COPY requirements.txt .

# Install any needed packages specified in requirements.txt
RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Models loaded from host volume mount - no download at build time
# HF_HOME tells sentence_transformers where to find cached models
ENV HF_HOME=/app/local_models
ENV SENTENCE_TRANSFORMERS_HOME=/app/local_models

# Copy the rest of the application code
COPY . .

# Expose the port the app runs on
EXPOSE 8000

# Command to run the application
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]