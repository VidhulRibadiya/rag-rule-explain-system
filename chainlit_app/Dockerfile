# FROM python:3.10-slim

# WORKDIR /app

# COPY requirements.txt .

# RUN pip install --upgrade pip && \
#     pip install --default-timeout=1000 --no-cache-dir -r requirements.txt


# COPY . .

# EXPOSE 8000

# CMD ["chainlit", "run", "app.py", "--host", "0.0.0.0", "--port", "8000"]




# FROM python:3.10-slim

# WORKDIR /app

# COPY requirements.txt .

# RUN pip install --upgrade pip && \
#     pip install --no-cache-dir -r requirements.txt

# COPY . .

# EXPOSE 8000

# CMD ["chainlit", "run", "app.py", "--host", "0.0.0.0", "--port", "8000"]




FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .

# Step 1: Upgrade pip FIRST.
# Old pip versions on Docker images can miss transitive dependencies
# like sniffio, causing "ModuleNotFoundError: No module named 'sniffio'"
#
# Step 2: Install with --no-cache-dir.
# Prevents pip from using stale cached wheels that may be missing deps.
RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000

CMD ["chainlit", "run", "app.py", "--host", "0.0.0.0", "--port", "8000"]