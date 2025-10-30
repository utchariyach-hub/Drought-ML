FROM python:3.10-slim

# Install system dependencies for GDAL, rasterio, geopandas, etc.
RUN apt-get update && apt-get install -y \
    gdal-bin \
    libgdal-dev \
    libspatialindex-dev \
    python3-dev \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Set GDAL environment variable (match GDAL version)
ENV CPLUS_INCLUDE_PATH=/usr/include/gdal
ENV C_INCLUDE_PATH=/usr/include/gdal
ENV GDAL_VERSION=3.6.2

# Create app directory
WORKDIR /app

# Install Python packages
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY . .

# Default command (optional)
# CMD ["python3", "/scripts/run_models.py"]
CMD ["python3", "scripts/run_models.py"]

# เปิด interactive shell เมื่อ container เริ่มทำงาน
# CMD ["/bin/bash"]


