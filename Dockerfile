FROM python:3.10-slim

WORKDIR /workspace

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements.txt timeseries/requirements.txt* ./
RUN pip install --no-cache-dir -r requirements.txt && \
    if [ -f timeseries/requirements.txt ]; then pip install --no-cache-dir -r timeseries/requirements.txt; fi && \
    pip install --no-cache-dir jupyter notebook

# Copy project files
COPY . .

# Expose Jupyter port
EXPOSE 8888

# Default command: start Jupyter
CMD ["jupyter", "notebook", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--allow-root"]
