# Red Hat Universal Base Image Minimal as base image
FROM registry.access.redhat.com/ubi9/ubi-minimal
# work dir
WORKDIR /app
# update dependence
RUN microdnf update -y && microdnf install -y \
    gcc \
    git \
    wget \
    unzip \
    && microdnf clean all
RUN microdnf install -y python3.11
# create python virtual env
RUN python3.11 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
# copy requirements.txt
COPY requirements.txt .
# install PyTorch (CPU version) and  Hugging Face lib & aliyun mirror https://mirrors.aliyun.com/pypi/simple
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt --index-url https://mirrors.sustech.edu.cn/pypi/web/simple
# copy code
COPY . .
# Open FastAPI default port
EXPOSE 8000
# start FastAPI service
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]








