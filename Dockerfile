FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    ENABLE_SAFETY_CHECKER=1 \
    GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_SERVER_PORT=7860

WORKDIR /app

# Dependances systeme minimales pour pillow / opencv / scikit-image
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
# Installation de PyTorch CPU par defaut (image plus legere et portable).
# Pour un conteneur GPU CUDA, surcharger avec --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu121
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
RUN pip install --upgrade pip \
    && pip install torch torchvision --index-url ${TORCH_INDEX_URL} \
    && pip install -r requirements.txt --extra-index-url ${TORCH_INDEX_URL}

COPY src ./src
COPY api ./api
COPY app ./app
COPY configs ./configs
COPY prompts ./prompts
COPY scripts ./scripts

EXPOSE 7860 8000

CMD ["python", "app/gradio_app.py"]
