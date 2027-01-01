# Arbeiter für den Flächen-Dienst (Runpod Serverless). Gebaut von .github/workflows/dienst.yml nach ghcr.io/maks1212/hausprobe-dienst.
FROM python:3.12-slim
ENV PIP_NO_CACHE_DIR=1 HF_HOME=/hf PYTHONUNBUFFERED=1
RUN pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124 && pip install transformers==4.57.1 pillow numpy runpod
COPY ml/lehrer/lehrer.py /app/ml/lehrer/lehrer.py
COPY ml/dienst/handler.py /app/ml/dienst/handler.py
# Modelle beim Bauen laden, damit der Start schnell geht (beim Import lädt lehrer.py sie aus HF_HOME).
RUN python -c "from transformers import AutoProcessor,AutoModelForZeroShotObjectDetection,SamModel,SamProcessor as S;m='IDEA-Research/grounding-dino-base';AutoProcessor.from_pretrained(m);AutoModelForZeroShotObjectDetection.from_pretrained(m);s='facebook/sam-vit-large';S.from_pretrained(s);SamModel.from_pretrained(s)"
ENV HF_HUB_OFFLINE=1
WORKDIR /app
CMD ["python","ml/dienst/handler.py"]
