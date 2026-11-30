FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 \
    GRADIO_ANALYTICS_ENABLED=False \
    NLTK_DATA=/usr/local/share/nltk_data \
    PORT=7860
RUN useradd --create-home app
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# the cleaning step needs NLTK's stop word list and WordNet, downloaded once at build time instead of on every start
RUN python -m nltk.downloader -q -d "$NLTK_DATA" stopwords wordnet
COPY predictor.py app.py ./
COPY model ./model
USER app
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:7860/', timeout=4)"]
CMD ["python", "app.py"]
