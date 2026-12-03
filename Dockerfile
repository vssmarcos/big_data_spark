FROM python:3.12-slim-bookworm

# Java is required by Spark
RUN apt-get update \
 && apt-get install -y --no-install-recommends openjdk-17-jre-headless procps \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /project

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# The notebook (and the executed copy with saved results, if present)
COPY *.ipynb ./

EXPOSE 8888

# The dataset (data/raw) is downloaded by the notebook on the first run
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--allow-root", \
     "--IdentityProvider.token=", "--ServerApp.password=", \
     "--ServerApp.default_url=/lab/tree/spotify_genre_pipeline.ipynb"]
