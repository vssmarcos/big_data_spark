FROM python:3.12-slim-bookworm

# Java is required by Spark
RUN apt-get update \
 && apt-get install -y --no-install-recommends openjdk-17-jre-headless procps \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /project

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# The two pipeline notebooks (and the executed copies with saved results)
COPY *.ipynb ./

# 8888: JupyterLab | 4040-4041: Spark UI of each notebook while it runs
EXPOSE 8888 4040 4041

# The dataset (data/raw) is downloaded by the notebook on the first run
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--allow-root", \
     "--IdentityProvider.token=", "--ServerApp.password=", \
     "--ServerApp.default_url=/lab/tree/01_data_pipeline.ipynb"]
