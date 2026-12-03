# Music genre prediction with Spark ML

PySpark notebook that predicts the macro-genre of a song (11 classes) from its audio features,
comparing logistic regression and Random Forest. Main file: `spotify_genre_pipeline.ipynb`.

`spotify_genre_pipeline_executed.ipynb` is the same notebook already run, with all results saved.

## Run with Docker (recommended)

Only Docker is needed. No Java or Python install. In a terminal inside this folder:

```bash
docker build -t spotify-genre-spark .
docker run --rm -p 8888:8888 spotify-genre-spark
```

The build takes a few minutes the first time and needs internet (it downloads Java and the Python libraries).

Then open <http://localhost:8888> in a browser. The notebook opens directly.
Use **Run > Run All Cells**. The run takes about 20–25 minutes.

- **Internet**: the notebook downloads the dataset (20 MB) from Hugging Face on the first run.
- **Memory**: Spark uses up to 4 GB. In Docker Desktop, give Docker at least 6 GB
  (Settings > Resources). To change Spark's limit, edit `spark.driver.memory` in the first code cell.
- Results are not saved outside the container. To see them without running, open
  `spotify_genre_pipeline_executed.ipynb`.

## Run locally on Windows (without Docker)

Requirements: a **Java JDK** (17 or newer) and **Python**. Check with `java -version` and `python --version`.

Install once, in PowerShell inside this folder:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m ipykernel install --sys-prefix --name python3
```

Then double-click `executar.bat`. Jupyter opens in the browser.

The run rewrites `data/dirty` and `data/clean`.

## Common problems

| Message | What to do |
|---|---|
| `No module named 'pyspark'` | Jupyter opened another Python. Open it with `executar.bat` and repeat the kernel install |
| `OutOfMemoryError: Java heap space` | Close other programs, or give Docker more memory |
| `JAVA_HOME is not set` or Java not found | Install a JDK and open a new terminal |
| Warning about `winutils.exe` or `HADOOP_HOME` | Safe to ignore: on Windows the notebook writes data with pandas and keeps the model in memory |
