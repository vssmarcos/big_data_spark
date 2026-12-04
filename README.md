# Music genre prediction with Spark ML

In this project we use PySpark to predict the macro-genre of a song (11 classes) from its audio features.
We compare two models: logistic regression and Random Forest. The work is split into two pipelines, one notebook each:

| Order | Notebook | What it does | Writes |
|---|---|---|---|
| 1 | `01_data_pipeline.ipynb` | downloads the dataset, adds dirt to it, cleans it, groups the genres into macro-genres, explores the data | `data/dirty/…csv`, `data/clean/spotify_tracks_clean.parquet` |
| 2 | `02_ml_pipeline.ipynb` | reads the clean Parquet, splits by artist, Spark ML pipeline with cross-validation, test evaluation, prediction for new songs | `results/*.csv`, `figures/*.png`, the model (`models/`, not on Windows) |

Run them **in this order**, because the second notebook only reads the clean Parquet made by the first one.
After the clean file exists, you can run `02_ml_pipeline.ipynb` again alone.

Data source: [Spotify Tracks Dataset](https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset) on Hugging Face
(114,000 songs, 114 genres). The first notebook downloads it by itself.

The report is in [`report/BigDataSpark_report.pdf`](report/BigDataSpark_report.pdf).

## Folders

```text
01_data_pipeline.ipynb      pipeline 1: data (run first)
02_ml_pipeline.ipynb        pipeline 2: machine learning
Dockerfile, requirements.txt
results/                    small CSV tables made by the notebooks
figures/                    charts made by the notebooks
docker_executed/            the two notebooks run in Docker, with their outputs (only to look at)
report/                     the report (PDF) and screenshots of the Spark UI (report/spark_ui/)
data/, models/              made when you run the notebooks (not in git)
```

## Notebooks already executed

You can see all the results without running anything:

- `01_data_pipeline.ipynb` and `02_ml_pipeline.ipynb` are saved with the results of our run on Windows.
  These are the numbers in `results/`, `figures/` and in the report.
- `docker_executed/01_data_pipeline_executed.ipynb` and `docker_executed/02_ml_pipeline_executed.ipynb` are the
  same notebooks run in Docker (Linux). They are only to look at: to run, use the notebooks in the main folder.

The data part gives the same 55,736 clean songs in both runs. The Random Forest numbers change a little
(less than one point), because on Windows the files are written with pandas and on Linux with Spark,
so the rows are not in the same order.

## Outputs

| Folder | Content | In git |
|---|---|---|
| `results/` | small CSV tables: cleaning funnel, songs and profile per genre, cross-validation scores, test metrics (with the baseline), F1 per genre, feature importance | yes |
| `figures/` | the charts of both notebooks (PNG) | yes |
| `data/` | raw, dirty and clean data (43 MB), made again by the first notebook | no |
| `models/` | the saved Spark model (only on Linux/Docker) | no |

## Run with Docker (recommended)

You only need [Docker](https://www.docker.com/products/docker-desktop/), no Java or Python. Open a terminal in this folder:

```bash
docker build -t spotify-genre-spark .
docker run --rm -p 8888:8888 -p 4040:4040 -p 4041:4041 spotify-genre-spark
```

The first build takes a few minutes and needs internet (it downloads Java and the Python libraries).

Then open <http://localhost:8888> in the browser. `01_data_pipeline.ipynb` opens first.
Click **Run > Run All Cells**, then open `02_ml_pipeline.ipynb` and do the same.
On a laptop the first notebook takes about 3 minutes and the second one about 15 (most of the time is the Random Forest cross-validation).

- **Internet**: the first notebook downloads the dataset (20 MB) from Hugging Face.
- **Memory**: Spark uses up to 4 GB, so give Docker at least 6 GB (Docker Desktop > Settings > Resources).
  To change it, edit `spark.driver.memory` in the first code cell.
- **Spark UI**: while a notebook is running, open <http://localhost:4040> to see the jobs, stages and cached data.
  If the Spark session of the other notebook is still open, the second one goes to <http://localhost:4041>.
  Screenshots from our run are in `report/spark_ui/`.
- The results stay inside the container and are lost when it stops. Use the command below if you want to keep them.

To run both notebooks without the browser and keep the results in a `docker_out` folder (PowerShell):

```powershell
docker run --rm -v "${PWD}/docker_out:/out" spotify-genre-spark bash -c "jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=3600 --output-dir /out 01_data_pipeline.ipynb && jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=3600 --output-dir /out 02_ml_pipeline.ipynb && cp -r results figures /out/"
```

## Run locally on Windows (without Docker)

You need **Java** (JDK 17 or newer) and **Python** (we used Python 3.14 locally and 3.12 in Docker).
Check with `java -version` and `python --version`.

Install once, in PowerShell inside this folder:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m ipykernel install --sys-prefix --name python3
```

Then run the two pipelines **in order**. Each command runs one notebook from start to end, without the browser,
and saves the results inside the notebook:

```powershell
$env:JUPYTER_PATH = "$PWD\.venv\share\jupyter"
.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 01_data_pipeline.ipynb
.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 02_ml_pipeline.ipynb
```

The `JUPYTER_PATH` line makes Jupyter use the kernel of `.venv`, even if another Python on the computer
also has a kernel called `python3`. If a notebook fails, the command stops and shows the cell with the error.

To open the notebooks in JupyterLab and run them cell by cell:

```powershell
$env:JUPYTER_PATH = "$PWD\.venv\share\jupyter"
.venv\Scripts\python.exe -m jupyterlab 01_data_pipeline.ipynb 02_ml_pipeline.ipynb
```

The first notebook writes `data/dirty` and `data/clean` again. They are the same on every run (fixed seed).
While a notebook runs, its Spark UI is at <http://localhost:4040> (or 4041 if another Spark session is open).

## Common problems

| Message | What to do |
|---|---|
| `FileNotFoundError: … run 01_data_pipeline.ipynb first` | The clean Parquet does not exist yet: run the first notebook |
| `No module named 'pyspark'` | Jupyter used the kernel of another Python. Set `JUPYTER_PATH` as above and do the kernel install again |
| `OutOfMemoryError: Java heap space` | Close other programs, or give Docker more memory |
| `JAVA_HOME is not set` or Java not found | Install a JDK and open a new terminal |
| Warning about `winutils.exe` or `HADOOP_HOME` | You can ignore it: on Windows the notebooks write the data with pandas and keep the model in memory |
| `netlib-blas ... libblas.so.3` in Docker | Only a warning: Spark uses its own Java code instead |
