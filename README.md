# Music genre prediction with Spark ML

PySpark project that predicts the macro-genre of a song (11 classes) from its audio features,
comparing logistic regression and Random Forest. It is split into two pipelines, one notebook each:

| Order | Notebook | What it does | Writes |
|---|---|---|---|
| 1 | `01_data_pipeline.ipynb` | downloads the dataset, injects dirt, cleans it, groups genres into macro-genres, explores | `data/dirty/…csv`, `data/clean/spotify_tracks_clean.parquet` |
| 2 | `02_ml_pipeline.ipynb` | reads the clean Parquet, splits by artist, Spark ML pipeline + cross-validation, test evaluation, prediction | `results/*.csv`, `figures/*.png`, the model (`models/`, not on Windows) |

Run them **in this order**: the second notebook only reads the clean Parquet written by the first.
Once the clean file exists, `02_ml_pipeline.ipynb` can be rerun alone.

`01_data_pipeline_executed.ipynb` and `02_ml_pipeline_executed.ipynb` are the same notebooks already run, with all results saved.

## Outputs

| Folder | Content | In git |
|---|---|---|
| `results/` | small CSV tables: cleaning funnel, songs and profile per genre, cross-validation scores, test metrics (with the baseline), F1 per genre, feature importance | yes |
| `figures/` | the charts of both notebooks (PNG) | yes |
| `data/` | raw, dirty and clean data (43 MB): the first notebook downloads and rebuilds it | no |
| `models/` | the saved Spark model (Linux/Docker only) | no |

## Run with Docker (recommended)

Only Docker is needed. No Java or Python install. In a terminal inside this folder:

```bash
docker build -t spotify-genre-spark .
docker run --rm -p 8888:8888 -p 4040:4040 -p 4041:4041 spotify-genre-spark
```

The build takes a few minutes the first time and needs internet (it downloads Java and the Python libraries).

Then open <http://localhost:8888> in a browser. `01_data_pipeline.ipynb` opens directly.
Use **Run > Run All Cells**, then open `02_ml_pipeline.ipynb` and do the same.
On a laptop the first notebook takes about 3 minutes and the second about 15 (most of it is the Random Forest cross-validation).

- **Internet**: the first notebook downloads the dataset (20 MB) from Hugging Face on the first run.
- **Memory**: Spark uses up to 4 GB. In Docker Desktop, give Docker at least 6 GB
  (Settings > Resources). To change Spark's limit, edit `spark.driver.memory` in the first code cell.
- **Spark UI**: while a notebook is running, open <http://localhost:4040> to see its jobs, stages and cached data.
  If the other notebook's Spark session is still open, the second one uses <http://localhost:4041>.
- Results are not saved outside the container. To see them without running, open
  the two `*_executed.ipynb` notebooks.

## Run locally on Windows (without Docker)

Requirements: a **Java JDK** (17 or newer) and **Python**. Check with `java -version` and `python --version`.

Install once, in PowerShell inside this folder:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m ipykernel install --sys-prefix --name python3
```

Then run the two pipelines **in order**, in PowerShell inside this folder. Each command runs one notebook
from start to end, without opening a browser, and saves it with its results in a `*_executed.ipynb` copy:

```powershell
$env:JUPYTER_PATH = "$PWD\.venv\share\jupyter"
.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=3600 --output 01_data_pipeline_executed.ipynb 01_data_pipeline.ipynb
.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=3600 --output 02_ml_pipeline_executed.ipynb 02_ml_pipeline.ipynb
```

The first line makes Jupyter use the kernel of this project (`.venv`), even if another Python on the computer
also has a kernel called `python3`. If a notebook fails, the command stops and prints the cell with the error.

To open the notebooks in JupyterLab instead, and run them cell by cell:

```powershell
$env:JUPYTER_PATH = "$PWD\.venv\share\jupyter"
.venv\Scripts\python.exe -m jupyterlab 01_data_pipeline.ipynb 02_ml_pipeline.ipynb
```

The first notebook rewrites `data/dirty` and `data/clean`. They are the same on every run (fixed seed).
While a notebook runs, its Spark UI is at <http://localhost:4040> (or 4041 if another Spark session is open).

## Common problems

| Message | What to do |
|---|---|
| `FileNotFoundError: … run 01_data_pipeline.ipynb first` | The clean Parquet does not exist yet: run the first notebook |
| `No module named 'pyspark'` | Jupyter used another Python's kernel. Set `JUPYTER_PATH` as above and repeat the kernel install |
| `OutOfMemoryError: Java heap space` | Close other programs, or give Docker more memory |
| `JAVA_HOME is not set` or Java not found | Install a JDK and open a new terminal |
| Warning about `winutils.exe` or `HADOOP_HOME` | Safe to ignore: on Windows the notebooks write data with pandas and keep the model in memory |
