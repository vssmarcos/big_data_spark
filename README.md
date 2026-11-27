# Previsão de gênero musical com Spark ML

Notebook PySpark que prevê o macrogênero de uma música (11 classes) a partir das características de áudio,
comparando regressão logística e Random Forest. Arquivo principal: `spotify_genre_pipeline.ipynb`.

## Requisitos (Windows)

- **Java (JDK)** e **Python**: testado com Java 25 e Python 3.14. Confira com `java -version` e `python --version`.
- **Memória**: o Spark pode usar até 8 GB. Para mudar, edite `spark.driver.memory` na primeira célula.
- Não precisa de Docker nem de Hadoop.

## Instalar (uma vez)

No PowerShell, dentro desta pasta:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m ipykernel install --sys-prefix --name python3
```

## Executar

1. Abra `executar.bat` (dois cliques). O Jupyter abre no navegador.
2. Use **Run > Run All Cells**. Leva cerca de 22 minutos em um PC com 32 GB de memória.

Sem abrir o navegador:

```powershell
$env:PYTHONUTF8 = "1"
.venv\Scripts\python.exe -m nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --output executado.ipynb spotify_genre_pipeline.ipynb
```

A execução regrava `data/dirty` e `data/clean`.

## Problemas comuns

| Mensagem | O que fazer |
|---|---|
| `No module named 'pyspark'` | O Jupyter abriu outro Python. Abra por `executar.bat` e repita a instalação do kernel |
| `OutOfMemoryError: Java heap space` | Feche outros programas ou aumente `spark.driver.memory` |
| `JAVA_HOME is not set` ou Java não encontrado | Instale um JDK e abra um novo terminal |
| Aviso sobre `winutils.exe` ou `HADOOP_HOME` | Pode ignorar: o notebook grava os dados com pandas e mantém o modelo em memória |
