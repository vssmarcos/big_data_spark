import os, sys, time, urllib.request

# O Spark precisa usar o mesmo Python do notebook (importante no Windows)
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from pyspark.sql import SparkSession, functions as F, types as T
from pyspark.sql.window import Window

spark = (
    SparkSession.builder
    .appName("spotify-genre-classification")
    .master("local[*]")
    .config("spark.driver.memory", "4g")
    .config("spark.sql.shuffle.partitions", "16")
    .config("spark.ui.showConsoleProgress", "false")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("ERROR")

SEED = 42
RAW_PATH = "data/raw/spotify_tracks.csv"
DIRTY_PATH = "data/dirty/spotify_tracks_dirty.csv"
CLEAN_PATH = "data/clean/spotify_tracks_clean.parquet"
DATA_URL = "https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset/resolve/main/dataset.csv"

if not os.path.exists(RAW_PATH):
    os.makedirs("data/raw", exist_ok=True)
    urllib.request.urlretrieve(DATA_URL, RAW_PATH)


# No Windows, o Spark só grava arquivos com o winutils.exe do Hadoop (HADOOP_HOME).
# Sem ele, apenas a GRAVAÇÃO passa pelo pandas; toda leitura e processamento continuam em Spark.
SPARK_CAN_WRITE = not (os.name == "nt" and not os.environ.get("HADOOP_HOME"))


def save(df, path, fmt):
    if SPARK_CAN_WRITE:
        writer = df.coalesce(1).write.mode("overwrite")
        writer.csv(path, header=True, quote='"', escape='"') if fmt == "csv" else writer.parquet(path)
    else:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        pdf = df.toPandas()
        pdf.to_csv(path, index=False) if fmt == "csv" else pdf.to_parquet(path, index=False)
    print(f"[{'spark' if SPARK_CAN_WRITE else 'pandas'}] gravado em {path}")


print("Spark", spark.version)

df_raw = spark.read.csv(RAW_PATH, header=True, inferSchema=True, quote='"', escape='"', multiLine=True)
df_raw = df_raw.drop("_c0")   # coluna de índice exportada pelo pandas
df_raw.printSchema()
print(f"Linhas: {df_raw.count():,}  |  Colunas: {len(df_raw.columns)}")
df_raw.show(5, truncate=25)

NUM_FEATS = ["danceability", "energy", "loudness", "speechiness", "acousticness",
             "instrumentalness", "liveness", "valence", "tempo"]
CAT_FEATS = ["key", "mode", "time_signature"]

df_raw.select(NUM_FEATS + ["duration_ms"]).summary("count", "mean", "stddev", "min", "max").show(truncate=10)

genre_counts = df_raw.groupBy("track_genre").count()
genre_counts.agg(F.count("*").alias("n_generos"), F.min("count").alias("min_por_genero"),
                 F.max("count").alias("max_por_genero")).show()

print("Valores nulos por coluna:")
df_raw.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in df_raw.columns]).show(vertical=True)

dup_ids = df_raw.count() - df_raw.select("track_id").distinct().count()
print(f"track_id repetidos (mesma música em vários gêneros): {dup_ids:,}")

def rnd(i):
    # Gerador aleatório reproduzível, diferente para cada problema injetado
    return F.rand(SEED + i)

d = df_raw.drop("popularity")

# 1. nulos nas features
for i, c in enumerate(NUM_FEATS + ["duration_ms"] + CAT_FEATS):
    d = d.withColumn(c, F.when(rnd(i) < 0.03, F.lit(None)).otherwise(F.col(c)))

# 2. escala percentual
d = d.withColumn("danceability", F.when(rnd(20) < 0.02, F.col("danceability") * 100).otherwise(F.col("danceability")))
# 3. segundos em vez de ms  /  4. sinal invertido
d = d.withColumn("duration_ms",
    F.when(rnd(21) < 0.02, F.round(F.col("duration_ms") / 1000).cast("int"))
     .when(rnd(22) < 0.005, -F.col("duration_ms"))
     .otherwise(F.col("duration_ms")))
# 5. magnitude errada no loudness  /  6. tempo impossível
d = d.withColumn("loudness", F.when(rnd(23) < 0.01, F.col("loudness") * 10).otherwise(F.col("loudness")))
d = d.withColumn("tempo", F.when(rnd(24) < 0.01, F.lit(0.0)).otherwise(F.col("tempo")))

# Exportação "real": tudo vira texto
d = d.select([F.col(c).cast("string").alias(c) for c in d.columns])

# 7. texto em coluna numérica
d = d.withColumn("tempo", F.when(rnd(25) < 0.0025, F.lit("N/A"))
                           .when(rnd(26) < 0.0025, F.lit("?"))
                           .otherwise(F.col("tempo")))
# 8. vírgula decimal
for i, c in enumerate(["energy", "valence", "acousticness"]):
    d = d.withColumn(c, F.when(rnd(30 + i) < 0.08, F.regexp_replace(c, r"\.", ",")).otherwise(F.col(c)))

# 9. booleano inconsistente
true_vals = F.array(*[F.lit(v) for v in ["True", "true", "1", "yes", "Y"]])
false_vals = F.array(*[F.lit(v) for v in ["False", "false", "0", "no", "N"]])
pick = (F.floor(rnd(40) * 5) + 1).cast("int")
d = d.withColumn("explicit",
    F.when(F.col("explicit") == "true", F.element_at(true_vals, pick))
     .otherwise(F.element_at(false_vals, pick)))

# 10. rótulo mal formatado  /  11. rótulo ausente
r = rnd(50)
d = d.withColumn("track_genre",
    F.when(r < 0.01, F.lit(None))
     .when(r < 0.06, F.upper("track_genre"))
     .when(r < 0.11, F.concat(F.lit("  "), F.col("track_genre"), F.lit(" ")))
     .when(r < 0.16, F.regexp_replace("track_genre", "-", "_"))
     .otherwise(F.col("track_genre")))

# 12. artista ausente
d = d.withColumn("artists", F.when(rnd(60) < 0.01, F.lit(None)).otherwise(F.col("artists")))

# 13. duplicatas + embaralhamento
d = d.unionByName(d.sample(fraction=0.05, seed=SEED)).orderBy(F.rand(SEED))

save(d, DIRTY_PATH, "csv")

dirty = spark.read.csv(DIRTY_PATH, header=True, inferSchema=False, quote='"', escape='"', multiLine=True)
n_dirty = dirty.count()
print(f"Linhas no CSV sujo: {n_dirty:,}")

# Diagnóstico: para cada coluna numérica, quantos nulos e quantos textos que não são número
num_cols = NUM_FEATS + ["duration_ms"] + CAT_FEATS
diag = dirty.select(
    *[F.sum(F.col(c).isNull().cast("int")).alias(f"{c}__nulos") for c in num_cols],
    *[F.sum((F.col(c).isNotNull() & F.col(c).try_cast("double").isNull()).cast("int")).alias(f"{c}__nao_numerico")
      for c in num_cols],
)
diag_row = diag.first().asDict()
rows = [(c, diag_row[f"{c}__nulos"], diag_row[f"{c}__nao_numerico"]) for c in num_cols]
spark.createDataFrame(rows, ["coluna", "nulos", "nao_numericos"]).show()

print("Valores distintos de explicit:")
dirty.groupBy("explicit").count().orderBy("explicit").show()
print("Exemplos de rótulos mal formatados:")
dirty.filter(F.col("track_genre") != F.lower(F.trim("track_genre"))).select("track_genre").distinct().show(8)

funnel = [("CSV sujo", n_dirty)]

# a) duplicatas exatas
c = dirty.dropDuplicates()
funnel.append(("sem duplicatas exatas", c.count()))

# b) rótulo: minúsculas, sem espaços, '_' -> '-'; remove rótulos ausentes
c = (c.withColumn("track_genre", F.regexp_replace(F.lower(F.trim("track_genre")), r"[_\s]+", "-"))
      .filter(F.col("track_genre").isNotNull() & (F.col("track_genre") != "")))
funnel.append(("com rótulo válido", c.count()))

# c) booleano
c = c.withColumn("explicit",
    F.when(F.lower(F.trim("explicit")).isin("true", "1", "yes", "y"), F.lit(True))
     .when(F.lower(F.trim("explicit")).isin("false", "0", "no", "n"), F.lit(False)))

# d) números: vírgula -> ponto e conversão segura (texto inválido vira null)
for col in num_cols:
    c = c.withColumn(col, F.regexp_replace(col, ",", ".").try_cast("double"))

# e) escala percentual -> 0..1, depois tudo que sair de [0, 1] vira null
c = c.withColumn("danceability",
    F.when((F.col("danceability") > 1) & (F.col("danceability") <= 100), F.col("danceability") / 100)
     .otherwise(F.col("danceability")))
for col in ["danceability", "energy", "speechiness", "acousticness", "instrumentalness", "liveness", "valence"]:
    c = c.withColumn(col, F.when(F.col(col).between(0, 1), F.col(col)))

# f) loudness com magnitude x10 -> divide; fora de [-60, 5] dB vira null
c = c.withColumn("loudness",
    F.when((F.col("loudness") < -60) | (F.col("loudness") > 5), F.col("loudness") / 10).otherwise(F.col("loudness")))
c = c.withColumn("loudness", F.when(F.col("loudness").between(-60, 5), F.col("loudness")))

# g) tempo impossível
c = c.withColumn("tempo", F.when(F.col("tempo").between(30, 250), F.col("tempo")))

# h) duração: sinal invertido -> valor absoluto; em segundos -> x1000; fora de [10 s, 90 min] -> null
c = c.withColumn("duration_ms", F.abs("duration_ms"))
c = c.withColumn("duration_ms", F.when(F.col("duration_ms") < 1000, F.col("duration_ms") * 1000).otherwise(F.col("duration_ms")))
c = c.withColumn("duration_ms", F.when(F.col("duration_ms").between(10_000, 5_400_000), F.col("duration_ms")))

# i) categóricas dentro do domínio
c = (c.withColumn("key", F.when(F.col("key").between(0, 11), F.col("key")))
      .withColumn("mode", F.when(F.col("mode").isin(0, 1), F.col("mode")))
      .withColumn("time_signature", F.when(F.col("time_signature").between(0, 7), F.col("time_signature"))))

# j) artista ausente + artista principal (usado para separar treino/teste)
c = (c.withColumn("artists", F.coalesce(F.col("artists"), F.lit("unknown")))
      .withColumn("main_artist", F.split("artists", ";").getItem(0)))

# k) linhas com muitas features faltando (> 3) são descartadas; o resto será imputado no pipeline
n_null = sum(F.col(col).isNull().cast("int") for col in num_cols)
c = c.withColumn("n_null", n_null).filter(F.col("n_null") <= 3).drop("n_null")
funnel.append(("com no máx. 3 features ausentes", c.count()))

c = c.cache()

GENRE_MAP = {
    "Rock":                 ["alt-rock", "alternative", "grunge", "hard-rock", "indie", "psych-rock", "punk",
                             "punk-rock", "rock", "rock-n-roll", "rockabilly", "j-rock", "emo"],
    "Metal":                ["black-metal", "death-metal", "heavy-metal", "metal", "metalcore", "grindcore",
                             "hardcore", "industrial"],
    "Eletrônica":           ["chicago-house", "deep-house", "detroit-techno", "drum-and-bass", "dubstep", "edm",
                             "electro", "electronic", "house", "idm", "minimal-techno", "progressive-house",
                             "techno", "trance", "breakbeat", "hardstyle", "club", "garage", "trip-hop"],
    "Pop":                  ["pop", "indie-pop", "power-pop", "synth-pop", "dance", "k-pop", "j-pop"],
    "Hip-Hop / R&B":        ["hip-hop", "r-n-b"],
    "Brasileira":           ["brazil", "mpb", "pagode", "samba", "sertanejo", "forro"],
    "Latina":               ["latin", "latino", "reggaeton", "salsa", "tango"],
    "Jazz / Blues / Soul":  ["jazz", "blues", "soul", "gospel", "funk", "groove"],
    "Clássica / Ambiente":  ["classical", "opera", "piano", "ambient", "new-age", "sleep"],
    "Folk / Country":       ["acoustic", "folk", "country", "bluegrass", "honky-tonk", "singer-songwriter", "songwriter"],
    "Reggae / Ska":         ["reggae", "dancehall", "dub", "ska"],
}
map_df = spark.createDataFrame([(g, macro) for macro, gs in GENRE_MAP.items() for g in gs],
                               ["track_genre", "macro_genre"])

# Gêneros que ficaram de fora (para documentar a escolha)
c.select("track_genre").distinct().join(map_df, "track_genre", "left_anti") \
 .agg(F.sort_array(F.collect_list("track_genre")).alias("generos_descartados")).show(truncate=False)

c = c.join(F.broadcast(map_df), "track_genre", "inner")
funnel.append(("gênero mapeado em macrogênero", c.count()))

# l) mesma música (track_id) em vários macrogêneros -> rótulo ambíguo, descartada;
#    mesma música repetida no mesmo macrogênero -> fica uma única linha
w = Window.partitionBy("track_id")
c = (c.withColumn("n_macro", F.size(F.collect_set("macro_genre").over(w)))
      .filter(F.col("n_macro") == 1)
      .withColumn("rn", F.row_number().over(w.orderBy("track_genre")))
      .filter(F.col("rn") == 1)
      .drop("n_macro", "rn"))
funnel.append(("1 linha por música, rótulo sem conflito", c.count()))

for col in CAT_FEATS:
    c = c.withColumn(col, F.col(col).cast("double"))

clean = c.select("track_id", "track_name", "artists", "main_artist", "track_genre", "macro_genre",
                 "duration_ms", "explicit", *NUM_FEATS, *CAT_FEATS)
save(clean, CLEAN_PATH, "parquet")
clean = spark.read.parquet(CLEAN_PATH).cache()

spark.createDataFrame(funnel, ["etapa", "linhas"]).show(truncate=False)

# Verificação: as estatísticas da base limpa devem voltar a ficar próximas das do dataset original
orig = df_raw.select([F.round(F.mean(x), 3).alias(x) for x in NUM_FEATS + ["duration_ms"]]).withColumn("base", F.lit("original"))
dirt = dirty.select([F.round(F.mean(F.col(x).try_cast("double")), 3).alias(x) for x in NUM_FEATS + ["duration_ms"]]).withColumn("base", F.lit("suja"))
clea = clean.select([F.round(F.mean(x), 3).alias(x) for x in NUM_FEATS + ["duration_ms"]]).withColumn("base", F.lit("limpa"))
orig.unionByName(dirt).unionByName(clea).select("base", *NUM_FEATS, "duration_ms").show()

print("Nulos que sobraram (serão imputados pelo Imputer do pipeline):")
clean.select([F.sum(F.col(x).isNull().cast("int")).alias(x) for x in NUM_FEATS + ["duration_ms"] + CAT_FEATS + ["explicit"]]).show()

import matplotlib.pyplot as plt

dist = clean.groupBy("macro_genre").count().orderBy(F.desc("count"))
dist.show(truncate=False)

pdf = dist.toPandas()   # tabela de 11 linhas, só para o gráfico
plt.figure(figsize=(9, 4))
plt.barh(pdf["macro_genre"], pdf["count"], color="#1DB954")
plt.gca().invert_yaxis()
plt.title("Músicas por macrogênero (base limpa)")
plt.xlabel("músicas")
plt.tight_layout(); plt.show()

profile = clean.groupBy("macro_genre").agg(*[F.round(F.mean(x), 2).alias(x) for x in NUM_FEATS if x not in ("loudness", "tempo")])
profile.orderBy("macro_genre").show(truncate=False)

pp = profile.orderBy("macro_genre").toPandas().set_index("macro_genre")
plt.figure(figsize=(9, 5))
plt.imshow(pp.values, cmap="Greens", aspect="auto")
plt.xticks(range(len(pp.columns)), pp.columns, rotation=40, ha="right")
plt.yticks(range(len(pp.index)), pp.index)
for i in range(pp.shape[0]):
    for j in range(pp.shape[1]):
        plt.text(j, i, f"{pp.values[i, j]:.2f}", ha="center", va="center", fontsize=7)
plt.title("Perfil médio de cada macrogênero")
plt.colorbar(); plt.tight_layout(); plt.show()

# Split por artista: hash do artista principal decide treino (80%) ou teste (20%)
bucket = F.abs(F.xxhash64("main_artist")) % 10
train = clean.filter(bucket < 8).cache()
test = clean.filter(bucket >= 8).cache()
print(f"treino: {train.count():,} músicas  |  teste: {test.count():,} músicas")
print("artistas em comum:", train.select("main_artist").distinct().intersect(test.select("main_artist").distinct()).count())

# Peso de cada classe = n_total / (n_classes * n_classe)  -> classes raras pesam mais
n_train, n_classes = train.count(), train.select("macro_genre").distinct().count()
weights = train.groupBy("macro_genre").agg((F.lit(n_train) / (F.lit(n_classes) * F.count("*"))).alias("class_weight"))
train = train.join(F.broadcast(weights), "macro_genre").cache()
weights.orderBy("class_weight").show(truncate=False)

from pyspark.ml import Pipeline
from pyspark.ml.feature import (StringIndexer, Imputer, SQLTransformer, Bucketizer,
                                OneHotEncoder, VectorAssembler, StandardScaler, IndexToString)
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder

IMPUTE_COLS = NUM_FEATS + ["duration_ms"] + CAT_FEATS

label_indexer = StringIndexer(inputCol="macro_genre", outputCol="label")
imputer = Imputer(inputCols=IMPUTE_COLS, outputCols=IMPUTE_COLS, strategy="median")
feature_eng = SQLTransformer(statement='''
    SELECT *,
           duration_ms / 60000.0                   AS duration_min,
           energy * danceability                   AS energy_x_dance,
           acousticness - energy                   AS acoustic_minus_energy,
           CASE WHEN speechiness > 0.33 THEN 1.0 ELSE 0.0 END AS is_speechy,
           CASE WHEN explicit THEN 1.0 ELSE 0.0 END AS explicit_num
    FROM __THIS__''')
tempo_bucketizer = Bucketizer(inputCol="tempo", outputCol="tempo_bucket",
                              splits=[-float("inf"), 90, 120, 150, float("inf")])
onehot = OneHotEncoder(inputCols=["key", "mode", "time_signature", "tempo_bucket"],
                       outputCols=["key_oh", "mode_oh", "ts_oh", "tempo_oh"], handleInvalid="keep")

FEATURE_COLS = NUM_FEATS + ["duration_min", "energy_x_dance", "acoustic_minus_energy", "is_speechy",
                            "explicit_num", "key_oh", "mode_oh", "ts_oh", "tempo_oh"]
assembler = VectorAssembler(inputCols=FEATURE_COLS, outputCol="features_raw", handleInvalid="keep")
scaler = StandardScaler(inputCol="features_raw", outputCol="features", withMean=True, withStd=True)

prep_stages = [label_indexer, imputer, feature_eng, tempo_bucketizer, onehot, assembler, scaler]

lr = LogisticRegression(family="multinomial", weightCol="class_weight", maxIter=100)
rf = RandomForestClassifier(weightCol="class_weight", seed=SEED, subsamplingRate=0.8)

pipe_lr = Pipeline(stages=prep_stages + [lr])
pipe_rf = Pipeline(stages=prep_stages + [rf])

f1_eval = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="f1")

grid_lr = (ParamGridBuilder()
           .addGrid(lr.regParam, [0.0, 0.01, 0.1])
           .addGrid(lr.elasticNetParam, [0.0, 0.5])
           .build())
grid_rf = (ParamGridBuilder()
           .addGrid(rf.numTrees, [60, 120])
           .addGrid(rf.maxDepth, [10, 15])
           .build())

cv_lr = CrossValidator(estimator=pipe_lr, estimatorParamMaps=grid_lr, evaluator=f1_eval,
                       numFolds=3, parallelism=2, seed=SEED)
cv_rf = CrossValidator(estimator=pipe_rf, estimatorParamMaps=grid_rf, evaluator=f1_eval,
                       numFolds=3, parallelism=2, seed=SEED)

t0 = time.time()
cv_lr_model = cv_lr.fit(train)
print(f"Regressão logística: {time.time() - t0:.0f} s")

t0 = time.time()
cv_rf_model = cv_rf.fit(train)
print(f"Random Forest:       {time.time() - t0:.0f} s")

def show_cv(cv_model, grid, name):
    print(f"\n{name} — F1 médio por combinação (validação cruzada):")
    rows = [({p.name: v for p, v in params.items()}, round(m, 4)) for params, m in zip(grid, cv_model.avgMetrics)]
    for params, m in sorted(rows, key=lambda x: -x[1]):
        print(f"  {m:.4f}  {params}")

show_cv(cv_lr_model, grid_lr, "Regressão logística")
show_cv(cv_rf_model, grid_rf, "Random Forest")

best_lr, best_rf = cv_lr_model.bestModel, cv_rf_model.bestModel

from pyspark.ml.functions import vector_to_array

labels = best_lr.stages[0].labels   # ordem dos índices do StringIndexer

def evaluate(model, name):
    pred = model.transform(test).cache()
    res = {"modelo": name}
    for m in ["accuracy", "f1", "weightedPrecision", "weightedRecall"]:
        res[m] = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName=m).evaluate(pred)
    # top-3: ordena as probabilidades e verifica se o rótulo está entre os 3 maiores índices
    top3 = (pred.withColumn("p", vector_to_array("probability"))
                .withColumn("top3", F.expr("slice(transform(array_sort(transform(p, (x, i) -> struct(-x AS neg, i AS idx))), s -> s.idx), 1, 3)"))
                .select(F.mean(F.expr("array_contains(top3, cast(label AS int))").cast("int")).alias("top3"))
                .first()["top3"])
    res["top3_accuracy"] = top3
    return res, pred

res_lr, pred_lr = evaluate(best_lr, "Regressão logística")
res_rf, pred_rf = evaluate(best_rf, "Random Forest")

results = spark.createDataFrame([res_lr, res_rf]).select("modelo", "accuracy", "f1", "weightedPrecision",
                                                           "weightedRecall", "top3_accuracy")
results.select("modelo", *[F.round(c, 3).alias(c) for c in results.columns[1:]]).show(truncate=False)

# F1 por classe para os dois modelos
rows = []
for i, lab in enumerate(labels):
    ev = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction",
                                           metricName="fMeasureByLabel", metricLabel=float(i))
    rows.append((lab, round(ev.evaluate(pred_lr), 3), round(ev.evaluate(pred_rf), 3)))
spark.createDataFrame(rows, ["macro_genre", "f1_logistica", "f1_random_forest"]).orderBy(F.desc("f1_random_forest")).show(truncate=False)

import numpy as np

def confusion(pred, title):
    # matriz de confusão calculada no Spark (groupBy) e normalizada por linha
    cm = pred.groupBy("label", "prediction").count().collect()
    k = len(labels)
    m = np.zeros((k, k))
    for r in cm:
        m[int(r["label"]), int(r["prediction"])] = r["count"]
    m = m / m.sum(axis=1, keepdims=True)
    plt.figure(figsize=(8, 7))
    plt.imshow(m, cmap="Greens", vmin=0, vmax=1)
    plt.xticks(range(k), labels, rotation=45, ha="right"); plt.yticks(range(k), labels)
    for i in range(k):
        for j in range(k):
            plt.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", fontsize=7,
                     color="white" if m[i, j] > 0.5 else "black")
    plt.xlabel("previsto"); plt.ylabel("real"); plt.title(title)
    plt.tight_layout(); plt.show()

confusion(pred_lr, "Matriz de confusão — Regressão logística (por linha)")
confusion(pred_rf, "Matriz de confusão — Random Forest (por linha)")

# Importância das features no Random Forest (nomes recuperados dos metadados do VectorAssembler)
rf_model = best_rf.stages[-1]
attrs = best_rf.transform(test.limit(1)).schema["features_raw"].metadata["ml_attr"]["attrs"]
names = {a["idx"]: a["name"] for group in attrs.values() for a in group}
imp = sorted(((names[i], float(v)) for i, v in enumerate(rf_model.featureImportances.toArray())), key=lambda x: -x[1])[:15]

plt.figure(figsize=(8, 5))
plt.barh([n for n, _ in imp][::-1], [v for _, v in imp][::-1], color="#1DB954")
plt.title("Random Forest — 15 features mais importantes")
plt.tight_layout(); plt.show()

print("Melhores hiperparâmetros:")
print("  Logística: regParam =", best_lr.stages[-1].getRegParam(), "| elasticNetParam =", best_lr.stages[-1].getElasticNetParam())
print("  RF:        numTrees =", rf_model.getNumTrees, "| maxDepth =", rf_model.getMaxDepth())

from pyspark.ml import PipelineModel

best_model = best_rf if res_rf["f1"] >= res_lr["f1"] else best_lr
if SPARK_CAN_WRITE:
    best_model.write().overwrite().save("models/best_genre_model")
    model = PipelineModel.load("models/best_genre_model")
    print("Modelo salvo e recarregado de models/best_genre_model")
else:
    model = best_model   # Windows sem winutils.exe: o Spark não grava modelos; usamos o modelo em memória
    print("Windows sem HADOOP_HOME: modelo não gravado em disco, usando o modelo em memória.")

# Três músicas "inventadas" com perfis típicos (macro_genre é só um valor qualquer exigido pelo StringIndexer)
new_songs = spark.createDataFrame([
    ("rap pesado",       0.85, 0.70, -5.0, 0.35, 0.10, 0.00, 0.12, 0.55, 92.0, 200000, True,  1.0, 1.0, 4.0),
    ("piano calmo",      0.30, 0.08, -24.0, 0.04, 0.98, 0.92, 0.10, 0.20, 70.0, 260000, False, 5.0, 1.0, 4.0),
    ("metal rápido",     0.30, 0.98, -4.0, 0.10, 0.00, 0.20, 0.30, 0.25, 170.0, 280000, False, 4.0, 0.0, 4.0),
], ["descricao", "danceability", "energy", "loudness", "speechiness", "acousticness", "instrumentalness",
    "liveness", "valence", "tempo", "duration_ms", "explicit", "key", "mode", "time_signature"]) \
    .withColumn("duration_ms", F.col("duration_ms").cast("double")) \
    .withColumn("macro_genre", F.lit(labels[0]))

label_arr = F.array(*[F.lit(l) for l in labels])
out = (model.transform(new_songs)
       .withColumn("p", vector_to_array("probability"))
       .withColumn("top", F.expr("slice(array_sort(transform(p, (x, i) -> struct(-x AS neg, i AS idx))), 1, 3)"))
       .withColumn("sugestoes", F.transform("top", lambda s: F.format_string("%s (%.0f%%)", F.element_at(label_arr, s["idx"] + 1), -s["neg"] * 100)))
       .select("descricao", "sugestoes"))
out.show(truncate=False)
