"""Phases 2-3 : Data Lake (raw/clean/feature/serving) + traitement Spark, repli pandas si Spark/Java absent."""
import json, os, shutil, sys, time
from pathlib import Path
import pandas as pd

from commun import BASE as ROOT, CSV_DEFAUT

CSV = Path(sys.argv[1]) if len(sys.argv) > 1 else CSV_DEFAUT
LAKE = ROOT / "datalake"
SENS = ["temperature", "vibration", "pressure", "power"]
KEY = ["equipment_id", "timestamp"]
for z in ("raw", "clean", "feature", "model", "serving"):
    (LAKE / z).mkdir(parents=True, exist_ok=True)


def avec_pandas(df):
    t = time.perf_counter()
    c = df.drop_duplicates(KEY).sort_values(KEY).reset_index(drop=True)
    c[SENS] = c.groupby("equipment_id")[SENS].ffill()   # passé uniquement
    f = c.copy()
    for s in SENS:
        r = f.groupby("equipment_id")[s].rolling(24, min_periods=1)
        f[f"{s}_moy24"] = r.mean().reset_index(level=0, drop=True)
        f[f"{s}_max24"] = r.max().reset_index(level=0, drop=True)
    return c, f, time.perf_counter() - t


def avec_spark():
    """Calcul avec Spark (Java requis). Sous Windows sans winutils (HADOOP_HOME), Spark sait lire et calculer
    mais pas écrire : les résultats sont alors écrits en Parquet via pandas/pyarrow, le calcul reste fait par Spark."""
    from pyspark.sql import SparkSession, Window, functions as F
    ecriture_pandas = os.name == "nt" and not os.environ.get("HADOOP_HOME")
    if not getattr(sys, "frozen", False):          # dans l'exe, sys.executable est l'exe : ne pas l'imposer aux workers
        os.environ["PYSPARK_PYTHON"] = sys.executable
    spark = SparkSession.builder.master("local[*]").appName("maintenance").getOrCreate()
    try:
        t = time.perf_counter()
        df = spark.read.csv(str(LAKE / "raw" / CSV.name), header=True, inferSchema=True)
        w = Window.partitionBy("equipment_id").orderBy("timestamp")
        c = df.dropDuplicates(KEY)
        for s in SENS:
            c = c.withColumn(s, F.last(s, ignorenulls=True).over(w.rowsBetween(Window.unboundedPreceding, 0)))
        f = c
        for s in SENS:
            f = f.withColumn(f"{s}_moy24", F.avg(s).over(w.rowsBetween(-23, 0)))
            f = f.withColumn(f"{s}_max24", F.max(s).over(w.rowsBetween(-23, 0)))
        for zone, d in (("clean", c), ("feature", f)):
            cible = LAKE / zone / "spark"
            if ecriture_pandas:
                shutil.rmtree(cible, ignore_errors=True)
                cible.mkdir(parents=True)
                d.orderBy(*KEY).toPandas().to_parquet(cible / "part-00000.snappy.parquet", index=False)
            else:
                d.write.mode("overwrite").parquet(str(cible))
        if not ecriture_pandas:
            f.count()
        return time.perf_counter() - t
    finally:
        spark.stop()


def main():
    shutil.copy(CSV, LAKE / "raw" / CSV.name)          # zone Raw : copie non modifiée
    df = pd.read_csv(CSV, parse_dates=["timestamp"])
    c, f, t_pd = avec_pandas(df)
    c.to_parquet(LAKE / "clean" / "clean.parquet", index=False)
    f.to_parquet(LAKE / "feature" / "feature.parquet", index=False)
    try:
        t_sp = avec_spark()
        moteur = "PySpark + pandas" + (" (écriture Parquet via pandas, sans winutils)" if os.name == "nt" and not os.environ.get("HADOOP_HOME") else "")
    except Exception as e:
        t_sp, moteur = None, f"pandas (Spark indisponible : {str(e).splitlines()[0][:120]})"
    # seuils = 99e percentile des mesures hors risque
    seuils = c.loc[c.failure_next_24h == 0, SENS].quantile(0.99)
    dern = c.groupby("equipment_id").tail(1).set_index("equipment_id")[SENS]
    (dern > seuils).assign(nb_depassements=lambda d: d.sum(axis=1)).to_csv(LAKE / "serving" / "depassements.csv")
    c.groupby("equipment_id")[SENS].agg(["mean", "max"]).to_csv(LAKE / "serving" / "agregations.csv")
    q = {"lignes_brutes": len(df), "doublons": len(df) - len(c), "lignes_propres": len(c),
         "manquants": {s: int(df[s].isna().sum()) for s in SENS},
         "moteur": moteur, "duree_pandas_s": round(t_pd, 2),
         "duree_spark_s": round(t_sp, 2) if t_sp else None,
         "memoire_pandas_Mo": round(df.memory_usage(deep=True).sum() / 1e6, 1),
         "seuils": seuils.round(3).to_dict()}
    (LAKE / "serving" / "qualite.json").write_text(json.dumps(q, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(q, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
