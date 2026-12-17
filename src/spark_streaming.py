"""Prédiction temps réel : Spark Structured Streaming + Kafka + modèle entraîné.
Lancer : spark-submit --packages org.apache.spark:spark-sql-kafka-0-10_2.13:<version_spark> spark_streaming.py
(puis `python flux.py produire` dans un autre terminal). Les alertes vont dans datalake/serving/alertes_streaming.csv."""
from collections import defaultdict, deque
import pandas as pd
from pyspark.sql import SparkSession, functions as F
from commun import BASE, predire

SORTIE = BASE / "datalake" / "serving" / "alertes_streaming.csv"
SORTIE.parent.mkdir(parents=True, exist_ok=True)
memoire = defaultdict(lambda: deque(maxlen=48))   # historique glissant par équipement (driver)

spark = SparkSession.builder.appName("flux").getOrCreate()
schema = ("timestamp timestamp, equipment_id string, temperature double, vibration double, "
          "pressure double, power double, operating_hours long")
s = (spark.readStream.format("kafka").option("kafka.bootstrap.servers", "localhost:9092")
     .option("subscribe", "capteurs").load()
     .select(F.from_json(F.col("value").cast("string"), schema).alias("m")).select("m.*"))


def traiter(batch, _id):
    """Pour chaque micro-lot : met à jour l'historique, prédit le risque, enregistre les alertes."""
    lignes = []
    for r in batch.orderBy("timestamp").toPandas().to_dict("records"):
        h = memoire[r["equipment_id"]]
        h.append(r)
        p = predire(pd.DataFrame(h))
        if p["alerte"]:
            lignes.append({"timestamp": r["timestamp"], "equipment_id": r["equipment_id"],
                           "score": round(p["score"], 4), "modele": p["modele"], "version": p["version"]})
            print("ALERTE", r["equipment_id"], r["timestamp"], round(p["score"], 3), flush=True)
    if lignes:
        pd.DataFrame(lignes).to_csv(SORTIE, mode="a", header=not SORTIE.exists(), index=False)


(s.writeStream.foreachBatch(traiter).option("checkpointLocation", str(BASE / "datalake" / "checkpoint"))
 .start().awaitTermination())
