"""Kafka : docker compose up -d kafka ; python flux.py consommer ; python flux.py produire"""
import json, sys, time
from collections import defaultdict, deque
import pandas as pd
from kafka import KafkaConsumer, KafkaProducer
from commun import BASE, predire
TOPIC, SERVEUR = "capteurs", "localhost:9092"


def main():
    if sys.argv[1:] == ["produire"]:
        p = KafkaProducer(bootstrap_servers=SERVEUR, value_serializer=lambda v: json.dumps(v).encode())
        for r in pd.read_csv(BASE / "data" / "maintenance_predictive.csv").sort_values("timestamp").to_dict("records"):
            p.send(TOPIC, {k: (None if pd.isna(v) else v) for k, v in r.items()}); time.sleep(0.05)
        p.flush()
    else:
        memoire = defaultdict(lambda: deque(maxlen=48))
        for m in KafkaConsumer(TOPIC, bootstrap_servers=SERVEUR, value_deserializer=json.loads):
            h = memoire[m.value["equipment_id"]]; h.append(m.value)
            r = predire(pd.DataFrame(h))
            if r["alerte"]:
                print("ALERTE", m.value["equipment_id"], m.value["timestamp"], round(r["score"], 3))


if __name__ == "__main__":
    main()
