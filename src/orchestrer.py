"""Orchestration : python orchestrer.py [heures]  (répète si un intervalle est donné)."""
import shutil, subprocess, sys, time
from commun import BASE as ROOT, commande


def main():
    while True:
        for s in ("pipeline.py", "analyse_exercice4.py", "modeles_ml_dl.py"):
            subprocess.run(commande(s), cwd=ROOT, check=True)
        # registre des modèles : une copie par version dans la zone Model
        shutil.copytree(ROOT / "resultats_modeles", ROOT / "datalake" / "model" / time.strftime("%Y%m%d-%H%M%S"))
        if len(sys.argv) < 2:
            break
        time.sleep(float(sys.argv[1]) * 3600)


if __name__ == "__main__":
    main()
