"""Textes et tableaux de suivi des sections du TP (1 à 11), dans l'ordre de l'énoncé."""
import pandas as pd
import streamlit as st
import ui
from commun import BASE, RES

LAKE = BASE / "datalake"


def ok(*paths):
    return "Fait" if all(p.exists() for p in paths) else "À lancer"


def tableau(rows, cols):
    d = pd.DataFrame(rows, columns=cols)
    st.dataframe(ui.colorer_statuts(d) if "État" in cols else d, hide_index=True, width="stretch")


def contexte():
    st.markdown('<div class="chapo">Un arrêt non planifié coûte bien plus cher qu\'une visite de contrôle. '
                'Ici, les mesures des machines (température, vibration, pression, puissance, heures de marche) '
                'servent à estimer, heure par heure, le risque qu\'un équipement tombe en panne dans les '
                '24 heures qui suivent, pour décider où envoyer les techniciens en priorité.</div>', unsafe_allow_html=True)
    qs = [("Quand ?", "Un score de risque et une alerte à l'horizon de 24 h.", "9 · Vue globale"),
          ("Qui ?", "Un classement des machines selon leur niveau de risque.", "9 · Vue globale"),
          ("Pourquoi ?", "Les signaux qui précèdent la panne, expliqués variable par variable.", "4 · Q1-Q2 ; 7 · SHAP"),
          ("À quelle échelle ?", "Un Data Lake et Spark pour de gros volumes.", "6 · Spark / Big Data"),
          ("En continu ?", "Des mesures reçues en flux via Kafka.", "11 · Flux temps réel")]
    cols = st.columns(len(qs))
    for col, (q, r, o) in zip(cols, qs):
        col.markdown(f'<div class="carte"><h4>{q}</h4><p>{r}</p><p style="margin-top:8px;color:#b4570f;font-weight:700">{o}</p></div>',
                     unsafe_allow_html=True)


def dataset(df, n_dup):
    st.markdown("Jeu de données : mesures horaires de 30 équipements sur 6 mois (CSV fourni, 8 colonnes).")
    tableau([("timestamp", "Date et heure de mesure", "2026-01-10 14:00"),
             ("equipment_id", "Identifiant de l'équipement", "MTR-042"),
             ("temperature", "Température", "78.4"), ("vibration", "Niveau de vibration", "0.83"),
             ("pressure", "Pression", "4.12"), ("power", "Consommation électrique", "12.7"),
             ("operating_hours", "Heures de fonctionnement", "2450"),
             ("failure_next_24h", "Cible binaire", "0 ou 1")], ["Champ", "Description", "Exemple"])
    st.caption(f"{len(df)} lignes · {n_dup} doublons écartés · "
               f"{int(df.isna().sum().sum())} mesures manquantes · aperçu :")
    st.dataframe(df.head(50), hide_index=True, width="stretch")
    _fichiers_complementaires()


def _fichiers_complementaires():
    """Fiche des équipements et journal des pannes (data/equipements.csv, data/evenements_maintenance.csv)."""
    fe, fj = BASE / "data" / "equipements.csv", BASE / "data" / "evenements_maintenance.csv"
    if fe.exists():
        E = pd.read_csv(fe)
        st.subheader("Fiche des équipements")
        c = st.columns(3)
        c[0].metric("Équipements", len(E))
        c[1].metric("Sites", E["site"].nunique())
        c[2].metric("Types", E["type"].nunique())
        st.dataframe(E, hide_index=True, width="stretch")
    if fj.exists():
        J = pd.read_csv(fj)
        P = J[J["type"] == "panne"]
        st.subheader("Journal des pannes et maintenances")
        c = st.columns(3)
        c[0].metric("Pannes", len(P))
        c[1].metric("Maintenances préventives", int((J["type"] == "maintenance_preventive").sum()))
        c[2].metric("Arrêt moyen par panne (h)", f"{P['duree_arret_h'].mean():.0f}" if len(P) else "–")
        if len(P):
            st.caption("Pannes par mode de défaillance")
            st.bar_chart(P["mode"].value_counts())
        st.dataframe(J, hide_index=True, width="stretch")


def objectifs():
    axes = [("1", "Infrastructure de données", "Monter un Data Lake, comparer traitement par lots et en flux, utiliser Spark, penser sécurité.", "2 · 6 · 11"),
            ("2", "Apprentissage automatique", "Préparer les données, créer des variables temporelles, comparer des algorithmes sans fuite d'information, juger avec des métriques métier.", "4 · 7"),
            ("3", "Apprentissage profond", "Travailler sur des séquences avec LSTM et CNN, arrêter l'entraînement à temps, comparer au ML classique.", "8"),
            ("4", "Mise en production", "Versionner les modèles, tracer les essais avec MLflow, exposer une API et un tableau de bord.", "7 · 9")]
    cols = st.columns(2)
    for i, (n, t, d, sct) in enumerate(axes):
        cols[i % 2].markdown(f'<div class="carte {"cuivre" if i % 2 else ""}" style="margin-bottom:14px"><span class="num">{n}</span>'
                             f'<h4>{t}</h4><p>{d}</p><p style="margin-top:8px;font-weight:700;color:#b4570f">Sections : {sct}</p></div>',
                             unsafe_allow_html=True)


def _tag(etat):
    cls = "ok" if etat in ("Fait", "Fourni") else "warn" if etat in ("Non testé", "À relire", "À lancer") else "info"
    return f'<span class="tag {cls}">{etat}</span>'


def _etapes(rows):
    """rows : (pastille, titre, description, lieu, état)"""
    for pas, t, d, lieu, etat in rows:
        st.markdown(f'<div class="etape"><div class="pastille">{pas}</div><div style="flex:1"><div class="t">{t}</div>'
                    f'<div class="d">{d}</div><div class="d" style="color:#b4570f;font-weight:600">{lieu}</div></div>'
                    f'<div>{_tag(etat)}</div></div>', unsafe_allow_html=True)


def _phase(titre, pas, lignes, lieu, etat):
    """Une phase de l'énoncé, avec ses étapes numérotées comme dans le sujet."""
    items = "".join(f'<li value="{n}">{t}</li>' for n, t in lignes)
    st.markdown(f'<div class="etape"><div class="pastille" style="width:auto;flex:0 0 auto;border-radius:18px;padding:0 12px">{pas}</div>'
                f'<div style="flex:1"><div class="t">{titre}</div><ol class="d" style="margin:6px 0 4px 18px;padding:0">{items}</ol>'
                f'<div class="d" style="color:#b4570f;font-weight:600">{lieu}</div></div><div>{_tag(etat)}</div></div>',
                unsafe_allow_html=True)


def deroulement():
    r = RES
    st.markdown('<div class="chapo">Le projet avance en cinq phases, plus une partie Deep Learning. Les numéros sont ceux de l\'énoncé '
                '(étapes 6 à 32). Le badge de droite indique si les résultats de chaque phase existent déjà.</div>', unsafe_allow_html=True)
    _phase("Phase 1 · Mise en place du cloud", "6-9", [
        (6, "Créer une VM, un notebook cloud ou un cluster pédagogique."),
        (7, "Créer un espace de stockage objet ou un bucket."),
        (8, "Configurer les droits d'accès et les variables secrètes."),
        (9, "Installer les dépendances : PySpark, pandas, scikit-learn, MLflow, TensorFlow/PyTorch et Streamlit.")],
        "Section 2 · docs/DEPLOIEMENT_CLOUD.md", "À exécuter avec votre compte cloud")
    _phase("Phase 2 · Ingestion et exploration", "10-14", [
        (10, "Déposer les données brutes dans la zone Raw."),
        (11, "Lire les fichiers avec pandas puis avec Spark."),
        (12, "Identifier les valeurs manquantes, doublons et valeurs aberrantes."),
        (13, "Visualiser les distributions et l'évolution des capteurs."),
        (14, "Documenter la qualité des données.")],
        "Sections 4 et 6", ok(LAKE / "raw"))
    _phase("Phase 3 · Pipeline Big Data", "15-18", [
        (15, "Nettoyer et typer les colonnes avec Spark."),
        (16, "Créer des agrégations par équipement et par fenêtre temporelle."),
        (17, "Écrire les données Clean et Feature dans le Data Lake en Parquet."),
        (18, "Comparer le temps et les ressources entre pandas et Spark.")],
        "Section 6", ok(LAKE / "serving" / "qualite.json"))
    _phase("Phase 4 · Modèles prédictifs", "19-23", [
        (19, "Créer un modèle de référence simple."),
        (20, "Entraîner et comparer plusieurs algorithmes ML."),
        (21, "Construire un modèle Deep Learning."),
        (22, "Évaluer sur une période chronologiquement postérieure à l'entraînement."),
        (23, "Enregistrer les expériences et le meilleur modèle dans MLflow.")],
        "Sections 7 et 8", ok(r / "comparaison.csv"))
    _phase("Phase 5 · Mise à disposition", "24-27", [
        (24, "Créer une API de prédiction."),
        (25, "Construire le tableau de bord."),
        (26, "Afficher les scores, tendances et alertes."),
        (27, "Tester quelques équipements et documenter les limites.")],
        "Section 9", ok(r / "modele_api.joblib"))
    _phase("Travail demandé · Deep Learning", "28-32", [
        (28, "Transformer les mesures en séquences normalisées."),
        (29, "Construire et entraîner un modèle LSTM/GRU ou un autoencodeur."),
        (30, "Utiliser early stopping et sauvegarder le meilleur modèle."),
        (31, "Comparer le Deep Learning au meilleur modèle ML."),
        (32, "Analyser les erreurs et les cas de panne non détectés.")],
        "Section 8", ok(r / "comparaison.csv"))


def livrables():
    r = RES
    st.markdown('<div class="chapo">Huit pièces à rendre (livrables 33 à 40 de l\'énoncé). Chacune renvoie vers le fichier ou la section où la trouver.</div>', unsafe_allow_html=True)
    _etapes([
        ("33", "Schéma d'architecture cloud et description des services", "Services et circulation des données.", "Section 2", "Fait"),
        ("34", "Notebook ou scripts d'ingestion, nettoyage et traitement Spark", "Ingestion, nettoyage, Spark.", "pipeline.py", "Fait"),
        ("35", "Jeu de données ou générateur documenté", "Mesures horaires des équipements.", "data/maintenance_predictive.csv · generate_data.py", "Fourni"),
        ("36", "Modèles ML et Deep Learning avec métriques", "ML et Deep Learning comparés.", "modeles_ml_dl.py · sections 7 et 8", ok(r / "comparaison.csv")),
        ("37", "Journal MLflow ou équivalent des expériences", "Essais tracés avec MLflow.", "mlflow.db · journal_experiences.csv", ok(BASE / "mlflow.db")),
        ("38", "API ou application de prédiction", "Service FastAPI.", "api.py", "Fait"),
        ("39", "Tableau de bord fonctionnel", "Cette application.", "app.py", "Fait"),
        ("40", "Rapport final et présentation de 15 minutes", "Brouillons à relire ci-dessous.", "Section 10", "À relire"),
    ])


def bareme():
    st.subheader("Barème sur 20 points")
    b = [("Architecture cloud et sécurité", 2, "Section 2"), ("Ingestion, Data Lake et qualité des données", 3, "Sections 4 et 6"),
         ("Traitement Spark / Big Data", 3, "Section 6"), ("Modèles Machine Learning", 3, "Section 7"),
         ("Modèle Deep Learning", 3, "Section 8"), ("Évaluation et interprétation", 2, "Sections 7 et 8"),
         ("API, MLOps et versionnement", 2, "Sections 7 et 9"), ("Tableau de bord", 1, "Section 9"),
         ("Rapport et présentation", 1, "Section 10")]
    d = pd.DataFrame(b, columns=["Élément", "Points", "Où dans l'application"])
    st.dataframe(pd.concat([d, pd.DataFrame([("Total", int(d["Points"].sum()), "")], columns=d.columns)]),
                 hide_index=True, width="stretch")
    st.subheader("Organisation indicative en 6 séances")
    _etapes([("1", "Séance 1", "Contexte, cloud, stockage et ingestion.", "Sections 1, 2 et 4", "Fait"),
             ("2", "Séance 2", "Exploration et qualité des données.", "Section 4", "Fait"),
             ("3", "Séance 3", "Pipeline Spark et Data Lake.", "Section 6", "Fait"),
             ("4", "Séance 4", "Machine Learning et évaluation.", "Section 7", "Fait"),
             ("5", "Séance 5", "Deep Learning et comparaison.", "Section 8", "Fait"),
             ("6", "Séance 6", "API, dashboard, rapport et soutenance.", "Sections 9 et 10", "À relire")])


def extensions_infra():
    st.markdown('<div class="chapo">Pistes pour aller plus loin que le socle : flux continu, conteneurs, suivi des modèles, '
                'explicabilité et coûts.</div>', unsafe_allow_html=True)
    _etapes([
        ("+", "Kafka à la place du CSV", "Recevoir les mesures en continu.", "flux.py · docker-compose.yml", "Non testé"),
        ("+", "Spark Structured Streaming", "Prédire en temps réel.", "spark_streaming.py", "Non testé"),
        ("+", "Registre de modèles", "Versionner chaque modèle publié.", "datalake/model/<version> · MLflow Model Registry", ok(BASE / "mlflow.db")),
        ("+", "Automatisation du pipeline", "Enchaîner les étapes, comme le ferait Airflow.", "orchestrer.py", "Fait"),
        ("+", "Docker et Kubernetes", "Empaqueter et déployer.", "Dockerfile · docker-compose.yml · k8s.yaml", "Non testé"),
        ("+", "Dérive et réentraînement", "Détecter quand le modèle vieillit.", "Onglet Dérive", "Fait"),
        ("+", "Coûts cloud", "Comparer serverless, VM et cluster.", "Onglet Coûts", "Fait"),
        ("+", "Explicabilité SHAP", "Comprendre chaque prédiction.", "Onglet SHAP", "Fait"),
    ])
