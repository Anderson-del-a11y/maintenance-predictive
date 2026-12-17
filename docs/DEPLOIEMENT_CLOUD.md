# Déploiement sur une VM Ubuntu (AWS, Azure ou GCP)
1. Créer une VM (8 Go) et un bucket privé ; accès par rôle IAM, aucun secret dans le code.
2. Pare-feu : SSH et port 8501 limités à votre adresse IP.
3. Installer Docker, copier le projet, puis `docker compose up -d --build` (depuis la racine du dépôt).
4. Envoyer le Data Lake vers le bucket, ex. : `aws s3 sync datalake s3://MON-BUCKET/datalake`
