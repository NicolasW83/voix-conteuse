# voix-conteuse

Fabrique la voix « la Conteuse » d'une appli pour enfants.

- `phrases.json` : les phrases à dire. `essai.json` : les numéros des phrases d'essai.
- `voix_conteuse.py` : la voix et son contrôle. `voix-conteuse/reference.wav` est la voix elle-même : ne pas la changer.
- `fabriquer.py` : fabrique un lot. `.github/workflows/fabriquer.yml` : lance les lots sur GitHub.
- Résultat : la branche `voix` (`mp3/`, et `doutes/` pour les phrases à réécouter).

Voix de synthèse : elle n'imite aucune personne réelle. Modèle VoxCPM2 (Apache 2.0).
Les textes et les enregistrements ne sont pas libres de droits.
