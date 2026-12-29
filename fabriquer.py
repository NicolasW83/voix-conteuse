# -*- coding: utf-8 -*-
"""
FABRIQUER.PY — fabrique un lot de phrases avec la Conteuse
    python fabriquer.py --lot 1 --lots 12 --deja voix --sortie sortie
Un lot = une part des phrases. Les phrases déjà faites (dossier --deja) sont sautées.
Le programme s'arrête de lui-même après --minutes, pour ne jamais perdre son travail.
"""
import argparse
import json
import os
import subprocess
import tempfile
import time

import posee
import voix_conteuse

parser = argparse.ArgumentParser()
parser.add_argument('--lot', type=int, required=True)
parser.add_argument('--lots', type=int, required=True)
parser.add_argument('--essai', action='store_true', help='seulement les phrases de essai.json')
parser.add_argument('--deja', default='voix')
parser.add_argument('--sortie', default='sortie')
parser.add_argument('--minutes', type=int, default=300)
args = parser.parse_args()

debut = time.time()
with open('phrases.json', encoding='utf-8') as f:
    phrases = json.load(f)
if args.essai:
    with open('essai.json', encoding='utf-8') as f:
        phrases = {numero: phrases[numero] for numero in json.load(f)}
# de la plus longue à la plus courte, distribuées comme des cartes : les lots durent autant
ordre = sorted(phrases, key=lambda numero: (-len(phrases[numero]), numero))[args.lot - 1::args.lots]
reste = [n for n in ordre if not os.path.exists(os.path.join(args.deja, 'mp3', n + '.mp3'))]
print(f'Lot {args.lot} sur {args.lots} : {len(ordre)} phrases, {len(reste)} à faire.', flush=True)

os.makedirs(os.path.join(args.sortie, 'mp3'), exist_ok=True)
os.makedirs(os.path.join(args.sortie, 'doutes'), exist_ok=True)
if reste:
    conteuse = voix_conteuse.Conteuse()
    courte = posee.Posee(conteuse)      # pour les phrases très courtes
    print(f'Modèles prêts en {time.time() - debut:.0f} s.', flush=True)
for rang, numero in enumerate(reste, 1):
    if time.time() - debut > args.minutes * 60:
        print('Temps écoulé : relance le même travail, il reprendra ici.')
        break
    depart = time.time()
    mp3 = os.path.join(args.sortie, 'mp3', numero + '.mp3')
    with tempfile.TemporaryDirectory() as temporaire:
        wav = os.path.join(temporaire, 'voix.wav')
        voix = courte if len(phrases[numero]) <= voix_conteuse.PHRASE else conteuse
        doute = voix.dire(phrases[numero], wav)
        # même finition que generer-audios.py : silence au début, volume égalisé, mono, 48 kbit/s
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', wav,
                        '-af', f'atempo={voix_conteuse.VITESSE},adelay=80,loudnorm=I=-18:TP=-2:LRA=9',
                        '-ac', '1', '-ar', '22050', '-b:a', '48k', mp3], check=True)
    if doute:
        with open(os.path.join(args.sortie, 'doutes', numero + '.json'), 'w', encoding='utf-8') as f:
            json.dump({'texte': phrases[numero], 'probleme': doute}, f, ensure_ascii=False)
    print(f'[{rang}/{len(reste)}] {time.time() - depart:.0f} s, {len(phrases[numero])} lettres'
          + (' : À RÉÉCOUTER ' + doute if doute else '') + ' | ' + phrases[numero], flush=True)
