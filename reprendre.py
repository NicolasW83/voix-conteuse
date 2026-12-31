# -*- coding: utf-8 -*-
"""
REPRENDRE.PY — refait les phrases mal dites, avec d'autres façons de les écrire
    python reprendre.py --lot 1 --lots 3 --sortie sortie
Dans reprises.json, pour chaque phrase (par son numéro) :
    "variantes" : les façons d'écrire à essayer, la meilleure d'abord
    "attendu"   : (facultatif) ce qu'on doit entendre, si le contrôle se trompe sur la phrase d'origine
    "entendre"  : (facultatif) les sons exigés, sans espaces, en expressions régulières (quand le contrôle est trop indulgent)
    "souffle"   : (facultatif) durée minimum, en millisecondes, du souffle d'un « s » au début (sinon on entend « té ça »)
    "calme"     : (facultatif) nombre de prises par façon d'écrire ; on les fait toutes et on garde la plus posée
                  (voix basse, fin qui descend). Les bonnes prises vont aussi dans sortie/prises/, pour les comparer.
On garde la meilleure prise, sous le même numéro : le reste de l'appli ne change pas.
"""
import argparse
import json
import os
import re
import subprocess
import tempfile
import time

import librosa
import numpy
import soundfile

import posee
import voix_conteuse

parser = argparse.ArgumentParser()
parser.add_argument('--lot', type=int, required=True)
parser.add_argument('--lots', type=int, required=True)
parser.add_argument('--sortie', default='sortie')
args = parser.parse_args()

with open('phrases.json', encoding='utf-8') as f:
    phrases = json.load(f)
with open('reprises.json', encoding='utf-8') as f:
    reprises = json.load(f)
ordre = sorted(reprises, key=lambda numero: (-len(phrases[numero]), numero))[args.lot - 1::args.lots]
for dossier in ('mp3', 'doutes'):
    os.makedirs(os.path.join(args.sortie, dossier), exist_ok=True)

c = voix_conteuse.Conteuse()
courte = posee.Posee(c)
PRISES = 4      # par façon d'écrire


def souffle(son, frequence):
    """Durée (ms) du souffle avant la première voyelle : 65 au moins pour un « s » bien dit."""
    pas = int(frequence * 0.005)
    n = int(frequence) // pas
    sons = [numpy.abs(numpy.fft.rfft(son[i * pas:(i + 1) * pas] * numpy.hanning(pas), 1024)) ** 2 for i in range(n)]
    f = numpy.fft.rfftfreq(1024, 1 / frequence)
    aigu = numpy.array([s[(f > 3500) & (f < 11000)].sum() for s in sons])
    grave = numpy.array([s[(f > 100) & (f < 1500)].sum() for s in sons])
    voyelle = int(numpy.argmax(grave > 0.15 * numpy.sort(grave)[-10]))
    if voyelle == 0:
        return 0
    return 5 * (voyelle - int(numpy.argmax(aigu[:voyelle] > 0.1 * aigu[:voyelle].max())))


def hauteurs(son, frequence):
    """Hauteur de la voix en hertz : (au début, au milieu, à la fin)."""
    son = librosa.resample(son, orig_sr=frequence, target_sr=16000)
    h, chantees, _ = librosa.pyin(son, fmin=70, fmax=600, sr=16000)
    h = h[chantees]
    return [round(float(numpy.median(x))) for x in (h[:len(h) // 3], h, h[-12:])]


def ecrire(son, fichier):
    with tempfile.TemporaryDirectory() as temporaire:
        wav = os.path.join(temporaire, 'voix.wav')
        soundfile.write(wav, son, c.frequence)
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', wav,
                        '-af', f'atempo={voix_conteuse.VITESSE},adelay=80,loudnorm=I=-18:TP=-2:LRA=9',
                        '-ac', '1', '-ar', '22050', '-b:a', '48k', fichier], check=True)


def candidats(texte, prises=PRISES):
    """Fabrique des prises d'un texte, l'une après l'autre."""
    if len(texte) <= voix_conteuse.PHRASE:
        with tempfile.TemporaryDirectory() as temporaire:
            wav = os.path.join(temporaire, 'voix.wav')
            courte.dire(texte, wav)             # choisit déjà parmi 6 prises
            yield soundfile.read(wav, dtype='float32')[0]
        return
    for prise in range(prises):
        c.torch.manual_seed(50 + prise)
        yield c.modele.generate(text=texte, reference_wav_path=voix_conteuse.REFERENCE, cfg_value=2.0, inference_timesteps=10)


for rang, numero in enumerate(ordre, 1):
    depart = time.time()
    attendu = reprises[numero].get('attendu', phrases[numero])
    exiges = reprises[numero].get('entendre', [])
    minimum = reprises[numero].get('souffle', 0)
    calme = reprises[numero].get('calme', 0)
    rang_prise = 0
    meilleure = None
    for texte in reprises[numero]['variantes']:
        for son in candidats(texte, calme or PRISES):
            note, juste, entendu = c.controler(son, attendu)
            accent = entendu.count('ɾ')         # des « r » roulés : la voix a pris un accent étranger
            sons = entendu.split('sons entendus : ')[1].replace(' ', '')
            presents = sum(bool(re.search(e, sons)) for e in exiges)
            if exiges and presents == len(exiges):
                note = 1.0                      # tous les sons exigés sont là : la prise est bonne
            elif exiges:
                note = min(note, 0.8)
            if minimum:
                duree = souffle(numpy.asarray(son, dtype='float32'), c.frequence)
                entendu += f' ; souffle {duree} ms'
                if duree < minimum:
                    note = min(note, 0.3)       # début avalé
            valeur = (juste, -accent, note, presents)
            if calme:
                debut, milieu, fin = hauteurs(numpy.asarray(son, dtype='float32'), c.frequence)
                valeur = (juste, -accent, note, -(debut + milieu + fin))
                entendu += f' ; hauteur {debut} {milieu} {fin}'
                if juste and not accent and note >= 0.85:
                    rang_prise += 1
                    os.makedirs(os.path.join(args.sortie, 'prises'), exist_ok=True)
                    ecrire(son, os.path.join(args.sortie, 'prises', f'{numero}-{debut + milieu + fin}-{rang_prise}.mp3'))
            print(f'   {texte[:50]} | {valeur} | {entendu[:300]}', flush=True)
            if meilleure is None or valeur > meilleure[0]:
                meilleure = (valeur, son, entendu, texte)
            if not calme and juste and not accent and note >= 0.85:
                break
        if not calme and juste and not accent and note >= 0.85:
            break
    (juste, accent, note, _), son, entendu, texte = meilleure
    bon = juste and not accent and note >= voix_conteuse.RESSEMBLANCE
    ecrire(son, os.path.join(args.sortie, 'mp3', numero + '.mp3'))
    # un fichier « {} » dans doutes/ veut dire : c'était douteux, c'est réglé
    with open(os.path.join(args.sortie, 'doutes', numero + '.json'), 'w', encoding='utf-8') as f:
        json.dump({} if bon else {'texte': phrases[numero], 'probleme': entendu}, f, ensure_ascii=False)
    print(f'[{rang}/{len(ordre)}] {time.time() - depart:.0f} s' + ('' if bon else ' : À RÉÉCOUTER') + f' | {texte} | {entendu}', flush=True)
