# -*- coding: utf-8 -*-
"""
VOIX_CONTEUSE.PY — la Conteuse, la voix de l'appli
========================================================================

C'est une voix inventée : aucune personne réelle n'a été imitée. Elle est fabriquée
par VoxCPM2 (licence Apache 2.0, vente permise), à partir de l'enregistrement
outils/voix-conteuse/reference.wav. Ce fichier EST la voix : ne le change jamais.

La machine se trompe parfois, surtout sur les phrases très courtes. Alors chaque
phrase est contrôlée, et refaite si besoin (4 prises au plus, on garde la meilleure) :
  1. un logiciel écrit les sons qu'il entend, en alphabet phonétique, et on les compare
     aux sons attendus. Les noms propres sont vérifiés son par son :
     « Triquératops » est refusé, car on attend le son « s » et non « k ».
  2. la hauteur de la voix : est-elle normale, ni cassée ni trop aiguë ?

Installer (Python 3.10 à 3.13) :
    pip install voxcpm librosa phonemizer-fork espeakng-loader "torch==2.9.1" "torchaudio==2.9.1"
Les modèles (environ 5 Go) se téléchargent tout seuls la première fois.
Sans carte graphique, compte environ 13 secondes de calcul par seconde de voix.
"""

import difflib
import json
import os
import re
import subprocess

DOSSIER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'voix-conteuse')
REFERENCE = os.path.join(DOSSIER, 'reference.wav')
PRONONCIATIONS = os.path.join(DOSSIER, 'prononciations.json')

VITESSE = 0.9               # 0.9 = débit à 90 %, pour les petits
PRISES = 4                  # nombre d'essais au plus pour une phrase
RESSEMBLANCE = 0.8          # 1 = exactement les sons attendus
HAUTEUR = (150, 330)        # en hertz ; la Conteuse parle vers 215
HAUTEUR_PHRASE = 260        # maximum pour une vraie phrase : au-dessus, le ton est trop enjoué
PHRASE = 30                 # une vraie phrase a plus de 30 lettres ; « Bravo ! » peut monter plus haut
ECOUTE = 'Cnam-LMSSC/wav2vec2-french-phonemizer'   # le logiciel qui écoute (licence MIT)
REGLAGE = 'conteuse-2'      # à changer si un réglage ci-dessus change : tout sera refait


def prononcer(texte):
    """Corrections propres à la Conteuse, par mots entiers."""
    with open(PRONONCIATIONS, encoding='utf-8') as f:
        for mot, dire in json.load(f).items():
            texte = re.sub(r'\b' + re.escape(mot) + r'\b', dire, texte)
    return texte


# Sons trop proches pour être comptés comme des erreurs (à gauche → à droite)
PROCHES = str.maketrans({'ɛ': 'e', 'ə': 'e', 'ø': 'e', 'œ': 'e', 'ɔ': 'o', 'ɒ': 'o', 'ɑ': 'a',
                         'ɡ': 'k', 'z': 's', 'b': 'p', 'd': 't', 'v': 'f', 'ʒ': 'ʃ', 'j': 'i', 'w': 'u', 'y': 'u'})
VOYELLES = 'aeiou'


def simplifier(sons):
    """Enlève espaces, accents toniques et nuances : « tʁiseʁˈatɔps » → « tʁiseʁatops »."""
    sons = re.sub(r'\(\w+\)', '', sons)                     # espeak note (en) les mots anglais
    return re.sub(r'[^a-zʁʃɲŋ]', '', sons.translate(PROCHES))


def consonnes(sons):
    return ''.join(son for son in simplifier(sons) if son not in VOYELLES)


def ecart(nom, entendu):
    """Nombre de sons faux, en trop ou manquants dans `nom`, là où il ressemble le plus à `entendu`."""
    ligne = [0] * (len(entendu) + 1)                 # 0 : le nom peut commencer n'importe où
    for i, son in enumerate(nom, 1):
        avant, ligne = ligne, [i]
        for j, autre in enumerate(entendu, 1):
            ligne.append(min(avant[j - 1] + (son != autre), avant[j] + 1, ligne[j - 1] + 1))
    return min(ligne)


def nom_bien_dit(attendu, entendu):
    """Toutes les consonnes justes, et un seul son d'écart au plus (voyelles comprises)."""
    return consonnes(attendu) in consonnes(entendu) and ecart(simplifier(attendu), simplifier(entendu)) <= 1


def fin_juste(attendu, entendu):
    """« Brachiosauré » est refusé : une voyelle à la fin, là où on attend une consonne."""
    fin = simplifier(attendu)[-1:]
    return fin in VOYELLES or simplifier(entendu)[-1:] not in VOYELLES


def noms_propres(texte):
    """Les mots d'au moins 7 lettres avec une majuscule : ce sont surtout les noms savants."""
    return [mot for mot in re.findall(r'[\w-]+', texte) if len(mot) >= 7 and mot[0].isupper()]


class Conteuse:
    def __init__(self):
        import torch
        import espeakng_loader
        from phonemizer.backend import EspeakBackend
        from phonemizer.backend.espeak.wrapper import EspeakWrapper
        from transformers import AutoModelForCTC, Wav2Vec2Processor
        from voxcpm import VoxCPM
        self.torch = torch
        self.modele = VoxCPM.from_pretrained('openbmb/VoxCPM2', load_denoiser=False,
                                             optimize=torch.cuda.is_available())
        self.frequence = self.modele.tts_model.sample_rate
        self.ecouteur = Wav2Vec2Processor.from_pretrained(ECOUTE)
        self.oreille = AutoModelForCTC.from_pretrained(ECOUTE).eval()
        EspeakWrapper.set_library(espeakng_loader.get_library_path())
        EspeakWrapper.set_data_path(espeakng_loader.get_data_path())
        self.espeak = EspeakBackend('fr-fr', preserve_punctuation=False, with_stress=False)

    def sons_attendus(self, texte):
        return self.espeak.phonemize([texte], strip=True)[0]

    def sons_entendus(self, son):
        entree = self.ecouteur(son, sampling_rate=16000, return_tensors='pt').input_values
        with self.torch.no_grad():
            return self.ecouteur.batch_decode(self.oreille(entree).logits.argmax(-1))[0]

    def controler(self, son, texte):
        """Renvoie (note entre 0 et 1, hauteur correcte ou non, ce qui ne va pas)."""
        import librosa
        import numpy
        # on contrôle le son ralenti : c'est celui que l'enfant entendra
        brut = subprocess.run(['ffmpeg', '-loglevel', 'error', '-f', 'f32le', '-ar', str(self.frequence), '-ac', '1', '-i', '-',
                               '-af', f'atempo={VITESSE}', '-ar', '16000', '-f', 'f32le', '-'],
                              input=numpy.asarray(son, dtype='float32').tobytes(), capture_output=True, check=True).stdout
        son = numpy.frombuffer(brut, dtype='float32').copy()
        entendu = self.sons_entendus(son)
        note = difflib.SequenceMatcher(None, simplifier(self.sons_attendus(texte)), simplifier(entendu)).ratio()
        rates = [nom for nom in noms_propres(texte) if not nom_bien_dit(self.sons_attendus(nom), entendu)]
        if not fin_juste(self.sons_attendus(texte), entendu):
            rates.append('la fin de la phrase')
        if rates:
            note = min(note, 0.5) - 0.1 * len(rates)       # un nom mal dit : on refait la phrase
        hauteurs, chantees, _ = librosa.pyin(son, fmin=70, fmax=600, sr=16000)
        hauteurs = hauteurs[chantees]
        # moins de 0,1 s de voix claire = voix chuchotée ou cassée
        maximum = HAUTEUR_PHRASE if len(texte) > PHRASE else HAUTEUR[1]
        juste = len(hauteurs) >= 4 and HAUTEUR[0] <= numpy.median(hauteurs) <= maximum
        return note, bool(juste), (('à vérifier : ' + ', '.join(rates) + ' ; ') if rates else '') + f'sons entendus : {entendu}'

    def dire(self, texte, fichier_wav):
        """Fabrique la phrase. Renvoie None si tout va bien, sinon ce qu'il faut réécouter."""
        import soundfile
        meilleure = None
        for prise in range(PRISES):
            self.torch.manual_seed(7 + prise)       # un autre tirage à chaque prise
            son = self.modele.generate(text=texte, reference_wav_path=REFERENCE,
                                       cfg_value=2.0, inference_timesteps=10)
            note, juste, entendu = self.controler(son, texte)
            if meilleure is None or (juste, note) > meilleure[:2]:
                meilleure = (juste, note, entendu, son)
            # phrase courte = un nom, souvent : on vise mieux que « acceptable », ça coûte peu de temps
            if juste and note >= (0.97 if len(texte) <= PHRASE else RESSEMBLANCE):
                break
        juste, note, entendu, son = meilleure
        soundfile.write(fichier_wav, son, self.frequence)
        if juste and note >= RESSEMBLANCE:
            return None
        return ('' if juste else 'hauteur anormale ; ') + entendu
