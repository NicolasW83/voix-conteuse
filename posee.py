# -*- coding: utf-8 -*-
"""POSEE.PY — les phrases très courtes, dites après une autre phrase puis coupées."""
import voix_conteuse

PRISES_COURTES = 6              # essais au plus pour une phrase très courte
PORTEUSE = 'Voici la suite.'    # dite avant une phrase courte, puis coupée


class Posee:
    """Pour les phrases très courtes (un nom, une réponse) : seules, la Conteuse les dit souvent
    bizarrement (« la raiiie manta »). On lui fait dire une phrase avant, puis on coupe au
    silence : c'est la méthode retenue à l'oreille."""

    def __init__(self, conteuse):
        self.conteuse = conteuse

    def dire(self, texte, fichier_wav):
        import librosa
        import soundfile
        c, simple = self.conteuse, voix_conteuse.simplifier
        frequence, attendu = c.frequence, simple(c.sons_attendus(texte))
        meilleure = None
        for prise in range(PRISES_COURTES):
            c.torch.manual_seed(300 + prise)
            son = c.modele.generate(text=PORTEUSE + ' ' + texte, reference_wav_path=voix_conteuse.REFERENCE,
                                    cfg_value=2.0, inference_timesteps=10)
            bouts = librosa.effects.split(son, top_db=35)          # les morceaux entre les silences
            # on essaie de couper à chaque silence assez long, du dernier au premier
            for i in range(len(bouts) - 1, 0, -1):
                if bouts[i][0] - bouts[i - 1][1] < 0.15 * frequence:
                    continue
                mot = son[max(0, bouts[i][0] - int(0.05 * frequence)):bouts[-1][1] + int(0.12 * frequence)]
                _, juste, entendu = c.controler(mot, texte)
                sons = simple(entendu.split('sons entendus : ')[1])
                faux = voix_conteuse.ecart(attendu, sons) + abs(len(attendu) - len(sons))    # faux ou en trop
                if meilleure is None or (not juste, faux) < meilleure[:2]:
                    meilleure = (not juste, faux, mot, entendu)
            if meilleure and not meilleure[0] and meilleure[1] == 0:
                break
        if meilleure is None:                       # aucune coupe possible : on dit la phrase seule
            return c.dire(texte, fichier_wav)
        anormale, faux, mot, entendu = meilleure
        soundfile.write(fichier_wav, mot, frequence)
        return entendu if anormale or faux > 1 else None
