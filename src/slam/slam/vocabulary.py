"""
Vocabulaire de mots visuels ORB (equivalent simplifie de DBoW2, utilise par ORB-SLAM3 pour la
reconnaissance de lieux) : k-moyennes binaires hierarchiques (2 niveaux, distance de Hamming, centres par
vote majoritaire des bits), poids TF-IDF, score L1 normalise s(a, b) = 1 - |a - b|_1 / 2  (dans [0, 1]).

Entrainement : ros2 run slam train_vocabulary --bag <bag> [--out config/orb_vocabulary.npz]
"""
import argparse

import numpy as np


def _bits(desc):
    return np.unpackbits(np.asarray(desc, np.uint8), axis=1).astype(np.float32)


def _hamming(a_bits, b_bits):
    """Distances de Hamming entre deux ensembles de descripteurs deja "depliques" en bits."""
    return a_bits.sum(1)[:, None] + b_bits.sum(1)[None, :] - 2.0 * (a_bits @ b_bits.T)


def _kmajority(bits, k, iters, rng):
    n = len(bits)
    if n <= k:
        return bits.copy()
    C = bits[rng.choice(n, k, replace=False)].copy()
    for _ in range(iters):
        a = np.argmin(_hamming(bits, C), axis=1)
        for j in range(k):
            m = a == j
            if m.any():
                C[j] = (bits[m].mean(0) > 0.5).astype(np.float32)
            else:
                C[j] = bits[rng.integers(n)]
    return C


class Vocabulary:

    def __init__(self, c1, c2, idf):
        self.c1 = c1                       # (K1, 256) bits
        self.c2 = c2                       # (K1, K2, 256) bits
        self.idf = idf                     # (K1*K2,)
        self.k1, self.k2 = c2.shape[0], c2.shape[1]

    @property
    def size(self):
        return self.k1 * self.k2

    # ------------------------------------------------------------------ apprentissage
    @classmethod
    def train(cls, descriptors_per_image, k1=32, k2=32, iters=8, seed=0, max_desc=250000):
        rng = np.random.default_rng(seed)
        D = np.vstack(descriptors_per_image)
        if len(D) > max_desc:
            D = D[rng.choice(len(D), max_desc, replace=False)]
        bits = _bits(D)
        c1 = _kmajority(bits, k1, iters, rng)
        a = np.argmin(_hamming(bits, c1), axis=1)
        c2 = np.zeros((k1, k2, 256), np.float32)
        for j in range(k1):
            sub = bits[a == j]
            if len(sub) == 0:
                sub = c1[j:j + 1]
            cj = _kmajority(sub, k2, iters, rng)
            c2[j, :len(cj)] = cj
            c2[j, len(cj):] = cj[-1]
        voc = cls(c1, c2, np.ones(k1 * k2))
        # IDF : log(N images / N images contenant le mot)
        n_img = len(descriptors_per_image)
        df = np.zeros(voc.size)
        for d in descriptors_per_image:
            if len(d):
                df[np.unique(voc.words(d))] += 1
        voc.idf = np.log(n_img / np.maximum(df, 1.0))
        return voc

    def save(self, path):
        np.savez_compressed(path, c1=np.packbits(self.c1.astype(np.uint8), axis=1),
                            c2=np.packbits(self.c2.astype(np.uint8), axis=2), idf=self.idf)

    @classmethod
    def load(cls, path):
        z = np.load(path)
        return cls(np.unpackbits(z['c1'], axis=1).astype(np.float32),
                   np.unpackbits(z['c2'], axis=2).astype(np.float32), z['idf'])

    # ------------------------------------------------------------------ utilisation
    def words(self, desc):
        if len(desc) == 0:
            return np.zeros(0, np.int64)
        bits = _bits(desc)
        a = np.argmin(_hamming(bits, self.c1), axis=1)
        w = np.zeros(len(desc), np.int64)
        for j in np.unique(a):
            m = a == j
            w[m] = j * self.k2 + np.argmin(_hamming(bits[m], self.c2[j]), axis=1)
        return w

    def bow(self, desc):
        """-> (mots de chaque descripteur, vecteur TF-IDF normalise L1 {mot: poids})."""
        w = self.words(desc)
        if len(w) == 0:
            return w, {}
        u, c = np.unique(w, return_counts=True)
        v = c / len(w) * self.idf[u]
        s = v.sum()
        if s <= 0:
            return w, {}
        return w, dict(zip(u.tolist(), (v / s).tolist()))

    @staticmethod
    def score(a, b):
        """Score L1 de DBoW2 pour des vecteurs normalises : somme des minimums des mots communs."""
        if len(a) > len(b):
            a, b = b, a
        return float(sum(min(x, b[k]) for k, x in a.items() if k in b))


# ---------------------------------------------------------------------- outil d'entrainement
def main(args=None):
    import os

    import cv2

    from slam.keyframe import SlamParams, extract_orb, orb_extractor

    ap = argparse.ArgumentParser(description='Entraine le vocabulaire ORB (sac de mots) sur les images d\'un bag')
    ap.add_argument('--bag', required=True)
    ap.add_argument('--topic', default='/suv/stereo/left/image_raw')
    ap.add_argument('--every', type=int, default=8, help='1 image sur N')
    ap.add_argument('--out', default=os.path.join(os.path.dirname(__file__), '..', 'config', 'orb_vocabulary.npz'))
    a = ap.parse_args(args)
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import Image
    p = SlamParams()
    orb = orb_extractor(p)
    r = rosbag2_py.SequentialReader()
    storage = 'mcap' if a.bag.endswith('.mcap') else 'sqlite3'
    r.open(rosbag2_py.StorageOptions(uri=a.bag, storage_id=storage), rosbag2_py.ConverterOptions('cdr', 'cdr'))
    r.set_filter(rosbag2_py.StorageFilter(topics=[a.topic]))
    descs, k = [], 0
    while r.has_next():
        _, data, _ = r.read_next()
        k += 1
        if k % a.every:
            continue
        m = deserialize_message(data, Image)
        img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, -1)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.shape[2] == 3 else img[:, :, 0]
        descs.append(extract_orb(gray, orb, p)[1])
    print(f'{len(descs)} images, {sum(len(d) for d in descs)} descripteurs ; apprentissage...')
    voc = Vocabulary.train(descs)
    voc.save(a.out)
    print(f'vocabulaire de {voc.size} mots -> {os.path.abspath(a.out)}')


if __name__ == '__main__':
    main()
