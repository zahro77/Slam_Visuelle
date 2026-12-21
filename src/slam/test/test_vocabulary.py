"""Vocabulaire binaire (sac de mots) : meme image >> images differentes ; aller-retour fichier."""
import numpy as np

from slam.vocabulary import Vocabulary


def _images(seed=0, n=6, per=300):
    rng = np.random.default_rng(seed)
    base = [rng.integers(0, 256, (per, 32), np.uint8) for _ in range(n)]
    return base, rng


def test_vocabulary_scores_and_roundtrip(tmp_path):
    imgs, rng = _images()
    voc = Vocabulary.train(imgs, k1=8, k2=8, iters=4)
    # meme lieu revu : descripteurs avec quelques bits inverses
    noisy = imgs[0].copy()
    flip = rng.integers(0, 8, noisy.shape, np.uint8) == 0
    noisy ^= (flip * rng.integers(1, 256, noisy.shape)).astype(np.uint8) & 1
    _, b0 = voc.bow(imgs[0])
    _, bn = voc.bow(noisy)
    _, b3 = voc.bow(imgs[3])
    assert voc.score(b0, bn) > 2 * voc.score(b0, b3)
    path = str(tmp_path / 'v.npz')
    voc.save(path)
    v2 = Vocabulary.load(path)
    assert np.array_equal(v2.words(imgs[1]), voc.words(imgs[1]))
