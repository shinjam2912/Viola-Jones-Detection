"""Viola-Jones face detector written from scratch (Viola and Jones, CVPR 2001).

Modules
-------
features  : normalisation, integral image, rectangle features        (paper Sec. 2)
adaboost  : weak classifier search, AdaBoost, one cascade stage        (paper Sec. 3, 4.1)
cascade   : stacking stages, mining negatives, training the cascade    (paper Sec. 4, 4.1)
data      : train/validation split, face augmentation, random patches
detect    : sliding-window scan over a photo, merging boxes            (paper Sec. 5)
"""

__version__ = "0.1.0"
