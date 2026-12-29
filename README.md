# Viola-Jones-Algorithm

A face detector written from scratch, following Viola and Jones,
*"Rapid Object Detection using a Boosted Cascade of Simple Features"* (CVPR 2001).


Implementation:

1. **Normalisation** of every 19x19 window (mean 0, standard deviation 1)
2. **Integral image**: any rectangle sum in four ways
3. **Rectangle features**: 63,960 two-, three- and four-rectangle features per window
4. **AdaBoost**: picks the best single-feature threshold rule each round and combines them in a weighted vote
5. **Attentional cascade**: stages of increasing size; each stage keeps nearly all faces and
   rejects many non-faces, and each new stage is trained on the non-faces the earlier ones let through
6. **Sliding-window scanner**: tries every position and scale of a photo then merges overlapping hits into boxes

## Results

Two trained cascades are included in `trained_classifiers/`, both with 8 stages.
Using the MIT CBCL test set (236 faces, about 11,800 non-faces)

| | v1 | v2 |
|---|---|---|
| What differs | trained on the original faces | trained on faces plus altered copies (zoom, tilt, blur, lighting); cutoffs chosen on validation data that includes realistic faces |
| Features in total | 61 | 400 |
| Faces detected | 31.4% | 91.1% |
| Non-faces wrongly accepted | 1.22% | 20.4% |
| Average features evaluated per non-face window | 11.0 | 156.6 |

I would say v1 is conservative (few false alarms but misses many faces), v2 is generous in finding a face but also fires on strong white colors in background.

On a test of 10 face photos and 10 face-free photos (settings fixed beforehand) v1 couldnt detect any of the faces, while v2 detected all 10 face photos (not always covering the whole face); tilted
or turned heads were the worst and 13 false boxes on 5 of the 10 face-free photos. NOTE: Twenty photos is only a
rough check, not a benchmark.
Check out the ![results](results/fin_test_10f.png) on these 10 pics containing faces.

## Use the trained cascades on your own photo

**Install**

```bash
git clone https://github.com/shinjam2912/Viola-Jones-Detection.git
cd Viola-Jones-Detection
pip install -r requirements.txt
```
**Run** 

```python
import cv2
from viola_jones.features import make_features
from viola_jones.cascade import load_cascade
from viola_jones.detect import load_gray, detect

feats = make_features(19, 19)                         
cascade = load_cascade("trained_classifiers/cascade_v2.pkl")   # or cascade_v1.pkl

gray = load_gray("put_ur_pic_here.png")                       # grayscale; longer side shrunk to 640 px
faces = detect(gray, cascade, feats, min_neighbors=30) 
print(len(faces), "box(es)")
out = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
for (x1, y1, x2, y2), hits in faces:
    cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
    cv2.putText(out, str(hits), (int(x1), int(y1) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
cv2.imwrite("my_photo_detected.png", out)
```
Number above each box is overlapping detections at the same spot.

**Selecting  `min_neighbors`?**

- `cascade_v1.pkl` finds fewer, rarely false positives comes up. Start with `min_neighbors=10`.
- `cascade_v2.pkl` finds more, false positives are also more. Start with `min_neighbors=30`.
- **Raise** `min_neighbors` to remove false boxes, **lower** it to catch more faces. These starting values were
  chosen from a handful of photos, so treat them as a starting point and adjust per photo.

**Tips**

- Works best on frontal, upright faces with reasonable lighting. Strongly tilted or turned heads, sunglasses and heavy shadows are often missed.
- A face must be at least about 19 pixels wide after the photo is shrunk to 640 px.
- For a slower, more thorough scan: `detect(gray, cascade, feats, min_neighbors=30, step=1, scale=1.1)`.
- The cascades only work with `make_features(19, 19)` exactly as in this repo, because a trained stage refers to features by position in that list.

## Train it yourself

The notebook in `notebooks/` walks through every step with notes, from the integral image to the final tests.
The same code is available as modules in `viola_jones/`:

| Module | Contents |
|---|---|
| `features.py` | normalisation, integral image, rectangle features |
| `adaboost.py` | best weak classifier, AdaBoost, training one stage |
| `cascade.py` | mining negatives, training the cascade, scoring |
| `data.py` | train/validation split, face augmentation, random non-face patches |
| `detect.py` | sliding-window scan and box merging |

**Data (not included in this repo):**

- MIT CBCL Face Database #1: 19x19 grayscale faces and non-faces (2,429 + 4,548 for training, 472 + 23,573 for testing). Please check its terms of use.
- CIFAR-10 images, used as an extra source of non-face windows when later stages run out of non-faces.

Training the cascades is slow. Retraining will not reproduce the saved v1 and v2 exactly, because of random sampling.

## Repository layout

```
notebooks/            full walkthrough with notes
viola_jones/          the detector as Python modules
trained_classifiers/  cascade v1 and v2 (pickled)
results/              figures
tests/                tests on synthetic data (no dataset needed)
requirements.txt
```

Run the tests from the repository folder: `python tests/test_modules.py` and `python tests/test_scan.py`.

## Limitations

- Small cascades (8 stages) trained on about 2,400 faces at 19x19, with a limited pool of non-faces.
- v2 fires on strong textures and edges (foliage, wood grain, paths) because its training non-faces came only from CBCL and CIFAR-10.
- Tilted or turned heads are often missed.
- The `min_neighbors` values were chosen on very few photos.

## References

- P. Viola and M. Jones, "Rapid Object Detection using a Boosted Cascade of Simple Features", CVPR 2001.

## License

MIT, see `LICENSE`.
