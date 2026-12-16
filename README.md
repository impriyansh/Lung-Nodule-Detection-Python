# Lung Nodule Detection (Python)

Find lung nodules in a chest CT scan with a classic computer vision pipeline, explained one step at a time.

**[Try the live viewer →](https://impriyansh.github.io/Lung-Nodule-Detection-Python/)** Scroll through a real CT scan in your browser and watch each step find the tumour.

![The viewer showing the top pick sitting on the experts' tumour outline](docs/viewer.jpg)

## What it is

A **lung nodule** is a small, roundish lump in the lung. Most are harmless, but some are early lung cancer, so spotting them matters. This project looks for them with classic image steps plus one small trained model, no deep learning:

1. **Find the lungs.** Everything darker than −320 HU is air. Throw away the air outside the body, keep the two biggest pockets left, then smooth and fill them so anything inside the lungs counts too.
2. **Find candidate blobs.** Inside the lungs, keep bright voxels (above −400 HU). On each slice, roll a 5 mm disk around inside them and rub away anything too thin for it to fit, which cuts most blood vessels off. Group what is left into blobs 5 to 80 mm wide.
3. **Measure each blob.** Size, roundness, how much of its box it fills, how bright it is, and how much it hugs the lung wall.
4. **Pick the nodules.** A small random forest, trained on the other scans in the dataset, votes on each blob. Blobs with 25% or more of the votes are picked. (The original k-means way is still there to compare with.)
5. **Check the answer.** Compare with the tumour outline drawn by experts, which the steps above never see.

**Tested on all 63 scans in the dataset**, each judged by a forest that never saw it, the real tumour is our **#1 blob on 35 of 63 scans (56%)** and in the **top 3 on 47 (75%)**, with about 2 picks per scan instead of 19.

![Our top pick (pink) inside the experts' outline (green)](docs/answer.png)

This is a fresh Python rebuild of my older MATLAB project, [Lung-Nodule-Detection](https://github.com/impriyansh/Lung-Nodule-Detection), which used the same first steps and k-means at the end.

## How to run it

You need Python 3.10 or newer.

```bash
git clone https://github.com/impriyansh/Lung-Nodule-Detection-Python.git
cd Lung-Nodule-Detection-Python
pip install -r requirements.txt
```

**The notebook** walks through every step with pictures:

```bash
jupyter notebook notebooks/lung_nodule_walkthrough.ipynb
```

**From your own Python code:**

```python
import nodule_finder as nf

scan = nf.load_scan("data/lung_057.npz")
result = nf.find_nodules(scan)
print(result.summary)        # how many candidates, how many picked, was the tumour found
print(result.nodules.head()) # the picked nodules, best first

# The original k-means way, to compare:
old = nf.find_nodules(scan, method="kmeans")
```

**The tests:**

```bash
pytest
```

**Try another scan.** There are 63 scans to choose from. This downloads just the one you pick (about 35 to 250 MB) and shrinks it:

```bash
python scripts/get_scan.py --list
python scripts/get_scan.py lung_043
```

**Score it on many scans, or retrain the forest.** Download the scans you want into a folder first (all 63 is about 6 GB):

```bash
python scripts/get_scan.py lung_001 --out scans/     # repeat for each scan
python scripts/score.py scans/                     # how often is the tumour our #1 blob?
python scripts/score.py scans/ --method kmeans     # the same for the original way
python scripts/train.py scans/                     # rebuild data/training_blobs.csv
```

**Update the web viewer** with the results for a scan, then open it locally:

```bash
python scripts/export_web.py data/lung_057.npz
python -m http.server --directory web 8000   # then open http://localhost:8000
```

## Where the data comes from

The sample scan is `lung_057` from the lung task of the [Medical Segmentation Decathlon](http://medicaldecathlon.com/) ([Simpson et al., 2019](https://arxiv.org/abs/1902.09063)). Those scans come from The Cancer Imaging Archive and each one has a tumour outline drawn by experts. The dataset is shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), and so is the shrunk copy kept here. See [data/README.md](data/README.md) for exactly what was changed.

Only that one small sample (about 5 MB) lives in this repo, plus `data/training_blobs.csv`: the measurements of every candidate blob from all 63 scans, which the forest learns from. Other scans are downloaded on demand by `scripts/get_scan.py`.

## How good is it?

`scripts/score.py` runs everything on all 63 lung scans in the dataset. With the forest, each scan is judged by a forest trained only on the other 62, so it never sees the answer. "#1 blob" means the real tumour came out on top when all of that scan's blobs are sorted best first.

| | first version (k-means) | new candidate step, still k-means | **this version (forest)** |
|---|---|---|---|
| tumour among the candidates | 49 of 63 | 57 of 63 | **57 of 63** |
| tumour picked as a nodule | 37 of 63 | 37 of 63 | **42 of 63** |
| tumour is the #1 blob | 27 of 63 (43%) | 16 of 63 (25%) | **35 of 63 (56%)** |
| tumour in the top 3 | 39 of 63 (62%) | 32 of 63 (51%) | **47 of 63 (75%)** |
| blobs picked per scan | 18.8 | 16.2 | **2.2** |

A blob only counts as "on the tumour" if at least a quarter of it is inside the experts' outline, or it holds at least half of the tumour, so a long vessel that just brushes past doesn't count. The new candidate step finds 8 more tumours, mostly ones that used to be stuck to vessels or were bigger than 35 mm. On its own that doesn't help k-means, which gets confused by the extra big blobs. The forest is what turns it into better rankings and far fewer wrong picks. (The 25% pick line was chosen by looking at these same results, so treat the "picked" row as a little optimistic.)

What still goes wrong:

- **Faint "ground glass" tumours** are darker than the −400 HU cut-off, so only bits of them become blobs.
- **Tumours pressed against the chest wall or heart** look a lot like the wall itself, so they get a low score.
- The dataset only outlines the main tumour, so a smaller real nodule elsewhere counts as a "wrong" pick here.

Modern systems learn the whole job from thousands of labelled scans with deep learning. This project shows how far careful classic steps plus a small trained model can go.

**This is a learning project, not a medical tool.**

## What's in the repo

```
nodule_finder/     the pipeline, one small file per step
notebooks/         the step-by-step walkthrough with pictures
scripts/           get_scan.py (download a scan), score.py (test on many scans),
                   train.py (forest examples), export_web.py (results for the viewer)
web/               the browser viewer (plain HTML, CSS and JavaScript)
tests/             tests on a pretend chest we draw ourselves, plus the real sample
data/              the sample scan, the forest's training examples, and where they came from
```

Every pull request runs the tests and the notebook, and gets an automatic review from Claude. Each change to `main` puts the viewer online with GitHub Pages.
