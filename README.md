# Lung Nodule Detection (Python)

Find lung nodules in a chest CT scan with a classic computer vision pipeline, explained one step at a time.

**[Try the live viewer →](https://impriyansh.github.io/Lung-Nodule-Detection-Python/)** Scroll through a real CT scan in your browser and watch each step find the tumour.

![The viewer showing the top pick sitting on the experts' tumour outline](docs/viewer.jpg)

## What it is

A **lung nodule** is a small, roundish lump in the lung. Most are harmless, but some are early lung cancer, so spotting them matters. This project looks for them the "old school" way, with hand-made rules and k-means, no deep learning:

1. **Find the lungs.** Everything darker than −320 HU is air. Throw away the air outside the body, keep the two biggest pockets left, then smooth and fill them so anything inside the lungs counts too.
2. **Find candidate blobs.** Inside the lungs, keep bright voxels (above −400 HU), rub away thin vessel lines, and group what is left into blobs 5 to 35 mm wide.
3. **Measure each blob.** Size, roundness, how much of its box it fills, and how bright it is.
4. **Pick the nodules.** K-means splits the blobs into two groups. The rounder, bigger group is called the nodule group, and a simple score sorts them best first.
5. **Check the answer.** Compare with the tumour outline drawn by experts, which the steps above never see.

On the sample scan, the real tumour comes out as the **number one pick out of 30 candidates**.

![Our top pick (pink) inside the experts' outline (green)](docs/answer.png)

This is a fresh Python rebuild of my older MATLAB project, [Lung-Nodule-Detection](https://github.com/impriyansh/Lung-Nodule-Detection), which followed the same steps.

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

**Update the web viewer** with the results for a scan, then open it locally:

```bash
python scripts/export_web.py data/lung_057.npz
python -m http.server --directory web 8000   # then open http://localhost:8000
```

## Where the data comes from

The sample scan is `lung_057` from the lung task of the [Medical Segmentation Decathlon](http://medicaldecathlon.com/) ([Simpson et al., 2019](https://arxiv.org/abs/1902.09063)). Those scans come from The Cancer Imaging Archive and each one has a tumour outline drawn by experts. The dataset is shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), and so is the shrunk copy kept here. See [data/README.md](data/README.md) for exactly what was changed.

Only that one small sample (about 5 MB) lives in this repo. Other scans are downloaded on demand by `scripts/get_scan.py`.

## How good is it?

I tried it on four scans from the dataset:

| scan | tumour found? | why |
|---|---|---|
| lung_057 | yes, rank #1 of 30 | solid, roundish tumour in open lung |
| lung_043 | yes, rank #1 of 22 | same |
| lung_042 | no | a faint "ground glass" tumour, darker than the −400 HU cut-off |
| lung_078 | no | the tumour touches big vessels, so it joins into one blob over 35 mm |

So it does well on clear cases and misses the hard ones, which is what you would expect from hand-made rules. It also picks some vessel bits as nodules (13 picks on the sample scan). Modern systems learn from thousands of labelled scans with deep learning instead.

**This is a learning project, not a medical tool.**

## What's in the repo

```
nodule_finder/     the pipeline, one small file per step
notebooks/         the step-by-step walkthrough with pictures
scripts/           get_scan.py (download a scan), export_web.py (results for the viewer)
web/               the browser viewer (plain HTML, CSS and JavaScript)
tests/             tests on a pretend chest we draw ourselves, plus the real sample
data/              the sample scan and where it came from
```

Every pull request runs the tests and the notebook, and gets an automatic review from Claude. Each change to `main` puts the viewer online with GitHub Pages.
