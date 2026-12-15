# Data

## `lung_057.npz` — the sample scan

One chest CT scan, `lung_057`, from the lung task of the
[Medical Segmentation Decathlon](http://medicaldecathlon.com/)
(Simpson et al., 2019, ["A large annotated medical image dataset for the development and evaluation of segmentation algorithms"](https://arxiv.org/abs/1902.09063)).
The original lung scans come from The Cancer Imaging Archive and each has a
tumour outline drawn by experts.

The dataset is shared under the
[Creative Commons Attribution-ShareAlike 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
licence, so this shrunk copy is shared under the same licence.

What we changed, using `scripts/get_scan.py`:

- every 2 × 2 block of pixels in a slice became 1 pixel (512 × 512 → 256 × 256), slices kept as they are
- the empty space around the body was cut away
- CT numbers were clipped to −1000 … 1000 HU and rounded to steps of 4 HU
- each slice was turned so the front of the chest is at the top

Inside the file:

| name | what it is |
|---|---|
| `hu` | the CT numbers, shape (slices, rows, columns), int16 |
| `spacing` | size of one voxel in mm: (between slices, row, column) |
| `truth` | the experts' tumour outline, True/False, same shape as `hu` |

## `msd_lung_index.json`

The Decathlon keeps all 63 lung scans in one 8.5 GB file. This index says
where each scan starts inside that file, so `scripts/get_scan.py` can download
just the one you ask for (about 35 to 250 MB).
