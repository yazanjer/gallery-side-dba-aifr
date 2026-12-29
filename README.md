# gallery-side-dba-aifr

Code and results of the article *Gallery-Side Database Augmentation Outperforms Retraining for Age-Invariant Face Recognition: A Controlled Comparison with LoRA, Partial and Full Fine-Tuning*.

The study compares database-side feature augmentation of the gallery with LoRA, partial and full fine-tuning on frozen ArcFace backbones.

## Contents

| Path | Content |
|---|---|
| `src/` | adapters, training, evaluation, re-ranking and pool-adaptation scripts |
| `harness/` | alignment, embedding and scoring code of the companion frozen-backbone study, which this study reuses |
| `docs/RESULTS.md` | trace of the reported values |
| `results/` | aggregated result tables; no face images or per-image files |

## Installation

```
pip install -r requirements.txt
```

## Data

No dataset is redistributed here. Obtain the data from the owners, under their own terms:

- CACD and CACD-VS (https://bcsiriuschen.github.io/CARC/)
- FG-NET, AgeDB, B3FD and LAG, obtained from their owners under their research-use terms

## Use

```
export HARNESS=harness AIFR_WORK=/work
python harness/pilot/p0_embed.py      # alignment and frozen embeddings
python src/prep.py align
python src/train.py --bb ir50 --method lora --loss id+age+pres --seed 0
python src/evaluate.py
```

Data paths are set to `/work` in the scripts. The list of CACD file names used by `p0_embed.py` (`harness/pilot/meta/cacd_image.list`) is not included because the file names contain the names of the persons shown; it can be rebuilt from the CACD release.

## Archive

Trained adapters and weights will be placed on Zenodo under the reserved DOI 10.5281/zenodo.25330803. The record is restricted until the article is published.

## Notes on provenance

This is a cleaned release of the development repository. Commit and branch identifiers in the documents and result files (for example `r/<run>`) refer to that repository, and the dates of any pre-registered plan rest on its history. Working notes, job-control scripts and upload scripts were removed, and result uploads were replaced by local storage. The methods and the reported results were not changed.

## Licence

The code is released under the MIT licence (see `LICENSE`). Datasets and third-party pretrained models keep their own licences.
