# Does TGP just learn its judge's labels?

**Status:** planned on 25 December 2026 and pushed before any run. It runs once, on Hashir's laptop. **Nobody else needs to run it.**

## The idea

TGP never trains on the judge's images directly. It only uses them to decide which training pairs get more weight. But favouring the pairs that
help the judge may amount to training on the judge in disguise. In a small pilot (a linear model on preference data, 3 seeds), TGP ended up
within 0.7 points of a model trained only on the judge.

## The test

Put wrong labels **only on the judge's examples**: 0%, 20% and 40%. The examples flipped at 20% are also flipped at 40%.

**Prediction:** TGP gets worse as the judge's labels get worse, and tracks the method that trains on the judge openly. Random weights don't change.
If TGP does not follow the judge's labels, the idea is wrong, and we report that.

| | PACS | Reddit preferences (SHP) |
|---|---|---|
| Model | frozen ResNet-18 features, lambda 1, corrected flags | linear reward model on frozen language-model features |
| Uses the judge | `tgp`; `judge_ce` = plain training + cross-entropy on the same judge images | `tgp`; `judge_only` = trained only on the judge pairs |
| Does not use the judge | `random` weights | `random` weights, `all`, `uniform` (plain training on the same pairs as TGP) |
| Training labels | clean | clean, and again 40% flipped |
| Seeds and targets | seeds 10-14, 4 targets: 140 runs | seeds 0-4, 6 targets |
| Learning rate | as in all frozen PACS runs | tuned per method on source validation; the grid is extended if the best rate is at its edge |

Every PACS run also logs its loss on the full reserved judge set, with the given labels and with the true ones.

**Fixed in advance:** the flip levels, methods, seeds and comparisons (`COMPARE` in `scripts/run_judge_labels.py`, `summary` in
`headroom/judge_labels.py`). We report every row, and nobody adds seeds or changes settings after seeing results.

## Commands

```bash
python scripts/run_judge_labels.py              # PACS; needs the original data/pacs_resnet18_feats.pt
python scripts/run_judge_labels.py --summary

python -m headroom.data shp                     # Reddit: download and prepare the pairs
python -m headroom.features shp                 # language-model features (also needs: pip install transformers)
python -m headroom.features shp --assemble
python -m headroom.judge_labels shp
python -m headroom.judge_labels shp --summary
```

Tests: `python -m pytest tests headroom/tests -q`
