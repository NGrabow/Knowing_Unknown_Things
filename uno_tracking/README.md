# UNO anomaly tracking

Turns per-frame UNO anomaly score maps into tracked, per-pixel instance IDs
over time. Given the raw anomaly score maps as,
the pipeline for each frame is:

```
raw UNO anomaly score map
  -> 8-connected components of score >= low_threshold
  -> keep components whose peak score >= strong_threshold
  -> Kalman-filtered box prediction + one-to-one box-IoU association
     across frames (SORT-style tracker)
  -> per-pixel mask with a persistent track ID
  -> [optional, non-causal] drop tracks shorter than min_track_length
     frames (with gaps <= max_gap), applied after tracking is complete
```

All thresholds/tracker parameters are frozen in `baseline/config.py`
(override with `--config` for one-off variants).

## Running

Needs numpy, scipy, matplotlib, PyYAML, Pillow.

```bash
python run_predict.py --knut-dir <dataset-root> --score-maps-dir <anomaly-maps-dir> \
    --split val --preds-root <output-dir>
```

writes per-frame track-ID masks (`.npy`, in `tracking_uno/clip_ood_<N>/`) and per-instance metadata
(`metadata.csv`) to `<output-dir>`. 


## Licence and origin

The code in this folder is released under the [MIT License](LICENSE). The UNO anomaly score maps are produced with the authors' code, [Open-set-M2F](https://github.com/matejgrcic/Open-set-M2F), which is not part of this folder.
