# OoD baseline tracking
The code is adapted from [OOD-Tracking](https://github.com/kmaag/OOD-Tracking)

For LiDAR and images seperate files are used. 

## Repository structure

```
lidar_tracking.py           # Main script for running tracking on LiDAR data
lidar_tracking_utils.py     # Tracking for LiDAR is computed
run_tracking.py             # Main script for running tracking on Image data
tracking_utils.py           # Tracking for Images is computed
```

## How to run

For LiDAR data `lidar_tracking.py` is the main script. Pathes has to be changed.
For Image data `run_tracking.py` is the main script. Pathes has to be changed. 

**Example**:
```bash
python lidar_tracking.py
```


## Licence and origin

The code in this folder is released under the [MIT License](LICENSE). It is adapted from [OOD-Tracking](https://github.com/kmaag/OOD-Tracking) (MIT).
