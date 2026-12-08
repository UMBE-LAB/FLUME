# FLUME (Fast Localized Urban Microclimate Emulator)

Code for the 3-D urban wind prediction of *Fast localized urban microclimate emulator: wind and temperatures in unseen urban morphologies* (https://arxiv.org/abs/2503.19708).

FLUME predicts the time-averaged wind in an urban area from its buildings. The geometry around every grid cell is described by multi-directional distance features (MDDF) and a signed distance field (SDF). A neural network with Fourier layers and gated MLPs maps local patches of these features to the wind, and the patch predictions are blended into one field for the whole area. The model is trained on the CityFFD-UrbanMicroclimate dataset (https://huggingface.co/datasets/UMBE-LAB/CityFFD-UrbanMicroclimate).

All commands below are run from the repository root. The features are written to `data/features/`, and every trained model and its predictions to `runs/<run-name>/`.

## Installation

An NVIDIA GPU is needed.

```
pip install -r requirements.txt
```

## Code

```
prepare_features.py    computes the SDF and MDDF of every grid cell from the buildings
train.py               trains the model
infer.py               predicts the wind of whole areas and, if the CFD wind is given, reports the error
flume/
  mddf.py              MDDF computed on the GPU
  data.py              reads the data files, assembles the model inputs and cuts the patches
  model.py             neural network with Fourier layers and gated MLPs
  config.py            constants and the training, validation and test areas
```

## Data

The model is trained on the CFD simulations in `data/`. Download them into the repository root with the `hf` command (`pip install huggingface_hub`):

```
hf download UMBE-LAB/CityFFD-UrbanMicroclimate --repo-type dataset --include "data/*" --local-dir .
```

Each file `data/<id>.nc` holds one urban area. It contains `building`, which is 1 inside buildings and 0 elsewhere, and the CFD wind `u`, `w` and `v` in m/s. The file has the axes (z, y, x), each cell is 4 m x 4 m horizontally and 1.5 m vertically, and the inflow blows along +x.

The code works on the grid [Y, Z, X]. Y and X are horizontal, Z is the height, and the inflow blows along +X. Y is the y axis of the files in reverse order, and X is their x axis. Wind arrays have the channels (u, w, v), the velocity components along X, Z and Y, so v is the file's v with the sign changed.

## Usage

### prepare_features.py

Computes the model inputs of every urban area from its buildings.

Input: `building` of `data/<id>.nc`.

Output: `data/features/sdf/<id>.npy` (SDF), `data/features/horizontal_mddf/<id>.npy` (horizontal MDDF), `data/features/vertical_mddf/<id>.npy` (vertical MDDF) and `data/features/settings.json` (the MDDF settings).

```
python prepare_features.py
```

To process only some areas, give their ids, the names of their `.nc` files without the extension, with `--ids`, for example `--ids hkg13 osa01`. The SDF is the signed distance to the nearest building surface. The MDDF describe, for every cell, the distance to the nearest building in many directions, both in the horizontal plane and in the vertical plane along the inflow. These distances are reduced to their mean and their lowest Fourier modes over the directions.

The numbers of directions and of stored Fourier modes are set with `--horizontal-directions`, `--vertical-directions`, `--horizontal-modes` and `--vertical-modes`, and `--direction-k` sets how densely the directions gather around the inflow direction. The model uses the number of modes given in `flume/config.py`, so the files may hold more modes than that. The settings are recorded in `settings.json`. To compute features with other settings, write them to another folder with `--feature-dir`, since one folder holds features of one setting only. The model stores the settings it was trained with, and `infer.py` stops with an error if the features have different settings.

### train.py

Trains the model on cubic patches of the training areas and keeps the epoch with the lowest error on the validation areas. The training, validation and test areas are listed in `flume/config.py`.

Input: the features, and the CFD wind of `data/<id>.nc`.

Output: `runs/<run-name>/best.pt` (model of the best epoch), `last.pt` (model of the last epoch) and `log.txt` (training and validation error of every epoch).

```
python train.py --run-name my_run
```

The inputs of every cell are the MDDF, the SDF, the building mask and the grid coordinates. During training, the script prints its progress after every fifth of an epoch. It stops if `runs/<run-name>/` already holds a run, so use another run name or delete that folder. `python train.py --help` shows the other options, such as the number of epochs.

### infer.py

Predicts the wind of whole urban areas. Each area is covered by overlapping patches whose predictions are blended.

Input: the model `runs/<run-name>/best.pt` and the features. To compute the error, the CFD wind of `data/<id>.nc` is also needed.

Output: `runs/<run-name>/predictions/<id>.npy`, float32 with shape (Y, Z, X, 3), holding the predicted u, w and v in m/s on the grid [Y, Z, X]. If `data/<id>.nc` contains the CFD wind, the script also writes `runs/<run-name>/predictions/<id>.json` with the RMSE and MAE outside buildings, for every variable in m/s and for all variables together in normalized units.

```
python infer.py --run-name my_run
```

Without `--ids`, the test areas listed in `flume/config.py` are predicted, and `python infer.py --help` shows them.

To predict the wind of another urban area, write its buildings to `data/<id>.nc` as one variable `building`, which is 1 inside buildings and 0 elsewhere, with the dimensions (z, y, x), cells of 4 m x 4 m horizontally and 1.5 m vertically starting at the ground, and the inflow along +x. Then run `prepare_features.py` and `infer.py` with `--ids <id>`. The area needs at least 45 cells along every axis, which is the size of one patch.

## Citation

If you find this work useful, please cite:

```bibtex
@misc{qin2026fastlocalizedurbanmicroclimate,
  title={Fast localized urban microclimate emulator: wind and temperatures in unseen urban morphologies},
  author={Shaoxiang Qin and Theodore Potsis and Dongxue Zhan and Xue Liu and Ted Stahopoulos and Liangzhu Leon Wang},
  year={2026},
  eprint={2503.19708},
  archivePrefix={arXiv},
  primaryClass={physics.flu-dyn},
  url={https://arxiv.org/abs/2503.19708},
}
```
## License

This software is available only for noncommercial academic research and teaching by eligible academic users.

Commercial use, paid consulting, commercial product development, and research performed for commercial sponsors are prohibited
under this license.

See [LICENSE](LICENSE) for the complete terms.

## Contact

Liangzhu Leon Wang, Concordia University: leon.wang@concordia.ca

