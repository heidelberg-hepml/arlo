<div align="center">
    
## Accurate surrogate amplitudes with calibrated uncertainties

<p align="center">
<a href="https://arxiv.org/abs/2412.12069"><img alt="Arxiv" src="https://img.shields.io/badge/arXiv-2412.12069-b31b1b.svg"></a>
<a href="https://github.com/psf/black"><img alt="Code style: black" src="https://img.shields.io/badge/Code%20Style-Black-black.svg?labelColor=gray"></a>
<a href="https://pytorch.org"><img alt="pytorch" src="https://img.shields.io/badge/PyTorch_2.0+-ee4c2c?logo=pytorch&logoColor=white"></a>
</p>

</div>

This is the original repository for the **Accurate surrogate amplitudes with calibrated uncertainties** (2412.12069) paper.

## Getting Started

Install dependencies:
```sh
pip install -r requirements.txt
```

Example config files for Bayesian Neural Networks, Repulsive Ensembles and Kolmogorov-Arnold Networks are located in `configs`

Run an experiment:

```sh
python src/main.py --config configs/params.yaml
```
The arguments that can be passed to `main.py` are listed here:
| Arguments| Description                                 | Type    | Default |
|-----------------------|---------------------------------------------|---------|---------|
| param_file            | yaml parameters file                        | str     | —       |
| -c, --use_cuda        | use CUDA                                    | flag    | False   |
| -p, --plot            | generate plots from a trained network       | flag    | False   |
| -d, --model_dir       | directory of existing model                 | str     | None    |
| -ep, --epoch          | epoch to load                               | str     | ''      |
| -r, --predict         | run prediction, otherwise load saved predictions                              | flag    | False   |
| --which_cuda          | CUDA device index  | int | 0 


Citation
If you use this code, please cite the corresponding paper:

```
@article{Bahl:2024gyt,
    author = "Bahl, Henning and Elmer, Nina and Favaro, Luigi and Hau{\ss}mann, Manuel and Plehn, Tilman and Winterhalder, Ramon",
    title = "{Accurate Surrogate Amplitudes with Calibrated Uncertainties}",
    eprint = "2412.12069",
    archivePrefix = "arXiv",
    primaryClass = "hep-ph",
    month = "12",
    year = "2024"
}

```
