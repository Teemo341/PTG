# PTG: PosTerior Generalization (PR2026)

Official PyTorch implementation of [Bayesian Domain Invariant Learning via Posterior Generalization of Parameter Distributions](open access after publication)

Shiyu Shen, Bin Pan, Zhenwei Shi.

[paper](open access after publication)

![Flowchart](./assets/flowchart.png)

## Preparation

### Dependencies

```sh
conda env create -f environment.yaml
conda activate ptg
```

### Datasets

```sh
bash ./shells/download.sh
```

### Environments

Environment details used for the main experiments.

```yml
Environment:
    Python: 3.7.15
    PyTorch: 1.13.0
    Torchvision: 0.14.0
    CUDA: 11.6
    CUDNN: 8302
    NumPy: 1.21.5
    PIL: 9.2.0
```

## How to Run

**Note**: please first refer to [DomainBed](https://github.com/facebookresearch/DomainBed) for the basic knowledge of training, cleaning and evaluation. Our code is heavily based on DomainBed.

### Training by manual hyperparameters

#### Train PTG with only ImageNet pretrained initialization

1. Change `Line 13 --dataset` in `./shells/train.sh` to select the dataset.
    Change `Line 14 --algorithm` in `./shells/train.sh` to `PTG_without_prior`, and run the script to train PTG without prior.

    ```bash
    bash ./shells/train.sh
    ```

#### Train PTG with DG pretrained initialization

1. First train the prior model, change `Line 14 --algorithms` in `./shells/train.sh` to the target algorithm and run the script. **Make sure** that the specific hyperparameters are set according to the original paper, or skip this step and use the auto-searched hyperparameters introduced latter in the sweep step.

    ```bash
    bash ./shells/train.sh
    ```

2. After training, find the best checkpoint of the prior model and change `Line 12 --input_dir` in `./shells/transfer_priors.sh` to the path of the checkpoint, then run the script prepare the prior.

    ```bash
    bash ./shells/transfer_priors.sh
    ```

3. Finally, change `Line 14 --algorithm` in `./shells/train.sh` to `ptg`, and run the script to train PTG with initialization.

    ```bash
    bash ./shells/train.sh
    ```

### Hyperparameter sweep

#### Sweep PTG with only ImageNet pretrained initialization

1. Change `Line 18 --datasets` in `./shells/sweep.sh` to select the datasets, allow sweep multi datasets separated by space in the same time.
   Change `Line 17 --algorithms` in `./shells/sweep.sh` to `PTG_without_prior`, and run the script to sweep hyperparameters for PTG without prior, allow sweep multi algorithms separated by space in the same time.

    ```bash
    bash ./shells/sweep.sh
    ```

#### Sweep PTG with DG pretrained initialization

1. First sweep the prior model, change `Line 17 --algorithms` in `./shells/sweep.sh` to the target algorithm and run the script.

    ```bash
    bash ./shells/sweep.sh
    ```

2. After sweeping, run `./shells/list_top_hparams.sh` to find the checkpoint selected by DomainBed. Change `Line 13 --algorithm` and `Line 14 --dataset` to the target algorithm and dataset, then run the script to prepare the prior.

    ```bash
    bash ./shells/transfer_priors.sh
    ```
    **Note**: this script only organizes the checkpoints by dataset. If you want to change prior or backbone, you should rerun the script after changing the corresponding lines. The newer checkpoint of a specific dataset will overwrite the older one, so make sure to change the lines before running the sweep script.

3. Finally, change `Line 17 --algorithms` in `./shells/sweep.sh` to `ptg`, and run the script to sweep hyperparameters for PTG with initialization.

    ```bash
    bash ./shells/sweep.sh
    ```

### Collect results, must run after sweep

Just run the script to collect the results of all algorithms and datasets. The results will be saved in `./results/`, including both txt and a latex table file.

```bash
bash ./shells/collect_results.sh
```

### Visualization

1. Similar to the training step, run the following script. This training script will save the domain specific checkpoints and the aggregate checkpoint, which will be used for visualization.

    ```bash
    bash ./shells/train_visualization.sh
    ```

2. After training, run the following script to visualize the results. The visualization results will be saved in `./visualization/pic/`.

    ```bash
    bash ./shells/draw_hotmaps.sh
    ```

## License

This project is released under the MIT license, included [here](./LICENSE).

This project include some code from [facebookresearch/DomainBed](https://github.com/facebookresearch/DomainBed) (MIT license).