# Graph-pcc

Point cloud compression experiments based on [D-PCC](https://github.com/yunhe20/D-PCC), with graph-based sampling and feature extraction. This repository is a modified experimental implementation; it is not the official D-PCC implementation. Please compare the configuration, dataset preparation and evaluation protocol before comparing results with a paper.

## Environment

The existing experiments used Python 3.10, PyTorch 2.1.0 with CUDA 12.1, NumPy 1.26.0, PyTorch Geometric 2.4.0, torch-cluster 1.6.3, torch-scatter 2.1.2, CompressAI 1.2.4, and Open3D 0.17.0. Install a PyTorch build and PyG extensions matching your CUDA toolkit and GPU, then install the remaining packages from `requirements.txt`. A compatible CUDA toolkit with `nvcc`, C++ compiler, and Ninja are required for building the extensions. These versions describe the environment used for the existing experiments, not a guarantee for all systems.

Build the CUDA extensions from their respective directories:

```bash
cd models/Chamfer3D
python setup.py build
cd ../pointops
python setup.py build_ext --inplace
cd ../..
```

Set `TORCH_CUDA_ARCH_LIST` to the target GPU architecture when required (for example, `8.0` for an A100). The original Chamfer wrapper is used here; if its binary does not support the GPU, kernel errors may be printed without stopping execution and the reported losses may be invalid. Check the build and verify the forward and backward results on the target hardware before training.

## Data

Datasets and pretrained weights are not included. Download datasets separately, following their terms of use. The default prepared-file paths are specified in `args/shapenet_args.py` and `args/semantickitti_args.py`; data preprocessing may be configured with:

```bash
python prepare_shapenet.py --data_root /path/to/ShapeNetCore.v1 --manifold_dir /path/to/Manifold/build
python prepare_semantickitti_seg.py --data_root /path/to/sequences
python prepare_mvub.py --data_root /path/to/mvub
```

ShapeNet preparation also requires the [Manifold](https://github.com/hjwdzh/Manifold) executable. Preparation scripts write the generated data under `data/`. Alternatively, specify the paths to already-prepared pickle files using the corresponding arguments in the configuration files. Only load pickle data from trusted sources.

## Training

```bash
python train.py --dataset shapenet --epochs 20 --bpp_lambda 1e-2 --max_train_steps 3000
```

Checkpoints are written to `output/<experiment time>/ckpt/`. The ShapeNet default limits each epoch to 3000 batches; `--max_train_steps` can change this limit. Other model and dataset options are defined in `args/` and exposed through `train.py --help`. Record the complete training arguments printed at startup: checkpoints contain model weights but do not store the training configuration.

## Evaluation

```bash
python test.py --dataset shapenet --model_path /path/to/ckpt-best.pth
```

Supply `--test_data_path` if the prepared test data is elsewhere, and match model parameters to those used during training. The output includes patch averages. The reported BPP counts compressed payload and excludes point-cloud metadata; PSNR aggregation excludes infinite patch values. These metrics and their aggregation are not automatically equivalent to those used in other implementations or papers. CUDA timing is not synchronized, so the displayed encode/decode times should not be treated as a rigorous benchmark.

`metrics/pc_error.py` is an optional wrapper around the external `pc_error_d` program, which is not bundled; the normal test command uses the repository's Python metrics instead.

## Acknowledgments

This project uses code based on [D-PCC](https://github.com/yunhe20/D-PCC) and incorporates components from [PU-GCN](https://github.com/guochengqian/PU-GCN). D-PCC acknowledges [DEPOCO](https://github.com/PRBonn/deep-point-map-compression), [PAConv](https://github.com/CVMI-Lab/PAConv), [Point Transformer](https://github.com/qq456cvb/Point-Transformers), and [MCCNN](https://github.com/viscom-ulm/MCCNN). Check the applicable licenses and attribution requirements for all incorporated components before distribution.

D-PCC: Yun He et al., “Density-preserving Deep Point Cloud Compression,” CVPR 2022.
