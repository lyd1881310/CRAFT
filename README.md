# Cross City Traffic Flow Generation via Retrieval Augmented Diffusion Model
<img src="assets/framework.png" alt="The framework of CRAFT" width="900">

This repository is the official implementation of the paper: 
*Cross City Traffic Flow Generation via Retrieval Augmented Diffusion Model*

### Requirements
To run the code, you need to create a Python environment and 
install all dependencies with the following command (for Linux):
```angular2html
conda create -n craft python=3.9
conda activate craft
pip install -r requirements.txt
```

### Datasets
You can download the processed datasets from 
[Google Drive](https://drive.google.com/file/d/1fke5wGfDo9PBRaeNp_Cj_bFoETcG1vxM/view?usp=drive_link)
and put them into `./cleared_data` directory.

### Training, generation and evaluation
We used datasets from four cities, including Chicago (chi), Washington, D.C. (dc), Toronto (toronto) and New York City (ny).
You can specify the source and target cities using the commands below, and complete the entire pipeline of training, generation, and testing.
```angular2html
python main.py --exp_id 0 --src_cities dc toronto ny --trg_cities chi --seq_length 24 --device cuda:0
```

### Acknowledgement
Some modules in this repository use the following excellent open-source code projects, 
and we would like to express our heartfelt gratitude here.
+ [denoising-diffusion-pytorch](https://github.com/lucidrains/denoising-diffusion-pytorch)
+ [graph-transformer-pytorch](https://github.com/lucidrains/graph-transformer-pytorch?tab=readme-ov-file)
