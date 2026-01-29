# TEB

```sh
conda create -n exdm python=3.8
conda activate exdm
pip install -r requirements.txt
pip install torch==1.8.0+cu111 torchvision==0.9.0+cu111 -f https://download.pytorch.org/whl/torch_stable.html


python pretrain.py domain=maze task=maze_square_tree configs/agent=tea seed=1 device=cuda:1 
```