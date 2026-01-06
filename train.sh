export CUDA_VISIBLE_DEVICES=4,5,6,7
export XDG_CACHE_HOME=/storages/hld_data/
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 python scripts/train.py pi05_libero_plus --exp-name=pi05_libero_plus_object --overwrite