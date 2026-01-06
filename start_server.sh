export CUDA_VISIBLE_DEVICES=6,7
source .venv/bin/activate
python scripts/serve_policy.py --env LIBERO