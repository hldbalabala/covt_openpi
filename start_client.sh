export CUDA_VISIBLE_DEVICES=2,3
source examples/libero/.venv/bin/activate
export PYTHONPATH=$PYTHONPATH:$PWD/third_party/LIBERO-plus
# Increase multiprocessing handshake timeout to prevent TimeoutError
# Default is 20 seconds, increase to 120 seconds for slow worker initialization
export MP_TIMEOUT=120
python examples/libero/main.py #--args.no-replay-mode --args.no-get-each-seg