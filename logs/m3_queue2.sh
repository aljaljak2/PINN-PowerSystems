#!/bin/sh
cd ~/local/etf/LosPollosWind
while [ ! -f logs/m3_queue.done ]; do sleep 30; done
while ps -eo args | grep -q "^.venv/bin/python -m lpw.m3 --farm penmanshiel --delta"; do sleep 30; done
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python -m lpw.m3 --farm kelmarsh --delta 6 > logs/m3_kel_d6_cos.log 2>&1
echo done > logs/m3_queue2.done
