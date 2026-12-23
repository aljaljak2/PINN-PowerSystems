#!/bin/sh
cd ~/local/etf/LosPollosWind
PREP=$(ps -eo pid,args | awk "/lpw.m3_prep/ && !/awk/ {print \$1}" | head -1)
while [ -n "$PREP" ] && kill -0 "$PREP" 2>/dev/null; do sleep 30; done
.venv/bin/python -m lpw.m3 --farm kelmarsh --delta 1 > logs/m3_kel_d1_cos.log 2>&1
.venv/bin/python -m lpw.m3 --farm kelmarsh --delta 6 > logs/m3_kel_d6_cos.log 2>&1
.venv/bin/python -m lpw.m3 --farm kelmarsh --delta 1 --yaw_power m1 > logs/m3_kel_d1_m1.log 2>&1
.venv/bin/python -m lpw.m3 --farm kelmarsh --delta 1 --no_quad --sources persistence,blend --tag d1_noquad > logs/m3_kel_d1_noquad.log 2>&1
.venv/bin/python -m lpw.m3 --farm penmanshiel --delta 1 > logs/m3_pen_d1_cos.log 2>&1
echo done > logs/m3_queue.done
