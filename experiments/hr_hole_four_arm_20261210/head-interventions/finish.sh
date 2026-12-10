#!/bin/bash
set -euo pipefail
cd ~/pixal-hr-hole-fourarm-1210/head-interventions
bash run_gpu4.sh decode_saved.py att_7_0-29_all_2_head att_8_0-29_all_2_head att_9_0-29_all_2_head att_7-9_0-29_all_2_head att_7-9_0_all_2_head att_7-9_1-29_all_2_head att_7-9_0-29_all_2_far 2>&1 | tee finish.log
