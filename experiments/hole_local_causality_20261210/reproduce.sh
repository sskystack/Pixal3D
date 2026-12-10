#!/usr/bin/env bash
# Run in the fixed server working directory used by server_run.sh.
set -euo pipefail
bash server_run.sh causal_geometry.py
bash server_run.sh causal_sampler.py \
 att_12_0_5_2_both att_12_0_x5_2_both att_12_0_all_2_both att_12_1-29_all_2_both \
 att_12_0-29_all_2_both att_12_0-29_all_2_far att_11_0-29_all_2_both att_10_0-29_all_2_both \
 att_1_0_all_2_both state11 state9 state6 \
 swap_12_0_5_2_head swap_12_0_5_2_shell att_10-12_0-29_all_2_both att_7-9_0-29_all_2_both \
 att_1-6_0-29_all_2_both att_7-12_0-29_all_2_both att_1-12_0-29_all_2_both \
 att_1_0_5_2_both att_1_0_x5_2_both att_1_0_all_2_far att_1_0_all_2_shell att_1_0_all_2_head \
 att_1_0_10_2_shell att_1_0_8_2_head att_1_0_7+8+10_2_shell \
 num_1_0_all_2_shell mask_1_0_all_2_shell can_1_0_all_2_both can_1_0_x5_2_both
bash server_run.sh check_latents.py
python3 summarize_causal.py
python3 validate.py
# Optional independent decoder extension (not included in the 39 measured arms).
if [[ ${1:-} == --extra-neighbors ]]; then bash server_run.sh neighbor_split.py; fi
