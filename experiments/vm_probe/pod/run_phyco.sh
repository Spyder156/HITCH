#!/bin/bash
# waits for: FP+KM run finished (GPU free) and PhyCo env ready; then runs PhyCo with the authors flags
until grep -q "KM exit" /root/hitch/logs/run_all.log 2>/dev/null; do sleep 60; done
until grep -q "PHYCO_ENV_OK" /root/hitch/logs/setup_phyco.log 2>/dev/null; do
  if ! pgrep -f setup_phyco.sh >/dev/null; then echo "setup_phyco failed"; exit 1; fi; sleep 60; done
cd /root/hitch/repos/phyco
source .venv/bin/activate
export PYTHONPATH=$(pwd)
COMMON="--dit_path checkpoints/phyco/phyco.pt \
  --controlnet_branch_names controlnet_1,controlnet_2,controlnet_3 \
  --active_controlnets controlnet_1,controlnet_2,controlnet_3 \
  --dynamic_controlnet --pipeline_config controlnet_multi_24fps_57frames \
  --conditioning_type image_blob --blob_type circle --resolution 480 --fps 24 \
  --physprop_type friction_bounciness_deformable_force_move_dir --num_splits 1 --split_index 0"
date -Is; echo "PHYCO main start"
bash scripts/launch/run_physprop_kubric_mpgu.sh --batch_input_json /root/hitch/run/phyco_in/phyco_batch_pod.json \
  --post_dit_subfolder probe --seeds 42,7 --controlnet_branch_scales 1.0,1.0,1.0 $COMMON
echo "PHYCO main exit $?"
bash scripts/launch/run_physprop_kubric_mpgu.sh --batch_input_json /root/hitch/run/phyco_in/phyco_batch_ctl_pod.json \
  --post_dit_subfolder probe_noforce --seeds 42 --controlnet_branch_scales 0.0,0.0,0.0 $COMMON
echo "PHYCO ctl exit $?"; date -Is
