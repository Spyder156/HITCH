#!/bin/bash
cd /root/hitch/code
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
FP_SRC=/root/hitch/repos/force-prompting/src/force-prompting FP_BASE=/root/hitch/models/CogVideoX-5b-I2V \
FP_CKPT=/root/hitch/models/force-prompting/step-5000-checkpoint-point-force.pt FP_OFFLOAD=0 \
  /root/venv-fp/bin/python fp_runner.py /root/hitch/run/jobs_pod.json > /root/hitch/logs/fp.log 2>&1
echo "FP exit $?" >> /root/hitch/logs/run_all.log
/root/venv-km/bin/python km_runner.py /root/hitch/run/km_jobs_pod.json > /root/hitch/logs/km.log 2>&1
echo "KM exit $?" >> /root/hitch/logs/run_all.log
