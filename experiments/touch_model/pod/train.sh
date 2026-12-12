#!/bin/bash
# Fine-tune Force Prompting point-force ControlNet on our touch data. Args = authors train_4_gpu.sh
# except: 1 GPU (no DeepSpeed), our data/paths, max_train_steps, warmup 100, 4 dataloader workers.
# Init: their step-5000 weights copied as step-1-checkpoint.pt -> train.py loads the weights but
# global_step = 0, so optimizer + LR schedule start fresh (no resume of their schedule).
cd /root/hitch/repos/force-prompting
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 HF_HOME=/root/hitch/.cache
/root/venv-train/bin/accelerate launch --num_processes 1 --num_machines 1 --mixed_precision bf16 --dynamo_backend no \
  src/force-prompting/train.py \
  --gradient_checkpointing --csv_path_val "" --image_root_dir_val "" \
  --num_inference_steps 50 --num_validation_videos 4 --validation_steps 1000000000 \
  --video_root_dir /root/hitch/data/train/videos --csv_path /root/hitch/data/train/pokes_all.csv \
  --controlnet_type point_force --num_train_epochs 40 --max_train_steps ${MAX_STEPS:-1500} \
  --tracker_name cogvideox-controlnet --pretrained_model_name_or_path /root/hitch/models/CogVideoX-5b-I2V \
  --enable_tiling --enable_slicing --seed 42 --mixed_precision bf16 --output_dir /root/hitch/ft \
  --height 480 --width 720 --fps 8 --max_num_frames 49 --stride_min 1 --stride_max 3 \
  --controlnet_transformer_num_layers 6 --controlnet_input_channels 3 --downscale_coef 8 \
  --controlnet_weights 1.0 --init_from_transformer --train_batch_size 1 --dataloader_num_workers 4 \
  --checkpointing_steps 250 --gradient_accumulation_steps 2 --learning_rate 1e-5 \
  --lr_scheduler cosine_with_restarts --lr_warmup_steps 100 --lr_num_cycles 1 \
  --optimizer AdamW --adam_beta1 0.9 --adam_beta2 0.95 --max_grad_norm 1.0 --allow_tf32 \
  --pretrained_controlnet_path /root/hitch/ft/step-1-checkpoint.pt
echo "TRAIN exit $?"
