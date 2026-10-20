# Configure WANDB_API_KEY in the environment before enabling online W&B logging.
g1_script_path="$(realpath -- "${BASH_SOURCE[0]}")" || exit 1
g1_script_dir="$(dirname -- "${g1_script_path}")"
cd -- "${g1_script_dir}" || exit 1
export PYTHONPATH="${g1_script_dir}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export DIT4DIT_DEEPSPEED_CONFIG="${g1_script_dir}/DiT4DiT/config/deepseeds/ds_config_ga4.yaml"
export DIT4DIT_GRADIENT_ACCUMULATION_STEPS=4

Framework_name=DiT4DiT
base_vlm=/home/ruiyangz/motionwam/trained_models/Cosmos-Predict2.5-2B
freeze_module_list="backbone_interface.extractor.text_encoder,backbone_interface.extractor.vae" # just for fast debug, sota is under fully FT, i.g., freeze_module_list=""
DIT_TYPE="DiT-B"
data_root_dir=/home/ruiyangz/motionwam/data
data_mix=cola_belt


run_root_dir=./ckpts
run_id=dit4dit_cola_belt_8g_bs2_ga4_step12k_ah50_vlm1e-5_ahead1e-4
pretrained_ckpt=/home/ruiyangz/motionwam/trained_models/pretrain/stage2_psi0/final_model/pytorch_model.pt

export WANDB_MODE=offline

output_dir="${run_root_dir}/${run_id}"
mkdir -p "${output_dir}"
# mv this script to the output dir
cp -- "${g1_script_path}" "${output_dir}/"

accelerate launch \
  --config_file DiT4DiT/config/deepseeds/deepspeed_zero2_ga4.yaml \
  --num_processes 8 \
  DiT4DiT/training/train.py \
  --config_yaml ./DiT4DiT/config/real_robot/dit4dit_g1.yaml \
  --framework.name ${Framework_name} \
  --framework.cosmos25.base_model "${base_vlm}" \
  --framework.action_model.action_model_type ${DIT_TYPE} \
  --framework.action_model.action_horizon 50 \
  --framework.action_model.future_action_window_size 49 \
  --datasets.vla_data.data_root_dir "${data_root_dir}" \
  --datasets.vla_data.data_mix ${data_mix} \
  --datasets.vla_data.per_device_batch_size 2 \
  --trainer.freeze_modules ${freeze_module_list} \
  --trainer.pretrained_checkpoint "${pretrained_ckpt}" \
  --trainer.max_train_steps 12000 \
  --trainer.gradient_accumulation_steps 4 \
  --trainer.save_interval 10000 \
  --trainer.logging_frequency 10 \
  --trainer.eval_interval 100 \
  --trainer.learning_rate.base 3e-5 \
  --trainer.learning_rate.backbone_interface 1e-5 \
  --trainer.learning_rate.action_model 1e-4 \
  --run_root_dir "${run_root_dir}" \
  --run_id ${run_id} \
  --wandb_project DiT4DiT_playground \
  --wandb_entity jiazheng \
  --framework.cosmos25.extract_layer 17 \
