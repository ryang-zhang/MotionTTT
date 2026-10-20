# Configure WANDB_API_KEY in the environment before enabling online W&B logging.
export PYTHONPATH=/data/nas_ray/home/jia.zheng/cus_DiT4DiT/


Framework_name=DiT4DiT
base_vlm=/data/nas_ray/project/rx/model/Cosmos-Predict2.5-2B
freeze_module_list="backbone_interface.extractor.text_encoder,backbone_interface.extractor.vae"
DIT_TYPE="DiT-B"
data_root_dir=/data/nas_ray/project/rx/dataset/real_robot/sonic
data_mix=sonic_pnp_bottle


run_root_dir=./ckpts
run_id=dit4dit_bottle_cfm_8g_bs8_step14k_warm700_vlm1e-5_ahead1e-4_v2_pretrain
# pretrained_ckpt=/data/nas_ray/home/teli.ma/Code/DiT4DiT/playground/Checkpoints_pretrain/dit4dit_pretrain_v1/final_model/pytorch_model.pt
pretrained_ckpt=ckpts/pretrain_v2/final_model/pytorch_model.pt
reload_modules=backbone_interface

export WANDB_MODE=online

output_dir=${run_root_dir}/${run_id}
mkdir -p ${output_dir}
cp $0 ${output_dir}/

accelerate launch \
  --config_file DiT4DiT/config/deepseeds/deepspeed_zero2.yaml \
  --num_processes 8 \
  DiT4DiT/training/train.py \
  --config_yaml ./DiT4DiT/config/action_pretrain/mixture_action_posttrain.yaml \
  --framework.name ${Framework_name} \
  --framework.cosmos25.base_model ${base_vlm} \
  --framework.action_model.action_model_type ${DIT_TYPE} \
  --framework.action_model.action_horizon 50 \
  --framework.action_model.future_action_window_size 49 \
  --datasets.vla_data.data_root_dir ${data_root_dir} \
  --datasets.vla_data.data_mix ${data_mix} \
  --datasets.vla_data.per_device_batch_size 8 \
  --trainer.freeze_modules ${freeze_module_list} \
  --trainer.pretrained_checkpoint ${pretrained_ckpt} \
  --trainer.reload_modules ${reload_modules} \
  --trainer.max_train_steps 14000 \
  --trainer.num_warmup_steps 700 \
  --trainer.save_interval 10000 \
  --trainer.logging_frequency 10 \
  --trainer.eval_interval 200000 \
  --trainer.learning_rate.base 3e-5 \
  --trainer.learning_rate.vlm_interface 1e-5 \
  --trainer.learning_rate.action_model 1e-4 \
  --run_root_dir ${run_root_dir} \
  --run_id ${run_id} \
  --wandb_project DiT4DiT_sonic \
  --wandb_entity jiazheng \
  --framework.cosmos25.extract_layer 17 \