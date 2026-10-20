# EgoDex（人类第一人称，训练权重 30%）
python examples/Video_pretrain/extract_test_frames.py \
  --video /data/nas_ray/project/rx/dataset/EgoDex_Lerobot/videos/chunk-057/observation.images.image/episode_057575.mp4 \
  --output_dir playground/infer_test_egodex --stride 6

python examples/Video_pretrain/infer_future_video.py \
  --config_yaml DiT4DiT/config/video_pretrain/mixture_video_pretrain.yaml \
  --checkpoint playground/Checkpoints_pretrain/dit4dit_pretrain_v1/final_model/pytorch_model.pt \
  --image playground/infer_test_egodex/cond_frame.png \
  --prompt "$(cat playground/infer_test_egodex/prompt.txt)" \
  --num_future_frames 8 --num_inference_steps 16 \
  --output_dir playground/infer_out_egodex \
  framework.cosmos25.base_model=/data/nas_ray/project/rx/model/Cosmos-Predict2.5-2B

