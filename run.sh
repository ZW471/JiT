IMAGENET_PATH=/nas-dev-slow/datasets/imagenet_standard
#OUTPUT_DIR=/nas-dev-slow/zhiyu_data/tmp/train_img_out
OUTPUT_DIR=/vepfs-dev/zhiyu/exploration/JiT/ckpt/myJiT-B16-optimized
export OMP_NUM_THREADS=16

# Increase NCCL timeout for long-running operations (30 minutes)
export NCCL_TIMEOUT=3600000
export TORCH_NCCL_BLOCKING_WAIT=1

screen -L torchrun --nproc_per_node=8 --nnodes=1 --node_rank=0 \
main_jit.py \
--model JiT-B/16 \
--proj_dropout 0.0 \
--P_mean -0.8 --P_std 0.8 \
--img_size 256 --noise_scale 1.0 \
--batch_size 128 \
--blr 2.5e-5 \
--epochs 600 --warmup_epochs 5 \
--gen_bsz 256 \
--num_images 50000 --cfg 2.9 --interval_min 0.1 --interval_max 1.0 \
--output_dir ${OUTPUT_DIR} --resume ${OUTPUT_DIR} \
--data_path ${IMAGENET_PATH} --online_eval

clear