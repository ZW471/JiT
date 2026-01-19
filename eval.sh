export OMP_NUM_THREADS=8
IMAGENET_PATH=/nas-dev-slow/datasets/imagenet_standard
OUTPUT_DIR=/nas-dev-slow/zhiyu_data/tmp/eval_img_out
CKPT_DIR=./ckpt/JiT-B16

torchrun --nproc_per_node=4 --nnodes=1 --node_rank=0 \
main_jit.py \
--model JiT-B/16 \
--img_size 256 --noise_scale 1.0 \
--gen_bsz 256 --num_images 50000 --cfg 3.0 --interval_min 0.1 --interval_max 1.0 \
--output_dir ${OUTPUT_DIR} --resume ${CKPT_DIR} \
--data_path ${IMAGENET_PATH} --evaluate_gen