# ========================================
# 通用超参数（修改这里即可调整所有实验）
# ========================================
gpu=0
net=cdclip
topk=6
loss_fn=bcedice
lr=1e-4
backbone_layers="[0,1,2,3]"
batch_size=32
all_iters=40000
deep_weight="[1.0,0.4,0.1]"
class_name_path=./data_process/rscls.txt
prompt_a_json_name=A_clipcls_vit16_ordered.json
prompt_b_json_name=B_clipcls_vit16_ordered.json
resume=True

# 修改 dataset_name 以切换数据集
dataset_name=WHU-CD
# dataset_name=LEVIR-CD
# dataset_name=CDD
# dataset_name=GZ-CD

python main.py \
    --gpu $gpu \
    --net $net \
    --topk $topk \
    --loss_fn $loss_fn \
    --lr $lr \
    --backbone_layers "$backbone_layers" \
    --batch_size $batch_size \
    --all_iters $all_iters \
    --deep_weight $deep_weight \
    --dataset_name $dataset_name \
    --class_name_path $class_name_path \
    --prompt_a_json_name $prompt_a_json_name \
    --prompt_b_json_name $prompt_b_json_name \
    --resume $resume
