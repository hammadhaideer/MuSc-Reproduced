#!/usr/bin/env bash
# MuSc zero-shot (paper Table 1): the authors' musc_main.py with the arguments of their scripts/musc.sh (visualisation and Excel output off).
#   DATASETS="mvtec visa" GPU=0 bash reproduction/scripts/run_reproduction.sh        SMOKE=1: one class per dataset
set -u
PY=${PY:-python}; OUT=reproduction/results; mkdir -p $OUT/logs
for ds in ${DATASETS:-mvtec visa}; do
  if [ $ds = mvtec ]; then d="--data_path ./data/mvtec_anomaly_detection/ --dataset_name mvtec_ad"; one=bottle; else d="--data_path ./data/visa/ --dataset_name visa"; one=candle; fi
  name=$ds; cls=ALL; [ "${SMOKE:-0}" = 1 ] && { name=smoke_$ds; cls=$one; }
  grep -q "^mean" $OUT/logs/$name.txt 2>/dev/null && { echo "skip $name"; continue; }
  a="$d --class_name $cls --backbone_name ViT-L-14-336 --pretrained openai --feature_layers 5 11 17 23 --img_resize 518 --divide_num 1 --r_list 1 3 5 --batch_size 4 --vis False --save_excel False"
  echo "python reproduction/run_musc.py --out $OUT/$name -- --device 0 $a" >> $OUT/commands.txt
  CUDA_VISIBLE_DEVICES=${GPU:-0} $PY reproduction/run_musc.py --out $OUT/$name -- --device 0 $a > $OUT/logs/$name.txt 2> $OUT/logs/$name.err && echo "DONE $name" || { echo "FAILED $name"; tail -5 $OUT/logs/$name.err; }
done
