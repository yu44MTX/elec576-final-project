# Helpers for the Slurm jobs. Source after scripts/env.sh, from the repo root.
mkdir -p "$DATA" results/fid results/train results/analysis results/timing outputs/runs logs

teacher() {  # dataset nfe solver dir: teacher trajectories, skipped when already complete
  local ds=$1 nfe=$2 solver=$3 dir=$4
  if [ -f "$dir/meta.json" ]; then echo "teacher $dir exists"; return 0; fi
  python -u src/teacher.py --dataset "$ds" --nfe "$nfe" --solver "$solver" --out_dir "$dir"
}

train_eval() {  # name dataset teacher_dir [train args...]: train, then FID-50k of the kept checkpoint
  local name=$1 ds=$2 tdir=$3; shift 3
  local run=outputs/runs/$name
  if [ ! -f "$run/summary.json" ]; then
    python -u src/train.py --teacher_dir "$tdir" --out_dir "$run" "$@" || return 1
  fi
  cp "$run/summary.json" "results/train/$name.json"
  if [ ! -f "results/fid/$name.json" ]; then
    python -u src/evaluate.py fid --dataset "$ds" --method corrector --ckpt "$run/best.pt" --batch "$(fid_batch $ds)" --out "results/fid/$name.json"
  fi
}

fid_batch() {  # ImageNet-64 attention at batch 500 is close to the 40 GB limit
  if [ "$1" = imagenet64 ]; then echo 250; else echo 500; fi
}

fid_base() {  # dataset method nfe: FID-50k of a training-free sampler
  local out=results/fid/${1}_${2}_nfe${3}.json
  [ -f "$out" ] || python -u src/evaluate.py fid --dataset "$1" --method "$2" --nfe "$3" --batch "$(fid_batch $1)" --out "$out"
}

on_gpu() {  # gpu logname command...: run a chain on one GPU in the background, log to logs/
  local gpu=$1 log=logs/$2_${SLURM_JOB_ID:-local}.log; shift 2
  ( export CUDA_VISIBLE_DEVICES=$gpu; "$@" ) > "$log" 2>&1 &
}
