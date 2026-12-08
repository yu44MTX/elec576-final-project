# Source this from bash before running anything:  source scripts/env.sh
if [ -z "${BASH_VERSION:-}" ]; then echo "scripts/env.sh needs bash" >&2; return 1; fi
# Activate a Python 3.10 environment with PyTorch 2.6, torchvision, numpy, scipy and lpips first.
export PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# dnnlib download cache (holds the Inception-v3 pickle used for FID).
export DNNLIB_CACHE_DIR="${DNNLIB_CACHE_DIR:-$PROJ/outputs/cache/dnnlib}"
# Optional local copies of the official EDM networks and FID reference statistics. When a file is
# missing, src/config.py falls back to the official download URL.
A="$PROJ/outputs/assets"
for v in "EDM_CIFAR10_PKL:edm-cifar10-32x32-uncond-vp.pkl" "EDM_IMAGENET64_PKL:edm-imagenet-64x64-cond-adm.pkl" \
         "FID_REF_CIFAR10:cifar10-32x32.npz" "FID_REF_IMAGENET64:imagenet-64x64.npz"; do
  name=${v%%:*}; file=${v#*:}
  if [ -f "$A/$file" ]; then export "$name=$A/$file"; fi
done
# Teacher trajectories are large and regenerable: keep them on a scratch file system if there is one.
export DATA="${SCRATCH:-$PROJ/data}/elec576-final-project"
