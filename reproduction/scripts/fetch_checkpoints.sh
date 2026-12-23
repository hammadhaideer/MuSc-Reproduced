#!/usr/bin/env bash
# The only weights MuSc uses: OpenAI CLIP ViT-L/14@336px (public). Nothing is trained.   usage (repository root): bash reproduction/scripts/fetch_checkpoints.sh
set -euo pipefail
f=pretrained_ckpts/clip/ViT-L-14-336px.pt; mkdir -p "$(dirname $f)"
[ -s $f ] || { curl -L --fail --retry 5 -C - -o $f.part https://openaipublic.azureedge.net/clip/models/3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02/ViT-L-14-336px.pt; mv $f.part $f; }
sha256sum -c reproduction/provenance/checkpoints.sha256
