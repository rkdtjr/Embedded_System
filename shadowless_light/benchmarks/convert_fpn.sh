#!/usr/bin/env bash
# Convert the aligned FPN 192 checkpoint exported by training/train_fpn.py.
set -eu
D=runs/simcc_pose/fpn_1216/crop
mkdir -p "$D/ncnn"
cp "$D/best.onnx" "$D/ncnn/model.onnx"
.venv/bin/pnnx "$D/ncnn/model.onnx" 'inputshape=[1,3,192,192]' fp16=0
test -s "$D/ncnn/model.ncnn.param" && test -s "$D/ncnn/model.ncnn.bin"
