#!/bin/bash
# usage: sweep.sh <tag> <styles> <ks> <pre> cfg1 cfg2 ...   (runs all configs in parallel; prints summary)
tag=$1; styles=$2; ks=$3; pre=$4; shift 4
i=0
for cfg in "$@"; do
  node exp.mjs --pre "$pre" --styles "$styles" --ks "$ks" --test ${TEST:-60} --seeds ${SEEDS:-1} --cfg "$cfg" --aug "${AUG:-{\}}" > logs/$tag-$i.log 2>&1 &
  i=$((i+1))
done
wait
i=0
for cfg in "$@"; do
  echo "=== $tag-$i $cfg"
  cat logs/$tag-$i.log
  i=$((i+1))
done
