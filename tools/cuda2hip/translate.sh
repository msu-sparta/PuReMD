#!/bin/bash
# translate.sh: regenerate src/dist_mem/hip from the optimized src/dist_mem/cuda.
# Each file is a 3-way merge: sed(optimized cuda) + the manual HIP edits that upstream
# made on top of sed(upstream cuda).  Files not touched by the optimization are the
# upstream hip files unchanged.
set -u
HERE=$(cd $(dirname $0); pwd)
TOP=$(cd $HERE/../..; pwd)
UP=${UP:-/mnt/research/amberreax/PuReMD/src/dist_mem}
S=$HERE/cuda2hip.sed
W=$(mktemp -d)
C=$TOP/src/dist_mem/cuda; H=$TOP/src/dist_mem/hip
mkdir -p $H
for f in $C/*.cu $C/*.h; do
  b=$(basename $f)
  # files whose upstream HIP edits are dropped on purpose (sed output used as is):
  #   gpu_environment.cu: upstream commented out the stream priorities
  if [ $b = gpu_environment.cu ]; then sed -f $S $f > $H/$b; echo "sedonly $b"; continue; fi
  if [ -f $UP/cuda/$b ] && cmp -s $f $UP/cuda/$b; then cp $UP/hip/$b $H/$b; echo "same    $b"; continue; fi
  sed -f $S $f > $W/mine
  if [ -f $UP/cuda/$b ]; then
    sed -f $S $UP/cuda/$b > $W/base
    diff3 -m $W/mine $W/base $UP/hip/$b > $W/out; rc=$?
    # on a conflict keep the optimized side (between <<<<<<< and |||||||)
    awk '/^<<<<<<< /{m=1;next} /^\|\|\|\|\|\|\| /{m=2;next} /^=======$/{if(m==2){m=3;next}} /^>>>>>>> /{if(m==3){m=0;next}} m<2{print}' $W/out > $H/$b
    echo "merged  $b conflicts=$rc upstream_manual_lines=$(diff $W/base $UP/hip/$b | grep -c '^[<>]')"
  else cp $W/mine $H/$b; echo "new     $b"; fi
done
sed -i -f $HERE/hip_post.sed $H/*.cu $H/*.h
rm -rf $W
