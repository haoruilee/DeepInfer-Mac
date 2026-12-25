#!/bin/bash
# After tier1c: the held-memory index arms, the GPU keep-warm decode control, then the shipped driver with the final helper.
L=~/deepinfer-m1/results/chain21.log
for i in $(seq 1 600); do [ -f ~/deepinfer-m1/results/tier1c/tier1c.DONE ] && break; sleep 5; done
echo "[$(date '+%m-%d %H:%M:%S')] tier1c done, starting tier1d" >> $L
bash ~/m1-kit/tier1d.sh; echo "[$(date '+%m-%d %H:%M:%S')] tier1d done" >> $L
sleep 20
bash ~/m1-kit/gpuwarm.sh; echo "[$(date '+%m-%d %H:%M:%S')] gpuwarm done" >> $L
sleep 20
bash ~/m1-kit/repro4.sh; echo "[$(date '+%m-%d %H:%M:%S')] repro-final done" >> $L
touch ~/deepinfer-m1/results/chain21.DONE
