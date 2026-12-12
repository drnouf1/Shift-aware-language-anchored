#!/bin/bash
# Aggregate all result files into tables, derived statistics and figures (run after all experiments).
cd /home/claude/work
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -I scripts/make_tables.py results/final_a2g.json,results/final_g2a.json results/extra.json results/gap.json results/tables 2>&1 | grep -v -i warn
python3 -I scripts/derive.py results/tables/summary.json results/boot.json results/eff.json results/cp_post.json 2>&1 | grep -v -i warn
python3 -I scripts/make_figs.py results/tables/summary.json results/final_a2g.json,results/final_g2a.json results/final_a2g_preds.npz,results/final_g2a_preds.npz results/extra.json figs 2>&1 | grep -v -i "warn\|hatwidest"
