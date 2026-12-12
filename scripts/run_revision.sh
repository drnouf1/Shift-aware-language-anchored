#!/bin/bash
# Complete pipeline of the revised study, from the public data to the revised manuscript and the response letter.
# Expected layout: datasets in /home/claude/data, checkpoints in /home/claude/weights, MiDaS repositories in
# /home/claude/ext, this repository in /home/claude/work (see README.md). Takes several hours on a two-core CPU.
set -e
cd /home/claude/work
R=results_new; L=logs; mkdir -p $R $L cache figs
OLD=results/tables/summary.json            # tables of the submitted version (for highlighting changed numbers)

# 1. benchmark, features, confirmation benchmark
python3 -I scripts/prep_objects.py /home/claude/data cache > $L/prep.log
python3 -I scripts/extract.py depth base text > $L/extract_base.log 2>&1
python3 -I scripts/prep_confirm.py cache > $L/prep_confirm.log          # protocol: CONFIRMATION_PROTOCOL.md
python3 -I scripts/extract_confirm.py > $L/extract_confirm.log 2>&1
python3 -I scripts/bench_stats.py $R/bench_stats.json > $L/bench_stats.log

# 2. five-seed runs with the configurations of the submission (re-execution)
XP_THREADS=1 python3 -I scripts/run_main.py $R/final_a2g.json --seeds 5 --dirs 'aerial>ground' --runner_dir cache/runners_final > $L/main_a2g.log 2>&1 &
XP_THREADS=1 python3 -I scripts/run_main.py $R/final_g2a.json --seeds 5 --dirs 'ground>aerial' --runner_dir cache/runners_final > $L/main_g2a.log 2>&1 &
wait

# 3. fair tuning (target calibration splits of seeds 0 and 1) and five-seed revision runs
TM=lp_app,lp_fused,wise,transclip_zs,tda,clip_adapter,src_mlp,dann,coral,pseudo,im,mt_adv,xview
XP_THREADS=1 python3 -I scripts/tune.py $R/tune_a2g.json --dirs 'aerial>ground' --methods $TM > $L/tune_a2g.log 2>&1 &
XP_THREADS=1 python3 -I scripts/tune.py $R/tune_g2a.json --dirs 'ground>aerial' --methods $TM > $L/tune_g2a.log 2>&1 &
wait
python3 -I scripts/select_tuned.py $R/tune_a2g.json,$R/tune_g2a.json $R/tuned.json > $L/select.log 2>&1
STORED=zeroshot,lp_app,lp_fused,wise,clip_adapter,src_mlp,dann,coral,pseudo,im,xplat_src,entropy_gate,gate_only,teacher,teacher_static,experts_uniform,saga,saga_noadmit,saga_noshift,saga_entropy,saga_uniform,saga_jointT,saga_nolang,saga_srcgeo,saga_deep,saga_deep_static,oracle
NEW=transclip_zs,transclip_wise,tda,mt_adv,xview
TUN=lp_app_t,lp_fused_t,wise_t,transclip_zs_t,tda_t,clip_adapter_t,src_mlp_t,dann_t,coral_t,pseudo_t,im_t,mt_adv_t,xview_t
SV=saga_rep,saga_kappa,saga_imgfold,saga_nosigma,saga_g2d,saga_gonly,saga_donly,saga_d_g2d,saga_force_nosigma,saga_force_g2d,saga_force_gonly,saga_force_donly,saga_force_d_g2d,saga_noise,saga_kappa_noise,saga_force_noshift,saga_force_uniform,saga_force_entropy,saga_kappa_noshift,saga_kappa_uniform,saga_kappa_entropy
XP_THREADS=1 python3 -I scripts/run_rev.py $R/rev_a2g.json --dirs 'aerial>ground' --methods $STORED,$SV,$NEW,$TUN --tuned $R/tuned.json > $L/rev_a2g.log 2>&1 &
XP_THREADS=1 python3 -I scripts/run_rev.py $R/rev_g2a.json --dirs 'ground>aerial' --methods $STORED,$SV,$NEW,$TUN --tuned $R/tuned.json > $L/rev_g2a.log 2>&1 &
wait

# 4. analyses
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -I scripts/analysis_gap.py $R/gap.json > $L/gap.log 2>&1
python3 -I scripts/cp_post.py cache/runners_final $R/cp_post.json > $L/cp_post.log 2>&1
python3 -I scripts/expert_acc.py cache/runners_final $R/expert_acc.json > $L/expert_acc.log 2>&1
python3 -I scripts/gate_bins.py cache/runners_final $R/gate_bins.json > $L/gate_bins.log 2>&1
python3 -I scripts/admission_diag.py $R/admission_diag.json > $L/admission.log 2>&1
python3 -I scripts/descr_probe.py $R/descr_probe.json > $L/descr_probe.log 2>&1
python3 -I scripts/bootstrap.py cache/runners_final $R/boot.json > $L/boot_orig.log 2>&1
python3 -I scripts/boot_rev.py $R/rev_a2g_preds.npz,$R/rev_g2a_preds.npz $R/boot_rev.json > $L/boot_rev.log 2>&1
python3 -I scripts/cp_rev.py $R/rev_a2g_preds.npz,$R/rev_g2a_preds.npz $R/cp_rev.json > $L/cp_rev.log 2>&1
unset OMP_NUM_THREADS MKL_NUM_THREADS

# 5. sensor degradation and detection
python3 -I scripts/extract.py robust > $L/extract_robust.log 2>&1
OMP_NUM_THREADS=1 python3 -I scripts/robust_rev.py $R/robust_rev.json > $L/robust_rev.log 2>&1
python3 -I scripts/det_rev.py extract > $L/det_extract.log 2>&1
python3 -I scripts/det_convert.py > $L/det_convert.log 2>&1
python3 -I scripts/run_extra.py $R/extra.json --rdir cache/runners_final > $L/run_extra.log 2>&1
python3 -I scripts/det_rev.py eval $R/det_rev.json > $L/det_eval.log 2>&1
python3 -I scripts/bench_eff.py cache/runners_final/aerial2ground_0.pkl $R/eff.json > $L/eff.log 2>&1

# 6. tables, statistics, figures, comparison with the submitted results
python3 -I scripts/make_tables.py $R/final_a2g.json,$R/final_g2a.json $R/extra.json $R/gap.json $R/tables
python3 -I scripts/derive.py $R/tables/summary.json $R/boot.json $R/eff.json $R/cp_post.json
python3 -I scripts/rev_tables.py $R $R/tables_rev
python3 -I scripts/verify_repro.py $R/final_a2g.json results/final_a2g.json; python3 -I scripts/verify_repro.py $R/final_g2a.json results/final_g2a.json
python3 -I scripts/make_figs.py $R/tables/summary.json $R/final_a2g.json,$R/final_g2a.json $R/final_a2g_preds.npz,$R/final_g2a_preds.npz $R/extra.json figs
python3 -I scripts/make_figs_rev.py $R figs
python3 -I scripts/fig_framework.py figs/fig_framework; python3 -I scripts/fig_gap.py $R/gap.json figs/fig_gap; python3 -I scripts/fig_examples.py figs/fig_examples

# 7. manuscript (clean and highlighted), response letter, released object lists
scripts/build_paper_rev.sh
python3 -I scripts/fill_response.py $R/tables/summary.json $R/tables_rev/rev_summary.json $R/bench_stats.json $OLD \
  paper/tpl_rev/response_body_tpl.tex paper/tpl_rev/response_head.tex paper/build_rev/manuscript_revised_clean.aux paper/build_rev/response_to_reviewers.tex
(cd paper/build_rev && pdflatex -interaction=nonstopmode response_to_reviewers.tex > /dev/null && pdflatex -interaction=nonstopmode response_to_reviewers.tex > /dev/null)
python3 -I scripts/export_objects.py cache/objects.csv cache/confirm_objects.csv object_lists
