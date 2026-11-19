#!/bin/zsh
# FedDSM with the IF SE (2026-11-19) on every dataset family, for coverage. Same seeds as the
# original runs, so tau is identical; only se is new. Output: results/feddsm_se/<config>/.
cd "$(dirname $0)/.."
PY=~/miniforge3/envs/fedgm/bin/python
J=${JOBS:-3}
R=experiments/run.py; C=experiments/configs; O=results/feddsm_se
$PY $R $C/feddsm_ihdp.py      --reps 0-99 --jobs $J --out $O/feddsm_ihdp &&
$PY $R $C/feddsm_ihdp_att.py  --reps 0-99 --jobs $J --out $O/feddsm_ihdp_att &&
$PY $R $C/feddsm_authors.py     --reps 0-99 --jobs $J --out $O/feddsm_authors &&
$PY $R $C/feddsm_authors_att.py --reps 0-99 --jobs $J --out $O/feddsm_authors_att &&
$PY $R $C/ist_single_arm.py --reps 0-99 --jobs $J --out $O/ist_single_arm --configs feddsm_x &&
for c in ist ist_att; do
  $PY $R $C/$c.py --reps 0-99 --jobs $J --out $O/$c --configs feddsm_x feddsm_site || exit 1
done &&
for c in ist_rct ist_rct_att; do
  $PY $R $C/$c.py --reps 0-99 --jobs $J --out $O/$c --configs feddsm_x feddsm_site || exit 1
done &&
$PY $R $C/longtail.py --reps 0-99 --jobs $J --out $O/longtail --configs feddsm_x &&
$PY $R $C/feddsm_acic_att.py --reps 0-19 --jobs $J --out $O/feddsm_acic_att &&
$PY $R $C/feddsm_acic.py     --reps 0-19 --jobs $J --out $O/feddsm_acic &&
echo FEDDSM_SE_DONE
