"""Descriptive statistics of the benchmark splits for the revised manuscript: full split sizes, annotated objects and
retention by the 10-pixel filter, acquisition-group overlaps and the composition of the confirmation benchmark.
Usage: python -I bench_stats.py OUT_JSON"""
import sys, os, glob, json, collections
import numpy as np, pandas as pd
sys.path.insert(0, '/home/claude/work/scripts')
import bench_io as B
out = {}
df = pd.read_csv('/home/claude/work/cache/objects.csv')
cf = pd.read_csv('/home/claude/work/cache/confirm_objects.csv')
# full split sizes
for nm, d in [('visdrone_train', 'visdrone_train/VisDrone2019-DET-train'), ('visdrone_val', 'visdrone_val/VisDrone2019-DET-val'),
              ('visdrone_testdev', 'visdrone_testdev/VisDrone2019-DET-test-dev')]:
    out[f'size|{nm}'] = len(glob.glob(f'{B.DATA}/{d}/images/*.jpg'))
for sp in ('train', 'val'):
    out[f'size|kitti_{sp}'] = len(glob.glob(f'{B.DATA}/kitti/images/{sp}/*.png'))
out['size|voc07test'] = len(glob.glob(f'{B.DATA}/voc07test/VOCdevkit/VOC2007/JPEGImages/*.jpg'))
out['size|voc07trainval'] = len(glob.glob(f'{B.DATA}/voc07trainval/VOCdevkit/VOC2007/JPEGImages/*.jpg'))
# retention by the size filter
R = json.load(open('/home/claude/work/results_new/retention.json'))
for split, v in R.items():
    for c, x in v.items():
        out[f'ret|{split}|{c}|total'] = x['total']; out[f'ret|{split}|{c}|kept'] = x['kept']; out[f'ret|{split}|{c}|rate'] = x['rate'] / 100
main_rates = [x['rate'] for s in ('visdrone_train', 'visdrone_val', 'kitti_train', 'kitti_val') for x in R[s].values()]
out['ret|main_min'] = min(main_rates) / 100; out['ret|main_max'] = max(main_rates) / 100
# acquisition groups of the benchmark test sets and overlaps
seq = lambda n: B.visdrone_sequence(n)
names = {sp: set(os.path.basename(f)[:-4] for f in glob.glob(f'{B.DATA}/{d}/images/*.jpg')) for sp, d in
         [('train', 'visdrone_train/VisDrone2019-DET-train'), ('val', 'visdrone_val/VisDrone2019-DET-val'), ('testdev', 'visdrone_testdev/VisDrone2019-DET-test-dev')]}
S = {sp: set(seq(n) for n in v) for sp, v in names.items()}
out['vd|seq_train'] = len(S['train']); out['vd|seq_val'] = len(S['val']); out['vd|seq_testdev'] = len(S['testdev'])
out['vd|seq_train_val_shared'] = len(S['train'] & S['val']); out['vd|seq_testdev_shared'] = len((S['train'] | S['val']) & S['testdev'])
te = df[(df.domain == 'aerial') & (df.split == 'test')]
out['vd|test_images'] = int(te.img.nunique()); out['vd|test_sequences'] = len(set(B.group_ids(te, 'sequence')))
tr = df[(df.domain == 'aerial') & (df.split.isin(['train', 'cal']))]
out['vd|test_seq_shared_with_traincal'] = len(set(B.group_ids(te, 'sequence')) & set(B.group_ids(tr, 'sequence')))
kt = df[(df.domain == 'ground') & (df.split == 'test')]; ktr = df[(df.domain == 'ground') & (df.split.isin(['train', 'cal']))]
out['kt|test_images'] = int(kt.img.nunique()); out['kt|test_drives'] = len(set(B.group_ids(kt, 'sequence')))
out['kt|test_drives_shared_with_traincal'] = len(set(B.group_ids(kt, 'sequence')) & set(B.group_ids(ktr, 'sequence')))
alld = set(B.kitti_drive_frame(int(os.path.basename(f)[:-4]))[0] for sp in ('train', 'val') for f in glob.glob(f'{B.DATA}/kitti/images/{sp}/*.png'))
out['kt|drives_total'] = len(alld)
# images per split that contributed objects
for dom in df.domain.unique():
    for sp in df[df.domain == dom].split.unique():
        out[f'used|{dom}|{sp}'] = int(df[(df.domain == dom) & (df.split == sp)].img.nunique())
# confirmation benchmark
for dom in cf.domain.unique():
    d = cf[cf.domain == dom]
    out[f'conf|{dom}|objects'] = int(len(d)); out[f'conf|{dom}|images'] = int(d.img.nunique()); out[f'conf|{dom}|groups'] = int(d.group.nunique())
    for c in B.CLASSES:
        out[f'conf|{dom}|{c}'] = int((d.cls == c).sum())
    out[f'conf|{dom}|size_med'] = float(np.median(np.sqrt(d.w * d.h)))
out['conf|ground_conf|gap_med'] = float(cf[cf.domain == 'ground_conf'].gap.median())
out['conf|ground_conf|gap_min'] = float(cf[cf.domain == 'ground_conf'].gap.min())
used_seq = set(seq(n) for n in df[df.domain.isin(['aerial', 'aerial_ext'])].img_id.astype(str))
out['conf|aerial_conf|seq_candidates'] = len((S['train'] | S['val'] | S['testdev']) - used_seq)
json.dump(out, open(sys.argv[1], 'w'), indent=1)
for k, v in out.items():
    print(k, v)
