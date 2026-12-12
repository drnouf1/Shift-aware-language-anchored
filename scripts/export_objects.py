"""Export the object lists of the benchmark and of the confirmation benchmark for release, with the public source split,
image identifier, box, class, the split used in this study and the acquisition group (VisDrone sequence, KITTI raw drive
and frame from the KITTI devkit mapping). Paths on the build machine are replaced by dataset-relative identifiers.
Usage: python -I export_objects.py OBJECTS_CSV CONFIRM_CSV OUT_DIR"""
import sys, os
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_io import visdrone_sequence, kitti_drive_frame

OBJ, CONF, OUT = sys.argv[1:4]
os.makedirs(OUT, exist_ok=True)


def public_split(img):
    if 'VisDrone2019-DET-train' in img:
        return 'VisDrone2019-DET-train'
    if 'VisDrone2019-DET-val' in img:
        return 'VisDrone2019-DET-val'
    if 'VisDrone2019-DET-test-dev' in img:
        return 'VisDrone2019-DET-test-dev'
    if '/kitti/images/train/' in img:
        return 'KITTI-object-training (Ultralytics train partition)'
    if '/kitti/images/val/' in img:
        return 'KITTI-object-training (Ultralytics val partition)'
    if '/voc07test/' in img:
        return 'PASCAL-VOC-2007-test'
    if '/voc07trainval/' in img:
        return 'PASCAL-VOC-2007-trainval'
    return 'unknown'


def group(img, iid):
    if '/kitti/' in img:
        d, f = kitti_drive_frame(iid)
        return f'kitti_drive:{d}', f
    if 'VisDrone' in img:
        return f'visdrone_sequence:{visdrone_sequence(iid)}', ''
    return '', ''


def export(df, out, extra=()):
    rows = []
    for r in df.itertuples(index=False):
        g, fr = group(r.img, str(r.img_id))
        d = dict(obj_id=r.obj_id, set=r.domain, study_split=r.split, public_split=public_split(r.img), image_id=r.img_id,
                 image_file=os.path.basename(r.img), x=round(float(r.x), 2), y=round(float(r.y), 2), w=round(float(r.w), 2),
                 h=round(float(r.h), 2), cls=r.cls, acquisition_group=g, kitti_raw_frame=fr)
        for e in extra:
            d[e] = getattr(r, e)
        rows.append(d)
    o = pd.DataFrame(rows)
    assert (o.public_split != 'unknown').all(), o[o.public_split == 'unknown'].head()
    o.to_csv(out, index=False)
    print(out, len(o), o.groupby(['set', 'study_split']).size().to_dict())


export(pd.read_csv(OBJ, dtype={'img_id': str}), f'{OUT}/benchmark_objects.csv')
export(pd.read_csv(CONF, dtype={'img_id': str}), f'{OUT}/confirmation_objects.csv', extra=('gap',))
