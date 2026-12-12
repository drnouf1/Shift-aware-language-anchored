"""Fill «key|fmt» tokens of the revised templates from the re-executed results.
Sources: new summary.json (original analyses re-executed), rev_summary.json (revision analyses, prefix 'rev:'),
bench_stats.json (prefix 'bench:'), gap.json (prefix 'gap:'). A token whose key also exists in the submitted summary and
whose formatted value changed is wrapped in \\revnum{} so that the highlighted version marks it.
Usage: python -I fill_rev.py NEW_SUMMARY REV_SUMMARY BENCH OLD_SUMMARY TEMPLATE OUT"""
import sys, json, re
import numpy as np

NEW, REVS, BENCH, OLD, TPL, OUT = sys.argv[1:7]
S = json.load(open(NEW)); O = json.load(open(OLD))
for k, v in json.load(open(REVS)).items():
    S['rev:' + k] = v
for k, v in json.load(open(BENCH)).items():
    S['bench:' + k] = v
# largest change of a reported mean (percentage points) between the submitted and the re-executed results
mx = 0.0
for k, v in O.items():
    if isinstance(v, list) and k in S and isinstance(S[k], list) and len(v) == 3 and k.endswith(('|target|f1', '|target|acc')):
        if v[2] and S[k][2]:
            mx = max(mx, abs(100 * (v[0] - S[k][0])))
S['repro_max_change'] = mx
missing = []


def get(src, key):
    if key.startswith('cmp:'):
        k, field = key[4:].rsplit('|', 1)
        return src['comparisons'][k][field]
    if key.startswith('gap:'):
        v = src['gap']
        for p in key[4:].split('/'):
            v = v[p]
        return v
    if '/' in key and key.split('/')[0] in src:
        parts = key.split('/'); v = src[parts[0]]
        for p in parts[1:]:
            v = v[p]
        return v
    return src[key]


def fmt(val, f):
    m = val[0] if isinstance(val, (list, tuple)) else val
    sd = val[1] if isinstance(val, (list, tuple)) and len(val) > 1 else 0.0
    if f == 'pct':
        return f'{100 * m:.1f}'
    if f == 'pct2':
        return f'{100 * m:.2f}'
    if f == 'pm':
        return f'{100 * m:.1f}$\\pm${100 * sd:.1f}'
    if f == 'pmraw':
        return f'{m:.2f}$\\pm${sd:.2f}'
    if f == 'f0':
        return f'{m:.0f}'
    if f in ('f1', 'f2', 'f3'):
        t = f'{m:.{int(f[1])}f}'
        return f'${t}$' if t.startswith('-') else t
    if f == 'int':
        return f'{int(round(m)):,}'.replace(',', '{,}')
    if f == 'pp':
        return f'${100 * m:+.1f}$'
    if f == 'pp2':
        return f'${100 * m:+.2f}$'
    if f == 'ppa':
        return f'{abs(100 * m):.1f}'
    if f == 'p':
        return '<0.001' if m < 0.001 else f'{m:.3f}'
    if f == 'pct0':
        return f'{100 * m:.0f}'
    raise ValueError(f)


def rep(mo):
    tok = mo.group(1)
    if '|' not in tok:
        missing.append(tok); return '\\textbf{[' + tok.replace('_', ' ') + ']}'
    key, f = tok.rsplit('|', 1)
    try:
        new = fmt(get(S, key), f)
        if 'nan' in new.lower():
            raise ValueError('nan value')
    except Exception:
        missing.append(tok); return '\\textbf{??}'
    try:
        old = fmt(get(O, key), f)
        if old != new:
            return '\\revnum{' + new + '}'
    except Exception:
        pass
    return new


src = open(TPL).read()
out = re.sub('«([^»]+)»', rep, src)
open(OUT, 'w').write(out)
print('filled', OUT, 'missing:', missing[:30], len(missing))
if missing and not __import__('os').environ.get('ALLOW_MISSING'):
    sys.exit(1)
