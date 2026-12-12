"""Replace «key|fmt» tokens in a LaTeX template with values from summary.json so that every number in the
manuscript text is generated from the result files. Usage: python -I fill.py SUMMARY TEMPLATE OUT"""
import sys, json, re
import numpy as np
S = json.load(open(sys.argv[1])); src = open(sys.argv[2]).read()
missing = []


def get(key):
    if key.startswith('cmp:'):
        k, field = key[4:].rsplit('|', 1)
        return S['comparisons'][k][field]
    if key.startswith('gap:'):
        v = S['gap']
        for p in key[4:].split('/'):
            v = v[p]
        return v
    return S[key]


def fmt(val, f):
    m = val[0] if isinstance(val, (list, tuple)) else val
    sd = val[1] if isinstance(val, (list, tuple)) and len(val) > 1 else 0.0
    if f == 'pct':
        return f'{100 * m:.1f}'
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
        return f'{int(round(m)):,}'
    if f == 'pp':  # signed percentage points (math-mode sign)
        return f'${100 * m:+.1f}$'
    if f == 'pp2':  # signed percentage points, two decimals
        return f'${100 * m:+.2f}$'
    if f == 'ppa':  # absolute percentage points
        return f'{abs(100 * m):.1f}'
    if f == 'p':  # p-value
        return '<0.001' if m < 0.001 else f'{m:.3f}'
    if f == 'pct0':
        return f'{100 * m:.0f}'
    raise ValueError(f)


def rep(mo):
    if '|' not in mo.group(1):
        missing.append(mo.group(1)); return '\\textbf{[' + mo.group(1).replace('_', ' ') + ']}'
    key, f = mo.group(1).rsplit('|', 1)
    try:
        return fmt(get(key), f)
    except Exception:
        missing.append(mo.group(1)); return '\\textbf{??}'


out = re.sub('«([^»]+)»', rep, src)
open(sys.argv[3], 'w').write(out)
print('filled', sys.argv[3], 'missing:', missing[:20], len(missing))
