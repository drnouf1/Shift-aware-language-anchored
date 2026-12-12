"""Assemble the revised single-file manuscript (clean and highlighted versions).
Order: front matter, Introduction, Methods, Results, Discussion, Conclusion, declarations, references (ordered by first citation;
uncited entries dropped). \\input{tab_*} rows are inlined from the table directories; for regenerated tables of the
submitted version, cells whose content changed are wrapped in \\revnum{} (highlighted version only).
Usage: python -I assemble_rev.py FILLED_DIR OUT_CLEAN OUT_HIGHLIGHTED TABLE_DIR[,TABLE_DIR...] [OLD_TABLE_DIR]"""
import sys, re, os

FD, OUTC, OUTH, TDS = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4].split(',')
OLDT = sys.argv[5] if len(sys.argv) > 5 else None
read = lambda f: open(f).read()


def mark_changed(new, old):
    """Cell-level comparison of LaTeX table rows; changed cells are wrapped in \\revnum{}."""
    nl, ol = new.split('\n'), old.split('\n')
    if len(nl) != len(ol):
        return new
    out = []
    for a, b in zip(nl, ol):
        if a == b or '&' not in a:
            out.append(a); continue
        ca, cb = a.rstrip().rstrip('\\').rstrip().split('&'), b.rstrip().rstrip('\\').rstrip().split('&')
        if len(ca) != len(cb):
            out.append(a); continue
        cells = [x if x.strip() == y.strip() else ' \\revnum{' + x.strip() + '} ' for x, y in zip(ca, cb)]
        out.append('&'.join(cells) + ' \\\\')
    return '\n'.join(out)


def inline_inputs(txt, highlight):
    def rep(m):
        name = m.group(1)
        for base in TDS:
            f = os.path.join(base, name + '.tex')
            if os.path.exists(f):
                new = read(f).rstrip('\n')
                if highlight and OLDT and os.path.exists(os.path.join(OLDT, name + '.tex')):
                    new = mark_changed(new, read(os.path.join(OLDT, name + '.tex')).rstrip('\n'))
                return new
        raise SystemExit(f'missing input file {name}')
    return re.sub(r'\\input\{([^}]+)\}', rep, txt)


pre = read(f'{FD}/preamble.tex')
body_raw = '\n'.join(read(f'{FD}/{f}') for f in ('sec_front.tex', 'sec_intro.tex', 'sec_methods.tex', 'sec_results.tex',
                                                 'sec_discussion.tex', 'sec_conclusion.tex', 'sec_end.tex'))
refs = read(f'{FD}/refs.tex')
cited = []
for m in re.finditer(r'\\cite\{([^}]*)\}', body_raw):
    for k in m.group(1).split(','):
        k = k.strip()
        if k and k not in cited:
            cited.append(k)
items = re.findall(r'(\\bibitem\{([^}]+)\}.*?)(?=\\bibitem\{|\\end\{thebibliography\})', refs, flags=re.S)
lib = {k: txt.strip() for txt, k in items}
missing = [k for k in cited if k not in lib]
if missing:
    raise SystemExit(f'missing bibitems: {missing}')
unused = [k for k in lib if k not in cited]
bib = '\\begin{thebibliography}{%d}\n\\small\n\\setlength{\\itemsep}{1pt}\n' % len(cited) + \
      '\n\n'.join(lib[k] for k in cited) + '\n\\end{thebibliography}\n'
for out, hl in ((OUTC, False), (OUTH, True)):
    body = inline_inputs(body_raw, hl)
    if hl:
        macros = ('\\definecolor{revcolor}{RGB}{0,70,200}\n'
                  '% \\relax stops the \\ignorespaces of \\color, so a leading space of the argument is kept\n'
                  '\\newcommand{\\rev}[1]{{\\color{revcolor}\\relax#1}}\n\\newcommand{\\revnum}[1]{{\\color{revcolor}\\relax#1}}\n')
    else:
        macros = '\\newcommand{\\rev}[1]{#1}\n\\newcommand{\\revnum}[1]{#1}\n'
    doc = pre + macros + '\n\\begin{document}\n' + body + '\n' + bib + '\n\\end{document}\n'
    if '\u00ab' in doc or '??' in doc:
        print('WARNING: unresolved template tokens remain')
    open(out, 'w').write(doc)
print(f'cited {len(cited)} references; unused bibitems dropped: {unused}')
