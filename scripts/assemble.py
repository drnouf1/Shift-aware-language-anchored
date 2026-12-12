"""Assemble the single self-contained manuscript .tex from section files: inline table-row files, order references
by first citation and drop uncited entries. Usage: python -I assemble.py PAPER_DIR TABLE_DIR OUT_TEX"""
import sys, re, os
P, TD, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
read = lambda f: open(f).read()


def inline_inputs(txt):
    def rep(m):
        name = m.group(1)
        for base in (TD, P):
            f = os.path.join(base, name + '.tex')
            if os.path.exists(f):
                return read(f).rstrip('\n')
        raise SystemExit(f'missing input file {name}')
    return re.sub(r'\\input\{([^}]+)\}', rep, txt)


pre = read(f'{P}/preamble.tex')
body = '\n'.join(read(f'{P}/{f}') for f in ('sec_front.tex', 'sec_intro.tex', 'sec_results.tex', 'sec_discussion.tex',
                                             'sec_methods.tex', 'sec_avail.tex'))
body = inline_inputs(body)
end = inline_inputs(read(f'{P}/sec_end.tex'))
refs = read(f'{P}/refs.tex')
cited = []
for m in re.finditer(r'\\cite\{([^}]*)\}', body + end):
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
doc = pre + '\n\\begin{document}\n' + body + '\n' + bib + '\n' + end + '\n\\end{document}\n'
if '\u00ab' in doc or '??' in doc:
    print('WARNING: unresolved template tokens remain')
open(OUT, 'w').write(doc)
print(f'cited {len(cited)} references; unused bibitems dropped: {unused}')
