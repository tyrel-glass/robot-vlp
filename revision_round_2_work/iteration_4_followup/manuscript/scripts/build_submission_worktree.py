"""Round two adaptation of the sibling snapshot builder. Run from manuscript/."""
from pathlib import Path
import difflib, hashlib, re, shutil, subprocess, zipfile
import fitz

def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def run(command, cwd, output=None):
    if output:
        with output.open("wb") as stream:
            subprocess.run(command, cwd=cwd, stdout=stream, check=True)
    else:
        subprocess.run(command, cwd=cwd, check=True)


def compile_tex(root, name, logfile):
    with logfile.open("wb") as log:
        result = subprocess.run(
            ["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", name],
            cwd=root, stdout=log, stderr=subprocess.STDOUT,
        )
    if result.returncode:
        raise RuntimeError(f"Build failed; see {logfile}")


def page_count(path):
    info = subprocess.check_output(["pdfinfo", str(path)], text=True)
    return int(re.search(r"^Pages:\s+(\d+)", info, re.MULTILINE).group(1))


root = Path(__file__).resolve().parents[1]
base,source,build = (root/f for f in ('reviewed','source','build'))
out = root/'output/pdf'
stem = 'Sensors-117101-2026'
baseline=base/'Sensors-103366-2026_revised_clean.pdf'

def check_source():
    manifest=base/'source_manifest.sha256'
    assert digest(manifest)=='d6b4bdc8a7b6195c2e640a9e62d0bdd13215533eec128479266b7f4af4c5d2b3'
    assert digest(baseline)=='6b4bfa8d40b5c63424bc3fe04c52a17852eea278e723dbfcf9601e26c26f7af0'
    hashes={p:h for h,p in (s.split('  ',1) for s in manifest.read_text().splitlines())}
    for f in base.rglob('*'):
        if f.is_file() and f not in [manifest,baseline,base/'build_provenance.txt']:
            assert digest(f)==hashes[str(f.relative_to(base))],f
    for tree,label in [(base,'reviewed'),(source,'revised')]:
        run(['latexpand','--empty-comments','main.tex'],tree,build/(label+'_flat.tex'))
    a,b=[build/(label+'_flat.tex') for label in ('reviewed','revised')]
    (build/'changes.diff').write_text(''.join(difflib.unified_diff(
        a.read_text().splitlines(True),b.read_text().splitlines(True),'reviewed','revised')))
    with (build/'latexdiff.log').open('wb') as log, (build/'changes.tex').open('wb') as diff:
        subprocess.run(['latexdiff','--type=UNDERLINE','--graphics-markup=none',
            '--math-markup=whole','--config=PICTUREENV=(?:picture|DIFnomarkup|tabular|tabularx)',
            str(a),str(b)],cwd=build,stdout=diff,stderr=log,check=True)
    assert '\\DIFadd' in (build/'changes.tex').read_text()

def words(doc):
    return [(p.number,w) for p in doc for w in p.get_text('words') if w[1]>34]
def key(w):
    return w[4].strip().replace('ﬁ','fi').replace('ﬂ','fl')
def mark(clean,marked):
    # Compare rendered tokens to retain two-column layout, math, tables and bibliography.
    # Preserve unchanged runs of four or more words even when entire sections move.
    doc=fitz.open(clean)
    with fitz.open(baseline) as ref:
        orig=[key(w) for _,w in words(ref)]
    old={tuple(orig[i:i+4]) for i in range(len(orig)-3)}
    tokens=words(doc)
    now=[key(w) for _,w in tokens]
    same=set()
    for i in range(len(now)-3):
        if tuple(now[i:i+4]) in old:
            same.update(range(i,i+4))
    index=[]
    framed = set()
    for p in doc:
        shape=p.new_shape()
        # Adjacent glyphs and super/subscripts share one margin reference.
        for side in ['L','R']:
            rows=[]
            for i,(n,w) in enumerate(tokens):
                if n==p.number and ('L' if w[0]<p.rect.width/2 else 'R')==side:
                    rows.append(((w[1]+w[3])/2,w,i))
            groups=[]
            for y,w,i in sorted(rows):
                if not groups or y-groups[-1][0]>5.9:
                    groups.append([y,[]])
                groups[-1][1].append((w,i))
            for number,(y,g) in enumerate(groups,1):
                g.sort(key=lambda pair:pair[0][0])
                index.append(f'{p.number+1:02}{side}{number:02} '+' '.join(w[4] for w,i in g))
                x=25 if side=='L' else p.rect.width-38
                p.insert_text((x,y+1.8),f'{side}{number}',fontsize=5.4,color=(.28,.38,.44))
                band=None
                for w,i in g:
                    if i not in same:
                        box=fitz.Rect(w[0]-.2,w[1]+.75,w[2]+.25,w[3]-.7)
                        if band is not None and box.x0-band.x1<7 and abs(box.y0-band.y0)<2:
                            band.include_rect(box)
                        else:
                            if band is not None: shape.draw_rect(band)
                            band=box
                if band is not None: shape.draw_rect(band)
        shape.finish(color=None,fill=(1,.82,.12),fill_opacity=.32)
        shape.commit()
        if diagram_caption := p.search_for("Use of the ten Vive-guided runs"):
            caption = diagram_caption[0]
            boxes = [item["rect"] for item in p.get_drawings()
                     if item["fill"] is not None and abs(item["rect"].width - .29 * 252) < 15
                     and 0 < caption.y0 - item["rect"].y1 < 140]
            if boxes:
                framed.add("split")
                frame = fitz.Rect(boxes[0])
                for box in boxes:
                    frame.include_rect(box)
                frame.x1 = min(frame.x0 + 245, p.rect.width - 30)
                p.draw_rect(frame + (-4, -4, 4, 4), color=(.96,.64,.08), width=1.1)
        # The Matplotlib PDF paints a white rectangle around the complete figure.
        if p.search_for("Fraction of 50 events per class"):
            panels = [item["rect"] for item in p.get_drawings()
                      if item["fill"] == (1., 1., 1.) and item["rect"].height > 200]
            if panels:
                framed.add("recovery")
                frame = max(panels, key=lambda box: box.width * box.height)
                p.draw_rect(frame + (-2, -2, 2, 2), color=(.96,.64,.08), width=1.1)
    assert framed == {"split", "recovery"}, framed
    print("Outlined revised graphics:", ", ".join(sorted(framed)))
    (build/'line_index.txt').write_text('\n'.join(index)+'\n')
    doc.save(marked,garbage=3,deflate=True)
    with fitz.open(marked) as check:
        for a,b in zip(fitz.open(clean),check):
            rendered=b.get_text()
            assert all(w in rendered for w in a.get_text().splitlines() if w.strip())
    doc.close()

def main():
    check_source()
    with (build/'clean_build.log').open('ab') as log:
        subprocess.run(['latexmk','-pdf','-interaction=nonstopmode','-halt-on-error',
            '-outdir=../build/clean','main.tex'],cwd=source,stdout=log,stderr=subprocess.STDOUT,check=True)
    log=(build/'clean/main.log').read_text(errors='replace')
    assert not re.search(r'undefined|multiply defined|Missing character|Overfull \\hbox.*in paragraph',log)
    assert 'Warning--' not in (build/'clean/main.blg').read_text()
    clean=out/(stem+'_clean.pdf')
    marked=out/(stem+'_marked.pdf')
    built = build/'clean/main.pdf'
    with fitz.open(built) as document:
        if document.is_repaired:
            document.save(clean, garbage=3, deflate=True)
        else:
            shutil.copyfile(built, clean)
    if digest(built) != digest(clean):
        shutil.copyfile(clean, built)
    mark(clean,marked)
    assert page_count(clean)==page_count(marked)
    print('Clean and highlighted pages',page_count(clean))
    with zipfile.ZipFile(out.parent/(stem+'_source.zip'),'w',zipfile.ZIP_DEFLATED) as z:
        for path in sorted(source.rglob('*')):
            if path.is_file(): z.write(path,path.relative_to(source))
    (build/'source_manifest.sha256').write_text(''.join(
        f'{digest(f)}  {f.relative_to(root)}\n' for f in sorted(source.rglob('*')) if f.is_file()))
if __name__=='__main__':
    main()
