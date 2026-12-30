"""Build in an empty local directory, without access to other project files via input paths."""
from pathlib import Path
import zipfile, tempfile, subprocess, hashlib
import fitz
root=Path(__file__).resolve().parents[1]
def content(path):
    return subprocess.check_output(['pdftotext','-layout',str(path),'-'])
def test():
    with tempfile.TemporaryDirectory(dir=root/'tmp') as path:
        with zipfile.ZipFile(root/'output/Sensors-117101-2026_source.zip') as package:
            assert package.testzip() is None
            package.extractall(path)
        d=Path(path)
        with (root/'build/bundle_build.log').open('w') as log:
            flags=['-halt-on-error','-interaction=nonstopmode','main.tex']
            draft=['pdflatex','-draftmode']+flags
            for cmd in [draft,['bibtex','main'],draft,['pdflatex']+flags]:
                subprocess.run(cmd,cwd=d,stdout=log,stderr=subprocess.STDOUT,check=True)
        built = d / 'main.pdf'
        with fitz.open(built) as doc:
            if doc.is_repaired:
                repaired = d / 'repaired.pdf'
                doc.save(repaired, garbage=3, deflate=True)
                built = repaired
        expected=content(root/'output/pdf/Sensors-117101-2026_clean.pdf')
        assert expected==content(built)
        assert not any(k in (d/'main.log').read_text(errors='replace') for k in ['undefined','Missing character','multiply defined'])
        assert (d/'main.bbl').read_bytes()==(root/'build/clean/main.bbl').read_bytes()
        (root/'build/bundle_check.txt').write_text('Extracted source ZIP built with pdfLaTeX and BibTeX in an empty directory. Bibliography and page-layout text match the clean PDF.\nZIP SHA-256 '+hashlib.sha256((root/'output/Sensors-117101-2026_source.zip').read_bytes()).hexdigest()+'\n')
if __name__=='__main__':test()
