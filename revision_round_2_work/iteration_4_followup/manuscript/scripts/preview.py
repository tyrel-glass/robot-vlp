import sys,subprocess
from pathlib import Path
from PIL import Image
pdf,tag,w,n=sys.argv[1:]
w,n=int(w),int(n)
dest=Path('tmp/pdfs')/tag
subprocess.run(['pdftoppm','-scale-to-x',str(w),'-scale-to-y','-1','-png',pdf,str(dest)],check=True)
pages=sorted(dest.parent.glob(tag+'-*.png'))
h=Image.open(pages[0]).height
sheet=Image.new('RGB',((w+4)*n,(h+4)*((len(pages)+n-1)//n)), '#cccccc')
for i,p in enumerate(pages):sheet.paste(Image.open(p),((w+4)*(i%n),(h+4)*(i//n)))
sheet.save(str(dest)+'.png')
