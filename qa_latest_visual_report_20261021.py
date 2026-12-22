"""Render the Word-produced QA PDF with the bundled PDFium runtime."""
from pathlib import Path
import json
import pypdfium2 as pdfium
from pypdf import PdfReader
from PIL import Image, ImageDraw

root=Path(__file__).resolve().parent/'reports/latest_visual_report_20261021/qa'
doc=pdfium.PdfDocument(str(root/'word_render.pdf'))
thumbs=[]
for i,page in enumerate(doc):
    im=page.render(scale=1.8).to_pil();im.save(root/f'page-{i+1}.png')
    im.thumbnail((510,660));tile=Image.new('RGB',(540,710),'#dddddd')
    tile.paste(im,((540-im.width)//2,30));ImageDraw.Draw(tile).text((15,8),str(i+1),fill='black');thumbs.append(tile)
for k in range(0,len(thumbs),3):
    contact=Image.new('RGB',(1620,710),'white')
    for j,tile in enumerate(thumbs[k:k+3]):contact.paste(tile,(j*540,0))
    contact.save(root/f'contact-{k//3+1}.png')
reader=PdfReader(root/'word_render.pdf')
texts=[p.extract_text().encode('utf-8',errors='replace').decode('utf-8') for p in reader.pages]
(root/'render_text.txt').write_text('\n\n'.join(texts),encoding='utf-8')
rows=[{'page':i+1,'chars':len(t),'start':t[:55],'end':t[-65:]} for i,t in enumerate(texts)]
(root/'page_inventory.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'pages':len(texts),'page_char_counts':[len(t) for t in texts]}))
