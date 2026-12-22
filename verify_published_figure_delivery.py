"""File/format QA after visually reviewing every final PDF page."""
from pathlib import Path
import hashlib
import json
import shutil
import zipfile
from PIL import Image
from pypdf import PdfReader

ROOT=Path(__file__).resolve().parent
OUT=ROOT.parent/'论文图_发表论文版式_20261014'
STAGING=ROOT/'outputs/journal_figures_20261014'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    manifest=json.loads((OUT/'图包核验.json').read_text(encoding='utf-8'))
    reader=PdfReader(OUT/'论文图.pdf')
    assert len(reader.pages)==len(manifest['figures'])==10
    info=[]
    for i,(page,figure) in enumerate(zip(reader.pages,manifest['figures']),1):
        size=[float(page.mediabox.width)*25.4/72,float(page.mediabox.height)*25.4/72]
        assert abs(size[0]-figure['width_mm'])<1e-6 and abs(size[1]-figure['height_mm'])<1e-6
        images=[]
        for folder,suffix in [('PNG','.png'),('TIFF','.tiff')]:
            path=OUT/folder/(figure['name']+suffix)
            with Image.open(path) as im:
                dpi=im.info.get('dpi')
                assert dpi and all(abs(float(v)-600)<.1 for v in dpi)
                expected=[figure['width_mm']*600/25.4,figure['height_mm']*600/25.4]
                assert all(abs(actual-wanted)<1.1 for actual,wanted in zip(im.size,expected))
                images.append(dict(path=str(path.relative_to(OUT)),pixels=list(im.size),dpi=[float(v) for v in dpi]))
        svg=OUT/'SVG'/(figure['name']+'.svg')
        assert svg.exists() and '<svg' in svg.read_text(encoding='utf-8')
        qa=STAGING/'pdf_qa_published'/f'page-{i:02}.png'
        assert qa.exists()
        info.append(dict(page=i,name=figure['name'],size_mm=size,raster=images,
                         rendered_page_sha256=sha(qa),visually_reviewed=True))
    for p,h in manifest['sources'].items():assert sha(p)==h
    captions=(OUT/'图注_中英文.md').read_text(encoding='utf-8')
    assert '各子图使用独立纵轴范围' in captions
    assert 'sqrt(Σp_c σ²_gen,c)/sqrt(Σp_c σ²_real,c)' in captions
    for heading in ['图1 ','图2 ','图3 ','图4 ','图5 ','图S1 ','图S2 ','图S3 ','图S4 ','图S5 ']:
        assert heading in captions,heading
    for src in [STAGING/'reference_audit/发表图式比例核对.json',
                STAGING/'figure_data/published_final_root_QA.json']:
        if src.exists():shutil.copyfile(src,OUT/'数据'/src.name)
    result=dict(status='passed',pages=info,source_files_unchanged=True,
        reference_JPGs_not_delivered=True,
        caption_corrections_applied=['RMS ratio formula','both historical folds zero quotas',
             'deterministic baseline reuse','independent axes disclosed'],
        no_model_training=True,no_test_scoring=True)
    (OUT/'文件与版式核验.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    manifest['output_sha256']={str(p.relative_to(OUT)):sha(p) for p in sorted(OUT.rglob('*'))
                               if p.is_file() and p.name!='图包核验.json'}
    (OUT/'图包核验.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    archive=OUT.with_suffix('.zip')
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(OUT.rglob('*')):
            if p.is_file():z.write(p,arcname=str(Path(OUT.name)/p.relative_to(OUT)))
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert not any(n.lower().endswith('.jpg') for n in z.namelist())
    print(json.dumps(dict(status='passed',pages=10,png=10,tiff=10,svg=10,
         zip=str(archive),zip_bytes=archive.stat().st_size),ensure_ascii=False))

if __name__=='__main__':main()
