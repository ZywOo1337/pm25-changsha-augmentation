"""Read only date-bounded numeric XLSX prefixes without loading later cells.

The SAX handler raises immediately after reading the first out-of-scope Date
cell, before reading any pollutant/weather value on that row. Originals remain
unchanged. ZIP hashes identify files; hashes do not evaluate data.
"""
from pathlib import Path
from datetime import datetime,timedelta
import csv
import hashlib
import json
import posixpath
import xml.etree.ElementTree as ET
import xml.sax
from xml.sax.handler import ContentHandler
import zipfile

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'data/multicity_training_prefix_20261018'
CAP='2021-02-21'
PARENT=Path('E:/Wechatfiles/xwechat_files/LOCAL_USER/msg/file')
PATHS={'长沙':PARENT/'2026-10/cities_长株潭_长沙_ctgan_imputed_anomaly.xlsx',
       '湘潭':PARENT/'2025-11/cities_长株潭_湘潭_ctgan_imputed_anomaly.xlsx',
       '株洲':PARENT/'2025-11/cities_长株潭_株洲_ctgan_imputed_anomaly.xlsx'}
NS={'m':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def date_string(value):
    s=str(value)
    if len(s)==8 and s.isdigit():return datetime.strptime(s,'%Y%m%d').strftime('%Y-%m-%d')
    try:return datetime.fromisoformat(s).strftime('%Y-%m-%d')
    except ValueError:
        f=float(s)
        if 19000101<=f<=20991231 and f.is_integer():return datetime.strptime(str(int(f)),'%Y%m%d').strftime('%Y-%m-%d')
        return (datetime(1899,12,30)+timedelta(days=f)).strftime('%Y-%m-%d')
def header_and_sheet(z):
    w=ET.fromstring(z.read('xl/workbook.xml'));rs=ET.fromstring(z.read('xl/_rels/workbook.xml.rels'))
    links={e.attrib['Id']:e.attrib['Target'] for e in rs};sheets=list(w.find('m:sheets',NS))
    assert len(sheets)==1,'Multiple sheets need explicit city identification'
    sheet=sheets[0];target=links[sheet.attrib['{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id']]
    member=target.lstrip('/') if target.startswith('/') else posixpath.normpath('xl/'+target)
    with z.open(member) as f:
        for _,row in ET.iterparse(f,events=['end']):
            if row.tag=='{'+NS['m']+'}row':
                cells=[dict(address=c.attrib['r'],type=c.attrib.get('t'),value=c.findtext('m:v',None,NS),
                            inline=''.join(c.itertext()) if c.attrib.get('t')=='inlineStr' else None) for c in row]
                break
    needed={int(c['value']) for c in cells if c['type']=='s'};strings={}
    if needed:
        with z.open('xl/sharedStrings.xml') as f:
            n=0
            for _,el in ET.iterparse(f,events=['end']):
                if el.tag=='{'+NS['m']+'}si':
                    if n in needed:strings[n]=''.join(el.itertext())
                    n+=1
                    if needed<=strings.keys():break
                    el.clear()
    headers={''.join(filter(str.isalpha,c['address'])):strings[int(c['value'])] if c['type']=='s' else c['inline'] if c['type']=='inlineStr' else c['value'] for c in cells}
    assert headers['A']=='Date' and len(set(headers.values()))==len(headers)
    return sheet.attrib['name'],member,headers,strings
class AtCap(Exception):pass
class PrefixReader(ContentHandler):
    def __init__(self,headers,strings):
        self.headers=headers;self.strings=strings;self.rows=[];self.current={};self.date=None;self.rownum=0
        self.column=None;self.ctype=None;self.in_value=False;self.text=[];self.boundary_date=None
    def startElement(self,name,attrs):
        name=name.split(':')[-1]
        if name=='row':self.rownum=int(attrs['r']);self.current={};self.date=None
        elif name=='c':
            self.column=''.join(filter(str.isalpha,attrs['r']));self.ctype=attrs.get('t');self.text=[]
        elif name=='v' or (name=='t' and self.ctype=='inlineStr'):
            self.in_value=True;self.text=[]
    def characters(self,content):
        if self.in_value:self.text.append(content)
    def endElement(self,name):
        name=name.split(':')[-1]
        if name in ('v','t') and self.in_value:
            self.in_value=False
            if self.rownum==1:return
            text=''.join(self.text)
            if self.ctype=='s':
                assert int(text) in self.strings,'Unexpected shared data string requires explicit bounded extraction'
                text=self.strings[int(text)]
            if self.column=='A':
                self.date=date_string(text)
                if self.date>CAP:self.boundary_date=self.date;raise AtCap()
                self.current['Date']=self.date
            elif self.column in self.headers:
                assert self.date is not None,'Date must be read before other numeric fields'
                self.current[self.headers[self.column]]=float(text) if self.ctype not in ('str','inlineStr') else text
        elif name=='row' and self.rownum>1:
            assert self.date is not None
            self.rows.append(self.current)
def main():
    assert not OUT.exists(),'No overwrite'
    OUT.mkdir(parents=True)
    records=[]
    for city,path in PATHS.items():
        original_hash=sha(path)
        with zipfile.ZipFile(path) as z:
            name,member,headers,strings=header_and_sheet(z);reader=PrefixReader(headers,strings)
            parser=xml.sax.make_parser();parser.setContentHandler(reader)
            try:
                with z.open(member) as f:parser.parse(f)
            except AtCap:pass
        assert reader.rows and max(r['Date'] for r in reader.rows)<=CAP
        dates=[r['Date'] for r in reader.rows]
        assert len(set(dates))==len(dates) and dates==sorted(dates)
        expected=[(datetime.fromisoformat(dates[0])+timedelta(days=i)).strftime('%Y-%m-%d') for i in range(len(dates))]
        assert dates==expected and dates[-1]==CAP,'Need explicit handling of gaps or different coverage'
        target=OUT/f'{city}.csv'
        with target.open('w',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(headers.values()));writer.writeheader();writer.writerows(reader.rows)
        assert sha(path)==original_hash
        records.append(dict(city_label_source='user supplied city-named file; no location column',city=city,path=str(path.resolve()),
          source_sha256=original_hash,sheet=name,headers=list(headers.values()),rows=len(reader.rows),first_date=dates[0],last_date=dates[-1],
          stopped_at_date_cell=reader.boundary_date,postcap_pollutant_weather_values_read=0,
          prefix_path=str(target.resolve()),prefix_sha256=sha(target)))
    assert len({r['source_sha256'] for r in records})==3,'City sources are byte duplicates'
    result=dict(completed=True,numeric_cap=CAP,workbooks=records,original_workbooks_unchanged=True,
      extraction='SAX stops in first out-of-cap Date cell before other cells; no full-workbook numerical import',new_fits=0,script_sha256=sha(__file__))
    (OUT/'source_manifest.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
