"""Fetch the two public course Lab5 documents; no document modifications."""
import hashlib,json,urllib.request,zipfile,xml.etree.ElementTree as ET
from pathlib import Path
out=Path('lab5-official-documents');out.mkdir(exist_ok=True)
files=[('1yquttSVqB-h_v1nL3AlRkc7QuPdcnavs','lab5-instructions.docx'),('1t04rVyodmLKp53rZpq8mmZjdG12sjjGF','lab5-report-template.docx')]
manifest=[]
for file_id,name in files:
 url=f'https://drive.usercontent.google.com/uc?export=download&id={file_id}'
 with urllib.request.urlopen(url,timeout=60) as response:data=response.read()
 path=out/name;path.write_bytes(data)
 with zipfile.ZipFile(path) as archive:
  assert archive.testzip() is None
  tree=ET.fromstring(archive.read('word/document.xml'));ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
  paragraphs=[''.join(t.text or '' for t in p.findall('.//w:t',ns)) for p in tree.findall('.//w:p',ns)]
  (out/(name+'.txt')).write_text('\n'.join(paragraphs)+'\n')
  relationships=ET.fromstring(archive.read('word/_rels/document.xml.rels'))
  links=[r.attrib['Target'] for r in relationships if r.attrib.get('TargetMode')=='External']
 item={'file_id':file_id,'file':name,'download_url':url,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest(),'zip_crc_pass':True,'hyperlinks':links}
 manifest.append(item);print(json.dumps(item,indent=2),flush=True)
(out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
