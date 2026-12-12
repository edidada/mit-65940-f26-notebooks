"""Fetch the course's original MCUNet archive and inventory the actual contents."""
import hashlib,json,urllib.request,zipfile
from pathlib import Path
out=Path('lab3-predictor-results');out.mkdir(exist_ok=True)
url='https://www.dropbox.com/s/3y2n2u3mfxczwcb/mcunetv2-dev-main.zip?dl=1'
archive=Path('lab3-assets.zip')
try:
    with urllib.request.urlopen(url,timeout=60) as response,archive.open('wb') as dest:
        while chunk:=response.read(1024*1024):dest.write(chunk)
    digest=hashlib.sha256(archive.read_bytes()).hexdigest()
    root=Path('lab3-assets').resolve();root.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        listing=[{'name':i.filename,'bytes':i.file_size,'crc32':i.CRC} for i in z.infolist()]
        for i in z.infolist():assert (root/i.filename).resolve().is_relative_to(root),i.filename
        z.extractall(root)
    (out/'asset-inventory.json').write_text(json.dumps({'course_url':url,'zip_sha256':digest,'zip_bytes':archive.stat().st_size,'zip_crc_pass':True,'entries':listing},indent=2)+'\n')
    print('COURSE_ARCHIVE_DOWNLOADED_AND_CRC_VERIFIED',archive.stat().st_size,digest,flush=True)
    for i in listing:
        if any(x in i['name'] for x in ['acc_dataset','accuracy_predictor','vww_supernet']):print(i,flush=True)
except Exception as e:
    (out/'asset-error.json').write_text(json.dumps({'course_url':url,'error_type':type(e).__name__,'error':str(e)},indent=2)+'\n')
    raise
