"""Re-download the adopted Kaggle file with integrity verification."""
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile
from io import BytesIO
import hashlib,json
root=Path(__file__).resolve().parents[1]
url='https://www.kaggle.com/api/v1/datasets/download/kingabzpro/heart-disease-from-cleveland'
with urlopen(url,timeout=90) as r:content=r.read()
with ZipFile(BytesIO(content)) as archive:data=archive.read('Cleveland_hd.csv')
expected=json.loads((root/'data/source_audit.json').read_text())['sha256']
if hashlib.sha256(data).hexdigest()!=expected:
    raise ValueError('Source file changed; review before replacing the adopted data.')
(root/'data/Cleveland_hd.csv').write_bytes(data)
print('Kaggle source downloaded and hash verified.')
