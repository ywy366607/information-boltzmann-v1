from pathlib import Path
import hashlib,json
p=Path(__file__).resolve().parent
for name,digest in json.loads((p/'manifest.json').read_text()).items():assert hashlib.sha256((p/name).read_bytes()).hexdigest()==digest,name
print('manifest OK')
