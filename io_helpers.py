"""Read shipped reference outputs whether stored as text or gzip."""
from pathlib import Path
import gzip

def output_path(path):
 path=Path(path)
 if path.exists():return path
 alternate=path.with_name(path.name+'.gz')
 if alternate.exists():return alternate
 raise FileNotFoundError(path)

def output_text(path):
 path=output_path(path)
 if path.suffix=='.gz':
  with gzip.open(path,'rt',encoding='utf-8') as f:return f.read()
 return path.read_text(encoding='utf-8')
