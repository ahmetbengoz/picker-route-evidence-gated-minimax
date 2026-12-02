"""Optional regeneration from the original DWG after LibreDWG 0.13.4 dwg2dxf conversion.
Usage: python cad_extract.py path/to/layout.dxf
"""
import re
import sys
import hashlib
from pathlib import Path
import pandas as pd
import ezdxf

ROOT=Path(__file__).resolve().parent
def extract(dxf_path):
    doc=ezdxf.readfile(dxf_path)
    assert doc.header['$INSUNITS']==1
    rows=[]
    for e in doc.modelspace().query('MTEXT'):
        if e.dxf.layer!='22 Dimension':
            continue
        x,y,_=e.dxf.insert
        # The four disjoint plan views in the DWG: level one is upper left.
        if x>=6000 or y<=2000:
            continue
        code=e.plain_text().strip()
        if re.fullmatch(r'[A-Z]-\d\d-\d\d',code):
            rows.append((code,x,y))
    df=pd.DataFrame(rows,columns=['location','cad_x_in','cad_y_in']).sort_values(list(('location','cad_x_in','cad_y_in')))
    df.to_csv(ROOT/'routing_layout'/'cad_level1_labels.csv',index=False,float_format='%.8f')
    print(f'{len(df)} label insertions; $INSUNITS = 1 (inch)')
if __name__=='__main__':extract(sys.argv[1])
