#!/usr/bin/env python3
"""Check saved results against source hashes, certificates and exact benchmarks."""
import hashlib,json
import numpy as np
import pandas as pd
from io_helpers import output_path
from analysis import SOURCE,OUT

def main():
 a=json.loads((OUT/'data_audit.json').read_text());s=json.loads((OUT/'summary.json').read_text());e=json.loads((OUT/'exact_report.json').read_text())
 for name,expected in a['source_sha256'].items():
  if hashlib.sha256((SOURCE/name).read_bytes()).hexdigest()!=expected:raise AssertionError('Changed source '+name)
 d=pd.read_csv(output_path(OUT/'route_decisions.csv'));p=d[d.primary];m=pd.read_csv(OUT/'method_comparison.csv')
 assert len(p)==5251 and len(p)==s['primary_waves']
 assert int(p.minimax_gate.sum())==2239
 assert int((p.minimax_min_gain < -1e-10).sum())==0
 assert int((p.conventional_min_gain < -1e-10).sum())==1303
 assert float(p.dense_certificate_error.max())<1e-10
 base=p.nn_nominal.sum();gain=100*(p.loc[p.minimax_gate,'nn_nominal']-p.loc[p.minimax_gate,'minimax_nominal']).sum()/base
 assert abs(gain-5.387481212451514)<1e-9
 assert e['serialized_tours_checked']==5251 and e['two_start_exact_objective_count']==97
 assert e['nominal_2opt_exact_count']==230 and e['nominal_n']==250 and e['robust_n']==100
 for field in ['accepted_waves','reversal_waves']:
  assert (m[field]>=0).all()
 result={'source_hashes_checked':4,'primary_waves':len(p),'gated_waves':2239,'gated_reduction_pct':gain,'source_to_certificate_audit':'passed','exact_nominal_cases':250,'exact_robust_cases':100}
 (OUT/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
