"""Verify archived numerical records using only the Python standard library."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics


def read_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',type=Path,required=True)
    ap.add_argument('--report',type=Path)
    args=ap.parse_args()
    root=args.data.resolve()
    errors=[]
    manifest=root/'file_manifest.csv'
    if manifest.exists():
        for row in read_csv(manifest):
            p=root/row['path']
            if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=row['sha256']:
                errors.append('Hash mismatch: '+row['path'])
    cert=root/'certificate_validation'
    rows=read_csv(cert/'network_trace.csv')
    summary=read_csv(cert/'network_summary.csv')
    refs=read_csv(cert/'network_references.csv')
    if len(rows)!=1638:errors.append('Expected 1638 network records')
    cases={(r['sample_key'],float(r['t'])) for r in rows}
    if len(cases)!=96:errors.append('Expected 96 network cases')
    if len({r['sample_key'] for r in rows})!=16:errors.append('Expected 16 trajectory inputs')
    ratios=[];upper=[]
    for r in rows:
        c=float(r['residual_rms']);e=float(r['output_error_ref_rms']);b=float(r['reference_certificate_rms'])
        if not (c>0 and all(math.isfinite(v) for v in (c,e,b))):
            errors.append('Invalid network row');continue
        ratios.append(e/c);upper.append((e+b)/c)
        if (e+b)>c:errors.append('Reference-aware certificate violation')
        if not math.isclose((e+b)/c,float(r['certified_upper_ratio']),rel_tol=1e-12,abs_tol=1e-15):
            errors.append('Stored upper ratio mismatch')
    table9=[]
    for r in summary:
        t=float(r['t']);group=[x for x in rows if float(x['t'])==t]
        by_input={}
        for x in group:by_input.setdefault(x['sample_key'],[]).append(x)
        mean_calls=statistics.mean(max(int(x['inner_iteration']) for x in v) for v in by_input.values())
        median=statistics.median(float(x['output_error_ref_rms'])/float(x['residual_rms']) for x in group)
        maximum=max(float(x['output_error_ref_rms'])/float(x['residual_rms']) for x in group)
        for value,key in [(mean_calls,'mean_trace_calls'),(median,'median_error_to_certificate_ratio'),(maximum,'max_error_to_certificate_ratio')]:
            if not math.isclose(value,float(r[key]),rel_tol=1e-12,abs_tol=1e-14):errors.append('Scale summary mismatch: '+str(t)+' '+key)
        table9.append(dict(t=t,q=abs(1-t)/(1+t),mean_calls=mean_calls,median_ratio=median,maximum_ratio=maximum))
        for v in by_input.values():
            last=max(v,key=lambda x:int(x['inner_iteration']))
            if float(last['residual_rms'])>1e-8:errors.append('Terminal tolerance failure')
    if len(refs)!=96 or max(float(r['reference_certificate_rms']) for r in refs)>1e-13:
        errors.append('Reference precision/count mismatch')
    analytic=read_csv(cert/'analytic_trace.csv')
    analytic_cases={(r['case'],float(r['t'])) for r in analytic}
    if len(analytic_cases)!=12:errors.append('Expected 12 analytical cases')
    for r in analytic:
        e=float(r['exact_output_error_rms']);c=float(r['certificate_rms'])
        if e>c*(1+2e-10)+2e-14:errors.append('Analytical tolerance violation')
    inventory={}
    for name in ('fne_external_20261014','fne_soft_model_full_20261014','official_fne_locked_deblur_20261013','official_fne_locked_inpaint_20261013','certified_fne_locked_full_20261014'):
        # Exclude aggregated analysis/summary.json from per-run counts.
        inventory[name]=sum(1 for p in (root/'formal_results'/name).rglob('summary.json') if 'analysis' not in p.relative_to(root/'formal_results'/name).parts)
    for name,expected in [('fne_external_20261014',1140),('fne_soft_model_full_20261014',196),('certified_fne_locked_full_20261014',140)]:
        if inventory[name]!=expected:errors.append('Per-run summary count mismatch: '+name)
    report={'passed':not errors,'verification_kind':'archived-data audit, not GPU inference',
            'network_cases':len(cases),'network_records':len(rows),'analytic_cases':len(analytic_cases),
            'maximum_error_to_certificate_ratio':max(ratios),'maximum_reference_aware_ratio':max(upper),
            'maximum_reference_certificate_rms':max(float(r['reference_certificate_rms']) for r in refs),
            'table9_recomputed':table9,'per_run_summary_counts':inventory,'errors':errors}
    text=json.dumps(report,indent=2)
    print(text)
    if args.report:args.report.write_text(text+'\n',encoding='utf-8')
    if errors:raise SystemExit(1)


if __name__=='__main__':main()
