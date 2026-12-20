"""Aggregate a local CSV with pseudonymous participant IDs, without video.

Usage: python web/evaluate_volunteers.py --template web/data/volunteer-study/results.csv
       python web/evaluate_volunteers.py web/data/volunteer-study/results.csv
"""
import argparse,csv,json
from collections import Counter,defaultdict
from pathlib import Path

LABELS={'вы','да','мочь','мы','не','работать','ребёнок','ты','хорошо','человек','школа','я'}
FIELDS=['participant','trial','target','world','world_body']

def main():
    p=argparse.ArgumentParser();p.add_argument('csv_file',nargs='?',type=Path);p.add_argument('--template',type=Path);a=p.parse_args()
    if a.template:
        if a.csv_file:p.error('choose template or a CSV')
        a.template.parent.mkdir(parents=True,exist_ok=True)
        with a.template.open('x',encoding='utf-8',newline='') as f:csv.writer(f).writerow(FIELDS)
        print('Created header-only CSV:',a.template);return
    if not a.csv_file:p.error('specify a CSV or --template')
    with a.csv_file.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        if not set(FIELDS)<=set(reader.fieldnames or []):raise SystemExit('CSV must contain: '+', '.join(FIELDS))
        rows=[{k:(r.get(k) or '').strip().lower() for k in FIELDS} for r in reader]
    if not rows:raise SystemExit('No trials')
    seen=set()
    for num,r in enumerate(rows,2):
        if not r['participant'] or not r['trial']:raise SystemExit(f'Row {num}: participant and trial required')
        key=(r['participant'],r['trial'])
        if key in seen:raise SystemExit(f'Row {num}: duplicate participant and trial')
        seen.add(key)
        if r['target'] not in LABELS|{'other','no_gesture'}:raise SystemExit(f'Row {num}: unknown target {r["target"]!r}')
        for field in ('world','world_body'):
            if r[field] not in LABELS|{'no_output'}:raise SystemExit(f'Row {num}: invalid {field} {r[field]!r}')
    result={'participants':len({r['participant'] for r in rows}),'trials':len(rows),'note':'Descriptive statistics; no estimate of generalization without an appropriate study design.','models':{}}
    for model in ('world','world_body'):
        positives=[r for r in rows if r['target'] in LABELS];negative=[r for r in rows if r['target'] not in LABELS]
        per={}
        for target in sorted(LABELS):
            examples=[r for r in positives if r['target']==target]
            if examples:per[target]={'correct':sum(r[model]==target for r in examples),'total':len(examples)}
        people={}
        for signer in sorted({r['participant'] for r in positives}):
            examples=[r for r in positives if r['participant']==signer]
            people[signer]={'correct':sum(r[model]==r['target'] for r in examples),'total':len(examples)}
        result['models'][model]={'positive_correct':sum(r[model]==r['target'] for r in positives),'positive_total':len(positives),
            'positive_no_output':sum(r[model]=='no_output' for r in positives),
            'negative_emitted_label':sum(r[model]!='no_output' for r in negative),'negative_total':len(negative),
            'per_gesture':per,'per_participant':people}
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
