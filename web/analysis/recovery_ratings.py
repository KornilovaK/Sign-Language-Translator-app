"""Score separate browser exports without feeding annotations back into the filter."""
import json
from collections import Counter
from itertools import combinations
from pathlib import Path
import argparse
from analysis.contact_score import D


def compare(files):
    cases={x['id']:x for x in json.loads((D/'decisions.json').read_bytes())}
    people={}
    for file in files:
        doc=json.loads(Path(file).read_bytes())
        who=doc['reviewer']
        if who in people:
            raise ValueError('Два экспорта одного профиля. Оставьте последнюю версию.')
        ratings={k:x['rating'] for k,x in doc['records'].items()}
        if ratings.keys()-cases.keys() or set(ratings.values())-{'ok','bad','unclear'}:
            raise ValueError('Неизвестная запись или оценка')
        people[who]=ratings
        print(file)
        for group in ('loss','masked','single'):
            for version in (1,2):
                ids=[k for k,x in cases.items() if x['group']==group and (version==1 or x['v2'])]
                print(group,version,dict(Counter(ratings.get(k,'pending') for k in ids)))
    for a,b in combinations(people,2):
        x,y=people[a],people[b]
        shared=x.keys() & y.keys()
        diff=sorted(k for k in shared if x[k]!=y[k])
        print('reviewers',a,b,'agreed',len(shared)-len(diff),'of',len(shared),'disagreements',diff)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('files',nargs='+')
    compare(parser.parse_args().files)
