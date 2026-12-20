"""Make a reproducible signer-stratified manifest; retain source glosses."""
import json
from collections import Counter, defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / 'data/slovo-full-study'
SOURCE = DATA / 'manifest-stratified-draft.json'
OUT = DATA / 'manifest.json'
BACKUP = DATA / 'manifest-before-audit.json'
MAPPING = {'веселый': 'весёлый', 'желтый': 'жёлтый'}

def main():
    original = json.loads(OUT.read_text(encoding='utf8'))
    if not BACKUP.exists():
        BACKUP.write_text(json.dumps(original, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    data = json.loads(SOURCE.read_text(encoding='utf8'))
    data['original_labels'] = data['labels']
    data['label_normalization_map'] = MAPPING
    data['label_normalization_note'] = 'Orthographic variants only; source gloss is retained. Semantic equivalence remains to be checked.'
    labels = sorted({MAPPING.get(s['gloss'], s['gloss']) for s in data['samples']})
    targets = {name: i for i, name in enumerate(labels)}
    data['labels'] = labels
    data['draft'] = False
    data['splitting'] = 'Signer-disjoint grouped split, optimized for class coverage; no_event paired with original video by signer.'
    for sample in data['samples']:
        sample['source_gloss'] = sample['gloss']
        sample['training_label'] = MAPPING.get(sample['gloss'], sample['gloss'])
        sample['target_id'] = targets[sample['training_label']]
    parts = ('train', 'val', 'test')
    people = {part: {s['signer_id'] for s in data['samples'] if s['partition'] == part} for part in parts}
    for i, a in enumerate(parts):
        for b in parts[i+1:]:
            assert people[a].isdisjoint(people[b])
    ids = {s['video_id']: s for s in data['samples']}
    assert len(ids) == len(data['samples'])
    for s in data['samples']:
        if s['video_id'].startswith('no') and s['video_id'][2:] in ids:
            assert s['partition'] == ids[s['video_id'][2:]]['partition']
    counts = defaultdict(Counter)
    for s in data['samples']:
        counts[s['training_label']][s['partition']] += 1
    assert all(all(counts[label][part] for part in parts) for label in labels)
    OUT.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    report = ['# Классы и разбиение', '',
      'Разбиение по исполнителям; все исходные записи сохранены. Метки `веселый` / `весёлый` и `желтый` / `жёлтый` объединены по написанию, исходная метка сохранена. Равенство жестов нужно дополнительно проверить.', '',
      '| Метка для обучения | Исходные метки | Train | Val | Test |', '|---|---|---:|---:|---:|']
    for label in labels:
        sources = sorted({s['source_gloss'] for s in data['samples'] if s['training_label'] == label})
        label_escaped = label.replace('|', '\\|')
        report.append(f"| {label_escaped} | {', '.join(sources)} | {counts[label]['train']} | {counts[label]['val']} | {counts[label]['test']} |")
    (DATA/'КЛАССЫ_И_РАЗБИЕНИЕ.md').write_text('\n'.join(report)+'\n', encoding='utf8')
    print('labels',len(labels),'records',len(data['samples']))
    for part in parts:
        print(part, sum(s['partition'] == part for s in data['samples']), 'signers', len(people[part]))
    for label in ('я', 'Я', 'Привет!', 'весёлый', 'жёлтый', 'no_event'):
        print(label, dict(counts[label]))

if __name__ == '__main__':
    main()
