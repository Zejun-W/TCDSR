"""Recompute Table S3, its validation rule and the two paired contrasts. Standard library only."""
import argparse, csv, itertools, json, math, statistics as st
from pathlib import Path
ROOT=Path(__file__).resolve().parent
REF=ROOT/'reference'
def read(path):
    return json.loads(path.read_text(encoding='utf-8'))
def csvrows(filename):
    with (REF/filename).open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))
def check(a,b):
    if not math.isclose(float(a),float(b),abs_tol=1e-12,rel_tol=1e-12):
        raise ValueError((a,b))
def paired(x,y):
    d=[i-j for i,j in zip(x,y)]
    flips=list(itertools.product((1,-1),repeat=len(d)))
    p=sum(abs(sum(a*b for a,b in zip(d,s)))>=abs(sum(d))-1e-12 for s in flips)/len(flips)
    return dict(absolute=st.mean(d),sd=st.stdev(d),relative_pct=(st.mean(x)/st.mean(y)-1)*100,wins=sum(u>0 for u in d),p=p)
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared',type=Path,help='Compare a locally generated prepared.json to the fixed reference')
    args=parser.parse_args()
    plan=read(ROOT/'design.json')
    lock=read(REF/'locked.json')
    summary=read(REF/'summary.json')
    info=read(REF/'prepared.json')
    counts=[info['matrices'][k]['nnz'] for k in ('train','val','test','social')]
    assert counts==[102114,10995,10995,70874] and sum(counts[:3])==info['total']
    assert (info['users'],info['items'])==(3660,9751)
    assert info['views']['full']['documents']==counts[0]
    assert info['views']['masked']['documents']==85226
    if args.prepared is not None:
        if args.prepared.resolve()==(REF/'prepared.json').resolve():
            parser.error("Supply your newly prepared report, not the bundled reference.")
        generated=read(args.prepared)
        for key,value in info.items():
            if generated.get(key)!=value:
                raise ValueError(f"Prepared Ciao report differs from the study reference in {key}")
        print("Ciao preparation matches the reference counts, coordinates and text-view summaries.")
    rows=csvrows('validation.csv')
    val={(r['arm'],int(r['seed']),int(r['epoch'])):float(r['val_N20']) for r in rows}
    assert len(val)==len(rows)==75
    seeds=plan['seeds']
    chosen={}
    for arm in plan['arms']:
        trajectory={e:st.mean(val[arm,s,e] for s in seeds) for e in plan['epochs']}
        for e,v in trajectory.items():
            check(v,lock[arm]['validation'][str(e)])
        chosen[arm]=max(trajectory,key=trajectory.get)
        assert chosen[arm]==lock[arm]['epoch']==summary[arm]['epoch']==55
    tests=csvrows('test_scores.csv')
    scores={(row['arm'],int(row['seed'])):row for row in tests}
    assert len(scores)==len(tests)==15
    values={}
    print("Table S3. Ciao split from source records")
    print("Scorer\tEpoch\tRecall@20 (SD)\tNDCG@20 (SD)")
    for arm,epoch in chosen.items():
        lines=[arm,str(epoch)]
        assert all(int(scores[arm,s]['epoch'])==epoch for s in seeds)
        for key in ('R20','N20'):
            v=values[arm,key]=[float(scores[arm,s][key]) for s in seeds]
            assert all(0<=x<=1 for x in v)
            check(st.mean(v),summary[arm][key])
            check(st.stdev(v),summary[arm][key+'_sd'])
            lines.append(f'{st.mean(v):.6f} ({st.stdev(v):.6f})')
        print('\t'.join(lines))
    print('Contrast\tMetric\tMean difference\tSD\tGain (%)\tWins\tTwo-sided p')
    for x,y in plan['contrasts']:
        for key in ('N20','R20'):
            d=paired(values[x,key],values[y,key])
            if key=='N20':
                for k,v in d.items():
                    check(v,summary[x+'-'+y][k])
            print(f"{x}-{y}\t{key}\t{d['absolute']:.6f}\t{d['sd']:.6f}\t{d['relative_pct']:.2f}\t{d['wins']}\t{d['p']:.4f}")
if __name__=='__main__':
    if not __debug__:
        raise RuntimeError("Run without -O so that checks are enabled.")
    main()
