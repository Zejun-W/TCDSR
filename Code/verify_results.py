"""Recalculate the displayed results from per-run scores.
Use Python 3.10 or later. Supply the two Word files and all four CSVs.
The counts include repeated displays of the same result. Assertions are required.
"""
import sys
from pathlib import Path
from collections import Counter, defaultdict
from statistics import mean,stdev
from zipfile import ZipFile
import xml.etree.ElementTree as E
import os,csv,re,itertools,hashlib
dst=Path(__file__).resolve().parent

import argparse
from functools import lru_cache

if not __debug__:
 raise SystemExit("Run without -O so all checks are enabled.")

def xml_text(el):
 return ''.join(node.text or '' for node in el.iter() if node.tag.endswith('}t'))

parser = argparse.ArgumentParser(description="Verify the main and supplementary result tables from CRMSR.")
parser.add_argument("manuscript", type=Path, help="Anonymous manuscript in Word format")
parser.add_argument("supplement", type=Path, help="Separate supplementary document in Word format")
parser.add_argument("csv_dir", nargs="?", type=Path, help="Directory with all four CSVs (default: manuscript directory)")
args = parser.parse_args()
docpath, suppath = args.manuscript.resolve(), args.supplement.resolve()
assets = args.csv_dir.resolve() if args.csv_dir else docpath.parent
if docpath == suppath:
 parser.error("Two separate documents are required.")
readfiles = {docpath, suppath}

# (table, rows including the header, columns, offset to result columns,
#  number of decimal entries). Caption wording and page breaks are immaterial.
main_specs = [
 ('I',4,7,1,None), ('II',4,10,1,None), ('III',20,7,1,204),
 ('IV',12,7,1,132), ('V',6,5,2,30), ('VI',7,4,1,36), ('VII',16,7,1,90)
]
supp_specs = [
 ('S1',13,8,3,66), ('S2',9,5,2,48), ('S3',4,4,2,12), ('S4',7,7,2,60),
 ('S5',10,4,1,54), ('S6',6,4,1,30), ('S7',16,8,3,96), ('S8',13,7,3,72),
 ('S9',7,7,2,30), ('S10',14,5,2,78), ('S11',16,6,2,60),
 ('S12',4,7,1,15), ('S13',4,7,1,15), ('S14',4,7,1,15)
]

def fits(t,spec):
 label,nrows,ncols,offset,numbers = spec
 if len(t)!=nrows or any(len(row)!=ncols for row in t):
  return False
 cells=[v for row in t[1:] for v in row[offset:]]
 if label=='I':
  return all(re.fullmatch(r'\d+',v.replace(',','').replace(' ','')) for v in cells)
 if label=='II':
  return all(re.fullmatch(r'\d*\.?\d+',v) for v in cells)
 return sum(len(re.findall(r'\d+\.\d+',v)) for v in cells)==numbers

def read_document(path,specs):
 with ZipFile(path) as doc:
  xml=E.fromstring(doc.read('word/document.xml'))
 tables = [
   [[xml_text(c).strip() for c in row.findall('{*}tc')] for row in table.findall('{*}tr')]
   for table in xml.iter() if table.tag.endswith('}tbl')
 ]
 ps=[xml_text(el) for el in xml.iter() if el.tag.endswith('}p')]
 candidates=[tuple(i for i,t in enumerate(tables) if fits(t,spec)) for spec in specs]
 for spec,opts in zip(specs,candidates):
  if not opts:
   raise ValueError(f"{path.name}: table {spec[0]} is missing or its dimensions or result count changed. Expected {spec[1]} rows by {spec[2]} columns.")

 @lru_cache(None)
 def choose(j,start):
  if j==len(specs):
   return [()]
  ways=[]
  for i in candidates[j]:
   if i>=start:
    ways.extend((i,)+left for left in choose(j+1,i+1))
    if len(ways)>1:
     break
  return ways[:2]

 sequences=choose(0,0)
 if len(sequences)!=1:
  raise ValueError(f"{path.name}: expected one ordered sequence of tables. Check repeated, reordered or missing tables.")
 chosen=sequences[0]
 print(path.name, 'Word table positions (one-based):', ', '.join(f'{spec[0]}={i+1}' for spec,i in zip(specs,chosen)))
 return [tables[i] for i in chosen],ps

main_tables, main_text=read_document(docpath,main_specs)
supp_tables, supp_text=read_document(suppath,supp_specs)
tabs=main_tables+supp_tables
paras=main_text+supp_text

# The run archive uses Arabic table numbers and canonical method keys.
# Use fixed row order for the method keys because labels may be abbreviated.
# Output any differences explicitly for a manual check of label semantics.
methods = {3: ['EASE', 'GF-CF', 'LightGCN', 'DiffNet++', 'GBSR (fixed)', 'PULSE', 'LightGCN U', 'DiffNet++ U', 'SGSR-VP', 'DALR-U', 'LG-UI', 'ReCAFR-TF', 'RGX-Shared', 'EASE +5', 'GF-CF +5', 'LightGCN +5', 'LG-UI +5', 'PULSE +5', 'CRMSR'], 4: ['Score', 'G0', 'G1', 'G5', 'Profile56', 'G7 (CRMSR)', 'Linear', 'Plain', 'EASE-R', 'LG-0', 'LG-R'], 5: ['UI-0', 'UI-1', 'UI-5', 'UI-56', 'UI-7'], 7: ['UI-0', 'All-20', 'Authors-3', 'Maximum', 'Top-three mean', 'Mean', 'DeepCoNN-Rank', 'NARRE-Rank', 'MPCN-Rank', 'AARM-Topic', 'BEACON-Rank', 'UI-1', 'UI-5', 'UI-7', 'CRMSR (G7)']}
for table_id,keys_in_order in methods.items():
 visible=tabs[table_id-1][1:]
 assert len(visible)==len(keys_in_order)
 for row_id,(row,key) in enumerate(zip(visible,keys_in_order),2):
  if row[0]!=key:
   print(f"Label mapping: table {main_specs[table_id-1][0]} row {row_id}: {row[0]!r} -> {key!r}")


def getcsv(fn):
 path=Path(fn).resolve()
 readfiles.add(path)
 return list(csv.DictReader(path.read_text(encoding='utf-8-sig').splitlines()))
data1=assets/'Supplementary_Data_1.csv'
rows=getcsv(data1)
newcsv=getcsv(assets/'Supplementary_Data_2.csv')
assert len(rows)==1365
# Fixed row offsets for the tables in this submission.
# Read every displayed cell from the supplied document.
headers=[111,125,138,163,181,204,217,325,340,351,357,366,379,388,407,422,438,457,481]
assert [len(t)for t in tabs]==[4,4,20,12,6,7,16,13,9,4,7,10,6,16,13,7,14,16,4,4,4]
map_={base+idx:rr for base,t in zip(headers,tabs) for idx,rr in enumerate(t)}
def fields(i):return map_[i]
def readme(fn):return getcsv(dst/'evidence'/(Path(fn).name+'.csv'))
def dbread(fn):return getcsv(dst/'evidence'/(Path(fn).name+'.csv'))
def prob(delta):
 assert len(delta)==5
 return sum(abs(sum(a*b for a,b in zip(delta,sign)))>=abs(sum(delta))-1e-12 for sign in itertools.product([-1,1],repeat=5))/32
def vv(t,d,k,a='NDCG@20',rule=None,ep=None):
 vals={r['training_seed']:float(r[a]) for r in rows if str(t)in r['paper_table'].split(', ') and r['dataset']==d and r['method']==k and (rule is None or r['score_rule']==rule) and (ep is None or r['epoch_budget']==str(ep))}
 assert len(vals)in [1,5],(t,d,k,rule,ep)
 assert len(vals)==1 or set(vals)==set(map(str,range(2024,2029)))
 return [v for _,v in sorted(vals.items())]
ds=['Ciao','Epinions','Yelp']
def vals(t,*a,**kwargs):
 data=vv(t,*a,**kwargs)
 return mean(data),stdev(data)if len(data)>1 else None
checks=[]
def num(where,s,v):
 s=s.replace(' ',' ').replace('−','-').strip()
 if s in ['—','–']:return
 if '.' in s and '/' not in s:
  dec=len(s.partition('.')[2])
  checks.append((where,s,f"{v:.{dec}f}",v))
def val(where,s,vs):
 a=s.split('±')
 num(where+' mean',a[0],mean(vs))
 if len(a)==2:num(where+' sd',a[1],stdev(vs))
for t,begin,end in [(3,139,157),(4,164,174),(5,182,186),(6,205,210),(7,218,232)]:
 for ln in range(begin,end+1):
  k,*scores=fields(ln)
  if t in methods:k=methods[t][ln-begin]
  if t==5:scores=scores[1:]
  if t==6:k='G5' if ln==205 else 'G5 without match '+str(ln-205)
  for j,d in enumerate(ds):
   for idx,s in enumerate(scores[2*j:2*j+2] if t in [3,4,7] else [scores[j]]):
    a='Recall@20' if t in [3,4] and idx==0 else 'NDCG@20'
    rule=['Alone','Tuned'][idx] if t==7 else None
    val(f"T{t} {k} {d} {idx}",s,vv(t,d,k,a,rule))
for ln in range(326,338):
 d,k,ep,rec,nd,dd,win,p=fields(ln)
 if d:d0=d
 for a,s in [('Recall@20',rec),('NDCG@20',nd)]:
  val(f'S1 {d0} {k} {a}',s,vv('S1',d0,k,a))
 if k in ['UI-0','UI-56']:
  delta=[x-y for x,y in zip(vv('S1',d0,'UI-7'),vv('S1',d0,k))]
  s=dd.rstrip(')').replace(' (','±')
  val(f'S1 {d0} {k}',s,delta)
for ln in range(439,452):
 k,ep,*scores=fields(ln)
 for d,s in zip(ds,scores):
  val(f'S10 {d} {k} {ep}',s,vv('S10',d,k,ep=ep if ep.isdigit() else None))
for ln in range(458,473):
 d,k,*scores=fields(ln)
 if d:d0=d
 for rule,s in zip(['original','cosine','matches 1-5','matches 1-7'],scores):val(f'S11 {d0} {k} {rule}',s,vv('S11',d0,k+' +5' if rule=='matches 1-5'else k,rule=rule))
for ln in range(482,485):
 d,p56,g7,dd,sd,win,p=fields(ln)
 x,y=vv('S12',d,'G7 (CRMSR)'),vv('S12',d,'Profile56')
 val(f'S12 {d} p56',p56,y)
 val(f'S12 {d} g7',g7,x)
 delta=[a-b for a,b in zip(x,y)]
 val(f'S12 {d} delta',dd+'±'+sd,delta)
 pcalc=prob(delta)
 num(f'S12 {d} p',p,pcalc)

def byds(src,d,field='N20',k=None):
 return [float(r[field])for r in readme(src)if r['dataset']==d.lower() and (k is None or k==r['method'])]
for j,d in enumerate(ds):
 tt=readme('source/coverage_all')[j]
 assert [x.replace(',','')for x in fields(112+j)[1:]]==[str(tt[v])for v in ['users','items','train','val','test','social']]
 for f in ['d_raw','d_to_anchor','d_q_pair','d_output','d_q_anchor']:
  r=[r for r in readme('diagnostics/mechanism')if r['dataset']==d.lower()]
  assert all(float(s['d_to_anchor'])<float(s['d_q_anchor'])for s in r)
  vs=[mean(float(q[f])for q in r if q['seed']==str(seed))for seed in range(2024,2029)]
  line={'d_raw':382,'d_to_anchor':384,'d_q_pair':380,'d_output':381,'d_q_anchor':383}[f]
  val(f'S6 {d} {f}',fields(line)[1+j],vs)
 for ln in range(341,345):
  k,budget=fields(ln)[0:2]
  val(f'S2 {d} {k} {budget}',fields(ln)[2+j],[float(r['N20'])for r in readme('audit/extended_runs')if r['dataset']==d.lower()and r['method']==k and r['budget']==budget])
 for ln,k in [(345,'G0'),(348,'G7')]:
  val(f'S2 {d} {k}',fields(ln)[2+j],byds('checks/runs',d,'N20',k))
 val(f'S2 {d} global',fields(346)[2+j],byds('audit/shuffle_runs',d))
 vs=[mean(float(r['N20'])for r in readme('diagnostics/within_runs')if r['dataset']==d.lower() and r['draw']==str(k))for k in range(3)]
 val(f'S2 {d} within',fields(347)[2+j],vs)
 for index,k in enumerate(['No social','No rec.','Direct','G5','G7']):
  for off,metric in enumerate(['R20','N20']):
   vs=byds('checks/runs'if k!='Direct'else 'diagnostics/direct_runs',d,metric,k)
   val(f'S4 {d} {k} {metric}',fields(358+2*j+off)[index+2],vs)
 for q,k in enumerate(['paired','nogate','noalign','uniform','empty','self','dae','text','weak']):
  val(f'S5 {d} {k}',fields(367+q)[1+j],[float(r['N20']) for r in readme('diagnostics/encoder_scores')if r['dataset']==d.lower()and r['tag']==k])
 for q,k in enumerate(['G7','nogate','noalign','uniform','empty']):
  ln=389+j*5+q
  z=sorted((r for r in dbread('pathways/test')if r['dataset']==d.lower()and r['arm']==k),key=lambda r:r['seed'])
  for n,key in enumerate(['encoder_N20','N20']):
   vs=[float(r[key])for r in z]
   val(f'S7 {d} {k} {key}',fields(ln)[3+n],vs)
  if not q:ref=vs
  else:
   delta=[a-b for a,b in zip(ref,vs)]
   val(f'S7 {d} {k} change',fields(ln)[5].strip(')').replace(' (','±'),delta)
   pcalc=prob(delta)
   num(f'S7 {d} {k} p',fields(ln)[7],pcalc)
 for q,k in enumerate(['LightGCN_U','DiffNet++_U','DALR-U','Weak']):
  ln=408+j*4+q
  for digit,cap in enumerate(['60','180']):
   z=sorted((r for r in dbread('budget/scores')if r['dataset']==d.lower()and r['method']==k and r['cap']==cap),key=lambda r:r['seed'])
   vs=[float(r['N20'])for r in z]
   val(f'S8 {d} {k} {cap}',fields(ln)[3+digit],vs)
   if not digit:ref=vs
  delta=[a-b for a,b in zip(vs,ref)]
  val(f'S8 {d} {k} change',fields(ln)[5].strip(')').replace(' (','±'),delta)
 for q,k in enumerate(['G7','LG-R']):
  ln=423+j*2+q
  for h in range(5):
   z=[float(r['val_N20'])for r in dbread('calibration/validation')if r['dataset']==d.lower()and r['arm']==k and float(r['weight'])==h*0.25]
   val(f'S9 {d} {k} {h}',fields(ln)[2+h],z)

c3=getcsv(dst/'evidence/test_scores.csv')
for i,k in enumerate(['G0','Profile56','G7']):
 for j,m in enumerate(['R20','N20']):
  scores=[float(r[m])for r in c3 if r['arm']==k]
  assert len(scores)==5
  val(f'S3 {k} {m}',fields(352+i)[j+2],scores)
  print(k,m,mean(scores),stdev(scores))
for i,d in enumerate(ds):
 for j,k in enumerate(['UI-0','UI-56']):
  x,y=vv('S1',d,'UI-7'),vv('S1',d,k)
  delta=[a-b for a,b in zip(x,y)]
  pcalc=prob(delta)
  num(f'S1 {d} {k} p',fields(327+i*4+j)[7],pcalc)

rw=getcsv(dst/'evidence/validation_by_epoch.csv')
key=lambda x:(x['dataset'].lower(),x['training_seed'],x['permutation_seed'])
seq={(v['dataset'],v['seed'],v['arm'][3:]):v for v in rw if (v['stage']=='first'and v['arm']=='G7')or(v['stage']=='shuffle' and v['arm'] in ['G7_4101','G7_4102','G7_4103']) if v['selected']=='1'}
assert len(seq)==len(newcsv)==60 and set(map(key,newcsv))==set(seq)
for v in newcsv:
 a=seq[key(v)]
 assert a['epoch']==v['selected_scorer_epoch'] and float(a['N20'])==float(v['NDCG@20'])
 assert v['model']=='G7' and v['split']=='validation' and v['paper_section']=='4.3.2'and v['assignment']==('original' if not v['permutation_seed'] else 'within_author_shared')
print('60 rows all exact')
for d in ds:
 for rec in [True,False]:
  subset=[float(v['NDCG@20'])for v in newcsv if v['dataset']==d and (v['assignment']=='original')==rec]
  assert f"{mean(subset):.6f}" in ' '.join(paras), (d, 'missing validation mean', mean(subset))
  print(d,len(subset),mean(subset))



# S13 and S14. Choose a common epoch on the five validation runs before reading test means.
for file_id, first, second, table_index in [(3,'G6','G7',19),(4,'G5-column','G5',20)]:
 records=getcsv(assets/f'Supplementary_Data_{file_id}.csv')
 assert len(records)==150
 table_name='S'+str(table_index-6)
 for rid,d in enumerate(ds,1):
    vals_by_arm=[]
    for arm in [first,second]:
        samples=[r for r in records if r['dataset']==d and r['method']==arm]
        epochs=[4,10,20,35,55]
        seeds=list(range(2024,2029))
        lookup={(int(r['training_seed']),int(r['scorer_epoch'])):r for r in samples}
        assert len(lookup)==len(samples)==25
        best=max(epochs,key=lambda e:mean(float(lookup[k,e]['validation_NDCG@20']) for k in seeds))
        for (_,epoch),r in lookup.items():
            assert int(r['selected'])==int(epoch==best)
            assert all(bool(v)==(epoch==best) for key,v in r.items() if key.startswith('test_'))
        vals_by_arm.append([float(lookup[k,best]['test_NDCG@20'])for k in seeds])
    u,v=vals_by_arm
    delta=[b-a for a,b in zip(u,v)]
    label,mean1,mean2,dd,sd,win,p=tabs[table_index][rid]
    assert d==label and win==str(sum(x>0 for x in delta))+'/5'
    val(f'{table_name} {d} {first}',mean1,u)
    val(f'{table_name} {d} {second}',mean2,v)
    val(f'{table_name} {d} delta',dd+'±'+sd,delta)
    num(f'{table_name} {d} p',p,prob(delta))

print('\nReconciliation of displayed results. The mean column includes deterministic values and mean contrasts.')
print('Table | mean/point | sample SD | two-sided p | total')
offsets=[spec[3]for spec in main_specs[2:]+supp_specs]
keys=['T3','T4','T5','T6','T7']+['S'+str(k)for k in range(1,15)]
assert len({w for w,*_ in checks})==len(checks)==1143
allnums=Counter()
for t,tab,off in zip(keys,tabs[2:],offsets):
 group=[r for r in checks if r[0].split()[0]==t]
 # Independently inventory all displayed decimal values from the result columns
 # and reconcile their signed multiset against the quantities selected for tests.
 # Learning rates, epoch limits, labels, wins and cap counts are excluded.
 raw=[x for row in tab[1:]for cell in row[off:] for x in re.findall(r"[-+]?\d+\.\d+",cell.replace("−","-"))]
 assert Counter(raw)==Counter(q[1]for q in group),(t,raw[:3],len(group))
 cnt=Counter(z[0].split()[-1] for z in group)
 assert not set(cnt)-{'mean','sd','p'}
 allnums.update(cnt)
 print(f"{t:>4} | {cnt['mean']:>10} | {cnt['sd']:>9} | {cnt['p']:>11} | {len(group):>5}")
print(f" All | {allnums['mean']:>10} | {allnums['sd']:>9} | {allnums['p']:>11} | {len(checks):>5}")
bad=[z for z in checks if z[1].lstrip('+')!=z[2]]
if bad: print(bad)
assert not bad
print('All 1143 displayed table entries agree at displayed precision. Repeated results in different tables are separate displays.')
print('The count excludes integer entries, figures and procedural details.')
print('The script checks recorded results without retraining.')
print('\nInput SHA256')
for x in sorted(readfiles, key=lambda path: path.name):
 print(hashlib.sha256(x.read_bytes()).hexdigest(),x.name)
print('\nLocation | observed | recalculated (unrounded)')
for w,s,f,v in checks:print(w,'|',s,'|',v)
print('PASS')

