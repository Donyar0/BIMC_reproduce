"""V2 reproducible two-stage LLM vocabulary generation. Run from repo root.
No API calls on --self-test or --mode manual. No images, future class names,
test results, or V1 attribute phrases are included in the generation requests.
The V1 JSON is read solely for the verified base-name lists.
"""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from datetime import datetime, timezone
from urllib.request import Request, urlopen

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'description'/'fscil_llm_visual_atoms_v1.json'
DOMAINS={
    'cifar100':'Broad natural and manufactured object and scene image classification.',
    'cub200':'Fine-grained bird image classification.',
    'miniimagenet':'Broad natural and manufactured object image classification.'}
COUNTS={'cifar100':60,'cub200':100,'miniimagenet':60}
TAXONOMY="""You are a computer vision researcher constructing a reusable visual concept vocabulary for class-incremental image classification.
Given the visual domain and currently seen base classes, identify a suitable taxonomy of visually observable, reusable concept families. Cover the domain broadly, while including potential discriminative information among the base classes. Do not enumerate or infer future benchmark class labels. Do not assume a predefined list of concept families. Avoid redundant families.
Return only a JSON object {"families":[{"id":"f1","name":"...","definition":"...","reason":"..."}]}. Use concise English. Include 6 to 16 distinct families with unique ids."""
ATOMS="""You are a computer vision researcher generating short English visual concept phrases for a fixed sparse concept dictionary.
Use the supplied taxonomy and the source specification. Generate exactly 100 distinct candidate phrases. Each must represent a coherent visually observable property, part, shape, pattern or other reusable visual concept, not a full sentence. Avoid nonvisual facts, behaviors, locations, subjective judgments, class names, and redundant paraphrases. Do not enumerate or infer future benchmark classes. Do not repeat phrases in previous_batches. Do not invent new family ids. Use no more than seven English words per phrase.
Return only a JSON object {"atoms":[{"phrase":"...","family":"f1","source":"domain"}]}. The source value must equal the requested source for every entry."""
SOURCES={'domain':'Generate broad domain-shared visual concepts with potential transfer to unknown categories, not just properties of the supplied classes.',
         'base_discriminative':'Generate reusable visual concepts capturing fine-grained differences among the supplied base classes, not full class descriptions.'}

def canon(s):
    return re.sub(r'[^a-z0-9]+',' ',s.lower()).strip()

def dump(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def exact_json(path,obj):
    if path.exists():
        if json.loads(path.read_text(encoding='utf-8'))!=obj:
            raise ValueError('Existing request differs; use a fresh run directory: '+str(path))
    else:dump(path,obj)

def parse(raw):
    raw=raw.strip()
    if raw.startswith('```'):
        raw=re.sub(r'^\s*```(?:json)?\s*','',raw,flags=re.I)
        raw=re.sub(r'\s*```\s*$','',raw)
    o=json.loads(raw)
    if not isinstance(o,dict):raise ValueError('Expected JSON object')
    return o

def families(o):
    rows=o['families']
    if not isinstance(rows,list) or not 6<=len(rows)<=16:raise ValueError('Expected 6-16 taxonomy families')
    for r in rows:
        if not isinstance(r,dict) or any(not isinstance(r.get(k),str) or not r[k].strip() for k in ('id','name','definition','reason')):
            raise ValueError('Invalid taxonomy family')
    ids=[r['id'] for r in rows]
    if len(set(ids))!=len(ids):raise ValueError('Duplicate family id')
    return rows

def clean_batch(o,ids,source,base_names,seen):
    rows=o['atoms']
    if not isinstance(rows,list) or not 1<=len(rows)<=100:raise ValueError('Expected 1-100 raw atoms (target 100)')
    base=set(map(canon,base_names));keep=[];reject=[]
    for r in rows:
        if not isinstance(r,dict) or not isinstance(r.get('phrase'),str) or r.get('family') not in ids or r.get('source')!=source:
            reject.append({'raw':r,'reason':'invalid_schema'});continue
        p=canon(r['phrase'])
        if not p or len(p.split())>7:reason='empty_or_too_long'
        elif p in base:reason='exact_base_name'
        elif p in seen:reason='canonical_duplicate'
        else:
            seen.add(p);keep.append({'phrase':p,'family':r['family'],'source':source});continue
        reject.append({'raw':r,'reason':reason})
    return keep,reject

def obtain(folder,stem,prompt,inp,args):
    # Immutable exact user prompt. Both modes use identical prompt text.
    folder.mkdir(parents=True,exist_ok=True)
    message=prompt+'\n\nINPUT JSON:\n'+json.dumps(inp,ensure_ascii=False,indent=2)
    request={'model':args.model,'messages':[{'role':'user','content':message}]}
    req=folder/(stem+'.request.json');exact_json(req,request)
    txt=folder/(stem+'.prompt.txt')
    if txt.exists() and txt.read_text(encoding='utf-8')!=message:raise ValueError('Prompt changed')
    txt.write_text(message,encoding='utf-8')
    response=folder/(stem+'.response.json')
    raw=folder/(stem+'.raw.txt')
    if args.mode=='api':
        if not response.exists():
            key=os.environ.get('OPENAI_API_KEY')
            if not key:raise RuntimeError('Set OPENAI_API_KEY locally; never commit or paste the key in chat.')
            req_http=Request('https://api.openai.com/v1/chat/completions',
                data=json.dumps(request).encode(),headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'},method='POST')
            with urlopen(req_http,timeout=300) as f:
                result=json.load(f)
            dump(response,result)
        result=json.loads(response.read_text(encoding='utf-8'))
        choice=result['choices'][0]
        content=choice['message']['content']
        if not isinstance(content,str) or choice.get('finish_reason')!='stop':
            raise ValueError('Incomplete/refused API response preserved: '+str(response))
        if raw.exists() and raw.read_text(encoding='utf-8')!=content:raise ValueError('Raw output does not match API response')
        raw.write_text(content,encoding='utf-8')
    else:
        if not raw.exists():
            print('MANUAL: copy prompt from',txt,'into a fresh model conversation; save entire answer in',raw,flush=True)
            return None
        # Manual responses are user-supplied transcripts, not API provenance.
    return parse(raw.read_text(encoding='utf-8'))

def generate(ds,base,args,root):
    folder=root/ds
    inp={'visual_domain':DOMAINS[ds],'base_classes':base}
    o=obtain(folder,'00_taxonomy',TAXONOMY,inp,args)
    if o is None:return None
    tax=families(o)
    ids={r['id'] for r in tax}
    atoms=[];rejected=[];seen=set();previous=[];stats=[]
    for source in ('domain','base_discriminative'):
        for i in range(1,5):
            stem=f'{source}_{i:02d}'
            o=obtain(folder,stem,ATOMS,{**inp,'taxonomy':tax,'source':source,
                'source_specification':SOURCES[source],'batch':i,'previous_batches':previous},args)
            if o is None:return None
            k,r=clean_batch(o,ids,source,base,seen)
            atoms+=k;rejected.extend({'batch':stem,**x} for x in r)
            previous.extend(x['phrase'] for x in o['atoms'] if isinstance(x,dict) and isinstance(x.get('phrase'),str))
            stats.append({'batch':stem,'raw':len(o['atoms']),'kept':len(k),'rejected':len(r)})
    if not all(any(x['source']==s for x in atoms) for s in SOURCES):
        raise ValueError('One knowledge source is empty; inspect saved outputs, do not silently regenerate')
    dump(folder/'processing.json',{'batches':stats,'rejected':rejected,'final_count':len(atoms)})
    return {'base_names':base,'atoms':atoms,'taxonomy':tax,'batches':stats}

def self_test():
    ids={'f1'};seen=set()
    o={'atoms':[{'phrase':'White-wing bar','family':'f1','source':'domain'},
                {'phrase':'white wing bar','family':'f1','source':'domain'},
                {'phrase':'bird','family':'f1','source':'domain'}]}
    k,r=clean_batch(o,ids,'domain',['bird'],seen)
    assert len(k)==1 and len(r)==2 and k[0]['phrase']=='white wing bar'
    assert parse('```json\n{"a":1}\n```')=={'a':1}
    print('V2 deterministic processing self-test PASS')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['api','manual'],default='manual')
    p.add_argument('--model',help='Exact API model ID, or user-reported manual model label')
    p.add_argument('--run-dir',default='output/splice_llm_vocab_v2/run01')
    p.add_argument('--self-test',action='store_true')
    a=p.parse_args()
    if a.self_test:self_test();return
    if not a.model:p.error('--model is required; record the real generation model')
    root=Path(a.run_dir);root.mkdir(parents=True,exist_ok=True)
    source=json.loads(BASE.read_text(encoding='utf-8'))
    base={ds:source['datasets'][ds]['base_names'] for ds in DOMAINS}
    assert all(len(base[ds])==COUNTS[ds] for ds in DOMAINS)
    protocol={'version':'v2.0','model_requested_or_reported':a.model,'mode':a.mode,
        'domain':DOMAINS,'base_names':base,'taxonomy_prompt':TAXONOMY,'atom_prompt':ATOMS,
        'sources':SOURCES,'candidate_budget_per_source':400,'batch_size':100,
        'decoding':'provider defaults; request contains no temperature or seed',
        'base_source':'V1 file base_names only; verified against runtime DatasetManager at evaluation',
        'postprocessing':'canonical lowercase ASCII words, <=7 words, exact base name exclusion, exact dedup; no semantic or image screening'}
    exact_json(root/'protocol.json',protocol)
    data={}
    for ds in DOMAINS:
        d=generate(ds,base[ds],a,root)
        if d is None:return
        data[ds]=d
        print(ds,'accepted',len(d['atoms']),flush=True)
    hashes={str(f.relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest()
            for f in sorted(root.rglob('*')) if f.is_file() and f.name!='vocab_v2.json'}
    result={'schema':1,'provenance':{'generator':a.model,'mode':a.mode,'protocol':'v2.0',
        'raw_artifact_sha256':hashes,'method':'two-stage fixed prompts; four batches per source; no rule combinations; API defaults or manual transcript',
        'quality':'deterministic lexical screening only; not image verified'},'datasets':data}
    exact_json(root/'vocab_v2.json',result)
    print('V2 completed:',root/'vocab_v2.json',flush=True)

if __name__=='__main__':main()
