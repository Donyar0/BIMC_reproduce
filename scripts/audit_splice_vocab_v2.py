"""Offline verification of V2 chat-generated records; no API, GPU or dataset.
This verifies lexical processing and archived input/output integrity, not
independent LLM calls, factual visual grounding, or absence of prior model knowledge.
"""
import hashlib
import json
from pathlib import Path
from generate_splice_vocab_v2 import TAXONOMY, ATOMS, SOURCES, DOMAINS, COUNTS, families, clean_batch

ROOT=Path(__file__).resolve().parents[1]
DESC=ROOT/'description'
def load(p):return json.loads(p.read_text(encoding='utf-8'))
def blob_sha(p):
    b=p.read_bytes()
    return hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()

def main():
    final=load(DESC/'fscil_llm_visual_atoms_v2.json')
    tax=load(DESC/'v2_chat_taxonomy.json')
    v1=load(DESC/'fscil_llm_visual_atoms_v1.json')
    for rel,sha in final['provenance']['source_blobs'].items():
        assert blob_sha(ROOT/rel)==sha,rel
    for ds,domain in DOMAINS.items():
        t=tax['datasets'][ds]
        base=v1['datasets'][ds]['base_names']
        assert len(base)==COUNTS[ds]
        assert t['input']=={'visual_domain':domain,'base_classes':base}
        assert t['prompt']==TAXONOMY
        taxonomy=families(t['output'])
        ids={r['id'] for r in taxonomy}
        a=load(DESC/f'v2_chat_atoms_{ds}.json')
        assert a['prompt']==ATOMS and len(a['records'])==8
        seen=set();prev=[];kept=[];rejected=[];batches=[]
        for j,rec in enumerate(a['records']):
            source='domain' if j<4 else 'base_discriminative'
            expected={**t['input'],'taxonomy':taxonomy,'source':source,
                      'source_specification':SOURCES[source],'batch':j%4+1,
                      'previous_batches':prev.copy()}
            assert rec['input']==expected,(ds,j)
            assert len(rec['output']['atoms'])==100
            k,r=clean_batch(rec['output'],ids,source,base,seen)
            kept.extend(k);rejected.extend({'batch':j+1,**x} for x in r)
            prev.extend(row['phrase'] for row in rec['output']['atoms'])
            batches.append({'batch':j+1,'source':source,'raw':100,'accepted':len(k),'rejected':len(r)})
        expected={'base_names':base,'taxonomy':taxonomy,'atoms':kept,'batches':batches,'rejected':rejected}
        assert final['datasets'][ds]==expected,ds
        print(ds,'raw=',len(prev),'kept=',len(kept),'rejected=',len(rejected),'PASS')
    print('V2 archived records reproduce the exact final vocabulary; no API used.')

if __name__=='__main__':main()
