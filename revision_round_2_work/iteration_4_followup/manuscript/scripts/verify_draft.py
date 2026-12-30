"""Verify cross-document locations and consistency. This is not an independent audit."""
from pathlib import Path
import fitz, json, re
from build_submission_worktree import digest, root, out, build, stem, source, baseline

def inventories():
    status={}
    for name,n in [('release_validation.json',101),('archive_inputs.sha256.json',114)]:
        saved=root/'evidence'/name
        old=root/'../../iteration_3'
        assert digest(saved)==digest(old/name)
        rows=json.loads(saved.read_text())
        rows=rows.get("sha256",rows)
        assert len(rows)==n
        status[name]=[k for k,v in rows.items() if digest(old/k)!=v]
    (build/'inventory_check.json').write_text(json.dumps(status,indent=2)+'\n')
    print('Inventory mismatches',status)
    assert not any(status.values())

def main():
    pdf={}
    report={'status':'build checked, author approval pending','baseline_sha256':digest(baseline),'documents':{}}
    for file in sorted(out.glob('*.pdf')):
        doc=fitz.open(file)
        name=file.stem[len(stem)+1:]
        pages=[p.get_text() for p in doc]
        assert all('AUDIT-REVISED DRAFT' not in t and '??' not in t and '\ufffd' not in t for t in pages),file
        pdf[name]=pages
        report['documents'][name]={'pages':len(pages),'sha256':digest(file)}
    assert set(pdf) == {'clean', 'marked', 'response_to_reviewers', 'cover_letter', 'supplement'}
    assert len(pdf['clean']) == len(pdf['marked'])
    assert len(pdf['cover_letter']) == 1
    assert all(f'S{i}\n' in '\n'.join(pdf['supplement']) for i in range(1,8))
    aux=(build/'clean/main.aux').read_text()
    expected={'chewVisibleLightPositioningBased2024':23,'amstersInDepthAnalysisUnmodulated2019':24,
              'chenIONet2018':17,'haarnojaBackprop2016':18,'niehorsterAccuracyPrecisionPosition2017':29,'bauerVive2021':30}
    for k,v in expected.items():
        assert r'\bibcite{'+k+'}{'+str(v)+'}' in aux
    labels=dict((k,(n,int(p))) for k,n,p in re.findall(r'\\newlabel\{(.*?)\}\{\{(.*?)\}\{(\d+)\}',aux))
    for key in ('prior_robotic_vlp','targets_inputs','all_path_performance_grid','paired',
                'stress_test','folds','handover','density'):
        assert 'tab:'+key in labels
    for key in ('eq:axlex','eq:axley','fig:data_overview','fig:capture_errors','fig:confirmation'):
        assert key in labels
    reply=(root/'response/response_to_reviewers.md').read_text()
    ids=set(re.findall(r'^## (R[12]\.\d[ab]?) ',reply,re.M))
    assert ids==set('R1.1 R1.2 R1.3a R1.3b R1.4 R1.5 R2.1 R2.2 R2.3 R2.4 R2.5 R2.6 R2.7'.split())
    assert all(i in ' '.join(pdf['response_to_reviewers']) for i in ids)
    locations = re.findall(r'^\*\*Locations\*\*.*$', reply, re.M)
    assert len(locations) == len(ids) + 1
    actual = {key: labels[key][0] for key in (
        'tab:folds','tab:paired','tab:stress_test','tab:handover','tab:density',
        'fig:confirmation','fig:capture_errors','sec:paired','subsec:simulated_robot_capture',
        'subsec:initialization_errors','subsec:source_gain_sensitivity')}
    assert list(actual.values()) == ['VII','VIII','IX','X','XI','8','9','VIII-E','VIII-F','VIII-G','VIII-H'],actual
    (build/'location_check.txt').write_text('\n'.join(locations)+'\n')
    report['response_locations'] = actual
    for n in ['clean','marked','response_to_reviewers','cover_letter']:
        s=' '.join(pdf[n])
        for word in ['27.48','17.05','3.18','1.54','129','147']: assert word in s,(n,word)
    for n in ['clean','marked','response_to_reviewers']:
        for word in ['32.45','19.92','19.28']:
            assert word in ' '.join(pdf[n]),(n,word)
    for word in ['43.94','15.97','10.92','27.13','6.88','2.79','30.98','2.87','26.69','10.42','146','83.42','14.67','2.96','58.38','27.54','11.40','28.08','17.44']:
        assert word in ' '.join(pdf['clean']),word
    for name in ['supplement','response_to_reviewers']:
        for number in ('27.27','19.41','0.107','0.009'):
            assert number in ' '.join(pdf[name]), (name, number)
    for line in ('clean/main','supplement/supplement','response/cover_letter','response/response_to_reviewers'):
        text=(build/(line+'.log')).read_text(errors='replace')
        assert not re.search(r'undefined|multiply defined|Missing character|^!|Overfull \\hbox.*in paragraph',text,re.M),line
        if line!='clean/main':assert 'Overfull' not in text,line
    z=out.parent/(stem+'_source.zip')
    assert digest(z) in (build/'bundle_check.txt').read_text()
    report['source_zip_sha256']=digest(z)
    supp=out.parent/(stem+'_supplement_files.zip')
    assert digest(supp) in (build/'supplement_check.txt').read_text()
    report['supplement_zip_sha256']=digest(supp)
    (build/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
    files=[p for d in ('source','supplement','response','scripts','output','evidence') for p in (root/d).rglob('*') if p.is_file() and p.name!='.DS_Store']
    (build/'audit_revised.sha256').write_text(''.join(f'{digest(f)}  {f.relative_to(root)}\n' for f in sorted(files)))
if __name__=='__main__':
    main()
