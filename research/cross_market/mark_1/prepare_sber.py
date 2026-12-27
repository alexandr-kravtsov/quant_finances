"""Make a separate SBER baseline notebook from the unchanged Mark 6.4 protocol."""
from pathlib import Path
import argparse,json,hashlib,re,datetime
import nbformat

def prepare(root,test_start):
    datetime.date.fromisoformat(test_start)
    root=Path(root).resolve();original=root/'research/tradeflow/mark_6/order_flow_mark_6.4.ipynb';raw=original.read_bytes();n=nbformat.reads(raw.decode('utf-8'),as_version=4)
    c=next(x for x in n.cells if x.cell_type=='code');s=c.source
    s=s.replace("TICKER=setup.symbol()","TICKER='SBER'")
    s,count=re.subn(r"(?m)^TICKER=['\"][A-Z]+['\"]([^\n]*)$",r"TICKER='SBER'\1",s);assert count==1
    s=s.replace("TICKER=os.environ.get('JERICHON_SYMBOL',TICKER)","")
    if "clock.out6(ROOT,TICKER)" in s:
        s=s.replace("clock.out6(ROOT,TICKER)","clock.scope(ROOT/'research/cross_market/mark_1/outputs/sber_baseline')/TICKER")
    else:
        old="ROOT/'research/tradeflow/mark_6/outputs/mark_6_4'/TICKER";assert s.count(old)==1;s=s.replace(old,"ROOT/'research/cross_market/mark_1/outputs/sber_baseline'/TICKER")
    s,count=re.subn(r'(?m)^FRESH_TEST_START=None[^\n]*$',f'FRESH_TEST_START={test_start!r} # predeclared holdout',s);assert count==1;c.source=s
    n.cells.insert(0,nbformat.v4.new_markdown_cell('# SBER baseline — frozen original protocol\nTest start predeclared: '+test_start+'\nDo not choose date/strategy after seeing Test.'))
    n.cells.append(nbformat.v4.new_code_cell("from shutil import copy2\nDEST=ROOT/'research/cross_market/mark_1/bundles/SBER'/clock.mode()\nDEST.mkdir(parents=True,exist_ok=True)\nfor filename in ['SBER_strategy.json','SBER_model.pkl']:\n    p=DEST/filename\n    if p.exists(): raise FileExistsError('Archive previous baseline explicitly before publishing another')\nfor filename in ['SBER_strategy.json','SBER_model.pkl']:\n    copy2(EXPORT_DIR/filename,DEST/filename)\nprint(DEST)"))
    for cell in n.cells:
        if cell.cell_type=='code':cell.outputs=[];cell.execution_count=None
    dest=root/'research/cross_market/mark_1/04_sber_baseline_generated.ipynb';dest.parent.mkdir(parents=True,exist_ok=True);nbformat.write(n,dest)
    dest.with_suffix('.manifest.json').write_text(json.dumps(dict(source=str(original),source_sha256=hashlib.sha256(raw).hexdigest(),test_start=test_start,changes=['ticker','output directory','predeclared test start','separate bundle publish'],trained=False),indent=2),encoding='utf-8');return dest
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',default='.');p.add_argument('--test-start',required=True);a=p.parse_args();print(prepare(a.root,a.test_start))
