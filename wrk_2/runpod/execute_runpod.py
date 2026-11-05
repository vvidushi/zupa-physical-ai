import os, time, argparse
from pathlib import Path
import nbformat
from nbclient import NotebookClient
parser = argparse.ArgumentParser()
parser.add_argument('--approve-training', action='store_true', help='Use only after explicit human approval to start training')
args = parser.parse_args()
root=Path.cwd()
os.environ["ZUPA_PROFILE"]="runpod"
os.environ["ZUPA_RUN_TRAINING"]="1" if args.approve_training else "0"
os.environ["ZUPA_TRAINING_APPROVED"]="1" if args.approve_training else "0"
p=root/"wrk_2/train_m1_tiny.ipynb"
n=nbformat.read(p,as_version=4)
output=root/"runs/act_prep"/f"executed_runpod_{time.strftime('%Y%m%d_%H%M%S')}.ipynb"
output.parent.mkdir(parents=True,exist_ok=True)
def cell_start(cell, cell_index):
    first = cell.get('source', '').splitlines()
    print(f"START cell {cell_index}: {first[0][:100] if first else ''}", flush=True)
def cell_done(cell, cell_index, execute_reply):
    for item in cell.get('outputs', []):
        if item.get('output_type') == 'stream':
            print(item.get('text', ''), end='', flush=True)
    nbformat.write(n, output)
    print(f"SAVED through cell {cell_index}", flush=True)
try:
    NotebookClient(n,timeout=7200,kernel_name="zupa-act-runpod",resources={"metadata":{"path":str(root)}},on_cell_start=cell_start,on_cell_executed=cell_done).execute()
finally:
    nbformat.write(n,output)
    print(f"Executed notebook saved to {output}")
