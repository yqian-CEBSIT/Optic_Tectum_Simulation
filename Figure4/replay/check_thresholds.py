"""Read the executed threshold branches in both original notebooks and compare every population."""
import ast
import json
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
F4=HERE.parent


def read_thresholds(book, cell, names):
    code=json.loads((F4/book).read_text())['cells'][cell]['source']
    tree=ast.parse(''.join(code))
    init=next(c for c in ast.walk(tree) if isinstance(c,ast.ClassDef) and c.name=='Whole_OT')
    body=next(n for n in init.body if isinstance(n,ast.FunctionDef) and n.name=='__init__').body
    thresholds={}
    for n in body:
        if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and isinstance(n.value,ast.Call):
            for kw in n.value.keywords:
                if kw.arg=='V_th':
                    thresholds[n.targets[0].id]=ast.literal_eval(kw.value)
    loop=next(n for n in body if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='ntype')
    def pick(branch,name):
        if isinstance(branch,ast.If):
            code=compile(ast.Expression(branch.test),'notebook threshold','eval')
            taken=branch.body if eval(code,{'__builtins__':{}},{'ntype':name}) else branch.orelse
            return pick(taken[0],name)
        pars=next(k.value.id for k in branch.value.keywords if k.arg is None)
        return thresholds[pars]
    assignment=next(n for n in loop.body if isinstance(n,ast.If) or isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='neuron_group')
    return np.array([pick(assignment,n) for n in names])


def main():
    names=pd.read_csv(F4/'neuron_number.csv').Type
    csv=pd.read_csv(HERE/'notebook_thresholds.csv').pivot(index='population',columns='profile',values='threshold_mV').loc[names]
    records=[]
    for subtype,cell in [('baseline',5),('SL',13),('DL',19)]:
        full=read_thresholds('F4_BD_Total.ipynb',cell,names)
        np.testing.assert_array_equal(full,csv['baseline' if subtype=='baseline' else subtype+'_5HT_activation'])
        if subtype=='baseline':continue
        for block,i in ({'TPN_O':6,'TPN_E':7,'i_TIN':8} if subtype=='SL' else {'TPN_E':12,'TPN_O':13,'e_TIN':14,'i_TIN':15}).items():
            mask=names.str.startswith({'e_TIN':'E_','i_TIN':'I_'}.get(block,block))
            expected=np.where(mask,-50.,full)
            observed=read_thresholds('F4_BD_remove.ipynb',i,names)
            for name in names[observed!=expected]:
                records.append((subtype,block,i,name))
    print('Original blocking cells differing from selective removal:',records)
    print('SL e-TIN targets with nonbaseline threshold:',names[csv.SL_5HT_activation.to_numpy() != -50][lambda s:s.str.startswith('E_')].tolist())
    return records


if __name__=='__main__':main()
