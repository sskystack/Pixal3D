"""Render the bidirectional decoder counterfactuals with explicit base and donor."""
from pathlib import Path
import json
p=Path(__file__).parent
x=json.loads((p/'neighbor_split.json').read_text())
fields=['干预','供体→受体','替换 token 数','首失门 logit','原四角','原面覆盖','射线深度差（格）']
rows=[]
for k,v in x['patches'].items():
 site=k.split('_',1)[0]; target=site+'_1'; q=v['results'][target]; mode='BF16 → SDPA' if 'bf_into_sd' in k else 'SDPA → BF16'; gates=q['gates']['128' if site=='shell' else '256']; dep=q['delta_depth_voxels']
 rows.append([k,mode,str(v['n']),f'{gates[0]:+.3f}' if gates[0] is not None else '上级已缺',str(q['final_cells'])+'/4','是' if q['quad_covers'] else '否','漏底' if dep is None else f'{dep:+.3f}'])
table='| '+' | '.join(fields)+' |\n| '+' | '.join(['---']*len(fields))+' |\n'+''.join('| '+' | '.join(r)+' |\n' for r in rows)
(p/'neighbor-table.md').write_text('# 半径 1 内的局部 latent 移植\n\n'+table+'\n每行只在本点半径 1 内改动列出的 latent。各 Q 块由真实 64-token 邻居布局定义。按 Q 块挑选最终 latent 是 decoder 输入干预，不能单独证明对应 K 路由致因。\n')
