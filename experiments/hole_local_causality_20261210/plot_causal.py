"""Summarize the two priority rays without conflating coverage and original geometry."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle
from matplotlib import rcParams

def main():
 root=Path(__file__).resolve().parent
 p='/System/Library/Fonts/STHeiti Light.ttc'
 if Path(p).is_file(): fp=FontProperties(fname=p)
 else: fp=FontProperties(family='Noto Sans CJK SC')
 r={(z['arm'],z['target']):z for z in csv.DictReader((root/'interventions.csv').open())}
 arms=[('bf','原动态 BF16'),('r0','只换中心 latent'),('local','只换各自半径 1 的 latent'),('control','换远处 107 个 latent'),('att_1_0_all_2_both','首步 L0，两处局部全头'),('att_1_0_10_2_shell','首步 L0，壳片附近 head 10'),('att_1_0_all_2_far','首步 L0，远处 107 个 query'),('swap','末步 L0/H5，各自邻区等额补自块'),('att_10-12_0-29_all_2_both','第 10–12 步，两处局部所有层'),('state9','换第 9 步末两处局部状态')]
 colors={'original_quad_hits_pixel':'#cdeadd','near_alternate_surface':'#fce7ba','distant_surface':'#f4c8c9','no_hit':'#e5e7ed'}
 labels={'original_quad_hits_pixel':'原面','near_alternate_surface':'其他近面','distant_surface':'远面','no_hit':'漏底'}
 fig,ax=plt.subplots(figsize=(12.1,6.6));ax.set_xlim(0,12);ax.set_ylim(0,13.4);ax.axis('off')
 def text(x,y,s,sz=11,**kw):ax.text(x,y,s,fontproperties=fp,fontsize=sz,va='center',**kw)
 text(0,12.9,'同一条射线，门控转正后仍可能漏底',20)
 text(0,12.23,'0_img · 动态 BF16 与 SDPA 对照 · 只追踪原孔洞像素的第一条相机射线',10,color='#475569')
 xc=[[4.12,5.08,6.15,7.19],[8.08,9.04,10.12,11.21]]
 text(5.70,11.45,'龟头点 1  |  256³ 门',13,ha='center');text(9.68,11.45,'壳片点 1  |  128³ 门',13,ha='center')
 text(0,10.85,'干预位置',10)
 for xs in xc:
  for x,lab in zip(xs,['门值','原体素','命中','深度差']):text(x,10.85,lab,10,ha='center')
 for j,(key,lab) in enumerate(arms):
  y=10.1-.86*j
  if j%2==0:ax.add_patch(Rectangle((0,y-.40),12,.80,color='#f5f7f9',zorder=-2))
  text(.05,y,lab,10.3)
  for h,site in enumerate(['head_1','shell_1']):
   name=('head_r1' if h==0 else 'shell_r1') if key=='local' else ('swap_12_0_5_2_head' if h==0 else 'swap_12_0_5_2_shell') if key=='swap' else key
   z=r[name,site]; g=z['parent_gate_logit_first_corner']; d=z['signed_depth_difference_in_voxel_pitches'];kind=z['hit_class']; xs=xc[h]
   ax.add_patch(Rectangle((xs[2]-.49,y-.29),.98,.58,color=colors[kind],ec='none',zorder=-1))
   for x,v in zip(xs,[f'{float(g):+.1f}' if g else '—',z['original_final_cell_count']+'/4',labels[kind],f'{float(d):+.2f}' if d else '—']):text(x,y,v,10,ha='center')
 text(0,.96,'深度差以 1024³ 体素宽为单位，负值表示更远。原面要求原四边形实际投影覆盖该像素；其他近面在参考深度 ±4 格以内。',9,color='#475569')
 fig.tight_layout();fig.savefig(root/'causal-two-rays.png',dpi=165,bbox_inches='tight',pad_inches=.18);plt.close(fig)
if __name__=='__main__':main()
