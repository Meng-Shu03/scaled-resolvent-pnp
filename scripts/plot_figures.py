"""Plot Figure 3 and certificate traces without GPU, image data or weights.

Figure 2 requires --run-root pointing to a completed external/restricted rerun
and --assets pointing to frozen observation assets; both flags must be supplied.
"""
import argparse,csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
REPO=Path(__file__).resolve().parents[1]
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(fig,out,name):
    fig.savefig(out/(name+'.pdf'),bbox_inches='tight')
    fig.savefig(out/(name+'.png'),dpi=180,bbox_inches='tight');plt.close(fig)
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=REPO/'reproduced/figures')
    ap.add_argument('--run-root',type=Path);ap.add_argument('--assets',type=Path)
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if bool(a.run_root)!=bool(a.assets):ap.error('Figure 2 requires both --run-root and --assets')
    plt.rcParams.update({'font.size':11,'axes.titlesize':12,'legend.fontsize':9})
    fig,axes=plt.subplots(2,2,figsize=(11.6,7.5),layout='constrained')
    labels=['scaled_tau0333','scaled_tau0667','scaled_tau1200','direct_tau0667']
    names=['Scaled, tau=1/3','Scaled, tau=2/3','Scaled, tau=1.2','Direct, tau=2/3']
    for i,task in enumerate(['deblur','inpaint']):
        for label,name in zip(labels,names):
            rr=rows(REPO/'figure_data/figure3'/(task+'_'+label+'.csv'))
            y=[float(r['target_inclusion_rms']) for r in rr]
            for j,xkey in enumerate(['iteration','calls']):axes[i,j].semilogy([float(r[xkey]) for r in rr],y,label=name)
        for j in range(2):
            ax=axes[i,j];ax.axhline(1e-7,color='gray',ls=':',lw=1)
            ax.set(xlabel='Outer iterations' if j==0 else 'Cumulative denoiser calls',ylabel='Target inclusion residual (RMS)',title=('Deblurring' if i==0 else 'Inpainting'))
            ax.grid(alpha=.2);ax.legend()
    save(fig,a.out,'figure3')
    rr=rows(REPO/'results/certificate_validation/network_trace.csv')
    selected=rr[0]['sample_key'];fig,axes=plt.subplots(2,3,figsize=(11.6,6.7),layout='constrained')
    for ax,t in zip(axes.flat,[.2,.4,.8,1.5,2,5]):
        group=[r for r in rr if r['sample_key']==selected and float(r['t'])==t]
        k=[int(r['inner_iteration']) for r in group]
        ax.semilogy(k,[float(r['residual_rms']) for r in group],label='Equation residual')
        ax.semilogy(k,[float(r['output_error_ref_rms']) for r in group],'--',label='Error to reference')
        ax.set(xlabel='Inner iteration',ylabel='RMS',title=f't = {t:g}');ax.grid(alpha=.2);ax.legend()
    save(fig,a.out,'certificate_example')
    if a.run_root:
        manifest=json.loads((REPO/'restoration/formal_inputs/fne_external_20261014/manifest.json').read_text())
        entry=manifest['images'][0];stem=Path(entry['file']).stem
        fig,axes=plt.subplots(2,4,figsize=(12,6.6),layout='constrained')
        def image(x):return np.clip(np.asarray(x).squeeze().transpose(1,2,0)[:,:,::-1],0,1)
        gt=np.load(a.assets/'restoration'/entry['ground_truth']['path'],allow_pickle=False)
        for i,task in enumerate(['deblur','inpaint']):
            obs=np.load(a.assets/'restoration'/entry[task]['0.01']['observation']['path'],allow_pickle=False)
            pictures=[gt,obs];metrics=[None,None]
            for label in ['direct_tau0400','warm_tau0400']:
                folder=a.run_root/'formal_results/fne_external_20261014/restricted'/task/stem/label
                with np.load(folder/'final_state.npz',allow_pickle=False) as z:pictures.append(z['x'])
                metrics.append(json.loads((folder/'summary.json').read_text()))
            for j,(pic,title,m) in enumerate(zip(pictures,['Ground truth','Observation','Direct (tau=0.4)','Scaled warm (tau=0.4)'],metrics)):
                ax=axes[i,j];ax.imshow(image(pic));ax.set_title(title);ax.set_xticks([]);ax.set_yticks([])
                if j==0:ax.set_ylabel('Deblurring' if task=='deblur' else 'Inpainting')
                if m:ax.text(.02,.02,f"PSNR {m['final_psnr']:.4f} dB\nSSIM {m['final_ssim']:.6f}",transform=ax.transAxes,fontsize=9,bbox={'facecolor':'white','alpha':.8,'edgecolor':'none'})
        save(fig,a.out,'figure2')
    print('Plots written to',a.out.name)
if __name__=='__main__':main()
