"""Render publication-size PNGs, vector PDFs and small previews from landscape-level data."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from derive import load
book = None
from matplotlib.lines import Line2D
from matplotlib import colors as mc
from matplotlib.ticker import FuncFormatter
import settings as cfg
from analysis import read, summaries, budgets, rates

INK = '#152C3F'
MID = '#465D6B'
GRID = '#DAE3E7'
PALETTE = {0: '#364754', .25: '#008574', .5: '#065F97', .75: '#C54C1A', 1.: '#835393'}
STYLES = {0:'--',.25:(0,(5,1.8)),.5:'-',.75:'-',1.:(0,(1.5,1.35))}
MARKS = {0:'o',.25:'^',.5:'o',.75:'s',1.:'D'}
plt.rcParams.update({
    'font.family':'DejaVu Sans','font.size':10.5,'axes.labelsize':11,
    'axes.labelweight':'bold','axes.labelcolor':INK,'text.color':INK,
    'axes.edgecolor':MID,'xtick.color':MID,'ytick.color':MID,
    'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,
    'axes.spines.bottom':False,'xtick.major.size':0,'ytick.major.size':0,
    'xtick.major.pad':8,'ytick.major.pad':7,'axes.axisbelow':True,
    'lines.solid_capstyle':'round','pdf.fonttype':42,'ps.fonttype':42,
    'savefig.facecolor':'white','figure.facecolor':'white',
})


def save(fig, key):
    cfg.FIGURES.mkdir(exist_ok=True)
    for fmt,dpi in [('png',300),('pdf',300)]:
        fig.savefig(cfg.FIGURES/f'{key}.{fmt}',dpi=dpi)
    fig.savefig(cfg.FIGURES/f'{key}_preview.png',dpi=112)
    if book is not None:
        book.savefig(fig)
    plt.close(fig)


def header(fig,title,note):
    fig.text(.045,.947,title,fontsize=20.5,weight='bold',va='top')
    fig.text(.046,.866,note,fontsize=11.8,color=MID,va='top')


def keyline(fig, rs, y=.775):
    handles = [Line2D([0],[0],color=PALETTE[p],linestyle=STYLES[p],lw=2.5,
                      marker=MARKS[p],markersize=6.0,markeredgecolor='white',
                      label='No advice' if p==0 else f'{p:.0%} uptake') for p in rs]
    fig.legend(handles=handles,ncol=len(rs),loc='center',bbox_to_anchor=(.5,y),
               borderaxespad=0,fontsize=11.5,frameon=False,columnspacing=2.5)


def panel(ax,title,description,top=1.18):
    ax.text(0,top,title,transform=ax.transAxes,fontsize=13,weight='bold',va='top')
    ax.text(0,top-.105,description,transform=ax.transAxes,fontsize=10.15,color=MID,va='top')
    ax.grid(axis='y',color=GRID,linewidth=.9)


def signed(val, digits=3):
    return ('0' if abs(val)<1e-9 else f'{val:+.{digits}f}').replace('-','−')


def gap(ax,x,v,p,marks=None,group=0):
    m,h = summaries(v)
    y,e = m[group],h[group]
    c = PALETTE[p]
    ax.fill_between(x,y-e,y+e,color=c,alpha=.15,lw=0)
    ax.plot(x,y,color=c,lw=2.25,ls=STYLES[p],
            marker=MARKS[p] if marks is not None else None,markevery=marks,
            mec='white',mew=1,ms=7,zorder=4)
    return y,e


def highlight(ax,x,y,s,dx,dy,color,align='left'):
    ax.annotate(s,xy=(x,y),xytext=(dx,dy),textcoords='offset points',
                fontsize=10.4,fontweight='bold',ha=align,va='center',color=color,
                arrowprops=dict(arrowstyle='-',color=color,lw=.9,shrinkA=2,shrinkB=3),
                bbox=dict(facecolor='white',edgecolor='none',alpha=.90,pad=1.5),zorder=6)


def three_horizons(d):
    fig,axes=plt.subplots(1,3,figsize=(14.8,6.6))
    fig.subplots_adjust(left=.067,right=.975,bottom=.213,top=.6,wspace=.30)
    header(fig,'Heavy use of AI advice can reverse an early training lead',
           'Best fitness with training advice minus best fitness without it. Positive values favor the advised group. All tests are unaided.')
    keyline(fig,[.5,.75],.781)
    panels=[
        ('A   During training','Advice remains available for 500 moves.','Training step',
         np.arange(501),[0,100,200,300,400,500],[-.05,0,.05,.10,.15],(-.057,.19),[100,500]),
        ('B   After different training budgets','Each test allows exactly 100 moves.','Training steps before test',
         budgets,budgets,[0,.01,.02,.03],(-.003,.031),list(range(6))),
        ('C   Within the same test','Testing follows 500 training moves.','Unaided test step',
         np.arange(101),[0,20,40,60,80,100],[-.01,0,.01,.02,.03],(-.015,.035),[10,100])]
    for i,(ax,(title,note,xlabel,x,xt,yt,yl,marks)) in enumerate(zip(axes,panels)):
        panel(ax,title,note,top=1.207)
        ax.axhline(0,c=MID,lw=1.15,zorder=1)
        ax.set(xticks=xt,yticks=yt,ylim=yl,xlim=(-.02*x[-1],x[-1]*1.025))
        ax.set_xlabel(xlabel,labelpad=11)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda val,pos:signed(val,2)))
        for p in [.50,.75]:
            delta = [d[p]['train'][:,:,0]-d[0]['train'][:,:,0],
                     d[p]['scalar'][:,:,:,0]-d[0]['scalar'][:,:,:,0],
                     d[p]['trajectories'][:,:,-1]-d[0]['trajectories'][:,:,-1]][i]
            y,h = gap(ax,x,delta,p,marks)
            if p == .75:
                if i==0:
                    c = np.flatnonzero(y<0)[0]
                    highlight(ax,c,y[c],f'Falls behind at {c}',20,43,PALETTE[p])
                if i==1:
                    highlight(ax,500,y[-1],signed(y[-1],4),-12,-26,PALETTE[p],'right')
                if i==2:
                    c = np.flatnonzero(y>0)[0]
                    highlight(ax,c,y[c],f'Pulls ahead at {c}',19,-31,PALETTE[p])
            if i==1 and p==.5:
                highlight(ax,500,y[-1],signed(y[-1],4),-14,20,PALETTE[p],'right')
    fig.text(.045,.061,'Shading shows pointwise 95% intervals for paired differences. Each rate uses 200 landscapes and 20,000 learners. The five K levels receive equal weight.',
             color=MID,fontsize=10)
    save(fig,'01_three_horizons')


def levels(ax,x,y,p,markevery=None):
    ax.plot(x,y,color=PALETTE[p],lw=2.3,ls=STYLES[p],marker=MARKS[p],markevery=markevery,
            ms=7,mec='white',mew=1,zorder=4)


def test_timing(d):
    fig = plt.figure(figsize=(12.4,8.85))
    fig.text(.05,.948,'How much time does the learner have to search unaided?',
             fontsize=19,weight='bold')
    fig.text(.051,.903,'At 75% uptake, the advantage at test move 10 changes sign as training accumulates. At move 100, the advantage persists.',
             color=MID,fontsize=11)
    keyline(fig,[0,.75],.852)
    for i,step in enumerate((10,100)):
        ax=fig.add_axes([.090 + i*.472,.521,.365,.222])
        title = ['A   After 10 test moves','B   After 100 test moves'][i]
        ax.set_title(title,loc='left',fontsize=13,weight='bold',pad=13)
        ax.grid(axis='y',color=GRID,lw=.9)
        for p in [0,.75]:
            v=d[p]['trajectories'].mean((0,1))[:,step]
            levels(ax,budgets,v,p)
            ax.annotate(f'{v[-1]:.4f}',(500,v[-1]),xytext=(7,0),textcoords='offset points',
                        color=PALETTE[p],va='center',fontsize=10.6,weight='bold')
        ax.set(xlim=(-8,573),xticks=budgets,ylim=[(.735,.756),(.881,.902)][i],
               yticks=[[.736,.740,.744,.748,.752,.756],[.882,.886,.890,.894,.898,.902]][i])
        if i==0:
            ax.set_ylabel('Mean best fitness',labelpad=11)
        ax.set_xlabel('Training steps before test',labelpad=10)
    fig.text(.053,.379,'C   Difference in best fitness at selected moves of the same test',fontsize=13,weight='bold')
    fig.text(.054,.344,'Each cell subtracts the no-advice mean. Blue favors learners trained with advice. Rust favors learners trained without it.',
             fontsize=10.6,color=MID)
    steps = np.array([1,5,10,15,20,25,50,75,100])
    matrix = (d[.75]['trajectories']-d[0]['trajectories']).mean((0,1))[1:,steps]
    ax=fig.add_axes([.104,.132,.852,.188])
    cm=mc.LinearSegmentedColormap.from_list('difference',['#A2371D','#F7C8A8','#FCFAF5','#A1D2E5','#095280'])
    ax.imshow(matrix,aspect='auto',cmap=cm,vmin=-.016,vmax=.016,interpolation='none')
    ax.set_xticks(np.arange(len(steps)),steps)
    ax.set_yticks(np.arange(5),budgets[1:])
    ax.set_ylabel('Training steps',labelpad=12)
    ax.set_xlabel('Unaided test move',labelpad=9)
    for i in range(5):
        for j in range(len(steps)):
            v=matrix[i,j]
            ax.text(j,i,signed(v,4),color='white' if abs(v)>.0117 else INK,
                    ha='center',va='center',fontsize=10.4,weight='bold' if j in [2,8] else 'normal')
    for axis in [ax.xaxis,ax.yaxis]:
        axis.set_ticks_position('none')
    ax.set_xticks(np.arange(.5,len(steps)-1),minor=True)
    ax.set_yticks(np.arange(.5,5-1),minor=True)
    ax.tick_params(which='minor',length=0)
    ax.grid(which='minor',color='white',lw=1.7)
    fig.text(.051,.024,'Each test lasts 100 moves with frozen Q-values. All groups use matched starts and draws. At zero training, every difference is exactly zero.',
             color=MID,fontsize=9.7)
    save(fig,'02_unaided_search')


def uptake_comparison(d):
    fig,axs = plt.subplots(2,2,figsize=(12.6,9.2))
    fig.subplots_adjust(left=.087,right=.969,bottom=.124,top=.765,wspace=.226,hspace=.57)
    fig.text(.046,.945,'What changes when learners follow more advice?',fontsize=20,weight='bold')
    fig.text(.047,.902,'Advice targets the best immediate move. Learners still update their Q-values on every training step.',fontsize=11.5,color=MID)
    keyline(fig,rates,.848)
    settings=[
        ('A   Best solution found during training',4,[.86,.90,.94,.98],(.855,1.005)),
        ('B   Fitness at the current training position',5,[.50,.60,.70,.80,.90],(.46,.93)),
        ('C   States updated during training',7,[0,.10,.20,.30],(-.020,.375)),
        ('D   Best solution in a subsequent unaided test',0,[.88,.89,.90,.91,.92],(.877,.922))]
    for ax,(title,col,ticks,limits) in zip(axs.flat,settings):
        ax.set_title(title,loc='left',weight='bold',fontsize=12.4,pad=13)
        ax.grid(axis='y',color=GRID,lw=.9)
        for p in rates:
            vals=d[p]['scalar'].mean((0,1))[:,col]
            start=1 if col==4 else 0
            levels(ax,budgets[start:],vals[start:],p)
        ax.set(xticks=budgets[start:],yticks=ticks,xlim=(budgets[start]-10,510),ylim=limits)
        ax.set_xlabel('Cumulative training steps',labelpad=10)
        ax.set_ylabel('State coverage' if col==7 else 'Mean fitness',labelpad=7)
        if col==7:
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v,pos:f'{v:.0%}'))
        else:
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v,pos:f'{v:.2f}'))
    fig.text(.045,.032,'Panel A starts at the first nonzero checkpoint. Panel C shows the share of 1,024 states with a SARSA update. Panel D uses all 100 test moves.',
             color=MID,fontsize=10)
    save(fig,'03_uptake_and_coverage')


def by_k(d):
    fig,axes = plt.subplots(1,3,figsize=(14.6,6.8))
    fig.subplots_adjust(left=.079,right=.969,bottom=.225,top=.60,wspace=.229)
    header(fig,'Early test performance reverses at all five levels of task complexity',
           'At 75% uptake, the advised group leads early in the test after 100 training steps and trails after 500. Each gap uses the matching no-advice group.')
    colors = ['#087E79','#734EA3']
    handles=[Line2D([0],[0],marker=m,ms=7,ls='none',color=c,label=label)
             for m,c,label in zip(['o','s'],colors,['After 100 training steps','After 500 training steps'])]
    fig.legend(handles=handles,ncol=2,loc='center',bbox_to_anchor=(.50,.773),frameon=False,fontsize=11.5,columnspacing=2.5)
    X = d[.75]['scalar']-d[0]['scalar']
    E = d[.75]['trajectories']-d[0]['trajectories']
    values = [X[:,:,:,4], E[:,:,:,10], E[:,:,:,100]]
    bounds = [(-.084,.084),(-.0188,.011),(-.005,.0314)]
    ticks = [[-.08,-.04,0,.04,.08],[-.015,-.010,-.005,0,.005,.010],[0,.01,.02,.03]]
    titles = [('A   During training','Best fitness at the training checkpoint'),
              ('B   Unaided test, move 10','Best fitness so far in the test'),
              ('C   Unaided test, move 100','Best fitness over the full test')]
    y = np.arange(6)[::-1]
    for i,(ax,v,xlim,xt,(title,sub)) in enumerate(zip(axes,values,bounds,ticks,titles)):
        panel(ax,title,sub,top=1.203)
        ax.grid(False)
        ax.grid(axis='x',color=GRID,lw=.8)
        ax.axvline(0,lw=1.25,c=MID)
        ax.axhspan(4.55,5.45,color='#F0F4F5',zorder=-3)
        ax.set_xlim(xlim)
        ax.set_xticks(xt)
        ax.set_ylim(-.5,5.5)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v,pos,digits=(3 if i==1 else 2):signed(v,digits)))
        ax.set_yticks(y,['All K']+[f'K = {k}' for k in cfg.K_list] if i==0 else ['']*6)
        ax.set_xlabel('Best fitness difference',labelpad=11)
        for b,offset,mark,col in zip([1,5],[.14,-.14],['o','s'],colors):
            m,h=summaries(v[:,:,b])
            ax.errorbar(m,y+offset,xerr=h,fmt=mark,color=col,elinewidth=1.5,ms=6.8,
                        capsize=3,mec='white',mew=.9,zorder=4)
    fig.text(.046,.062,'Points to the right of zero favor training with advice. Whiskers show pointwise 95% intervals for paired differences across 40 landscapes per K.',
             fontsize=10.2,color=MID)
    save(fig,'04_complexity')


def uptake_grid(seed=1000):
    # Reuse the same landscape summaries for an independent check of the three contrasts.
    zero = load(seed,0)
    series = []
    for p in range(0,101,5):
        d = load(seed,p/100)
        train = d['train']-zero['train']
        test = d['trajectories']-zero['trajectories']
        v = np.stack([train[:,:,0,100], train[:,:,0,500],test[:,:,1,10],
                      test[:,:,5,10],test[:,:,1,100],test[:,:,5,100]],-1)
        m,h = summaries(v)
        series.append(np.stack([m[0], h[0]]))
    return np.stack(series)


def uptake_sweep():
    a = uptake_grid(1000)
    b = uptake_grid(2026)
    fig,axes=plt.subplots(1,3,figsize=(14.9,6.75))
    fig.subplots_adjust(left=.069,right=.971,bottom=.217,top=.604,wspace=.27)
    header(fig,'The reversal depends on how often learners follow advice',
           'Best fitness relative to the no-advice group at each training budget. Each point comes from a full simulation at the indicated uptake probability.')
    colors = ['#087E79','#734EA3']
    handles = [Line2D([0],[0],marker=m,ms=6,lw=2.3,color=c,label=label)
               for m,c,label in zip(['o','s'],colors,['After 100 training steps','After 500 training steps'])]
    handles.append(Line2D([0],[0],marker='x',ms=7,ls='none',color=MID,label='Independent repeat'))
    fig.legend(handles=handles,ncol=3,loc='center',bbox_to_anchor=(.50,.775),frameon=False,fontsize=11.4,columnspacing=2.5)
    x = np.arange(0,101,5)
    titles = [('A   During training','Advice is available.'),
              ('B   Unaided test, move 10','First 10 moves of the original test.'),
              ('C   Unaided test, move 100','All 100 moves of the original test.')]
    yt = [[-.08,-.04,0,.04,.08],[-.01,0,.01,.02,.03,.04,.05],[0,.01,.02,.03]]
    yl = [(-.09,.09),(-.016,.057),(-.002,.036)]
    for i,ax in enumerate(axes):
        panel(ax,*titles[i],top=1.204)
        ax.axhline(0,c=MID,lw=1.15,zorder=1)
        ax.set(xlim=(-1.5,101.5),ylim=yl[i],xticks=[0,20,40,60,80,100],yticks=yt[i])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v,pos:signed(v,2)))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v,pos:f'{int(v)}%'))
        ax.set_xlabel('Advice uptake during training',labelpad=11)
        for j,(c,mark) in enumerate(zip(colors,['o','s'])):
            idx = 2*i+j
            m,h=a[:,0,idx],a[:,1,idx]
            ax.fill_between(x,m-h,m+h,alpha=.14,fc=c,lw=0)
            ax.plot(x,m,color=c,lw=2,marker=mark,ms=4.5,mew=.5,mec='white',zorder=3)
            ax.plot(x,b[:,0,idx],ls='none',marker='x',ms=5,color=c,mew=1.15,zorder=4)
    fig.text(.044,.06,'Shading shows pointwise 95% intervals around the first run. Crosses show the second run. Each uses 200 landscapes and 20,000 learners per rate.',
             color=MID,fontsize=10.1)
    save(fig,'05_uptake_sweep')


if __name__ == '__main__':
    data=read()
    with PdfPages(cfg.ROOT/'HAI_figures.pdf',metadata={'Title':'Training with AI advice and subsequent unaided search',
                                                         'Author':'HAI experimental preview'}) as book:
        three_horizons(data)
        test_timing(data)
        uptake_comparison(data)
        by_k(data)
        uptake_sweep()
