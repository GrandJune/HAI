"""Static figures for the search mechanism, using the paired replay summaries."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
from figures import INK, MID, GRID, PALETTE, save, signed
from analysis import summaries
from mechanism_tables import read_replay, paired

H,A=PALETTE[0],PALETTE[.75]
ALT='#086F73'
ACCENT='#754D9B'
X=np.arange(101)
PCT=FuncFormatter(lambda x,_:f'{x:.0%}')
SIGN=FuncFormatter(lambda x,_:signed(x,3))


def headline(fig,title,sub):
    fig.text(.045,.937,title,fontsize=20.6,weight='bold',va='top')
    fig.text(.046,.855,sub,fontsize=11.8,color=MID,va='top')


def heading(ax,title,detail):
    ax.text(0,1.255,title,transform=ax.transAxes,fontsize=12.9,weight='bold',va='top')
    ax.text(0,1.143,detail,transform=ax.transAxes,fontsize=10.2,color=MID,va='top')
    ax.grid(axis='y',color=GRID,lw=.9)


def line(ax,values,col,ls,mark,label_at=(10,100)):
    m,w=summaries(values)
    m,w=m[0],w[0]
    ax.fill_between(X,m-w,m+w,lw=0,fc=col,alpha=.14)
    ax.plot(X,m,lw=2.45,color=col,ls=ls,marker=mark,markevery=list(label_at),
            mec='white',mew=1.0,ms=7.5,zorder=3)
    return m


def label(ax,x,y,s,col,dx,dy,ha='left',size=10.7):
    ax.annotate(s,(x,y),xytext=(dx,dy),textcoords='offset points',
                color=col,ha=ha,va='center',weight='bold',fontsize=size)


def encounter(d):
    fig=plt.figure(figsize=(14.9,6.75))
    headline(fig,'Why 12 updated states can outperform 350',
             'After 500 training moves, all learners search without advice. An informed state has at least one nonzero Q-value.')
    handles=[Line2D([0],[0],color=col,ls=ls,lw=2.4,marker=mark,mec='white',ms=7,
                    label=title) for col,ls,mark,title in [
                        (H,'--','o','Human-only training'),(A,'-','s','75% advice uptake during training')]]
    fig.legend(handles=handles,loc='center',bbox_to_anchor=(.5,.757),frameon=False,
               ncol=2,fontsize=11.3,columnspacing=2.4)
    ax=fig.add_axes([.072,.222,.250,.383])
    heading(ax,'A   When can Q guide search?', 'Tests with at least one informed decision')
    ax.set(xlim=(-1,104),ylim=(-.03,1.055),xticks=[0,10,25,50,75,100],yticks=[0,.25,.5,.75,1])
    ax.set_xlabel('Unaided test move',labelpad=10)
    ax.yaxis.set_major_formatter(PCT)
    ax.axvline(10,c='#A5B6BF',lw=1,ls=':')
    for i,col,ls,mark in [(0,H,'--','o'),(3,A,'-','s')]:
        y=line(ax,d['touched'][:,:,i,1],col,ls,mark)
        label(ax,10,y[10],f'{y[10]:.1%}',col,9,(-13 if i==0 else -7))
        label(ax,100,y[-1],f'{y[-1]:.0%}' if i==0 else f'{y[-1]:.1%}',col,-2,(-15 if i==0 else 13),'right')
    ax=fig.add_axes([.383,.222,.245,.383])
    heading(ax,'B   How good is the move?', 'Chance of choosing the best one-bit move')
    ax.set(xlim=(-.53,1.53),ylim=(-.03,1.055),xticks=[0,1],yticks=[0,.25,.5,.75,1])
    ax.set_xticklabels(['First encounter','Same states'],fontsize=10.3)
    ax.set_xlabel('Decisions compared',labelpad=10)
    ax.yaxis.set_major_formatter(PCT)
    ax.axhline(.1,lw=1,c='#738792',ls=(0,(2,2)))
    for i,col,shift,w in [(0,H,-.175,'h'),(3,A,.175,'a')]:
        y1=d['first_best_joint'][:,:,i,1].sum()/d['ever_hit'][:,:,i,1].sum()
        y2=d['sum_best_chance_'+w][:,:,1].sum()/d['common_states'][:,:,1].sum()
        for x,v in enumerate((y1,y2)):
            ax.bar(x+shift,v,width=.303,color=col,zorder=2)
            label(ax,x+shift,v,f'{v:.1%}',col,0,10,'center',10.3)
    ax=fig.add_axes([.711,.222,.25,.383])
    heading(ax,'C   What does learning add?', 'Best fitness relative to an untrained search')
    ax.set(xlim=(-1,104),ylim=(-.0108,.0204),xticks=[0,20,40,60,80,100],
           yticks=[-.01,0,.01,.02])
    ax.set_xlabel('Unaided test move',labelpad=10)
    ax.yaxis.set_major_formatter(SIGN)
    ax.axhline(0,c=MID,lw=1.05)
    for i,col,ls,mark in [(0,H,'--','o'),(3,A,'-','s')]:
        y=line(ax,d['eval_best'][:,:,i,1]-d['eval_zero'],col,ls,mark)
        label(ax,100,y[-1],signed(y[-1],4),col,-4,(29 if i==0 else 25),'right')
    fig.text(.045,.059,'Seed 1000  /  60,000 paired searches per group. The dotted line in B marks 10% random choice. Shading shows pointwise 95% intervals across landscapes.',
             fontsize=10.2,color=MID)
    save(fig,'06_encounters')


def tests(d,repeat):
    fig=plt.figure(figsize=(14.9,6.75))
    headline(fig,'The lead depends on using learned moves later in the test',
             'Each replay compares 75% advice uptake with human-only training. Positive values favor the advised group on best fitness.')
    ax=fig.add_axes([.085,.224,.339,.411])
    heading(ax,'A   What if both groups stop using Q?', 'Both branches keep the first 10 moves and the best so far.')
    ax.axhline(0,c=MID,lw=1.0)
    ax.axvline(10,c='#8295A1',lw=1.0,ls=':')
    ax.set(xlim=(-1,103),ylim=(-.014,.0175),yticks=[-.01,-.005,0,.005,.01,.015],
           xticks=[0,10,25,50,75,100])
    ax.yaxis.set_major_formatter(SIGN)
    ax.set_xlabel('Unaided test move',labelpad=10)
    for name,col,ls,mark in [('eval_best',A,'-','s'),('eval_switched',ALT,'--','o')]:
        y=line(ax,d[name][:,:,3,1]-d[name][:,:,0,1],col,ls,mark)
        if name=='eval_best':
            label(ax,100,y[-1],'Keep Q   '+signed(y[-1],4),col,-2,-27,'right')
        else:
            label(ax,100,y[-1],'Uniform after 10   '+signed(y[-1],4),col,-2,-17,'right')
    ax=fig.add_axes([.615,.224,.333,.411])
    heading(ax,'B   Which changes shrink the gap?', 'All comparisons use 500 training moves and a 100-move test.')
    ax.grid(False)
    ax.grid(axis='x',color=GRID,lw=.9)
    ax.set(ylim=(-.6,3.6),xlim=(-.0016,.0182),xticks=[0,.005,.010,.015])
    ax.set_yticks([3,2,1,0],['Original test','Equal row counts','Shuffled actions','Uniform after 10'],fontsize=10.5)
    ax.axvline(0,c=MID,lw=1.2)
    ax.xaxis.set_major_formatter(SIGN)
    ax.set_xlabel('Advised minus human-only',labelpad=10)
    vals=['best100_advised_minus_human','matched_count_advised_minus_human_100',
          'shuffled100_advised_minus_human','switched100_advised_minus_human']
    for data,col,off,marker,title in [(d,INK,.125,'o','Seed 1000'),(repeat,ACCENT,-.125,'s','Seed 2026')]:
        contrasts=paired(data,1)
        mu,hw=summaries(np.stack([contrasts[v] for v in vals],axis=-1))
        ax.errorbar(mu[0],np.arange(3,-1,-1)+off,xerr=hw[0],fmt=marker,c=col,ms=6.5,
                    mew=.85,mec='white',lw=1.5,capsize=3.3,label=title,zorder=3)
    ax.legend(loc='lower right',bbox_to_anchor=(1.02,.004),ncol=2,frameon=False,fontsize=10,
              columnspacing=.9,handletextpad=.3)
    fig.text(.045,.059,'Panel A uses seed 1000. Each run uses the same starts and random draws within each matched pair. Bands and whiskers give pointwise 95% paired intervals.',
             color=MID,fontsize=10.1)
    save(fig,'07_replay_tests')


if __name__=='__main__':
    first=read_replay(1000)
    assert list(first['rates'])==[0,.25,.5,.75,1] and list(first['budgets'])==[100,500]
    encounter(first)
    tests(first,read_replay(2026))
