"""Export paired effects, conditional frequencies, and test paths from the replay."""
import numpy as np
from analysis import summaries, ks, write_table
import settings as cfg

OUT = cfg.RESULTS / 'diagnostics'
SEEDS = [1000,2026]


def read_replay(seed):
    with np.load(OUT/f'replay_{seed}.npz') as z:
        return dict(z)


def average(x):
    levels = x.mean(axis=1)
    return np.concatenate([levels.mean(axis=0,keepdims=True),levels],axis=0)


def paired(d,b):
    """Scalar landscape contrasts, human and advised for the same runs."""
    h, a = list(d['rates']).index(0.),list(d['rates']).index(.75)
    def get(name,i):
        return d[name][:,:,i,b]
    effects = {key+'_advised_minus_human':get(key,a)-get(key,h)
               for key in ['best10','best100','switched100','shuffled100','global_peak',
                           'states','hit10','ever_hit','distinct100']}
    for name,i in [('human',h),('advised',a)]:
        for key in ['zero100','switched100','shuffled100']:
            effects[name+'_actual_minus_'+key] = get('best100',i)-get(key,i)
        effects[name+'_actual_minus_zero10'] = get('best10',i)-get('zero10',i)
        effects[name+'_gain_10_to_100'] = get('best100',i)-get('best10',i)
    effects['change_in_gap_if_keep_Q_after_10'] = (effects['best100_advised_minus_human']-
                                                    effects['switched100_advised_minus_human'])
    effects['change_in_gap_if_keep_action_labels'] = (effects['best100_advised_minus_human']-
                                                       effects['shuffled100_advised_minus_human'])
    for end in [10,100]:
        effects[f'matched_count_advised_minus_human_{end}'] = (
            d[f'trimmed_a{end}'][:,:,b] - d[f'trimmed_h{end}'][:,:,b])
    effects['matched_count_human_minus_full_human_100'] = d['trimmed_h100'][:,:,b]-get('best100',h)
    return effects


def main():
    summaries_out, effects_out, paired_out, paths_out = [],[],[],[]
    for seed in SEEDS:
        d=read_replay(seed)
        scalar={k:average(v) for k,v in d.items() if v.ndim==4}
        joint = {k:average(v) for k,v in d.items() if v.ndim==3 and k!='eval_zero'}
        series={k:average(v) for k,v in d.items() if v.ndim==5}
        ratios = {
            'first_best_joint':'ever_hit','first_lift_joint':'ever_hit',
            'first_hit_joint':'ever_hit','first_source_fitness_joint':'ever_hit',
            'first_destination_fitness_joint':'ever_hit',
            'alternating_level_joint':'last10_alternating','alternating_best_joint':'last10_alternating',
            'first_hit_effect_joint':'ever_hit','first_hit_effect10_joint':'hit10',
            'first_try_best':'states','single_action_rows':'states','pairs':'states'
        }
        names = ['first_best_given_hit','first_lift_given_hit','first_move_given_hit',
                 'source_fitness_given_hit','destination_fitness_given_hit',
                 'level_given_alternation','best_given_alternation',
                 'vs_zero_given_hit','vs_zero10_given_hit10','first_training_move_best_per_state',
                 'one_tried_action_share','actions_per_covered_state']
        for name,(num,den) in zip(names,ratios.items()):
            scalar[name]=scalar[num]/scalar[den]
        for who in ['h','a']:
            joint['common_best_prob_'+who]=joint['sum_best_chance_'+who]/joint['common_states']
        zero=average(d['eval_zero'])
        for j,b in enumerate(d['budgets']):
            effects=paired(d,j)
            mu,hw=summaries(np.stack(list(effects.values()),axis=-1))
            for ix,k in enumerate(ks):
                paired_out.append([seed,k,b,*[v[ix,j] for v in joint.values()]])
                for m,key in enumerate(effects):
                    y,e=mu[ix,m],hw[ix,m]
                    effects_out.append([seed,k,b,key,y,y-e,y+e])
                for i,p in enumerate(d['rates']):
                    summaries_out.append([seed,k,b,p,*[v[ix,i,j] for v in scalar.values()]])
                    for t in range(cfg.search_iteration+1):
                        paths_out.append([seed,k,b,p,t,zero[ix,t],*[v[ix,i,j,t] for v in series.values()]])
    keycols=['seed','K','training_steps']
    write_table(OUT/'mechanisms.csv',[*keycols,'advice_probability',*scalar],summaries_out)
    write_table(OUT/'paired_checks.csv',[*keycols,*joint],paired_out)
    write_table(OUT/'paired_effects.csv',[*keycols,'contrast','estimate','ci95_low','ci95_high'],effects_out)
    write_table(OUT/'test_paths.csv',[*keycols,'advice_probability','move','zero_best',*series],paths_out)
    print('Saved',len(summaries_out),'rows of estimates,',len(paired_out),'paired checks,',
          len(effects_out),'contrasts and',len(paths_out),'path rows.')


if __name__=='__main__':
    main()
