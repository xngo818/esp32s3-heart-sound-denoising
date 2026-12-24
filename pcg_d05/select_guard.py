from engine import *
cases=evaluate('validation')
save('validation_grid_sites.csv',cases)
stats=summarize(visits(cases))
save('validation_grid_detail.csv',stats)
metrics=[]
for a in GRID:
    subset=[r for r in stats if r['method']==f'{a:.2f}' and r['noise'] in ('white','pink','bursts','mixed')]
    assert len(subset)==4
    values={k:np.mean([r[k] for r in subset]) for k in ('gain_db','tpr','fpr','balanced')}
    if not a:
        base=values.copy()
    ok=values['gain_db']>=base['gain_db']-1.5 and values['tpr']>=base['tpr'] and values['fpr']<=base['fpr']+5
    metrics.append(dict(alpha=a,**values,pass_rule=int(ok)))
save('selection.csv',metrics)
choice=max(r['alpha'] for r in metrics if r['pass_rule'])
(OUT/'choice.json').write_text(json.dumps(dict(alpha=choice,threshold=float(get_probe()['threshold']))))
print('chosen',choice)
