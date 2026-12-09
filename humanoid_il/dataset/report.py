"""Portable HTML reporting for demonstration profiling (no server required)."""
import base64
import csv
import html
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from humanoid_il.dataset.diagnostics import compare_splits


def table(headers, rows):
    cell = lambda x: html.escape(str(x))
    return '<table><thead><tr>' + ''.join(f'<th>{cell(x)}</th>' for x in headers) + '</tr></thead><tbody>' + ''.join('<tr>' + ''.join(f'<td>{cell(x)}</td>' for x in row) + '</tr>' for row in rows) + '</tbody></table>'


def figure(fig):
    buffer = io.BytesIO()
    fig.savefig(buffer, format='png', dpi=135, bbox_inches='tight')
    plt.close(fig)
    return '<img loading="lazy" src="data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode() + '" alt="Statistical figure">'


def section(title, explanation, content):
    return f'<section><h2>{html.escape(title)}</h2><p>{html.escape(explanation)}</p>{content}</section>'


def hist_grid(x, labels, cols=3):
    rows = int(np.ceil(len(labels) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4*cols, 2.6*rows), squeeze=False, layout='constrained')
    for i, ax in enumerate(axes.flat):
        if i >= len(labels):
            ax.axis('off')
            continue
        ax.hist(x[:, i], bins=50, color='#287a91', alpha=.88)
        ax.set_title(labels[i], fontsize=9)
        ax.set_ylabel('Sample count')
        ax.set_xlabel('Stored value')
    return figure(fig)


def joint_range(q, labels, title, unit):
    labels = [s.replace('_joint', '') for s in labels]
    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(10, 8), layout='constrained')
    q = {k: np.array(v) for k, v in q.items()}
    ax.hlines(y, q['1'], q['99'], color='#90b8c4', lw=3, label='1–99%')
    ax.hlines(y, q['25'], q['75'], color='#1a647b', lw=6, label='25–75%')
    ax.scatter(q['50'], y, color='#ef9f35', s=14, zorder=3, label='Median')
    ax.set(yticks=y, yticklabels=labels, xlabel=unit, title=title)
    ax.invert_yaxis()
    ax.legend(loc='best')
    ax.grid(axis='x', alpha=.2)
    return figure(fig)


def heatmap(values, labels, title):
    fig, ax = plt.subplots(figsize=(10, 9), layout='constrained')
    im = ax.imshow(values, cmap='RdBu_r', vmin=-1, vmax=1)
    labels = [s.replace('_joint', '') for s in labels]
    ax.set(xticks=np.arange(len(labels)), yticks=np.arange(len(labels)), xticklabels=labels, yticklabels=labels, title=title)
    ax.tick_params(axis='both', labelsize=7)
    ax.tick_params(axis='x', labelrotation=90)
    fig.colorbar(im, ax=ax, shrink=.8)
    return figure(fig)


def feature_table(names, exact, sampled):
    rows = []
    for i, name in enumerate(names):
        values = [exact[k][i] for k in ('mean', 'std', 'min', 'max')]
        values += [sampled['percentiles'][k][i] for k in ('1', '50', '99')]
        higher = ['undefined', 'undefined'] if sampled['constant_sample'][i] else [f"{sampled[k][i]:.4g}" for k in ('skewness', 'excess_kurtosis')]
        rows.append([name, *[f'{v:.5g}' for v in values], *higher])
    return '<details><summary>Expand detailed feature statistics</summary>' + table(['Feature','Mean','Std','Min','Max','P1*','P50*','P99*','Skew*','Excess kurtosis*'], rows) + '</details>'


def write_feature_csv(path, names, exact, sampled=None):
    with path.open('w', newline='') as f:
        writer = csv.writer(f)
        header = ['feature', 'mean', 'variance', 'std', 'min', 'max']
        if sampled:
            header += [f'p{k}_sampled' for k in sampled['percentiles']] + ['skewness_sampled', 'excess_kurtosis_sampled']
        writer.writerow(header)
        for i, name in enumerate(names):
            row = [name] + [exact[k][i] for k in ('mean', 'variance', 'std', 'min', 'max')]
            if sampled:
                row += [v[i] for v in sampled['percentiles'].values()] + [sampled['skewness'][i] if not sampled['constant_sample'][i] else '', sampled['excess_kurtosis'][i] if not sampled['constant_sample'][i] else '']
            writer.writerow(row)


def findings_table(findings):
    order = {'CRITICAL': 0, 'WARNING': 1, 'LIMITATION': 2, 'INFO': 3, 'PASS': 4}
    rows = [[f['severity'], f['code'], f['evidence'], f['recommendation']] for f in sorted(findings, key=lambda f: order[f['severity']])]
    rendered = table(['Severity', 'Check', 'Evidence', 'Recommended action'], rows)
    for level in order:
        rendered = rendered.replace(f'<td>{level}</td>', f'<td><span class="badge {level.lower()}">{level}</span></td>')
    return rendered


def diagnostic_sections(r):
    d, a, m = r['diagnostics'], r['action_audit'], r['metadata']
    joints = m['action_joint_names']
    rows = [[v['shard'],v['row'],v['env_id'],v['episode_id'],v['episode_step'],joints[v['joint_index']],f"{v['action']:.6g}",f"{v['reward']:.6g}",v['done']] for v in a['top_rows']]
    content = table(['Joint','Rows exceeding bound','Rows ≥ 95% of bound'],[[j,n,k] for j,n,k in zip(joints,a['channel_exceedances'],a['channel_near_limit'])])
    if rows:
        content += '<h3>Largest flagged transitions (up to 30)</h3>'+table(['Shard','Row (0-based)','Env','Episode','Step','Joint','Raw action','Reward','Done'],rows)
        ep = {e['episode_id']:e for e in r['episodes']}
        content += '<h3>Episode attribution (first 100; full list in review manifest)</h3>'+table(['Episode','Flagged rows','Closed length','Return','Timeout'],[[i,n,ep.get(int(i),{}).get('length','Open'),ep.get(int(i),{}).get('return_','Open'),ep.get(int(i),{}).get('timeout','Open')] for i,n in list(a['affected_episodes'].items())[:100]])
        fig,ax=plt.subplots(figsize=(10,6),layout='constrained')
        ax.barh([j.replace('_joint','') for j in joints],a['channel_exceedances']); ax.set(xlabel='Number of rows above action bound',title='Exact action exceedances by joint'); ax.invert_yaxis()
        content+=figure(fig)
    for key,title in [('action_tails','Raw action tails'),('observation_tails','Current-frame observation tails')]:
        content += '<h3>'+title+'</h3>'+table(['Feature','Exact min','Exact max','Sample P1','Sample P99','IQR','Distance / IQR'],[[v['feature'],*[f"{v[k]:.5g}" for k in ('min','max','p1','p99','iqr','ratio')]] for v in d[key][:30]]) if d[key] else '<p>No nondegenerate-IQR tail flags for '+title.lower()+'.</p>'
    content += '<h3>Episode reward outliers (up to 30)</h3>'+table(['Episode','Mean step reward','Robust z-score'],[[e['episode_id'],f"{e['mean_reward']:.5g}",f"{e['robust_z']:.4g}"] for e in d['reward_outlier_examples']])
    coverage=table(['Command','Sample P1','Sample P99','Occupied bins / 10','Entropy (0–1)','Near zero (%)'],[[v['feature'],f"{v['p1']:.4g}",f"{v['p99']:.4g}",v['occupied_bins'],f"{v['entropy']:.3f}",f"{100*v['near_zero']:.2f}"] for v in d['command_coverage']])
    return section('Automatic diagnostic findings','Rules are screening heuristics, not proof of corruption. Counts for raw action limits are exact; tail and command coverage estimates depend on the sample.',findings_table(d['findings']))+section('Anomaly evidence and trajectory attribution','Raw labels exceeding the configured bound are flagged, not clipped or removed. Squared-label influence is the fraction of total loss for an all-zero predictor; actual model loss depends on predictions. Review candidates are not approved exclusions.',content)+section('Command coverage diagnostics','Occupancy and entropy use ten bins within sampled P1–P99; near-zero means absolute stored command ≤ 0.05. These are descriptive marginal measures, not coverage of the configured feasible task space.',coverage)


def write_report(output, results, samples):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    parts = []
    overview = []
    all_findings = [dict(f, code=f'{split}: {f["code"]}') for split,r in results.items() for f in r['diagnostics']['findings']]
    shifts = compare_splits(results,samples)
    for split in results:
        if split=='train': continue
        flagged=[v for v in shifts if v['split']==split and v['flag']]
        if flagged:
            all_findings.append(dict(severity='INFO' if split=='test' else 'WARNING',code=f'{split}: DISTRIBUTION_SHIFT',evidence=f'{len(flagged)} current-frame or action channels exceed screening thresholds.',recommendation='Clean test shift is expected; do not tune on test.' if split=='test' else 'Compare robust and exact metrics; inspect training outlier influence and validate task configuration.'))
    critical=sum(f['severity']=='CRITICAL' and not f['code'].startswith('test:') for f in all_findings)
    warnings=sum(f['severity']=='WARNING' and not f['code'].startswith('test:') for f in all_findings)
    verdict='HOLD — investigate before BC' if critical else ('REVIEW — inspect warnings before BC' if warnings else 'No configured blocking flags — physical validation still needed')
    parts.append('<nav><p>Jump to: '+ ' · '.join(f'<a href="#{split}">{split.title()}</a>' for split in results)+'</p></nav>')
    parts.append(section('Executive diagnostic summary',verdict+'. Test split is descriptive and does not determine training readiness.',findings_table(all_findings)))
    if shifts:
        ranked=[]
        for split in results:
            selected=[v for v in shifts if v['split']==split]
            ranked.extend(sorted(selected,key=lambda v:(v['flag'],v['js_divergence']),reverse=True)[:20])
        parts.append(section('Distribution shift diagnostics','Current-frame and raw-action comparisons: exact mean shift > 0.5 training std, std ratio outside [0.5, 2] for non-negligible spread, robust median shift > 0.5 training IQR, or sampled Jensen–Shannon divergence > 0.1 bits. These are review heuristics, not statistical significance tests. All channels are exported; displayed rows are ranked by flag then JS divergence.',table(['Split','Feature','Mean shift','Std ratio','Median shift / IQR','JS (bits)','Flag'],[[v['split'],v['feature'],f"{v['mean_shift']:.4g}",f"{v['std_ratio']:.4g}",f"{v['robust_median_shift']:.4g}" if v['robust_median_shift'] is not None else 'N/A',f"{v['js_divergence']:.4g}",v['flag']] for v in ranked])))
    (output/'diagnostics.json').write_text(json.dumps(dict(verdict=verdict,findings=all_findings,split_comparison=shifts),indent=2,allow_nan=False))
    manifest={split:dict(run_id=r['metadata']['run_id'],checkpoint_sha256=r['metadata']['checkpoint_sha256'],action_limit=r['action_audit']['limit'],candidate_episode_ids=r['diagnostics']['review_episode_ids'],affected_episode_counts=r['action_audit']['affected_episodes'],non_timeout_episode_ids=[e['episode_id'] for e in r['episodes'] if not e['timeout']],approved_exclusions=[]) for split,r in results.items()}
    (output/'review_manifest.json').write_text(json.dumps(dict(status='review_only',splits=manifest),indent=2))
    for split, r in results.items():
        m = r['metadata']
        overview.append([split, f"{m['transitions']:,}", m['num_envs'], m['obs_dim'], m['action_dim'], f"{m['transitions']*m['policy_dt']/3600:.2f}", m['done_count'], m['done_count']-m['timeout_count'], r['open_episodes'], m['seed']])
    parts.append(section('Dataset overview', 'Hours are aggregate simulated robot experience, not elapsed collection time. Open episodes are right-censored by the collection horizon.', table(['Split','Transitions','Envs','Obs','Actions','Robot hours','Boundaries','Non-timeout','Open episodes','Seed'], overview)))
    parts.append(section('Method and limitations', 'Means, population variances, extrema, episode totals and action differences use all rows. Percentiles, histograms, correlations and higher moments use uniformly sampled rows; temporal autocorrelation and spectra use sampled environment streams. Observations are stored policy features (scaled, potentially noisy), not verified physical units. Whole-body command labels follow the G1 command generator. Correlation is undefined for constant features; displayed as zero. Rewards and survival do not prove command tracking quality. Clean test is descriptive only, not for model selection.', ''))
    for split, r in results.items():
        m, x = r['metadata'], samples[split]
        names, joints = r['frame_names'], m['action_joint_names']
        q = r['observation_sample']['percentiles']
        take = lambda start,end: {k:v[start:end] for k,v in q.items()}
        parts.append(f'<h1 class="split" id="{html.escape(split)}">{html.escape(split.title())} split</h1>')
        parts.append(section('Provenance and findings', 'These indicators are descriptive, not automatic rejection criteria.', table(['Metric','Value'], [['Run ID',m['run_id']],['Checkpoint SHA256',m['checkpoint_sha256']],['Sampled rows',r['sample_rows']],['Sample seed',r['sample_seed']],['Temporal environments',len(r['temporal_env_ids'])],['Near-constant input features (std < 1e-6)',sum(v<1e-6 for v in r['observation']['std'])],['Near-constant action channels (std < 1e-6)',sum(v<1e-6 for v in r['action']['std'])],['Highest action variability',joints[int(np.argmax(r['action']['std']))]],['Mean step reward',f"{r['reward']['mean'][0]:.5g}"]])))
        parts.append(diagnostic_sections(r))
        parts.append(section('Proprioception and command coverage', 'Check angular velocity, gravity, velocity command ranges and underrepresented command values. Stored values may include observation scaling and noise.', hist_grid(x[:, :9], names[:9])))
        fig, ax = plt.subplots(figsize=(7,5), layout='constrained')
        h = ax.hexbin(x[:,6],x[:,7],gridsize=40,mincnt=1,bins='log'); fig.colorbar(h,ax=ax,label='Sample count (log scale)'); ax.set(xlabel='Stored vx command',ylabel='Stored vy command',title='Joint velocity-command coverage')
        parts.append(section('Combined locomotion commands', 'Marginal histograms alone can hide missing combinations of forward and lateral commands.', figure(fig)))
        parts.append(section('Whole-body commands', 'Inspect range and concentration of each of the ten stored command channels. Verify physical units and scale before interpreting magnitudes.', hist_grid(x[:,9:19],names[9:19],cols=2)))
        parts.append(section('Joint-state ranges', 'The joint positions and velocities are relative to defaults and may be scaled or noisy. Narrow ranges can indicate limited movement or intentional stabilization.', joint_range(take(19,48),m['observation_joint_names'],'Relative joint positions','Stored observation value')+joint_range(take(48,77),m['observation_joint_names'],'Relative joint velocities','Stored observation value')))
        parts.append(section('Expert actions', 'The expert labels are raw policy outputs, not torque or measured joint position. A large range is not automatically unsafe; interpret with action scaling, clipping and controller settings.', joint_range(r['action_sample']['percentiles'],joints,'Expert action ranges','Raw action')+heatmap(r['action_correlation'],joints,'Expert action Pearson correlation')+heatmap(r['joint_position_correlation'],m['observation_joint_names'],'Joint-position Pearson correlation')))
        # Conditional RMS action magnitude versus observed command bins.
        fig, ax = plt.subplots(figsize=(8,4), layout='constrained')
        edges=np.unique(np.quantile(x[:,6],np.linspace(0,1,11)))
        if len(edges)>1:
            ids=np.clip(np.searchsorted(edges,x[:,6],side='right')-1,0,len(edges)-2)
            ys=[np.sqrt(np.mean(x[ids==i,106:135]**2)) if np.any(ids==i) else np.nan for i in range(len(edges)-1)]
            ax.plot((edges[:-1]+edges[1:])/2,ys,'o-'); ax.set(xlabel='Stored vx command (quantile bin midpoint)',ylabel='RMS raw action',title='Conditional action magnitude')
        else:
            ax.text(.5,.5,'Constant command: no conditional variation',ha='center',transform=ax.transAxes)
        parts.append(section('Command-conditioned behaviour', 'This sampled statistic shows how action magnitude varies across forward-command bins, not causal effects or tracking accuracy.',figure(fig)))
        fig,ax=plt.subplots(figsize=(11,4),layout='constrained'); y=np.arange(len(joints))
        for key,label in [('action_difference','First difference'),('action_second_difference','Second difference')]:
            s=r[key]
            if s: ax.plot(y,np.sqrt(np.array(s['variance'])+np.array(s['mean'])**2),'o-',label=label)
        ax.set(xticks=y,xticklabels=[j.replace('_joint','') for j in joints],ylabel='RMS raw action difference'); ax.tick_params(axis='x',labelrotation=90,labelsize=8); ax.legend()
        temporal=r['temporal']; fig2,ax2=plt.subplots(figsize=(8,4),layout='constrained'); ac=np.array(temporal['autocorrelation']); valid=np.array(temporal['valid_autocorrelation']); ac=np.where(valid,ac,np.nan); ax2.plot(temporal['lags_s'],ac,alpha=.35); ax2.set(xlabel='Lag (s)',ylabel='Autocorrelation',ylim=(-1,1))
        content=figure(fig)+figure(fig2)
        if temporal['windows']:
            fig3,ax3=plt.subplots(figsize=(8,4),layout='constrained'); ax3.plot(temporal['frequency_hz'][1:],np.array(temporal['psd'])[1:]); ax3.set(xlabel='Frequency (Hz)',ylabel='Raw action²/Hz',title='Sampled action power spectrum'); content+=figure(fig3)
        parts.append(section('Temporal behaviour', 'First and second differences exclude reset discontinuities and include shard boundaries. They are discrete differences, not time derivatives or measured joint acceleration. Autocorrelation and windowed spectra use sampled environment streams within episode segments.',content))
        ep=r['episodes']; fig,axes=plt.subplots(1,3,figsize=(12,3.5),layout='constrained'); axes[0].hist(x[:,-1],bins=50); axes[0].set_title('Sampled step rewards'); axes[1].hist([e['length']*m['policy_dt'] for e in ep],bins=30); axes[1].set_title('Closed episode durations (s)'); axes[2].hist([e['return_'] for e in ep],bins=30); axes[2].set_title('Closed episode returns')
        parts.append(section('Trajectory quality', 'Episode lengths and returns use all closed episodes, including non-timeout terminations. Open episodes are excluded from these distributions. Returns are undiscounted.',figure(fig)+table(['Episode ID','Steps','Return'],[[e['episode_id'],e['length'],f"{e['return_']:.4g}"] for e in ep if not e['timeout']][:30])))
        current={k:(v[-106:] if isinstance(v,list) else v) for k,v in r['observation'].items()}
        parts.append(section('Detailed feature statistics', 'Expand either table for the current-frame and action statistics. Asterisks identify sampled estimates; exact variance and the complete history statistics are also exported to CSV.', '<h3>Current observation</h3>'+feature_table(names,current,r['observation_sample'])+'<h3>Expert actions</h3>'+feature_table(joints,r['action'],r['action_sample'])))
        folder=output/split; folder.mkdir(exist_ok=True)
        (folder/'statistics.json').write_text(json.dumps(r,indent=2,allow_nan=False))
        history=m['history_length']; names_full=[f't-{history-1-i}/{name}' for i in range(history) for name in names]
        write_feature_csv(folder/'observation_history.csv',names_full,r['observation'])
        write_feature_csv(folder/'current_observation.csv',names,current,r['observation_sample'])
        write_feature_csv(folder/'expert_actions.csv',joints,r['action'],r['action_sample'])
        with (folder/'episodes.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=['episode_id','length','return_','timeout']); w.writeheader(); w.writerows(ep)
    if 'train' in results:
        train=results['train']; mean=np.array(train['observation']['mean']); var=np.array(train['observation']['variance'])
        flagged=train['action_audit']['flagged_rows']>0
        norm_name='normalization_raw_review.npz' if flagged else 'normalization.npz'
        np.savez(output/norm_name,mean=mean.astype(np.float32),variance=var.astype(np.float32),count=train['observation']['count'])
        parts.append(section('Normalization readiness',f'{norm_name} contains exact raw training statistics. '+('Action-limit exceedances detected: this export is provisional; recompute using the approved training subset.' if flagged else 'Recompute if any episodes are subsequently excluded.'),''))
        rows=[]
        for split,r in results.items():
            if split=='train': continue
            mu=np.array(r['observation']['mean']); sd=np.sqrt(var); diff=np.abs(mu-mean)/np.maximum(sd,1e-6)
            for i in np.argsort(diff[-106:])[-10:][::-1]: rows.append([split,train['frame_names'][i],f'{diff[-106+i]:.3g}'])
        parts.append(section('Split comparison', 'Largest current-frame mean shifts in units of training standard deviation (floor 1e-6). Near-constant features can amplify this metric. Clean test differences are expected because randomization is reduced.',table(['Split','Feature','Standardized mean shift'],rows)))
    css='''.badge{display:inline-block;font-weight:700;padding:4px 8px;border-radius:6px;font-size:12px}.critical{color:#991b1b;background:#fee2e2}.warning{color:#854d0e;background:#fef3c7}.pass{color:#166534;background:#dcfce7}.info,.limitation{color:#334155;background:#e2e8f0}body{font:16px system-ui,sans-serif;background:#f1f5f8;color:#182d3b;margin:0}main{max-width:1120px;margin:auto;padding:32px}header{background:#15374b;color:white;padding:28px;border-radius:12px}section{background:white;margin:20px 0;padding:22px;border-radius:10px;border:1px solid #dce4e9}h2{margin-top:0;color:#174b63}p{line-height:1.6}summary{cursor:pointer;color:#174b63;font-weight:600;margin:12px 0}table{border-collapse:collapse;width:100%;font-size:14px;overflow-wrap:anywhere}td,th{padding:9px;text-align:left;border-bottom:1px solid #dce4e9}th{background:#e7f0f4}img{display:block;max-width:100%;height:auto;margin:16px auto} .split{border-bottom:3px solid #287a91;padding-top:20px} @media(max-width:700px){main{padding:10px}section{padding:12px;overflow-x:auto}}'''
    (output/'report.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>HumanoidIL dataset profile</title><style>'+css+'</style><main><header><h1>HumanoidIL | Dataset profile</h1><p>G1 expert demonstrations · Diagnostic profiling v2</p></header>'+''.join(parts)+'</main></html>',encoding='utf-8')
