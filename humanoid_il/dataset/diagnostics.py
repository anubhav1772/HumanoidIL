"""Evidence-based, configurable diagnostic rules; no automatic sample removal."""
from collections import Counter
import heapq

import numpy as np


class ActionAudit:
    """Exact raw-label exceedances, episode attribution and squared-label influence."""

    def __init__(self, dim, limit=100.0, top_k=30):
        if not np.isfinite(limit) or limit <= 0 or top_k < 1:
            raise ValueError('Invalid action audit settings')
        self.limit, self.top_k = float(limit), top_k
        self.count = self.rows = 0
        self.channels = np.zeros(dim, dtype=np.int64)
        self.near = np.zeros(dim, dtype=np.int64)
        self.energy = self.flagged_energy = 0.0
        self.episodes = Counter()
        self.top = []

    def update(self, actions, ids, steps, envs, reward, done, file, offset):
        x = np.asarray(actions, dtype=np.float64)
        absolute = np.abs(x)
        exceed = absolute > self.limit
        flagged = exceed.any(axis=1)
        self.rows += len(x)
        self.count += int(flagged.sum())
        self.channels += exceed.sum(axis=0)
        self.near += (absolute >= .95 * self.limit).sum(axis=0)
        self.energy += float(np.einsum('ij,ij->', x, x))
        bad = x[flagged]
        self.flagged_energy += float(np.einsum('ij,ij->', bad, bad))
        self.episodes.update(map(int, ids[flagged]))
        for row in np.flatnonzero(flagged):
            joint = int(absolute[row].argmax())
            magnitude = float(absolute[row, joint])
            if len(self.top) == self.top_k and magnitude <= self.top[0][0]:
                continue
            item = dict(shard=str(file), row=int(offset+row), env_id=int(envs[row]), episode_id=int(ids[row]), episode_step=int(steps[row]), joint_index=joint, action=float(x[row, joint]), reward=float(reward[row]), done=bool(done[row]))
            entry = (magnitude, str(file), int(offset+row), item)
            if len(self.top) < self.top_k:
                heapq.heappush(self.top, entry)
            else:
                heapq.heapreplace(self.top, entry)

    def result(self):
        return dict(limit=self.limit, rows=self.rows, flagged_rows=self.count, channel_exceedances=self.channels.tolist(), channel_near_limit=self.near.tolist(), flagged_energy_fraction=self.flagged_energy/self.energy if self.energy else 0., affected_episodes={str(k):v for k,v in sorted(self.episodes.items())}, top_rows=[x[3] for x in sorted(self.top, reverse=True)])


def tail_flags(exact, sampled, names, threshold=20., floor=1e-6):
    """Compare exact extrema to sampled central spread; diagnostic, not a label of corruption."""
    q = sampled['percentiles']
    median, lo, hi = (np.asarray(q[k]) for k in ('50','25','75'))
    spread = hi-lo
    distance = np.maximum(np.abs(np.asarray(exact['min'])-median), np.abs(np.asarray(exact['max'])-median))
    # Degenerate sampled IQR must not cause an arbitrary enormous ratio.
    ratio = distance / np.maximum(spread, floor)
    mask = (spread > floor) & (ratio > threshold)
    return [dict(feature=names[i], min=exact['min'][i], max=exact['max'][i], p1=q['1'][i], p99=q['99'][i], iqr=float(spread[i]), ratio=float(ratio[i])) for i in np.argsort(ratio)[::-1] if mask[i]]


def command_coverage(sample, names, zero_tol=.05):
    """Sampled occupancy of marginal observed ranges; not coverage of a configured task space."""
    x = sample[:,6:19]
    rows=[]
    for i,name in enumerate(names[6:19]):
        v=x[:,i]; lo,hi=np.percentile(v,[1,99]); span=hi-lo
        counts=np.histogram(v,bins=np.linspace(lo,hi,11))[0] if span>1e-6 else np.zeros(10,dtype=int)
        p=counts/counts.sum() if counts.sum() else np.zeros(10)
        positive=p[p>0]
        rows.append(dict(feature=name,p1=float(lo),p99=float(hi),occupied_bins=int(np.count_nonzero(counts)),entropy=float(-np.sum(positive*np.log(positive))/np.log(10)),near_zero=float(np.mean(np.abs(v)<=zero_tol)),degenerate=bool(span<=1e-6)))
    return rows


def diagnose_split(r, sample):
    m=r['metadata']; a=r['action_audit']; names=r['frame_names']; joints=m['action_joint_names']
    findings=[]
    def add(severity, code, evidence, recommendation):
        findings.append(dict(severity=severity,code=code,evidence=evidence,recommendation=recommendation))
    bad_ids=set(map(int,a['affected_episodes']))
    failed={e['episode_id'] for e in r['episodes'] if not e['timeout']}
    candidates=sorted(bad_ids | failed)
    if a['flagged_rows']:
        add('CRITICAL','RAW_ACTION_LIMIT',f"{a['flagged_rows']:,}/{a['rows']:,} rows exceed ±{a['limit']:g}; {len(bad_ids)} affected episodes; {100*a['flagged_energy_fraction']:.3g}% of total squared raw labels occurs in flagged rows.", 'Inspect listed transitions and their complete episodes. Confirm action clipping and replay cause. Do not train raw-label MSE before review; recompute normalization after any exclusions.')
    else:
        add('PASS','RAW_ACTION_LIMIT',f"No raw label exceeds configured ±{a['limit']:g} in {a['rows']:,} rows.", 'Still check data-dependent tails and tracking; this is not a physical feasibility certificate.')
    if failed:
        add('WARNING','NON_TIMEOUT',f'{len(failed)} non-timeout closed episodes; {len(failed & bad_ids)} also contain action-limit exceedances.', 'Inspect their returns and durations. A non-timeout is not automatically a fall or a corrupt trajectory.')
    if r['open_episodes']:
        add('INFO','CENSORED_EPISODES',f"{r['open_episodes']} episodes are open at the collection horizon.", 'Do not interpret these as successful or failed episodes; retain valid transitions unless evidence warrants exclusion.')
    current={k:v[-106:] if isinstance(v,list) else v for k,v in r['observation'].items()}
    tails=tail_flags(current,r['observation_sample'],names)
    action_tails=tail_flags(r['action'],r['action_sample'],joints)
    if tails or action_tails:
        add('WARNING','EXTREME_TAILS',f'{len(tails)} current-frame features and {len(action_tails)} action channels have exact extrema more than 20 sampled IQRs from their median.', 'Review exact extrema alongside sampled percentiles. Rare valid recovery states can be flagged; do not automatically remove them.')
    low=[i for i,v in enumerate(r['observation']['std']) if v<1e-6]
    if low:
        add('WARNING','LOW_VARIANCE',f'{len(low)} history features have std < 1e-6.', 'Check intended constants versus missing signals; use an epsilon/floor for normalization and avoid blindly dropping features.')
    std=np.asarray(r['action']['std']); positive=std[std>1e-6]
    if len(positive) and positive.max()/positive.min()>10:
        add('WARNING','ACTION_SCALE_IMBALANCE',f'Nonconstant action std ratio is {positive.max()/positive.min():.2f}×; largest variability: {joints[int(std.argmax())]}.', 'Compare joint-wise BC RMSE; check whether rare outliers inflate scales before considering weighted MSE.')
    if len(positive)<len(std):
        add('INFO','LOW_ACTION_VARIANCE',f'{len(std)-len(positive)} action channels have std ≤ 1e-6.', 'Check if low movement is intended by the task.')
    coverage=command_coverage(sample,names)
    narrow=[x['feature'] for x in coverage if x['degenerate'] or x['occupied_bins']<8 or x['entropy']<.65]
    if narrow:
        add('WARNING','COMMAND_CONCENTRATION',f"Concentrated or sparsely occupied sampled marginal command ranges: {', '.join(narrow)}.", 'Check configured ranges and task-specific desired command mix. Zero commands may intentionally train balance.')
    else:
        add('INFO','COMMAND_COVERAGE','All sampled command marginals occupy at least 8 of 10 central-range bins with normalized entropy ≥ 0.65.', 'This suggests marginal diversity only; joint command combinations, command-event coverage and tracking remain unverified.')
    ep=r['episodes']; nominal=[e for e in ep if e['timeout']]
    reward_flags=[]
    if len(nominal)>=5:
        baseline=np.array([e['return_']/e['length'] for e in nominal]); med=float(np.median(baseline)); mad=float(np.median(np.abs(baseline-med)))
        if mad>1e-9:
            reward_flags=[dict(episode_id=e['episode_id'],mean_reward=e['return_']/e['length'],robust_z=(e['return_']/e['length']-med)/(1.4826*mad)) for e in ep if abs(e['return_']/e['length']-med)>8*1.4826*mad]
            reward_flags.sort(key=lambda e:abs(e['robust_z']),reverse=True)
            if reward_flags:
                add('WARNING','EPISODE_REWARD_TAIL',f'{len(reward_flags)} closed episodes have mean step reward more than 8 robust standard deviations from timeout-episode median.', 'Inspect reward components and trajectory context; reward is task dependent, not a tracking metric.')
        else:
            add('INFO','REWARD_BASELINE','Timeout-episode reward MAD is near zero; robust episode reward screening skipped.', 'Review the episode returns directly.')
    if a['flagged_rows'] and bad_ids:
        sampled_envs=set(r['temporal_env_ids']); overlap=sorted({i % m['num_envs'] for i in bad_ids} & sampled_envs)
        if overlap:
            add('WARNING','TEMPORAL_CONTAMINATION',f'Sampled temporal streams include {len(overlap)} environments with flagged episodes: {overlap}.', 'Raw temporal spectra and autocorrelation may be distorted; repeat after confirmed exclusions.')
    ac=np.asarray(r['temporal']['autocorrelation']); valid=np.asarray(r['temporal']['valid_autocorrelation'])
    if ac.size and np.any(valid[0]):
        median_ac=float(np.median(ac[0][valid[0]]))
        if median_ac>.8:
            add('INFO','TEMPORAL_REDUNDANCY',f'Median valid lag-one action autocorrelation = {median_ac:.3f} (sampled streams).', 'Use reproducible trajectory-aware subsets; do not treat adjacent rows as independent.')
    if r['temporal']['windows']:
        freq=np.asarray(r['temporal']['frequency_hz']); psd=np.asarray(r['temporal']['psd']); power=psd[1:].sum(axis=0); high=psd[freq>=.2/m['policy_dt']].sum(axis=0)
        fraction=np.divide(high,power,out=np.zeros_like(power),where=power>0)
        if np.any(fraction>.25):
            add('WARNING','HIGH_FREQUENCY_ACTIONS',f'{int(np.sum(fraction>.25))} sampled channels have >25% of non-DC spectral power at ≥20% of policy sampling frequency.', 'Inspect oscillatory action commands and controller response. These are action spectra, not measured joint motion; thresholds are descriptive heuristics.')
    add('LIMITATION','PHYSICAL_QUALITY','Stored scaled/clipped/noisy observations and raw submitted actions lack measured tracking, torque and contact-force diagnostics.', 'Run closed-loop velocity, hand position, torso and contact/limit checks. Action and reward statistics cannot certify motor skill quality.')
    return dict(findings=findings,action_tails=action_tails,observation_tails=tails,command_coverage=coverage,reward_outlier_count=len(reward_flags),reward_outlier_examples=reward_flags[:30],review_episode_ids=sorted(set(candidates) | {e['episode_id'] for e in reward_flags}),low_variance_history_indices=low)


def compare_splits(results, samples):
    if 'train' not in results:
        return []
    t=results['train']; names=t['frame_names']+t['metadata']['action_joint_names']; x=samples['train'][:,:135]; rows=[]
    def moments(r,key):
        k=r[key]; return np.array(k['mean'][-106:] if key=='observation' else k['mean']), np.array(k['std'][-106:] if key=='observation' else k['std'])
    tm,ts=(np.concatenate(v) for v in zip(moments(t,'observation'),moments(t,'action')))
    for split,r in results.items():
        if split=='train': continue
        ym,ys=(np.concatenate(v) for v in zip(moments(r,'observation'),moments(r,'action')))
        y=samples[split][:,:135]
        for j,name in enumerate(names):
            q=np.percentile(x[:,j],[1,25,75,99]); spread=q[2]-q[1]
            shift=abs(ym[j]-tm[j])/max(ts[j],1e-6)
            ratio=ys[j]/max(ts[j],1e-6)
            robust=abs(float(np.median(y[:,j])-np.median(x[:,j])))/max(float(spread),1e-6) if spread>1e-6 else None
            # Fixed training quantile bins, with explicit under/overflow; Jensen-Shannon divergence in bits.
            interior=np.unique(np.quantile(x[:,j],np.linspace(.05,.95,19))); edges=np.r_[-np.inf,interior,np.inf]
            p=np.histogram(x[:,j],edges)[0]/len(x); q2=np.histogram(y[:,j],edges)[0]/len(y); mid=(p+q2)/2
            kl=lambda v: float(np.sum(v[v>0]*np.log2(v[v>0]/mid[v>0])))
            js=.5*(kl(p)+kl(q2)); variance_flag=(max(ts[j],ys[j])>1e-6 and (ratio<.5 or ratio>2))
            rows.append(dict(split=split,feature=('action/' if j>=106 else '')+name,mean_shift=float(shift),std_ratio=float(ratio),robust_median_shift=robust,js_divergence=js,flag=bool(shift>.5 or variance_flag or js>.1 or (robust is not None and robust>.5))))
    return rows
