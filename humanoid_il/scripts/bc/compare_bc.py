"""Record or reuse matched expert/student rollouts and publish a side-by-side comparison."""
import argparse
import csv
import html
import json
import math
import shutil
import subprocess
import sys
from fractions import Fraction
from pathlib import Path


METRICS = (
    ('mean_step_reward', 'Mean step reward'),
    ('planar_velocity_rmse', 'Planar velocity RMSE (m/s)'),
    ('yaw_rate_rmse', 'Yaw-rate RMSE (rad/s)'),
    ('max_raw_action', 'Maximum absolute raw action'),
    ('raw_action_delta_rms', 'Raw action difference RMS'),
    ('premature_count', 'Premature terminations'),
    ('timeout_count', 'Timeouts'),
    ('timeout_fraction_completed', 'Timeout fraction (completed episodes)'),
)


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def execute(command):
    print('+ ' + ' '.join(map(str, command)), flush=True)
    subprocess.run(list(map(str, command)), check=True)


def record(policy, checkpoint, output, args):
    command = [sys.executable, '-m', 'humanoid_il.scripts.bc.play_bc', '--policy', policy,
               '--checkpoint', checkpoint, '--output', output, '--num_envs', '1',
               '--steps', args.video_steps + 5, '--seed', args.seed, '--device', args.device,
               '--record-video', '--video-steps', args.video_steps, '--video-stride', args.video_stride]
    if args.clean:
        command.append('--clean')
    if not args.random_velocity:
        command.extend(['--velocity', *args.velocity])
    execute(command)


def load_rollout(directory, policy):
    directory = Path(directory).resolve()
    run = read_json(directory/'run.json')
    metrics = read_json(directory/'metrics.json')
    if run['status'] != 'complete' or run['policy'] != policy or run['num_envs'] != 1:
        raise ValueError(f'{directory}: expected a completed single-environment {policy} rollout')
    if metrics['steps'] != run['requested_steps'] or metrics['transitions'] != metrics['steps']:
        raise ValueError(f'{directory}: inconsistent rollout length')
    videos = sorted((directory/'videos').glob(f'{policy}_*.mp4'))
    if len(videos) != 1 or not videos[0].stat().st_size:
        raise ValueError(f'{directory}: expected exactly one nonempty {policy} video')
    with (directory/'steps.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    if len(rows) != metrics['steps'] or any(int(r['step']) != i for i, r in enumerate(rows, 1)):
        raise ValueError(f'{directory}: incomplete or nonsequential steps.csv')
    return dict(directory=directory, run=run, metrics=metrics, video=videos[0], rows=rows)


def validate_pair(expert, student):
    e, s = expert['run'], student['run']
    for key in ('seed', 'clean', 'fixed_velocity', 'num_envs', 'requested_steps', 'runtime_contract', 'raw_action_limit'):
        if e[key] != s[key]:
            raise ValueError(f'Expert/student mismatch: {key}')
    if e['checkpoint_sha256'] != s['expert_training_checkpoint_sha256']:
        raise ValueError('Reference expert does not match the teacher recorded in student checkpoint')
    if expert['metrics']['steps'] != student['metrics']['steps']:
        raise ValueError('Rollout step counts differ')


def probe(path):
    command = ['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-count_frames', '-show_entries',
               'stream=width,height,avg_frame_rate,nb_read_frames,duration', '-of', 'json', str(path)]
    stream = json.loads(subprocess.check_output(command, text=True))['streams'][0]
    return dict(width=int(stream['width']), height=int(stream['height']), fps=Fraction(stream['avg_frame_rate']),
                frames=int(stream['nb_read_frames']), duration=float(stream['duration']))


def validate_video_pair(expert, student, expected_frames=None, expected_fps=None):
    e, s = probe(expert), probe(student)
    for key in ('width', 'height', 'fps', 'frames'):
        if e[key] != s[key]:
            raise ValueError(f'Video mismatch in {key}: {e[key]} versus {s[key]}')
    if e['fps'] <= 0 or e['frames'] <= 0 or abs(e['duration'] - s['duration']) > 1/float(e['fps']):
        raise ValueError('Invalid or mismatched video duration')
    if expected_frames is not None and e['frames'] != expected_frames:
        raise ValueError(f"Expected {expected_frames} frames, found {e['frames']}")
    if expected_fps is not None and e['fps'] != expected_fps:
        raise ValueError(f"Expected {expected_fps} fps, found {e['fps']}")
    return e


def compose_video(expert, student, output):
    # Match dimensions and duration before composition; do not silently truncate.
    info = validate_video_pair(expert, student)
    # Separate title bars preserve the complete robot image. Static labels avoid
    # FFmpeg filter injection from user-provided experiment names.
    label = ('pad=iw:ih+48:0:48:color=0x192331,drawtext=font=Sans:'
             'text={}:fontcolor=white:fontsize=28:x=(w-tw)/2:y=(48-th)/2,setsar=1')
    fps = str(info['fps'])
    # Explicit constant-rate frame timestamps and one padding frame avoid
    # FFmpeg framesync dropping the final original frame at EOF.
    timing = f'settb=AVTB,setpts=N/(({fps})*TB),tpad=stop_mode=clone:stop=1'
    filters = (f"[0:v]{timing},{label.format('RL EXPERT')}[e];"
               f"[1:v]{timing},{label.format('BC STUDENT')}[s];[e][s]hstack=inputs=2[v]")
    execute(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-n', '-i', expert, '-i', student,
             '-filter_complex_threads', '1', '-filter_complex', filters, '-map', '[v]', '-an',
             '-r', fps, '-fps_mode', 'cfr', '-frames:v', info['frames'],
             '-c:v', 'libx264', '-crf', '18', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', output])
    result = probe(output)
    if result['frames'] != info['frames'] or result['fps'] != info['fps']:
        raise ValueError('Combined video has unexpected timing')
    return result


def make_gif(video, output, start, seconds):
    # One combined GIF, so both panels share a single playback clock.
    filters = ('fps=12,scale=960:-2:flags=lanczos,split[a][b];'
               '[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=3')
    execute(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-n', '-ss', start, '-t', seconds,
             '-i', video, '-filter_complex_threads', '1', '-filter_complex', filters, '-loop', '0', output])


def metric_table(expert, student):
    rows = []
    for key, label in METRICS:
        e, s = expert['metrics'][key], student['metrics'][key]
        rows.append(dict(metric=key, label=label, expert=e, student=s,
                         student_minus_expert=s-e if e is not None and s is not None else None))
    return rows


def format_value(value):
    if value is None:
        return 'N/A'
    return str(value) if isinstance(value, (int, str)) else f'{value:.5f}'


def plot_svg(expert, student, key, title, command_key=None):
    # Pre-step velocities/commands use (step-1)*dt; rewards/actions use logged step time.
    dt = expert['run']['runtime_contract']['policy_dt']
    curves = []
    for rollout, name, color in ((expert, 'Expert', '#2563eb'), (student, 'Student', '#c2410c')):
        curves.append((name, color, [(float(r['time_s'])-dt, float(r[key])) for r in rollout['rows']]))
    if command_key:
        curves.append(('Command (expert)', '#64748b', [(float(r['time_s'])-dt, float(r[command_key])) for r in expert['rows']]))
        if any(e[command_key] != s[command_key] for e, s in zip(expert['rows'], student['rows'])):
            curves.append(('Command (student)', '#15803d', [(float(r['time_s'])-dt, float(r[command_key])) for r in student['rows']]))
    points = [p for _, _, series in curves for p in series]
    xmin, xmax = 0, max(dt, max(x for x, _ in points))
    ymin, ymax = min(0., min(y for _, y in points)), max(0., max(y for _, y in points))
    if not all(math.isfinite(v) for p in points for v in p):
        raise ValueError(f'Nonfinite plot data: {key}')
    if ymin == ymax:
        ymax += 1
    left, top, width, height = 60, 36, 690, 180
    def xy(x, y):
        return left+width*(x-xmin)/(xmax-xmin), top+height*(ymax-y)/(ymax-ymin)
    svg = [f'<svg viewBox="0 0 780 276" role="img" aria-label="{html.escape(title)}">',
           f'<text x="60" y="21" font-size="15" font-weight="600">{html.escape(title)}</text>']
    for i in range(5):
        val = ymin+(ymax-ymin)*i/4
        _, y = xy(0, val)
        svg.append(f'<path d="M60 {y:.2f} H750" stroke="#dbe2ea"/><text x="53" y="{y+4:.2f}" text-anchor="end" font-size="11">{val:.2f}</text>')
        x, _ = xy(xmax*i/4, ymin)
        svg.append(f'<text x="{x:.2f}" y="234" text-anchor="middle" font-size="11">{xmax*i/4:.1f}s</text>')
    for i, (name, color, series) in enumerate(curves):
        pts = ' '.join(f'{x:.2f},{y:.2f}' for x, y in (xy(*p) for p in series))
        dash = ' stroke-dasharray="5 4"' if name.startswith('Command') else ''
        svg.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="1.4"{dash}/>')
        x = 60+170*i
        svg.append(f'<path d="M{x} 257 h18" stroke="{color}" stroke-width="2"{dash}/><text x="{x+23}" y="261" font-size="11">{name}</text>')
    return ''.join(svg)+'</svg>'


def write_report(output, expert, student, table, info):
    run = expert['run']
    rows = ''.join('<tr>'+''.join(f'<td>{html.escape(format_value(r[k]))}</td>' for k in ('label', 'expert', 'student', 'student_minus_expert'))+'</tr>' for r in table)
    plots = ''.join(plot_svg(expert, student, *params) for params in (
        ('actual_vx', 'Forward velocity (m/s)', 'command_vx'),
        ('actual_vy', 'Lateral velocity (m/s)', 'command_vy'),
        ('actual_yaw', 'Yaw rate (rad/s)', 'command_yaw'),
        ('planar_velocity_rmse', 'Instantaneous planar velocity error (m/s)'),
        ('yaw_rate_rmse', 'Instantaneous yaw-rate error (rad/s)')))
    command = html.escape(str(run['fixed_velocity']))
    epoch = html.escape(str(student['run']['checkpoint_epoch']))
    note = ('Single-environment visualization, not a robustness benchmark. Both runs use matched requested settings; '
            'randomization and command sequences can diverge after different resets. Metrics cover the whole rollout, '
            'including five warmup steps for newly recorded runs. Video alignment is by elapsed recording time, not gait phase.')
    (output/'report.html').write_text(f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>HumanoidIL policy comparison</title><style>body{{font:15px/1.6 system-ui,sans-serif;color:#192331;background:#f5f7fa;max-width:1100px;margin:30px auto;padding:0 20px}}video{{width:100%;background:#192331;border-radius:6px}}table{{width:100%;border-collapse:collapse;background:white}}th,td{{padding:9px;text-align:left;border-bottom:1px solid #dbe2ea}}svg{{width:100%;background:white;display:block;margin:12px 0;border-radius:6px}}.note{{color:#475569}}h2{{margin-top:28px}}</style></head><body><h1>G1 — RL expert vs BC student</h1><p>Seed {run['seed']} · clean={run['clean']} · velocity={command} · student epoch={epoch}</p><video src="comparison.mp4" controls loop playsinline preload="metadata"></video><p>{info['frames']} frames · {float(info['fps']):g} FPS · {info['duration']:.2f} s</p><p class="note">{note}</p><h2>Rollout metrics</h2><table><thead><tr><th>Metric</th><th>Expert</th><th>Student</th><th>Student − expert</th></tr></thead><tbody>{rows}</tbody></table><h2>Tracking traces (pre-step)</h2>{plots}<p class="note">Generated from steps.csv. A timeout fraction is undefined when no episode completes.</p></body></html>''', encoding='utf-8')


def upload_wandb(output, manifest, table, args):
    import wandb
    config = dict(protocol=manifest['protocol'], student_checkpoint_sha256=manifest['student']['checkpoint_sha256'],
                  expert_checkpoint_sha256=manifest['expert']['checkpoint_sha256'], student_epoch=manifest['student']['checkpoint_epoch'])
    with wandb.init(project=args.project, entity=args.entity, group='g1_closed_loop', name=output.name,
                    job_type='evaluation', mode=args.wandb_mode, dir=str(output.resolve()), config=config,
                    save_code=False, settings=wandb.Settings(disable_git=True, disable_code=True)) as run:
        values = {f'{policy}/{r["metric"]}': r[policy] for r in table for policy in ('expert', 'student') if r[policy] is not None}
        values['comparison/metrics'] = wandb.Table(columns=['Metric', 'Expert', 'Student', 'Student minus expert'],
                                                  data=[[r['label'], r['expert'], r['student'], r['student_minus_expert']] for r in table])
        values['comparison/video'] = wandb.Video(str(output/'comparison.mp4'), format='mp4', caption='Left: RL expert | Right: BC student')
        run.log(values)
        return dict(run_id=run.id, url=run.url, mode=args.wandb_mode)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--student-checkpoint', type=Path)
    p.add_argument('--expert-checkpoint', type=Path, default=Path('checkpoints/g1/expert/policy.pt'))
    p.add_argument('--expert-run', type=Path, help='Reuse an existing expert playback directory')
    p.add_argument('--student-run', type=Path, help='Reuse an existing student playback directory')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seed', type=int, default=2028)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--clean', action='store_true')
    p.add_argument('--velocity', nargs=3, type=float, default=[0.5, 0., 0.])
    p.add_argument('--random-velocity', action='store_true')
    p.add_argument('--video-steps', type=int, default=1000)
    p.add_argument('--video-stride', type=int, default=2)
    p.add_argument('--gif', action='store_true')
    p.add_argument('--gif-start', type=float, default=0.)
    p.add_argument('--gif-seconds', type=float, default=6.)
    p.add_argument('--logger', choices=['wandb', 'none'], default='wandb')
    p.add_argument('--project', default='HumanoidIL')
    p.add_argument('--entity')
    p.add_argument('--wandb-mode', choices=['online', 'offline'], default='online')
    args = p.parse_args()
    reuse = args.expert_run is not None or args.student_run is not None
    if reuse and (args.expert_run is None or args.student_run is None or args.student_checkpoint is not None):
        p.error('Reuse requires both --expert-run and --student-run; omit --student-checkpoint')
    if not reuse and (args.student_checkpoint is None or not args.student_checkpoint.is_file() or not args.expert_checkpoint.is_file()):
        p.error('Recording requires valid student and expert checkpoint paths')
    if args.video_stride < 1 or args.video_steps < args.video_stride or args.video_steps % args.video_stride or 50 % args.video_stride:
        p.error('Use a video stride dividing 50 Hz and a video step count divisible by the stride')
    if not all(math.isfinite(x) for x in (*args.velocity, args.gif_start, args.gif_seconds)) or args.gif_start < 0 or args.gif_seconds <= 0:
        p.error('Invalid velocity or GIF timing')
    if not all(shutil.which(x) for x in ('ffmpeg', 'ffprobe')):
        p.error('Install FFmpeg (ffmpeg and ffprobe must be on PATH)')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    if not reuse:
        args.expert_run, args.student_run = output/'expert', output/'student'
        record('expert', args.expert_checkpoint, args.expert_run, args)
        record('student', args.student_checkpoint, args.student_run, args)
    expert, student = load_rollout(args.expert_run, 'expert'), load_rollout(args.student_run, 'student')
    validate_pair(expert, student)
    dt = expert['run']['runtime_contract']['policy_dt']
    expected_fps = None if reuse else Fraction(round(1/(dt*args.video_stride)))
    validate_video_pair(expert['video'], student['video'], None if reuse else args.video_steps//args.video_stride, expected_fps)
    info = compose_video(expert['video'], student['video'], output/'comparison.mp4')
    if args.gif:
        if args.gif_start + args.gif_seconds > info['duration'] + 1e-6:
            raise ValueError('Requested GIF interval exceeds video duration')
        make_gif(output/'comparison.mp4', output/'comparison.gif', args.gif_start, args.gif_seconds)
    table = metric_table(expert, student)
    manifest = dict(expert=expert['run'], student=student['run'], expert_run=str(expert['directory']), student_run=str(student['directory']),
                    protocol={k: expert['run'][k] for k in ('seed', 'clean', 'fixed_velocity', 'num_envs', 'requested_steps')},
                    video={**info, 'fps': str(info['fps'])}, reused=reuse, metrics=table,
                    caveat='Matched requested settings, not guaranteed identical trajectories or command sequences.')
    write_json(output/'comparison.json', manifest)
    with (output/'metrics.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    write_report(output, expert, student, table, info)
    print(f'Local comparison saved: {output}', flush=True)
    if args.logger == 'wandb':
        manifest['wandb'] = upload_wandb(output, manifest, table, args)
        write_json(output/'comparison.json', manifest)
        print(f"W&B: {manifest['wandb']['url']}", flush=True)


if __name__ == '__main__':
    main()
