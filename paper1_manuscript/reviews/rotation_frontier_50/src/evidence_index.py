"""Refresh byte/blob/field fingerprints for sources used by this study."""
import hashlib
import json
from pathlib import Path
import subprocess
import numpy as np
from control_model import HERE, PAPER


def digest(data):
    return hashlib.sha256(data).hexdigest()


def run():
    root=PAPER
    relative=[
      'main_2_3_13.pdf',
      'reviews/dual_residual_common_g_20261212/inputs/original_platform.npz',
      'reviews/dual_residual_common_g_20261212/inputs/original_configuration.json',
      'reviews/dual_residual_common_g_20261212/inputs/original_gain_rows.json',
      'reviews/dual_residual_common_g_20261212/inputs/development_reference.npz',
      'results/main13/SUMMARY.json','results/main13/FINAL_AUDIT.json','results/main13/FILE_SHA256.json',
      'results/weighted_045_main13/PROTOCOL.json','results/two_state_main13/SUMMARY.json',
      'results/final_phase_trials_20261208/PHASE_RECEIPT.json',
      'review_audit_20261210/zhou_multiplicative_adaptation/protocol_and_results.json',
      'review_audit_20261210/detector_controls.json',
      'scripts/run_unified_benchmark.py','scripts/run_weighted_045.py','scripts/confirm_two_state_main13.py',
      'scripts/generate_main13_results.py','scripts/audit_main13.py',
      'sections/03_scheduling_optimality.tex','sections/04_scanner_interface.tex',
      'sections/05_experiments.tex','tables/unified_detection.tex']
    public_dir='reviews/dual_residual_common_g_20261212'
    relative.extend(f'{public_dir}/{name}' for name in ('SOURCE_INDEX.json','DEVELOPMENT.md',
        'export_sources.py','experiment_platform.py','baseline_check.py','BASELINE_CHECK.json','detectors.py'))
    relative.extend(path.relative_to(root).as_posix() for path in sorted((root/public_dir/'platform_sources').iterdir()) if path.is_file())
    relative.extend(['review_audit_20261210/zhou_multiplicative_adaptation/scene_summary.csv',
                     'results/weighted_045_main13/validation.npz'])
    for group,prefix in [('weighted_045_main13','scene'),('two_state_main13','scene'),
                         ('unified_half_amplitude_20261208','scene'),('final_phase_trials_20261208','periodic_scene')]:
        relative.extend(f'results/{group}/{prefix}_{i}.npz' for i in range(6))
    rows=[]
    for name in relative:
        path=root/name
        raw=path.read_bytes()
        body=subprocess.check_output(['git','rev-parse',f'8f13bdc:paper1_manuscript/{name}'],cwd=root,text=True).strip()
        item=dict(path=name,commit='8f13bdcbfc9a75078af5ac9dd1fc77084196c1f9',
                  readable=True,bytes=len(raw),sha256=digest(raw),git_blob=body,
                  purpose='Frozen P1 model, schedule, data or manuscript cross-check')
        if path.suffix=='.npz':
            with np.load(path,allow_pickle=False) as data:
                item['read_arrays']={
                    'original_platform.npz':['A','Q','H','R','links','receiver_ids','K_lookup','G_lookup','F_lookup','adjacency','attack_waveforms','rotation_book','time_blocks_6_1','time_blocks_7_1','time_blocks_8_1','time_blocks_8_0'],
                    'development_reference.npz':['gates','mse','early_scores','hits'],
                }.get(path.name, ['maxima'] if path.name=='validation.npz' else ['hits'])
                if path.name=='original_platform.npz':
                    item['read_arrays'].extend(f'time_ha_{w}_{s}' for w,s in ((6,1),(7,1),(8,1),(8,0)))
                if path.name=='development_reference.npz':
                    item['read_arrays']=['gates']
                if path.parent.name=='weighted_045_main13' and path.name.startswith('scene_'):
                    item['read_arrays'].append('mse')
                item['arrays']={key:{'shape':list(data[key].shape),'dtype':str(data[key].dtype)}
                                for key in item['read_arrays']}
        if path.suffix in ('.tex','.py','.json','.md','.csv','.bib'):
            normalized=raw.replace(b'\r\n',b'\n').replace(b'\r',b'\n')
            item['newline']={'CRLF_count':raw.count(b'\r\n'),'LF_count':raw.count(b'\n'),
                             'lf_normalized_sha256':digest(normalized)}
        rows.append(item)
    manifest=dict(public_anchor='8f13bdcbfc9a75078af5ac9dd1fc77084196c1f9',
                  local_development_commit='a1d329e4c8ed1a1a86399eda649c237e1f497f47',
                  attachment={'name':'P1_50node_preflight.zip','found':False},
                  sources=rows)
    (HERE/'SOURCE_INDEX.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    run()
