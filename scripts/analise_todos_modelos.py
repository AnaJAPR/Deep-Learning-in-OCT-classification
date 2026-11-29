"""Consolida Paula (DINOv3, ResNet-50) e Ana Júlia (RETFound, ViT-L, CNN) a partir dos relatórios salvos.

Uso, na raiz do repositório (CPU; requer pandas, numpy, matplotlib):
    python scripts/analise_todos_modelos.py

Não treina nem escolhe nada. Recalcula as métricas de Ana a partir das previsões e confere com os JSON salvos.
Gera tabelas em reports/results/ e figuras (PNG e PDF) em reports/figures/.
"""
from pathlib import Path
import json, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from oct_protocol import CLASSES, evaluate_predictions

R = ROOT / 'reports'; T = R / 'results'; F = R / 'figures'; F.mkdir(exist_ok=True)
FRACTIONS = [1, 5, 10, 25, 100]
LABEL = {'dinov3_vitl16': 'DINOv3 ViT-L', 'retfound_mae_oct': 'RETFound OCT', 'vit_large_supervised': 'ViT-L supervisionado',
         'resnet50': 'ResNet-50', 'small_cnn_scratch': 'CNN do zero'}
# Paleta categórica de referência (ordem fixa, validada para daltonismo); a cor segue o modelo.
COLOR = {'retfound_mae_oct': '#257de0', 'dinov3_vitl16': '#f47230', 'vit_large_supervised': '#00b894',
         'resnet50': '#f2a600', 'small_cnn_scratch': '#ee7fac'}
MARKER = {'retfound_mae_oct': 'o', 'dinov3_vitl16': 's', 'vit_large_supervised': '^', 'resnet50': 'D', 'small_cnn_scratch': 'v'}
TEXT, MUTED, GRID = '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': MUTED, 'axes.labelcolor': TEXT, 'xtick.color': MUTED,
                     'ytick.color': MUTED, 'axes.spines.top': False, 'axes.spines.right': False, 'figure.facecolor': 'white'})
GENERATED = []

def save(fig, name):
    for ext in ['png', 'pdf']:
        fig.savefig(F / f'{name}.{ext}', dpi=200, bbox_inches='tight'); GENERATED.append(F / f'{name}.{ext}')
    plt.close(fig)

# ---------------------------------------------------------------- 1. Resultados de Ana: caminhos e verificação
path_map = pd.read_csv(R / 'ana_execution/path_map.csv')
run_dir = {str(Path(s).parent): str(Path(r).parent) for s, r in zip(path_map.source_path, path_map.repo_path)}
ref = {s: pd.read_csv(ROOT / f'data/splits/{s}_fixed.csv', dtype={'image_id': str}) for s in ['val', 'test']}

def load_ana(split):
    d = pd.read_csv(T / f'ana_{"validation" if split == "val" else "test"}_summary.csv')
    d['run_path'] = d.run_path.map(run_dir); assert d.run_path.notna().all()
    prefix = 'validation' if split == 'val' else 'test'
    for row in d.itertuples():
        pred = pd.read_csv(ROOT / row.run_path / f'{prefix}_predictions.csv', dtype={'image_id': str})
        m, _, _ = evaluate_predictions(ref[split], pred)
        assert np.isclose(m['macro_f1'], row.macro_f1, atol=1e-12) and m['n'] == len(ref[split]), row.run_path
    d['owner'] = 'Ana Júlia'; d['n_eval'] = len(ref[split])
    return d

ana_test, ana_val = load_ana('test'), load_ana('val')
paula_test = pd.read_csv(T / 'test_summary.csv').assign(owner='Paula', n_eval=lambda x: x.n_test)
paula_val = pd.read_csv(T / 'validation_summary.csv').assign(owner='Paula', n_eval=2793)
COMMON = (['owner', 'model', 'adaptation', 'split', 'train_fraction_pct', 'subset_seed', 'n_train', 'n_eval',
           'macro_f1', 'accuracy', 'balanced_accuracy', 'auroc_macro'] + [f'recall_{c}' for c in CLASSES]
          + [f'auroc_{c}' for c in CLASSES] + ['selected_C', 'learning_rate', 'best_epoch', 'epochs_completed',
           'improved_at_limit', 'peak_allocated_gib', 'selected_run_epoch_seconds', 'run_path'])
test = pd.concat([paula_test.reindex(columns=COMMON), ana_test.reindex(columns=COMMON)], ignore_index=True)
val = pd.concat([paula_val.reindex(columns=COMMON), ana_val.reindex(columns=COMMON)], ignore_index=True)
keys = ['model', 'adaptation', 'train_fraction_pct', 'subset_seed']
assert not test.duplicated(keys).any() and not val.duplicated(keys).any()
assert len(test) == 63 and test.split.eq('test').all(), len(test)
test.to_csv(T / 'all_models_test_summary.csv', index=False); val.to_csv(T / 'all_models_validation_summary.csv', index=False)

# ---------------------------------------------------------------- 2. Curvas por fração
curve = (test.groupby(['model', 'adaptation', 'train_fraction_pct']).macro_f1
         .agg(mean='mean', std='std', n='count').reset_index())
curve.to_csv(T / 'all_models_test_learning_curve.csv', index=False)

fig, ax = plt.subplots(figsize=(8.6, 5))
order = ['retfound_mae_oct', 'dinov3_vitl16', 'vit_large_supervised', 'resnet50', 'small_cnn_scratch']
ends = []
for model in order:
    adaptation = 'from_scratch' if model == 'small_cnn_scratch' else 'linear_probe'
    g = curve[(curve.model == model) & (curve.adaptation == adaptation)].sort_values('train_fraction_pct')
    ax.plot(g.train_fraction_pct, g['mean'], color=COLOR[model], lw=2, marker=MARKER[model], ms=7,
            mec='white', mew=1.5, ls='--' if model == 'small_cnn_scratch' else '-',
            label=LABEL[model] + (' (1 semente)' if model == 'small_cnn_scratch' else ' congelado'))
    e = g[g.n > 1]
    ax.errorbar(e.train_fraction_pct, e['mean'], yerr=e['std'], fmt='none', ecolor=COLOR[model], capsize=3, lw=1)
    ends.append([g.iloc[-1]['mean'], LABEL[model]])
ends.sort(reverse=True)                      # rótulos diretos à direita, afastados para não colidir
for i in range(1, len(ends)): ends[i][0] = min(ends[i][0], ends[i - 1][0] - 0.022)
for y, text in ends:
    ax.annotate(text, (1, y), xycoords=('axes fraction', 'data'), xytext=(8, 0), textcoords='offset points',
                va='center', color=TEXT, fontsize=9)
for model in ['retfound_mae_oct', 'dinov3_vitl16']:
    g = curve[(curve.model == model) & (curve.adaptation == 'partial_finetuning')]
    ax.errorbar(g.train_fraction_pct, g['mean'], yerr=g['std'], fmt=MARKER[model], ms=9, mfc='white', mec=COLOR[model],
                mew=2, ecolor=COLOR[model], capsize=3, label=f'{LABEL[model]} ajuste parcial')
ax.set_xscale('log'); ax.set_xticks(FRACTIONS, [f'{f}%' for f in FRACTIONS]); ax.minorticks_off()
ax.set(xlabel='Fração do treino rotulado', ylabel='Macro-F1 no teste (2.797 imagens)', ylim=(0.3, 1.0))
ax.set_title('Desempenho por quantidade de rótulos (média ± desvio entre sementes)', color=TEXT, loc='left')
ax.grid(axis='y', color=GRID, lw=.8); ax.set_axisbelow(True)
ax.legend(frameon=False, loc='lower right', fontsize=8.5)
save(fig, 'all_models_test_learning_curve')

# ---------------------------------------------------------------- 3. Comparações pareadas (mesma fração e semente)
wide = test.pivot_table(index=['adaptation', 'train_fraction_pct', 'subset_seed'], columns='model', values='macro_f1')
pair = wide[['dinov3_vitl16', 'retfound_mae_oct']].dropna().copy()
pair['dinov3_minus_retfound_pp'] = 100 * (pair.dinov3_vitl16 - pair.retfound_mae_oct)
pair.reset_index().to_csv(T / 'paired_dinov3_vs_retfound_test.csv', index=False)
pair_summary = pair.groupby(level=['adaptation', 'train_fraction_pct']).dinov3_minus_retfound_pp.agg(
    mean_pp='mean', std_pp='std', n='count', min_pp='min', max_pp='max').reset_index()
pair_summary.to_csv(T / 'paired_dinov3_vs_retfound_summary.csv', index=False)

fig, ax = plt.subplots(figsize=(8, 4.4))
rows = [('linear_probe', f) for f in FRACTIONS] + [('partial_finetuning', 10)]
names = [f'{f}%\ncongelado' for f in FRACTIONS] + ['10%\najuste parcial']
for x, key in enumerate(rows):
    sub = pair.loc[key] if key in pair_summary.set_index(['adaptation', 'train_fraction_pct']).index else None
    vals = pair.xs(key, level=['adaptation', 'train_fraction_pct']).dinov3_minus_retfound_pp
    ax.scatter(np.full(len(vals), x) + np.linspace(-.12, .12, len(vals)), vals, s=36, color=MUTED, zorder=3,
               edgecolor='white', lw=1, label='Semente' if x == 0 else None)
    ax.scatter([x], [vals.mean()], s=90, marker='D', color=COLOR['dinov3_vitl16'], edgecolor='white', lw=1.5,
               zorder=4, label='Média' if x == 0 else None)
    ax.annotate(f'{vals.mean():+.1f}', (x, vals.mean()), xytext=(12, 0), textcoords='offset points', va='center', fontsize=9, color=TEXT)
ax.axhline(0, color=MUTED, lw=1)
ax.set_xticks(range(len(rows)), names, fontsize=9)
ax.set_ylabel('DINOv3 − RETFound (p.p. de macro-F1)')
ax.set_title('Diferença pareada no teste: valores negativos favorecem o RETFound', color=TEXT, loc='left')
ax.grid(axis='y', color=GRID, lw=.8); ax.set_axisbelow(True); ax.legend(frameon=False, fontsize=9)
save(fig, 'paired_dinov3_minus_retfound')

rf = test[(test.model == 'retfound_mae_oct') & (test.train_fraction_pct == 10)].pivot(
    index='subset_seed', columns='adaptation', values='macro_f1').reindex([17, 42, 2026])
rf['gain_pp'] = 100 * (rf.partial_finetuning - rf.linear_probe)
rf.reset_index().to_csv(T / 'retfound_partial_ft_paired_comparison_repo.csv', index=False)
ft_vs = wide.xs(('partial_finetuning', 10), level=['adaptation', 'train_fraction_pct'])[['dinov3_vitl16', 'retfound_mae_oct']]

fig, ax = plt.subplots(figsize=(6.6, 4.4))
for model in ['retfound_mae_oct', 'dinov3_vitl16']:
    p = test[(test.model == model) & (test.train_fraction_pct == 10)].pivot(index='subset_seed', columns='adaptation', values='macro_f1')
    for seed, row in p.iterrows():
        ax.plot([0, 1], row[['linear_probe', 'partial_finetuning']], color=COLOR[model], lw=1.5, alpha=.55,
                marker=MARKER[model], ms=6, mec='white')
    m = p[['linear_probe', 'partial_finetuning']].mean()
    ax.plot([0, 1], m, color=COLOR[model], lw=2.5, marker=MARKER[model], ms=9, mec='white', mew=1.5, label=f'{LABEL[model]} (média)')
    ax.annotate(f'{LABEL[model]}: {100 * (m.iloc[1] - m.iloc[0]):+.1f} p.p.', (1, m.iloc[1]), xytext=(10, 0),
                textcoords='offset points', va='center', fontsize=9, color=TEXT)
ax.set_xticks([0, 1], ['Congelado + linear', 'Ajuste parcial']); ax.set_xlim(-.2, 1.9)
ax.set_ylabel('Macro-F1 no teste'); ax.set_title('10% do treino: congelado versus ajuste parcial (3 sementes)', color=TEXT, loc='left')
ax.grid(axis='y', color=GRID, lw=.8); ax.set_axisbelow(True); ax.legend(frameon=False, fontsize=9, loc='lower right')
save(fig, 'frozen_vs_partial_ft_retfound_dinov3')

# ---------------------------------------------------------------- 4. Recall por classe e confusões
recall = test.groupby(['model', 'adaptation', 'train_fraction_pct'])[[f'recall_{c}' for c in CLASSES]].mean().reset_index()
recall.to_csv(T / 'all_models_recall_per_class.csv', index=False)
for frac in [1, 10]:
    sel = [(m, 'from_scratch' if m == 'small_cnn_scratch' else 'linear_probe') for m in order]
    if frac == 10: sel += [('retfound_mae_oct', 'partial_finetuning'), ('dinov3_vitl16', 'partial_finetuning')]
    mat = pd.DataFrame([recall[(recall.model == m) & (recall.adaptation == a) & (recall.train_fraction_pct == frac)]
                        [[f'recall_{c}' for c in CLASSES]].iloc[0].to_numpy() for m, a in sel],
                       index=[LABEL[m] + (' — ajuste parcial' if a == 'partial_finetuning' else '') for m, a in sel], columns=CLASSES)
    fig, ax = plt.subplots(figsize=(8.4, .55 * len(mat) + 1.4))
    im = ax.imshow(mat, cmap='Blues', vmin=.5, vmax=1, aspect='auto')
    for i in range(mat.shape[0]):
        for j in range(8):
            v = mat.iat[i, j]; ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=8.5, color='white' if v > .8 else TEXT)
    ax.set_xticks(range(8), CLASSES); ax.set_yticks(range(len(mat)), mat.index)
    ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
    ax.set_title(f'Recall por classe no teste — {frac}% do treino (média das sementes; cor de 0,5 a 1)', color=TEXT, loc='left')
    fig.colorbar(im, ax=ax, fraction=.03, pad=.02); save(fig, f'recall_per_class_p{frac:02d}')

errors = []
for row in ana_test.itertuples():
    cm = pd.read_csv(ROOT / row.run_path / 'test_confusion_counts.csv', index_col=0).loc[CLASSES, CLASSES]
    support = cm.sum(axis=1).to_numpy()
    assert np.array_equal(support, [350, 350, 350, 349, 350, 349, 350, 349])
    assert np.isclose(np.trace(cm.to_numpy()) / support.sum(), row.accuracy, atol=1e-9)
    for a in CLASSES:
        for p in CLASSES:
            if a != p: errors.append(dict(model=row.model, adaptation=row.adaptation, train_fraction_pct=row.train_fraction_pct,
                                          subset_seed=row.subset_seed, true_class=a, predicted_class=p, count=int(cm.loc[a, p]),
                                          fraction_of_true_class=cm.loc[a, p] / cm.loc[a].sum()))
    norm = cm.div(cm.sum(axis=1), axis=0)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, table, title, is_norm in [(axes[0], cm, 'Contagens', False), (axes[1], norm, 'Proporção por classe verdadeira', True)]:
        vmax = 1 if is_norm else cm.to_numpy().max()
        im = ax.imshow(table, cmap='Blues', vmin=0, vmax=vmax)
        ax.set_xticks(range(8), CLASSES, rotation=45, ha='right'); ax.set_yticks(range(8), CLASSES)
        ax.set(xlabel='Classe predita', ylabel='Classe verdadeira', title=title)
        for i in range(8):
            for j in range(8):
                x = table.iat[i, j]
                ax.text(j, i, f'{x:.2f}' if is_norm else str(int(x)), ha='center', va='center', fontsize=8,
                        color='white' if x > vmax / 2 else 'black')
        fig.colorbar(im, ax=ax, fraction=.046)
    name = f'confusion_{row.model}_{row.adaptation}_p{int(row.train_fraction_pct):02d}_seed{int(row.subset_seed)}'
    fig.suptitle(name.replace('_', ' ')); fig.tight_layout(); save(fig, name)
e = pd.DataFrame(errors); e.to_csv(T / 'ana_confusion_pairs_by_run.csv', index=False)
paula_pairs = pd.read_csv(T / 'confusion_pairs_by_run.csv')
allpairs = pd.concat([paula_pairs, e], ignore_index=True)
(allpairs.groupby(['model', 'adaptation', 'train_fraction_pct', 'true_class', 'predicted_class'])
 .agg(mean_count=('count', 'mean'), mean_fraction=('fraction_of_true_class', 'mean'), n_runs=('subset_seed', 'count'))
 .reset_index().sort_values('mean_fraction', ascending=False).to_csv(T / 'all_models_confusion_pairs_summary.csv', index=False))

# ---------------------------------------------------------------- 5. Custos de Ana, no mesmo formato de cost_runs.csv
def read(p): return json.loads(p.read_text(encoding='utf-8'))
cost = []
for short, model in [('retfound', 'retfound_mae_oct'), ('vit_large', 'vit_large_supervised')]:
    p = R / 'embeddings' / short / 'extraction_report.json'; j = read(p)
    cost.append(dict(model=model, stage='extraction_recorded_call', run=model, seconds=j['seconds'],
                     peak_allocated_gib=j.get('peak_allocated_gib'), source=p.relative_to(ROOT).as_posix(),
                     scope=f"new={j['new']}; reused={j['reused']}; batch 16, T4"))
    for p in sorted((R / 'linear_probe' / short).glob('*/trials.json')):
        trials = read(p)
        cost.append(dict(model=model, stage='linear_search_fit', run=p.parent.name, seconds=sum(t['seconds'] for t in trials),
                         source=p.relative_to(ROOT).as_posix(), scope=f'{len(trials)} candidatos; soma seconds'))
for folder, model, stage in [(R / 'partial_ft/retfound', 'retfound_mae_oct', 'partial_ft_candidate'),
                             (R / 'cnn', 'small_cnn_scratch', 'cnn_candidate')]:
    for p in sorted(folder.glob('p*_seed*/*/history.json')):
        h = read(p); lock = read(p.parent.parent / 'selection_lock.json')
        cost.append(dict(model=model, stage=stage, run=p.parent.relative_to(R).as_posix(),
                         seconds=sum(x['train_seconds'] + x['validation_seconds'] + x.get('checkpoint_seconds', 0) for x in h),
                         selected=Path(lock['selected']['run']).name == p.parent.name,
                         peak_allocated_gib=max(x['peak_allocated_gib'] for x in h), source=p.relative_to(ROOT).as_posix(),
                         scope=f'{len(h)} épocas; treino+validação+checkpoint'))
c = pd.DataFrame(cost); c.to_csv(T / 'ana_cost_runs.csv', index=False)
allc = pd.concat([pd.read_csv(T / 'cost_runs.csv'), c], ignore_index=True)
summary = allc.groupby(['model', 'stage']).agg(minutes=('seconds', lambda s: s.sum() / 60), records=('run', 'count'),
                                               peak_allocated_gib=('peak_allocated_gib', 'max')).reset_index()
summary.to_csv(T / 'all_models_cost_summary.csv', index=False)

# ---------------------------------------------------------------- 6. Resumo no terminal
pd.set_option('display.width', 160)
print('Teste: média de macro-F1 por fração')
print(curve.assign(mean=lambda d: d['mean'].round(4), std=lambda d: d['std'].round(4))
      .pivot_table(index=['model', 'adaptation'], columns='train_fraction_pct', values='mean'))
print('\nDINOv3 − RETFound (p.p.):'); print(pair_summary.round(2).to_string(index=False))
print('\nRETFound, ajuste parcial − congelado (10%):'); print(rf.round(4).to_string())
print('\nAjuste parcial 10%, por semente:'); print(ft_vs.round(4).to_string())
print('\nCustos (min):'); print(summary.round(2).to_string(index=False))
print(f'\n{len(GENERATED)} figuras geradas em {F.relative_to(ROOT)}')
