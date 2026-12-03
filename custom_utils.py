import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import textwrap
import math
import matplotlib.colors as mcolors
from matplotlib.patches import Rectangle

def impute_hierarchical(df, target, group_cols, min_group_size=5, verbose=False):
    out = df[target].copy()
    # most specific grouping first, then progressively coarser
    for k in range(len(group_cols), 0, -1):
        if verbose:
            print(f"Imputing {target} using {group_cols[:k]} (min group size: {min_group_size})")
        g = df.groupby(group_cols[:k], dropna=False)[target]   # stats from ORIGINAL values
        fill = g.transform('median').where(g.transform('count') >= min_group_size)
        out = out.fillna(fill)
    return out

def dummies_stats(target_series, dummies, sort_stats_by:str='sum', numerical_target=False):
    
    rows = []
    for idx, option in enumerate(dummies.columns):
        picked = dummies[option].astype('bool')
        mode_vals = target_series[picked].mode()                      # True for people who chose this option
        rows.append({
            'option': option,
            'sum': picked.sum(),
            'with_target': target_series[picked].notna().sum(),
            'missing_%_of_target_values': target_series[picked].isna().mean() * 100,
            'mode':mode_vals[0] if not mode_vals.empty else np.nan
        })
        if numerical_target:
            rows[idx].update({'median': target_series[picked].median(), # must be dict?
                        'mean': target_series[picked].mean(),
                        'min': target_series[picked].min(),
                        'max':target_series[picked].max(),
                        'std':target_series[picked].std()})
        
    summary = pd.DataFrame(rows).set_index('option').round(2)
    return summary.sort_values(sort_stats_by, ascending=False)


def plot_imputed_distribution_numeric(target, imp_target, df):
    
    results = df[[imp_target, target]]
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    fig.suptitle(f'{target} before and after imputation', fontsize=14)

    results.plot(kind='hist', alpha=0.6, bins=10, ax=axes[0], title='Counts')
    results.plot(kind='hist', alpha=0.6, bins=10, density=True, ax=axes[1], title='Density')


def wrap_labels(ax, width=15, axis='x'):
    ticks = ax.get_xticklabels() if axis == 'x' else ax.get_yticklabels()
    labels = [textwrap.fill(t.get_text(), width) for t in ticks]
    if axis == 'x':
        ax.set_xticks(ax.get_xticks())
        ax.set_xticklabels(labels)
    else:
        ax.set_yticks(ax.get_yticks())
        ax.set_yticklabels(labels)


def cols_info_ext(df):
    info = pd.DataFrame({
        'Dtype': df.dtypes,
        'Count': df.count(),
        'Size': len(df),
        'N_missing': df.isna().sum(),
        '%_missing': round(df.isna().mean() * 100, 1),
    }).reset_index(names='Columns')
    return info


def get_dummies_with_missing(df, multiselect_col:str, sep:str=';'):
    ms_series = df[multiselect_col]
    missing_ms = ms_series.isna()
    dummies = ms_series.str.get_dummies(sep=sep)
    dummies = dummies.astype('float')
    dummies.loc[missing_ms] = np.nan
    return dummies


# TODO fix normalisation here
def cross_table_multiselect_with_target(df, target:str, multiselect_col:str, sep:str=';'):
    dummies = get_dummies_with_missing(df=df, 
                                       multiselect_col=multiselect_col, 
                                       sep=sep)
    
    ct_share  = round(dummies.groupby(df[target]).mean() * 100, 1)   # % of the group
    ct_share['Total'] = ct_share.sum(axis=1)
    ct_share = ct_share.sort_values('Total', ascending=False).drop('Total', axis=1)
    return ct_share

def pretty_heatmap(data,
                   xlable,
                   ylable,
                   title,
                   cbar_lable, 
                   figsize=(13, 14), 
                   cmap='YlGnBu',
                   annot=True, 
                   fmt='.2f', 
                   annot_kws={'size': 7},
                   linewidths=0.5,
                   linecolor='white',
                   yticklabels=True,
                   cbar_shrink=0.6,
                   xticks_ha='right',
                   xticks_rotation=45,
                   lable_to_wrap:dict[str,int]={}):
    
    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        data=data,
        cmap=cmap,
        annot=annot, fmt=fmt, annot_kws=annot_kws,
        linewidths=linewidths, linecolor=linecolor,
        yticklabels=yticklabels,
        cbar_kws={'label': cbar_lable, 'shrink': cbar_shrink},
        ax=ax,
    )
    ax.set_xlabel(xlable)
    ax.set_ylabel(ylable)
    ax.set_title(title)
    for axis, width in lable_to_wrap.items():
        wrap_labels(ax, width, axis)
    plt.xticks(rotation=xticks_rotation, ha=xticks_ha)
    plt.tight_layout()
    plt.show()


def plot_colortable(colors, *, ncols=4, sort_colors=True):

    cell_width = 212
    cell_height = 22
    swatch_width = 48
    margin = 12

    # Sort colors by hue, saturation, value and name.
    if sort_colors is True:
        names = sorted(
            colors, key=lambda c: tuple(mcolors.rgb_to_hsv(mcolors.to_rgb(c))))
    else:
        names = list(colors)

    n = len(names)
    nrows = math.ceil(n / ncols)

    width = cell_width * ncols + 2 * margin
    height = cell_height * nrows + 2 * margin
    dpi = 72

    fig, ax = plt.subplots(figsize=(width / dpi, height / dpi), dpi=dpi)
    fig.subplots_adjust(margin/width, margin/height,
                        (width-margin)/width, (height-margin)/height)
    ax.set_xlim(0, cell_width * ncols)
    ax.set_ylim(cell_height * (nrows-0.5), -cell_height/2.)
    ax.yaxis.set_visible(False)
    ax.xaxis.set_visible(False)
    ax.set_axis_off()

    for i, name in enumerate(names):
        row = i % nrows
        col = i // nrows
        y = row * cell_height

        swatch_start_x = cell_width * col
        text_pos_x = cell_width * col + swatch_width + 7

        ax.text(text_pos_x, y, name, fontsize=14,
                horizontalalignment='left',
                verticalalignment='center')

        ax.add_patch(
            Rectangle(xy=(swatch_start_x, y-9), width=swatch_width,
                      height=18, facecolor=colors[name], edgecolor='0.7')
        )

    return fig

def create_long_table(df, id_col:str, multi_choice_col:str, long_col_name:str, delimiter:str=';'):
    df_long = (
    df[[id_col, multi_choice_col]]
    .dropna()
    .assign(**{long_col_name: lambda d: d[multi_choice_col].str.split(delimiter)})
    .explode(long_col_name)[[id_col, long_col_name]])
    return df_long

if __name__ == '__main__':
    plot_colortable(mcolors.CSS4_COLORS)
    plt.show()